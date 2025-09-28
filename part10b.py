import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms, models
from transformers import BertTokenizer, BertModel 
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

import sys
import time


EMBED_DIM = 768
HIDDEN_DIM = 500
NUM_HEADS = 8
NUM_ENC_LAYERS = 6


LR_BERT_EMB_OVERALL = 1e-5  
LR_BERT_EMB_EMBEDDING = 2e-6 
EPOCHS_BERT_EMB = 10 
BATCH_SIZE = 32
OUTPUT_SUFFIX = '_10b_bert'




class CLEVRDataset(Dataset):
    
    def __init__(self, split, base_dataset_path, save_path, tokenizer, max_len, transform=None, force_retokenize=False):
        assert split in ['trainA', 'valA', 'testA'], f"Invalid split: {split}"
        print(f"Initializing CLEVRDataset for split: {split}")

        self.split = split
        self.base_dataset_path = base_dataset_path
        self.save_path = save_path
        self.transform = transform
        self.tokenizer = tokenizer
        self.max_len = max_len

        self.image_dir = os.path.join(base_dataset_path, 'images', split)
        self.question_file = os.path.join(base_dataset_path, 'questions', f"CLEVR_{split}_questions.json")

        os.makedirs(self.save_path, exist_ok=True)

        self.tokenized_file_path = os.path.join(self.save_path, f"clevr_{split}_tokenized_{max_len}.npz")
        self.answer_map_file = os.path.join(self.save_path, 'answer2idx.json')

        if not os.path.exists(self.question_file): raise FileNotFoundError(f"Question file not found: {self.question_file}")
        if not os.path.exists(self.image_dir): raise FileNotFoundError(f"Image directory not found: {self.image_dir}")

        print(f"Loading questions from: {self.question_file}")
        with open(self.question_file, 'r') as f: self.data = json.load(f)['questions']

        if os.path.exists(self.tokenized_file_path) and not force_retokenize:
            print(f"Loading pre-tokenized data from: {self.tokenized_file_path}")
            npz_data = np.load(self.tokenized_file_path)
            self.input_ids = npz_data['input_ids']; self.attention_mask = npz_data['attention_mask']
            if len(self.input_ids) != len(self.data): print(f"WARNING: Mismatch length. Retokenizing."); self._tokenize_and_save()
        else: print(f"Tokenizing data for split {split}..."); self._tokenize_and_save()

        if split == 'trainA':
            print("Generating answer map from trainA data...")
            all_answers = sorted(set(q['answer'] for q in self.data))
            self.answer2idx = {a: i for i, a in enumerate(all_answers)}; self.idx2answer = {i: a for a, i in self.answer2idx.items()}
            print(f"Created answer map with {len(self.answer2idx)} answers.")
            try:
                with open(self.answer_map_file, 'w') as f: json.dump(self.answer2idx, f, indent=4); print(f"Saved answer map to: {self.answer_map_file}")
            except IOError as e: print(f"ERROR: Could not write answer map file: {e}"); raise
        else:
            if not os.path.exists(self.answer_map_file): raise FileNotFoundError(f"Answer map not found: {self.answer_map_file}. Run trainA first.")
            print(f"Loading answer map from: {self.answer_map_file}")
            with open(self.answer_map_file, 'r') as f: self.answer2idx = json.load(f)
            self.idx2answer = {int(i): a for a, i in self.answer2idx.items()}
            print(f"Loaded answer map with {len(self.answer2idx)} answers.")

        self.num_classes = len(self.answer2idx)
        print(f"Dataset init complete for {split}. Samples: {len(self.data)}")

    def _tokenize_and_save(self):
        questions_text = [q['question'] for q in self.data]
        tokens = self.tokenizer(questions_text, padding='max_length', truncation=True, max_length=self.max_len, return_tensors='np')
        self.input_ids = tokens['input_ids']; self.attention_mask = tokens['attention_mask']
        try:
            np.savez(self.tokenized_file_path, input_ids=self.input_ids, attention_mask=self.attention_mask)
            print(f"Saved tokenized data to: {self.tokenized_file_path}")
        except IOError as e: print(f"ERROR: Could not write tokenized data file: {e}"); raise

    def __len__(self): return min(len(self.data), len(self.input_ids))

    def __getitem__(self, idx):
        if idx >= len(self.data) or idx >= len(self.input_ids): raise IndexError(f"Index {idx} out of bounds.")
        sample = self.data[idx]
        image_filename = sample['image_filename']
        image_path = os.path.join(self.image_dir, image_filename)
        try:
            image = Image.open(image_path).convert('RGB')
            if self.transform: image = self.transform(image)
        except FileNotFoundError: print(f"ERROR: Image file not found: {image_path}. Returning zeros."); image = torch.zeros((3, 224, 224))
        except Exception as e: print(f"ERROR: loading image {image_path}: {e}. Returning zeros."); image = torch.zeros((3, 224, 224))
        input_id = self.input_ids[idx]; attention = self.attention_mask[idx]
        label = self.answer2idx.get(sample['answer'], 0)
        return {'image': image, 'input_ids': torch.tensor(input_id, dtype=torch.long), 'attention_mask': torch.tensor(attention, dtype=torch.long),
                'labels': torch.tensor(label, dtype=torch.long), 'question_text': sample['question'], 'answer_text': sample['answer'], 'image_filename': image_filename}






class ImageEncoder(nn.Module):
    def __init__(self, embed_dim=EMBED_DIM):
        super().__init__()
        try: resnet = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
        except TypeError: print("WARNING: Using pretrained=True for ResNet101."); resnet = models.resnet101(pretrained=True)
        modules = list(resnet.children())[:-2]; self.backbone = nn.Sequential(*modules)
        self.project = nn.Linear(2048, embed_dim)
        for param in self.backbone.parameters(): param.requires_grad = False 
        print("ImageEncoder initialized.")
    def forward(self, x):
        features = self.backbone(x); B, C, H, W = features.shape
        features = features.view(B, C, H * W).permute(0, 2, 1); return self.project(features)

class TextEncoder(nn.Module):
    def __init__(self, vocab_size, max_len, embed_dim=EMBED_DIM, num_layers=NUM_ENC_LAYERS, nhead=NUM_HEADS):
        super().__init__(); self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len + 1, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=nhead, batch_first=False)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        print(f"TextEncoder initialized ({num_layers} layers, batch_first=False).")
    def forward(self, input_ids, attention_mask):
        B, L = input_ids.size(); tok_emb = self.token_embedding(input_ids)
        cls_token = self.cls_token.expand(B, -1, -1); x = torch.cat([cls_token, tok_emb], dim=1)
        x = x + self.pos_embedding[:, :(L + 1), :]; x = x.permute(1, 0, 2)
        cls_mask = torch.zeros((B, 1), dtype=torch.bool, device=input_ids.device)
        key_padding_mask = (attention_mask == 0)
        full_key_padding_mask = torch.cat([cls_mask, key_padding_mask], dim=1)
        encoded = self.transformer(x, src_key_padding_mask=full_key_padding_mask)
        return encoded.permute(1, 0, 2)

class CrossAttentionFusion(nn.Module):
    def __init__(self, embed_dim=EMBED_DIM, num_heads=NUM_HEADS):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        print("CrossAttentionFusion initialized (batch_first=True).")
    def forward(self, text_feat, image_feat):
        attn_output, _ = self.cross_attn(query=text_feat, key=image_feat, value=image_feat)
        return attn_output, attn_output[:, 0, :]

class Classifier(nn.Module):
    def __init__(self, num_classes, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, num_classes))
        print(f"Classifier initialized ({num_classes} classes, Simple MLP).")
    def forward(self, x): return self.mlp(x)

class CLEVRModel(nn.Module):
    def __init__(self, vocab_size, max_len, embed_dim, num_classes):
        super().__init__(); self.image_encoder = ImageEncoder(embed_dim)
        self.text_encoder = TextEncoder(vocab_size, max_len, embed_dim)
        self.fusion = CrossAttentionFusion(embed_dim); self.classifier = Classifier(num_classes, embed_dim)
        print("CLEVRModel composed.")
    def forward(self, images, input_ids, attention_mask):
        img_feat = self.image_encoder(images); txt_feat = self.text_encoder(input_ids, attention_mask)
        _, cls_rep = self.fusion(txt_feat, img_feat); return self.classifier(cls_rep)





def get_tokenizer(model_name='bert-base-uncased'):
    print(f"Attempting to load tokenizer: {model_name}")
    offline_path = "/kaggle/input/bert-tokenizer-offline"
    if os.path.isdir(offline_path):
         print(f"Found offline tokenizer path: {offline_path}. Loading from there.")
         model_name_or_path = offline_path
    else:
         print(f"Offline tokenizer path not found. Loading '{model_name}'.")
         model_name_or_path = model_name
    try: return BertTokenizer.from_pretrained(model_name_or_path)
    except Exception as e: print(f"ERROR: Failed to load tokenizer from {model_name_or_path}: {e}"); raise

def get_transforms():
    return transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def determine_max_len(tokenizer, base_dataset_path, save_path, force_recalc=False):
    max_len_file = os.path.join(save_path, 'max_len.json')
    if os.path.exists(max_len_file) and not force_recalc:
        print(f"Loading max_len from {max_len_file}");
        with open(max_len_file, 'r') as f: return json.load(f)['max_len']
    print("Determining max token length across splits...")
    all_questions = []; splits = ['trainA', 'valA', 'testA']
    for split in splits:
        q_file = os.path.join(base_dataset_path, 'questions', f"CLEVR_{split}_questions.json")
        if os.path.exists(q_file):
            with open(q_file, 'r') as f:
                try: all_questions.extend([q['question'] for q in json.load(f)['questions']])
                except Exception as e: print(f"WARNING: Could not read/parse {q_file}: {e}")
        else: print(f"WARNING: Question file not found for max_len calc: {q_file}")
    if not all_questions: print("ERROR: No questions found for max_len."); exit(1)
    tokenized_all = tokenizer(all_questions, padding=False, truncation=False)
    max_len = max(len(x) for x in tokenized_all['input_ids']); print(f"Determined max_len: {max_len}")
    os.makedirs(save_path, exist_ok=True)
    with open(max_len_file, 'w') as f: json.dump({'max_len': max_len}, f)
    print(f"Saved max_len to {max_len_file}"); return max_len




def train_model(model, dataloaders, device, criterion, optimizer, num_epochs, save_path, model_suffix=OUTPUT_SUFFIX):
    
    start_time = time.time()
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    for epoch in range(num_epochs):
        print(f"\n--- Epoch {epoch+1}/{num_epochs} ---")
        model.train(); running_loss_train=0.0; running_corrects_train=0; total_samples_train=0
        loader_train = dataloaders['train']; print(f"Starting Training Phase for Epoch {epoch+1}...")
        for batch in loader_train:
            images=batch['image'].to(device); input_ids=batch['input_ids'].to(device)
            attention_mask=batch['attention_mask'].to(device) if 'attention_mask' in batch else torch.ones_like(input_ids).to(device)
            labels=batch['labels'].to(device); optimizer.zero_grad()
            with torch.set_grad_enabled(True):
                outputs = model(images, input_ids, attention_mask); loss = criterion(outputs, labels); preds = outputs.argmax(dim=1)
                loss.backward(); optimizer.step()
            running_loss_train += loss.item()*images.size(0); running_corrects_train += torch.sum(preds==labels.data); total_samples_train += labels.size(0)
        epoch_loss_train=running_loss_train/total_samples_train if total_samples_train>0 else 0
        epoch_acc_train=running_corrects_train.double()/total_samples_train if total_samples_train>0 else 0
        history['train_loss'].append(epoch_loss_train); history['train_acc'].append(epoch_acc_train.item())
        print(f"Finished Training Phase for Epoch {epoch+1}.")
        model.eval(); running_loss_val=0.0; running_corrects_val=0; total_samples_val=0
        loader_val = dataloaders['val']; print(f"Starting Validation Phase for Epoch {epoch+1}...")
        with torch.no_grad():
            for batch in loader_val:
                images=batch['image'].to(device); input_ids=batch['input_ids'].to(device)
                attention_mask=batch['attention_mask'].to(device) if 'attention_mask' in batch else torch.ones_like(input_ids).to(device)
                labels=batch['labels'].to(device)
                outputs = model(images, input_ids, attention_mask); loss = criterion(outputs, labels); preds = outputs.argmax(dim=1)
                running_loss_val += loss.item()*images.size(0); running_corrects_val += torch.sum(preds==labels.data); total_samples_val += labels.size(0)
        epoch_loss_val=running_loss_val/total_samples_val if total_samples_val>0 else 0
        epoch_acc_val=running_corrects_val.double()/total_samples_val if total_samples_val>0 else 0
        history['val_loss'].append(epoch_loss_val); history['val_acc'].append(epoch_acc_val.item())
        print(f"Finished Validation Phase for Epoch {epoch+1}.")
        print(f"Epoch {epoch+1} Summary: Train Loss: {epoch_loss_train:.4f}, Train Acc: {epoch_acc_train:.4f} | Val Loss: {epoch_loss_val:.4f}, Val Acc: {epoch_acc_val:.4f}")
        epoch_model_path = os.path.join(save_path, f'model_epoch_{epoch+1}{model_suffix}.pt') 
        try: torch.save(model.state_dict(), epoch_model_path); print(f"Saved model: {epoch_model_path}")
        except IOError as e: print(f"ERROR: Could not save model for epoch {epoch+1}: {e}")
    time_elapsed=time.time()-start_time; print(f'\nTraining complete in {time_elapsed//60:.0f}m {time_elapsed%60:.0f}s')
    history_path = os.path.join(save_path, f'training_history{model_suffix}.json') 
    try:
        with open(history_path, 'w') as f: json.dump(history, f, indent=4); print(f"History saved: {history_path}")
    except IOError as e: print(f"ERROR: Could not save history: {e}")
    return history

def evaluate_model(model, dataloader, device, criterion):
    
    print("\n--- Starting Evaluation ---"); model.eval(); all_preds=[]; all_labels=[]; running_loss=0.0; total_samples=0
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Evaluating", file=sys.stdout, leave=False)
        for batch in pbar:
            images=batch['image'].to(device); input_ids=batch['input_ids'].to(device)
            attention_mask=batch['attention_mask'].to(device) if 'attention_mask' in batch else torch.ones_like(input_ids).to(device)
            labels=batch['labels'].to(device)
            outputs = model(images, input_ids, attention_mask); loss = criterion(outputs, labels); preds = outputs.argmax(dim=1)
            running_loss += loss.item()*images.size(0); all_preds.extend(preds.cpu().numpy()); all_labels.extend(labels.cpu().numpy()); total_samples += labels.size(0)
    avg_loss=running_loss/total_samples if total_samples > 0 else 0; accuracy=accuracy_score(all_labels, all_preds)
    precision,recall,f1,_ = precision_recall_fscore_support(all_labels,all_preds,average='macro',zero_division=0)
    print(f"Eval Results: Loss:{avg_loss:.4f}, Acc:{accuracy:.4f}, P:{precision:.4f}, R:{recall:.4f}, F1:{f1:.4f}")
    return {'loss':avg_loss,'accuracy':accuracy,'precision_macro':precision,'recall_macro':recall,'f1_macro':f1}

def plot_curves(history, save_path, plot_suffix=OUTPUT_SUFFIX):
    
    if not history or not history.get('train_loss'): print("WARNING: History empty. Skipping plotting."); return
    epochs=range(1,len(history['train_loss'])+1); plt.figure(figsize=(12,5)); plt.subplot(1,2,1)
    plt.plot(epochs,history['train_loss'],'bo-',label='Train loss'); plt.plot(epochs,history['val_loss'],'ro-',label='Val loss')
    plt.title('Loss'); plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.legend(); plt.grid(True); plt.subplot(1,2,2)
    plt.plot(epochs,history['train_acc'],'bo-',label='Train acc'); plt.plot(epochs,history['val_acc'],'ro-',label='Val acc')
    plt.title('Accuracy'); plt.xlabel('Epochs'); plt.ylabel('Accuracy'); plt.legend(); plt.grid(True); plt.tight_layout()
    plot_filename=os.path.join(save_path,f'training_curves{plot_suffix}.png')
    try: plt.savefig(plot_filename); print(f"Curves saved: {plot_filename}"); plt.close()
    except Exception as e: print(f"ERROR: Failed to save plot: {e}")




if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="COL774 Assignment 4 - Part 10b: BERT Embedding Init")
    parser.add_argument('--mode', type=str, required=True, choices=['train', 'inference'], help="Mode")
    parser.add_argument('--dataset', type=str, required=True, help="Path to base CLEVR dataset")
    parser.add_argument('--model_path', type=str, required=True, help="Path to input model checkpoint (from Part 8, 9, or 10a)")
    parser.add_argument('--save_path', type=str, required=True, help="Path to save outputs")
    parser.add_argument('--force_retokenize', action='store_true', help="Force re-tokenization.")
    parser.add_argument('--force_recalc_maxlen', action='store_true', help="Force recalculation of max_len.")
    parser.add_argument('--num_workers', type=int, default=2, help="DataLoader num_workers") 
    parser.add_argument('--lr_overall', type=float, default=LR_BERT_EMB_OVERALL, help="LR for general model parameters")
    parser.add_argument('--lr_embedding', type=float, default=LR_BERT_EMB_EMBEDDING, help="LR for BERT embedding layer")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_path, exist_ok=True)

    
    print("="*60 + f"\nStarting Part 10b (BERT Embeddings) - Mode: {args.mode}\n" + "="*60)
    print(f"Args: {vars(args)}"); print(f"Device: {device}")

    try:
        tokenizer = get_tokenizer(); transform = get_transforms()
        max_len = determine_max_len(tokenizer, args.dataset, args.save_path, args.force_recalc_maxlen)
        train_dataset = CLEVRDataset('trainA', args.dataset, args.save_path, tokenizer, max_len, transform, args.force_retokenize)
        val_dataset = CLEVRDataset('valA', args.dataset, args.save_path, tokenizer, max_len, transform, args.force_retokenize)
        test_dataset = CLEVRDataset('testA', args.dataset, args.save_path, tokenizer, max_len, transform, args.force_retokenize)
        num_classes = train_dataset.num_classes; print(f"Num classes: {num_classes}")
        dataloaders = {
            'train': DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=args.num_workers, pin_memory=device!=torch.device('cpu')),
            'val': DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=args.num_workers, pin_memory=device!=torch.device('cpu')),
            'test': DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=args.num_workers, pin_memory=device!=torch.device('cpu'))
        }; print(f"Dataloaders created ({args.num_workers} workers).")
        model = CLEVRModel(tokenizer.vocab_size, max_len, EMBED_DIM, num_classes).to(device)
        criterion = nn.CrossEntropyLoss() 
    except Exception as e: print(f"\n!!! ERROR during setup/data loading: {e}\n"); import traceback; traceback.print_exc(); exit(1)

    if args.mode == 'train':
        print(f"Loading base weights from: {args.model_path}")
        if not os.path.exists(args.model_path): print(f"ERROR: Input model not found: {args.model_path}"); exit(1)
        try: model.load_state_dict(torch.load(args.model_path, map_location=device)); print("Loaded base weights.")
        except Exception as e: print(f"\n!!! ERROR loading base weights: {e}\n"); import traceback; traceback.print_exc(); exit(1)

        
        try:
            print("Loading pre-trained BERT model for embeddings...")
            bert_for_embs = BertModel.from_pretrained('bert-base-uncased')
            bert_embeddings = bert_for_embs.embeddings.word_embeddings.weight.data.clone().to(device) 
            print(f"BERT embedding shape: {bert_embeddings.shape}")
            del bert_for_embs 

            target_embedding_layer = model.text_encoder.token_embedding
            if target_embedding_layer.weight.size(0) == bert_embeddings.size(0) and \
               target_embedding_layer.weight.size(1) == bert_embeddings.size(1):
                print("Vocab sizes and embedding dims match. Copying BERT embedding weights...")
                target_embedding_layer.weight.data.copy_(bert_embeddings)
                print("Copied BERT weights to model's token embedding layer.")
            else:
                print(f"FATAL: Vocab/Embedding dim mismatch! Model: {target_embedding_layer.weight.shape}, BERT: {bert_embeddings.shape}.")
                exit(1)
        except Exception as e: print(f"\n!!! ERROR loading BERT or init embeddings: {e}\n"); import traceback; traceback.print_exc(); exit(1)

        
        
        for param in model.image_encoder.backbone.parameters(): param.requires_grad = True
        for param in model.image_encoder.project.parameters(): param.requires_grad = True
        for param in model.text_encoder.parameters(): param.requires_grad = True 
        for param in model.fusion.parameters(): param.requires_grad = True
        for param in model.classifier.parameters(): param.requires_grad = True

        
        
        

        
        optimizer_grouped_parameters = [
            {'params': model.text_encoder.token_embedding.parameters(), 'lr': args.lr_embedding},
            {'params': [p for n, p in model.named_parameters() if not n.startswith('text_encoder.token_embedding') and p.requires_grad], 'lr': args.lr_overall}
        ]
        optimizer = optim.Adam(optimizer_grouped_parameters)
        print(f"Using Adam with differential LR: Embeddings LR={args.lr_embedding}, Overall LR={args.lr_overall}")
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Training {trainable_params:,} parameters.")


        
        print(f"Starting training with {EPOCHS_BERT_EMB} epochs...")
        try:
            history = train_model(model=model, dataloaders=dataloaders, device=device, criterion=criterion,
                                  optimizer=optimizer, num_epochs=EPOCHS_BERT_EMB, save_path=args.save_path,
                                  model_suffix=OUTPUT_SUFFIX) 
        except Exception as e: print(f"\n!!! ERROR during training: {e}\n"); import traceback; traceback.print_exc(); exit(1)

        plot_curves(history, args.save_path, plot_suffix=OUTPUT_SUFFIX) 
        print(f"\nTraining finished. Models for each epoch saved in: {args.save_path}")

    elif args.mode == 'inference':
        print(f"Loading model from: {args.model_path}")
        if not os.path.exists(args.model_path): print(f"ERROR: Model not found: {args.model_path}"); exit(1)
        try: model.load_state_dict(torch.load(args.model_path, map_location=device)); print("Loaded model.")
        except Exception as e: print(f"\n!!! ERROR loading weights: {e}\n"); import traceback; traceback.print_exc(); exit(1)
        print("Evaluating model on test set...")
        try: evaluate_model(model, dataloaders['test'], device, criterion)
        except Exception as e: print(f"\n!!! ERROR during inference: {e}\n"); import traceback; traceback.print_exc(); exit(1)
    print("="*60 + "\nPart 10b script finished.\n" + "="*60)
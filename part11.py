import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms, models
from transformers import BertTokenizer

from tqdm import tqdm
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
BATCH_SIZE = 32 




class CLEVRDatasetZeroShot(Dataset):
    def __init__(self, split, base_dataset_path, tokenizer, max_len, answer2idx, transform=None):
        assert split == 'testB', f"This Dataset class is for 'testB', got: {split}"
        print(f"Initializing CLEVRDatasetZeroShot for split: {split}")

        self.split = split; self.base_dataset_path = base_dataset_path
        self.transform = transform; self.tokenizer = tokenizer
        self.max_len = max_len; self.answer2idx = answer2idx

        self.image_dir = os.path.join(base_dataset_path, 'images', split)
        self.question_file = os.path.join(base_dataset_path, 'questions', f"CLEVR_{split}_questions.json")

        if not os.path.exists(self.question_file): raise FileNotFoundError(f"Q file not found: {self.question_file}")
        if not os.path.exists(self.image_dir): raise FileNotFoundError(f"Image dir not found: {self.image_dir}")

        print(f"Loading questions from: {self.question_file}")
        with open(self.question_file, 'r') as f: self.data = json.load(f)['questions']

        print(f"Tokenizing {len(self.data)} questions for {split} (max_len={max_len})...")
        questions_text = [q['question'] for q in self.data]
        tokens = self.tokenizer(questions_text, padding='max_length', truncation=True, max_length=self.max_len, return_tensors='np')
        self.input_ids = tokens['input_ids']; self.attention_mask = tokens['attention_mask']
        print(f"Tokenization complete for {split}.")

        self.num_classes = len(self.answer2idx)
        print(f"ZeroShot Dataset init. Samples: {len(self.data)}. Num classes (TrainA map): {self.num_classes}")

    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        
        if idx >= len(self.data): raise IndexError(f"Index {idx} out of bounds.")
        sample=self.data[idx]; image_filename=sample['image_filename']
        image_path=os.path.join(self.image_dir, image_filename)
        try:
            image=Image.open(image_path).convert('RGB')
            if self.transform: image = self.transform(image)
        except FileNotFoundError: print(f"ERROR: Image not found: {image_path}"); image=torch.zeros((3,224,224))
        except Exception as e: print(f"ERROR loading image {image_path}: {e}"); image=torch.zeros((3,224,224))
        input_id=self.input_ids[idx]; attention=self.attention_mask[idx]
        label=self.answer2idx.get(sample['answer'],0)
        return {'image':image, 'input_ids':torch.tensor(input_id,dtype=torch.long),
                'attention_mask':torch.tensor(attention,dtype=torch.long),
                'labels':torch.tensor(label,dtype=torch.long),
                'question_text':sample['question'], 'answer_text':sample['answer'],
                'image_filename':image_filename}





class ImageEncoder(nn.Module):
    def __init__(self, embed_dim=EMBED_DIM):
        super().__init__()
        try: resnet = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
        except TypeError: print("WARNING: Using pretrained=True for ResNet101."); resnet = models.resnet101(pretrained=True)
        modules=list(resnet.children())[:-2]; self.backbone=nn.Sequential(*modules); self.project=nn.Linear(2048,embed_dim)
        for param in self.backbone.parameters(): param.requires_grad=False
        print("ImageEncoder structure initialized.")
    def forward(self,x): features=self.backbone(x); B,C,H,W=features.shape; features=features.view(B,C,H*W).permute(0,2,1); return self.project(features)

class TextEncoder(nn.Module):
    def __init__(self,vocab_size,max_len,embed_dim=EMBED_DIM,num_layers=NUM_ENC_LAYERS,nhead=NUM_HEADS):
        super().__init__(); self.token_embedding=nn.Embedding(vocab_size,embed_dim); self.cls_token=nn.Parameter(torch.randn(1,1,embed_dim))
        self.pos_embedding=nn.Parameter(torch.randn(1,max_len+1,embed_dim))
        encoder_layer=nn.TransformerEncoderLayer(d_model=embed_dim,nhead=nhead,batch_first=False) 
        self.transformer=nn.TransformerEncoder(encoder_layer,num_layers=num_layers)
        print(f"TextEncoder structure initialized ({num_layers} layers, batch_first=False).")
    def forward(self,input_ids,attention_mask):
        B,L=input_ids.size(); tok_emb=self.token_embedding(input_ids); cls_token=self.cls_token.expand(B,-1,-1)
        x=torch.cat([cls_token,tok_emb],dim=1); x=x+self.pos_embedding[:,:(L+1),:]; x=x.permute(1,0,2)
        cls_mask=torch.zeros((B,1),dtype=torch.bool,device=input_ids.device); key_padding_mask=(attention_mask==0)
        full_key_padding_mask=torch.cat([cls_mask,key_padding_mask],dim=1)
        encoded=self.transformer(x,src_key_padding_mask=full_key_padding_mask); return encoded.permute(1,0,2)

class CrossAttentionFusion(nn.Module):
    def __init__(self,embed_dim=EMBED_DIM,num_heads=NUM_HEADS):
        super().__init__(); self.cross_attn=nn.MultiheadAttention(embed_dim=embed_dim,num_heads=num_heads,batch_first=True)
        print("CrossAttentionFusion structure initialized.")
    def forward(self,text_feat,image_feat): attn_output,_=self.cross_attn(query=text_feat,key=image_feat,value=image_feat); return attn_output,attn_output[:,0,:]

class Classifier(nn.Module):
    def __init__(self,num_classes,embed_dim=EMBED_DIM,hidden_dim=HIDDEN_DIM):
        super().__init__(); self.mlp=nn.Sequential(nn.Linear(embed_dim,hidden_dim),nn.ReLU(),nn.Linear(hidden_dim,num_classes))
        print(f"Classifier structure initialized ({num_classes} classes, Simple MLP).")
    def forward(self,x): return self.mlp(x)

class CLEVRModel(nn.Module):
    def __init__(self,vocab_size,max_len,embed_dim,num_classes):
        super().__init__(); self.image_encoder=ImageEncoder(embed_dim); self.text_encoder=TextEncoder(vocab_size,max_len,embed_dim)
        self.fusion=CrossAttentionFusion(embed_dim); self.classifier=Classifier(num_classes,embed_dim)
        print("CLEVRModel structure composed.")
    def forward(self,images,input_ids,attention_mask):
        img_feat=self.image_encoder(images); txt_feat=self.text_encoder(input_ids,attention_mask)
        _,cls_rep=self.fusion(txt_feat,img_feat); return self.classifier(cls_rep)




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

def load_training_artifact_from_working_dir(filename, working_dir="/kaggle/working/"):
    """
    Loads JSON artifacts specifically from the /kaggle/working/ directory.
    """
    file_path = os.path.join(working_dir, filename)
    if not os.path.exists(file_path):
        print(f"ERROR: Required artifact file not found in working directory: {file_path}")
        print(f"Ensure '{filename}' was copied to '{working_dir}' by the calling notebook cell.")
        raise FileNotFoundError(f"Artifact not found in working dir: {file_path}")
    try:
        with open(file_path, 'r') as f: data = json.load(f)
        print(f"Loaded artifact: {file_path}")
        return data
    except Exception as e: print(f"ERROR loading artifact {file_path}: {e}"); raise

def evaluate_model(model, dataloader, device, criterion, idx2answer_map):
    print("\n--- Starting Evaluation on TestB ---")
    model.eval(); all_preds_idx=[]; all_labels_idx=[]; running_loss=0.0; total_samples=0
    with torch.no_grad():
        
        for batch_idx, batch in enumerate(dataloader):
            images=batch['image'].to(device); input_ids=batch['input_ids'].to(device)
            attention_mask=batch['attention_mask'].to(device) if 'attention_mask' in batch else torch.ones_like(input_ids).to(device)
            labels_idx=batch['labels'].to(device)
            outputs=model(images,input_ids,attention_mask); loss=criterion(outputs,labels_idx); preds_idx=outputs.argmax(dim=1)
            running_loss+=loss.item()*images.size(0); all_preds_idx.extend(preds_idx.cpu().numpy()); all_labels_idx.extend(labels_idx.cpu().numpy()); total_samples+=labels_idx.size(0)
            if batch_idx % 100 == 0 and batch_idx > 0: 
                 print(f"  Processed {batch_idx * dataloader.batch_size}/{len(dataloader.dataset)} samples...")
    print(f"  Finished processing {total_samples} samples.")
    avg_loss=running_loss/total_samples if total_samples>0 else 0
    accuracy_idx=accuracy_score(all_labels_idx,all_preds_idx)
    precision_idx,recall_idx,f1_idx,_ = precision_recall_fscore_support(all_labels_idx,all_preds_idx,average='macro',zero_division=0)
    print(f"\nZero-Shot Evaluation Results (TestB - Index-based vs TrainA map):")
    print(f"  Loss: {avg_loss:.4f}"); print(f"  Accuracy: {accuracy_idx:.4f}")
    print(f"  Precision (Macro): {precision_idx:.4f}"); print(f"  Recall (Macro): {recall_idx:.4f}"); print(f"  F1-Score (Macro): {f1_idx:.4f}")
    print("NOTE: Metrics compare predicted indices to GT indices based on TrainA answer map.")
    return {'loss':avg_loss,'accuracy':accuracy_idx,'precision_macro':precision_idx,'recall_macro':recall_idx,'f1_macro':f1_idx}

def visualize_predictions(model, dataloader, device, idx2answer_map, num_correct=5, num_errors=5, output_dir="part11_visualizations", prefix="part11_"):
    
    os.makedirs(output_dir, exist_ok=True) 
    model.eval(); correct_shown=0; errors_shown=0
    print(f"\n--- Visualizing Predictions (up to {num_correct} correct, {num_errors} errors) for {prefix} ---")
    if not dataloader.dataset: print("ERROR: Dataloader has no dataset assigned for visualization."); return

    
    
    
    temp_loader = DataLoader(dataloader.dataset, batch_size=dataloader.batch_size, shuffle=True, num_workers=dataloader.num_workers, collate_fn=dataloader.collate_fn if hasattr(dataloader, 'collate_fn') else None)


    for batch_idx, batch in enumerate(temp_loader):
        if correct_shown >= num_correct and errors_shown >= num_errors: break
        images_pil_or_tensor=batch['image'] 
        input_ids=batch['input_ids'].to(device); attention_mask=batch['attention_mask'].to(device) if 'attention_mask' in batch else torch.ones_like(input_ids).to(device)
        questions=batch['question_text']; gt_answers=batch['answer_text']

        images_tensor_for_model = []
        actual_pil_images = []

        
        if isinstance(images_pil_or_tensor, torch.Tensor):
            images_tensor_for_model = images_pil_or_tensor.to(device)
            
            pil_transform = transforms.ToPILImage()
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
            for img_tensor in images_tensor_for_model.cpu():
                img_unnorm = img_tensor * std + mean
                img_unnorm = torch.clamp(img_unnorm, 0, 1)
                actual_pil_images.append(pil_transform(img_unnorm))
        elif isinstance(images_pil_or_tensor, list) and all(isinstance(img, Image.Image) for img in images_pil_or_tensor):
            actual_pil_images = images_pil_or_tensor
            img_transform_for_model = get_transforms() 
            images_tensor_for_model = torch.stack([img_transform_for_model(img_pil) for img_pil in actual_pil_images]).to(device)
        else:
            print("ERROR: Unhandled image format in visualization batch.")
            continue


        with torch.no_grad(): outputs=model(images_tensor_for_model,input_ids,attention_mask); preds_idx=outputs.argmax(dim=1).cpu().numpy()

        for i in range(len(actual_pil_images)):
            if correct_shown>=num_correct and errors_shown>=num_errors: break
            pred_answer_text=idx2answer_map.get(str(preds_idx[i]), "UNK_PRED") 
            if pred_answer_text=="UNK_PRED": continue
            gt_answer_text=gt_answers[i]; question_text=questions[i]
            is_correct=(pred_answer_text.lower()==gt_answer_text.lower())
            should_show=False; type_prefix_file=""; display_prefix=""
            if is_correct and correct_shown<num_correct: correct_shown+=1; should_show=True; type_prefix_file="correct"; display_prefix="CORRECT"
            elif not is_correct and errors_shown<num_errors: errors_shown+=1; should_show=True; type_prefix_file="error"; display_prefix="ERROR"
            if should_show:
                plt.figure(figsize=(6,7)); plt.imshow(actual_pil_images[i])
                title=(f"{display_prefix}\nQ: {question_text}\nPred: {pred_answer_text}\nGT:   {gt_answer_text}")
                plt.title(title,fontsize=10); plt.axis('off')
                img_count=correct_shown if is_correct else errors_shown
                fig_filename=f"{prefix}{type_prefix_file}_{img_count}_b{batch_idx}_i{i}.png"; fig_path=os.path.join(output_dir,fig_filename)
                plt.savefig(fig_path); plt.close(); print(f"Saved visualization: {fig_path}")
        if correct_shown>=num_correct and errors_shown>=num_errors: break
    if correct_shown<num_correct or errors_shown<num_errors: print(f"INFO: Could not find enough samples. Correct: {correct_shown}, Errors: {errors_shown}")





if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="COL774 Assignment 4 - Part 11: Zero Shot Evaluation")
    parser.add_argument('--mode', type=str, default='inference', help="Mode (must be 'inference')")
    parser.add_argument('--dataset', type=str, required=True, help="Path to base CLEVR dataset")
    parser.add_argument('--model_path', type=str, required=True, help="Path to trained model (.pt file)")
    parser.add_argument('--output_dir', type=str, default='part11_results_output', help="Dir for logs/plots")
    parser.add_argument('--num_workers', type=int, default=2, help="DataLoader num_workers")
    
    parser.add_argument('--artifacts_path', type=str, default='/kaggle/working/', help="Path to directory containing answer2idx.json and max_len.json")


    args = parser.parse_args()
    if args.mode != 'inference': print(f"WARNING: Mode forced to 'inference' for Part 11."); args.mode = 'inference'

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print(f"Using device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)

    
    print("="*60 + f"\nStarting Part 11 (Zero Shot Evaluation)\n" + "="*60)
    print(f"Args: {vars(args)}")

    try:
        
        print(f"Attempting to load training artifacts from: {args.artifacts_path}")
        answer2idx = load_training_artifact_from_working_dir('answer2idx.json', args.artifacts_path)
        
        idx2answer = {v: k for k, v in answer2idx.items()} 
        
        
        
        
        
        
        idx2answer = {idx_val: ans_str for ans_str, idx_val in answer2idx.items()}


        max_len_data = load_training_artifact_from_working_dir('max_len.json', args.artifacts_path)
        max_len = max_len_data['max_len']
        num_classes = len(answer2idx)
        print(f"Loaded max_len={max_len}, num_classes={num_classes}")

        tokenizer = get_tokenizer() 
        transform = get_transforms()

        print("Loading TestB dataset...")
        testB_dataset = CLEVRDatasetZeroShot('testB', args.dataset, tokenizer, max_len, answer2idx, transform)
        
        
        testB_loader_eval = DataLoader(testB_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=args.num_workers, pin_memory=device!=torch.device('cpu'))
        
        
        
        testB_loader_vis = DataLoader(testB_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=args.num_workers, pin_memory=device!=torch.device('cpu'))

        print(f"Dataloaders created. Eval loader items: {len(testB_loader_eval)}, Vis loader items: {len(testB_loader_vis)}")


        print("Instantiating model structure...")
        model = CLEVRModel(tokenizer.vocab_size, max_len, EMBED_DIM, num_classes).to(device)
        print(f"Loading trained model weights from: {args.model_path}")
        if not os.path.exists(args.model_path): print(f"ERROR: Model checkpoint not found: {args.model_path}"); exit(1)
        model.load_state_dict(torch.load(args.model_path, map_location=device)); print("Successfully loaded model weights.")
        model.eval()
    except Exception as e: print(f"\n!!! ERROR during setup: {e}\n"); import traceback; traceback.print_exc(); exit(1)

    try:
        criterion = nn.CrossEntropyLoss()
        evaluate_model(model, testB_loader_eval, device, criterion, idx2answer)
    except Exception as e: print(f"\n!!! ERROR during evaluation: {e}\n"); import traceback; traceback.print_exc();

    try:
        print("\nAttempting visualization...")
        
        from torch.utils.data.dataloader import default_collate 
        def temp_custom_collate_for_vis(batch):
            pil_images = [item.pop('image_pil_for_vis') for item in batch]
            collated_batch = default_collate(batch)
            collated_batch['image_pil_for_vis'] = pil_images
            return collated_batch

        class TempVisDataset(Dataset): 
            def __init__(self, original_dataset, pil_transform):
                self.original_dataset = original_dataset
                self.pil_transform = pil_transform 
            def __len__(self): return len(self.original_dataset)
            def __getitem__(self, idx):
                item = self.original_dataset[idx] 
                
                
                
                
                img_path = os.path.join(self.original_dataset.image_dir, item['image_filename'])
                try:
                    pil_image = Image.open(img_path).convert('RGB')
                except:
                    pil_image = Image.new('RGB', (224,224)) 

                return {
                    'image_pil_for_vis': pil_image,
                    'image_tensor': item['image'], 
                    'input_ids': item['input_ids'],
                    'attention_mask': item['attention_mask'],
                    'question_text': item['question_text'],
                    'gt_answer': item['answer_text']
                }
        
        vis_dataset_temp = TempVisDataset(testB_dataset, transform) 
        vis_loader_temp = DataLoader(vis_dataset_temp, batch_size=BATCH_SIZE, shuffle=True, num_workers=args.num_workers, collate_fn=temp_custom_collate_for_vis)

        visualize_predictions(model, vis_loader_temp, device, idx2answer, num_correct=5, num_errors=5, output_dir=args.output_dir, prefix="part11_testB_")
    except Exception as e: print(f"\n!!! ERROR during visualization: {e}\n"); import traceback; traceback.print_exc();

    print("="*60 + "\nPart 11 script finished.\n" + "="*60)
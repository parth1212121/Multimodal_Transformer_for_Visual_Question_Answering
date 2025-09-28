#!/usr/bin/env python
# coding: utf-8

import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms, models
from transformers import BertTokenizer
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import argparse

# ===================== DATASET =====================

class CLEVRDataset(Dataset):
    def __init__(self, split, base_path, token_path, transform=None):
        assert split in ['trainA', 'valA', 'testA']
        self.split = split
        self.base_path = base_path
        self.token_path = token_path
        self.image_dir = os.path.join(base_path, 'images', split)
        self.question_file = os.path.join(base_path, 'questions', f"CLEVR_{split}_questions.json")
        self.transform = transform

        with open(self.question_file, 'r') as f:
            self.data = json.load(f)['questions']

        npz_data = np.load(os.path.join(self.token_path, 'clevr_tokenized_questions.npz'))
        self.input_ids = npz_data[f'{split}_input_ids']
        self.attention_mask = npz_data[f'{split}_attention_mask']

        idx_path = os.path.join(self.token_path, 'answer2idx.json')
        if split == 'trainA':
            all_answers = sorted(set(q['answer'] for q in self.data))
            self.answer2idx = {a: i for i, a in enumerate(all_answers)}
            with open(idx_path, 'w') as f:
                json.dump(self.answer2idx, f)
        else:
            with open(idx_path, 'r') as f:
                self.answer2idx = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        image = Image.open(os.path.join(self.image_dir, sample['image_filename'])).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return {
            'image': image,
            'input_ids': torch.tensor(self.input_ids[idx], dtype=torch.long),
            'attention_mask': torch.tensor(self.attention_mask[idx], dtype=torch.long),
            'labels': torch.tensor(self.answer2idx.get(sample['answer'], 0), dtype=torch.long)
        }

# ===================== MODEL COMPONENTS =====================

class ImageEncoder(nn.Module):
    def __init__(self, embed_dim=768):
        super().__init__()
        resnet = models.resnet101(pretrained=True)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.project = nn.Linear(2048, embed_dim)

    def forward(self, x):
        x = self.backbone(x)
        B, C, H, W = x.size()
        x = x.view(B, C, H * W).permute(0, 2, 1)
        return self.project(x)

class TextEncoder(nn.Module):
    def __init__(self, vocab_size, max_len, embed_dim=768, num_layers=6, nhead=8):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len + 1, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(embed_dim, nhead)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

    def forward(self, input_ids, attention_mask=None):
        B, L = input_ids.shape
        tok_emb = self.token_embedding(input_ids)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, tok_emb], dim=1) + self.pos_embedding[:, :L+1, :]
        x = x.permute(1, 0, 2)
        if attention_mask is not None:
            mask = torch.cat([torch.ones((B, 1), dtype=attention_mask.dtype, device=attention_mask.device), attention_mask], dim=1)
            key_padding_mask = mask == 0
        else:
            key_padding_mask = None
        x = self.transformer(x, src_key_padding_mask=key_padding_mask)
        return x.permute(1, 0, 2)

class CrossAttentionFusion(nn.Module):
    def __init__(self, embed_dim=768, num_heads=8):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

    def forward(self, text_feat, image_feat):
        output, _ = self.cross_attn(text_feat, image_feat, image_feat)
        return output[:, 0, :]

class Classifier(nn.Module):
    def __init__(self, embed_dim=768, hidden_dim=500, num_classes=28):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.mlp(x)

class CLEVRModel(nn.Module):
    def __init__(self, vocab_size, max_len, embed_dim, num_classes):
        super().__init__()
        self.image_encoder = ImageEncoder(embed_dim)
        self.text_encoder = TextEncoder(vocab_size, max_len, embed_dim)
        self.fusion = CrossAttentionFusion(embed_dim)
        self.classifier = Classifier(embed_dim, 500, num_classes)

    def forward(self, images, input_ids, attention_mask):
        img_feat = self.image_encoder(images)
        txt_feat = self.text_encoder(input_ids, attention_mask)
        cls = self.fusion(txt_feat, img_feat)
        return self.classifier(cls)

# ===================== TRAINING UTILS =====================

def train_model(model, dataloaders, device, save_path, num_epochs=10, lr=1e-5):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    best_acc = 0

    log_file = open(os.path.join(save_path, "training_log.txt"), 'w')
    def log(msg):
        print(msg)
        log_file.write(msg + '\n')

    for epoch in range(num_epochs):
        log(f"\nEpoch {epoch+1}/{num_epochs}\n" + "-"*40)
        print(f"\nEpoch {epoch+1}/{num_epochs}\n" + "-"*40)
        for phase in ['train', 'val']:
            model.train() if phase == 'train' else model.eval()
            running_loss, preds, labels = 0.0, [], []

            for batch in dataloaders[phase]:
                images = batch['image'].to(device)
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                targets = batch['labels'].to(device)

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(images, input_ids, attention_mask)
                    loss = criterion(outputs, targets)
                    if phase == 'train':
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                running_loss += loss.item() * targets.size(0)
                preds.extend(outputs.argmax(1).cpu().numpy())
                labels.extend(targets.cpu().numpy())

            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            acc = accuracy_score(labels, preds)
            log(f"{phase.upper()} Loss: {epoch_loss:.4f}, Accuracy: {acc:.4f}")
            print(f"{phase.upper()} Loss: {epoch_loss:.4f}, Accuracy: {acc:.4f}")

            if phase == 'val' and acc > best_acc:
                best_acc = acc
                torch.save(model.state_dict(), os.path.join(save_path, f"best_model.pt"))
                log(f"Saved best model (acc = {acc:.4f})")
                print(f"Saved best model (acc = {acc:.4f})")

    log_file.close()

# ===================== MAIN =====================



# ===================== EVALUATION + VISUALIZATION =====================

def evaluate_model(model, dataloader, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            targets = batch['labels'].to(device)

            output = model(images, input_ids, attention_mask)
            pred = output.argmax(1)
            preds.extend(pred.cpu().numpy())
            labels.extend(targets.cpu().numpy())

    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='macro')
    print(f"\nEvaluation Results:")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {p:.4f}")
    print(f"Recall: {r:.4f}")
    print(f"F1 Score: {f1:.4f}")

def visualize_predictions(model, dataloader, device, tokenizer, class_names,
                          save_path, errors_only=False, num_samples=5):
    model.eval()
    shown = 0

    subdir = "errors" if errors_only else "predictions"
    vis_dir = os.path.join(save_path, "visualizations", subdir)
    os.makedirs(vis_dir, exist_ok=True)

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(images, input_ids, attention_mask)
            preds = outputs.argmax(dim=1)

            for i in range(images.size(0)):
                pred = preds[i].item()
                label = labels[i].item()
                if errors_only and pred == label:
                    continue
                shown += 1
                if shown > num_samples:
                    return

                # Denormalize image
                img = images[i].cpu().permute(1,2,0).numpy()
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                img = std * img + mean
                img = np.clip(img, 0, 1)

                question = tokenizer.decode(input_ids[i], skip_special_tokens=True)

                plt.figure()
                plt.imshow(img)
                plt.title(f"Q: {question}\nPred: {class_names[pred]} | GT: {class_names[label]}")
                plt.axis('off')

                filename = os.path.join(vis_dir, f"{'error' if errors_only else 'prediction'}_{shown}.png")
                plt.savefig(filename, bbox_inches='tight')
                plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "eval"], required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)
    args = parser.parse_args()

    os.makedirs(args.save_path, exist_ok=True)
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')


    splits = ['trainA', 'valA', 'testA']
    all_questions, questions_by_split = [], {}

    for split in splits:
        path = os.path.join(args.dataset, 'questions', f"CLEVR_{split}_questions.json")
        with open(path, 'r') as f:
            q = json.load(f)['questions']
            questions_by_split[split] = [x['question'] for x in q]
            all_questions.extend(questions_by_split[split])

    tokenized = tokenizer(all_questions, padding=False, truncation=False)
    max_len = max(len(x) for x in tokenized['input_ids'])

    tokenized_splits = {}
    for split in splits:
        tokens = tokenizer(questions_by_split[split], padding='max_length', truncation=True,
                           max_length=max_len, return_tensors='np')
        tokenized_splits[split] = {'input_ids': tokens['input_ids'], 'attention_mask': tokens['attention_mask']}

    np.savez(os.path.join(args.save_path, 'clevr_tokenized_questions.npz'),
             **{f"{split}_input_ids": tokenized_splits[split]['input_ids'] for split in splits},
             **{f"{split}_attention_mask": tokenized_splits[split]['attention_mask'] for split in splits})

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = CLEVRDataset("trainA", args.dataset, args.save_path, transform)
    val_ds = CLEVRDataset("valA", args.dataset, args.save_path, transform)
    test_ds = CLEVRDataset("testA", args.dataset, args.save_path, transform)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=2)

    dataloaders = {'train': train_loader, 'val': val_loader, 'test': test_loader}
    with open(os.path.join(args.save_path, 'answer2idx.json'), 'r') as f:
        num_classes = len(json.load(f))

    model = CLEVRModel(tokenizer.vocab_size, max_len, 768, num_classes).to(device)


    with open(os.path.join(args.save_path, 'answer2idx.json')) as f:
        answer2idx = json.load(f)
    num_classes = len(answer2idx)

    # Load class names
    class_names = [None] * num_classes
    for answer, idx in answer2idx.items():
        class_names[idx] = answer


    if args.mode == 'train':
        train_model(model, dataloaders, device, args.save_path)
    elif args.mode == 'eval':
        # Use absolute path to your saved model
        model_path = "/kaggle/input/best_model23/pytorch/default/1/best_model_epoch15.pt"
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()

        evaluate_model(model, test_loader, device)

        print("\nShowing 5 random test predictions:")
        visualize_predictions(model, test_loader, device, tokenizer, class_names,
                              save_path=args.save_path, errors_only=False, num_samples=5)

        print("\nShowing 5 error cases:")
        visualize_predictions(model, test_loader, device, tokenizer, class_names,
                              save_path=args.save_path, errors_only=True, num_samples=5)


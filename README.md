# Multimodal Transformer for Visual Question Answering on CLEVR

This project implements and experiments with a **multimodal Transformer architecture** for **Visual Question Answering (VQA)** on the [CLEVR dataset](https://cs.stanford.edu/people/jcjohns/clevr/).  
The model combines a **ResNet101 image encoder** with a **Transformer-based text encoder**, fuses them via **cross-attention**, and predicts the answer from a fixed vocabulary.

---

## 🚀 Project Overview

**Task**: Given an image of a CLEVR scene and a natural language question, predict the correct answer (e.g., object attributes, counts, yes/no).  

**Architecture**:
- **Image Encoder**: ResNet101 (pretrained on ImageNet), truncated before pooling/FC to keep spatial feature maps, then projected to 768-d tokens.
- **Text Encoder**: Transformer encoder (6 layers, 8 heads) with learnable `[CLS]` token and positional embeddings.
- **Fusion**: Cross-attention (text queries attending over image patches).
- **Classifier**: 2-layer MLP over the fused `[CLS]` representation.

---

## 📂 Repository Structure

```
├── part8.py      # Base model training (ResNet frozen)
├── part9.py      # Fine-tuning with ResNet unfrozen
├── part10a.py    # Experiment with Focal Loss
├── part10b.py    # BERT embedding initialization + differential LR
├── part11.py     # Zero-shot evaluation on CLEVR-B
├── report.pdf    # Full project report with results & analysis
└── README.md     # Project description
```

---

## 🛠️ Requirements

- Python 3.8+
- PyTorch ≥ 1.12
- torchvision
- transformers (HuggingFace)
- scikit-learn
- matplotlib
- numpy, PIL

Install with:

```bash
pip install torch torchvision transformers scikit-learn matplotlib pillow numpy
```

---

## 📊 Key Experiments & Results (TestA unless noted)

| Part | Experiment                          | Accuracy | Macro-F1 |
|------|--------------------------------------|----------|----------|
| 8    | Base model (ResNet frozen)          | 74.2%    | 0.72     |
| 9    | Fine-tuned ResNet                   | 77.6%    | 0.64     |
| 10a  | Focal Loss                          | 77.7%    | 0.64     |
| 10b  | BERT embeddings (best performance)  | 78.7%    | 0.65     |
| 11   | Zero-shot on CLEVR-B (TestB)        | 67.2%    | 0.50     |

---

## ▶️ Usage

### Training
Run training with the desired part script, e.g.:

```bash
python part8.py --mode train   --dataset /path/to/CLEVR_dataset   --save_path ./outputs/part8
```

### Inference / Evaluation
```bash
python part8.py --mode inference   --dataset /path/to/CLEVR_dataset   --model_path ./outputs/part8/model_epoch_5.pt   --save_path ./outputs/part8
```

### Zero-Shot (CLEVR-B)
```bash
python part11.py --dataset /path/to/CLEVR_dataset   --model_path ./outputs/part10b/model_epoch_5.pt   --output_dir ./outputs/part11
```

---

## 🧠 Concepts Used

- CNN feature extraction (ResNet101 pretrained on ImageNet).
- Transformer encoder for question encoding.
- Cross-attention for multimodal fusion.
- Class imbalance handling via **Focal Loss**.
- Transfer learning with **BERT embedding initialization**.
- Zero-shot generalization test on CLEVR-B.

---

## 📖 Reference

- CLEVR dataset: *Johnson et al., CLEVR: A Diagnostic Dataset for Compositional Language and Elementary Visual Reasoning*, CVPR 2017.
- Vaswani et al., *Attention is All You Need*, NeurIPS 2017.
- Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017.
- Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL 2019.

---

## 👤 Author

Project completed as part of **COL774: Machine Learning (IIT Delhi)** coursework.  
Includes extensions and experiments beyond the base assignment (BERT embeddings, focal loss, zero-shot evaluation).

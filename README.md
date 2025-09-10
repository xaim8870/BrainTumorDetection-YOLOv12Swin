# 🧠 BrainTumorDetection-YOLOv12Swin
### Advanced Brain Tumor Detection using YOLOv12 with Swin Transformer Backbone  

![Sample Results](assets/sample_results.png)

---

## 📖 Overview
This repository contains a **custom-modified YOLOv12 architecture** with a **Swin Transformer backbone** for **brain tumor detection** from MRI scans.  
We combined YOLOv12's **anchor-free detection heads** with **Swin's hierarchical self-attention** to achieve **high accuracy and robust tumor localization**.

---

## 🚀 Key Features
- **Swin Transformer Backbone** for strong feature representation.
- **YOLOv12-Style Neck** with *AreaAttention2D* & *R-ELAN* for efficient multi-scale fusion.
- **Anchor-Free Detection Heads** for classification, bounding box regression, and objectness.
- **Custom Training Pipeline** for brain tumor detection on MRI scans.
- Supports **detection**, **segmentation**, and **classification** tasks.

---

## 📊 Results
| Epoch       | Precision (P) | Recall (R) | F1 Score | mAP@50 | mAP@50-95 | Train Loss |
|-------------|---------------|------------|----------|--------|-----------|------------|
| 097/100      | 0.984         | 0.994      | 0.989    | 0.990  | 0.869     | 0.0555      |
| 098/100      | 0.983         | 0.994      | 0.988    | 0.990  | 0.870     | 0.0567      |
| 099/100      | 0.984         | 0.994      | 0.989    | 0.990  | 0.869     | 0.0542      |
| 100/100      | 0.984         | 0.994      | 0.989    | 0.990  | 0.870     | 0.0553      |

**Final Metrics**:  
- **mAP@50**: 99.0%  
- **mAP@50-95**: 87.0%  
- **Precision**: 98.4%  
- **Recall**: 99.4%  

---

## 🏗️ Model Architecture

YOLOv12–Swin Hybrid (PyTorch)

• **Swin Transformer backbone** (from timm) for strong hierarchical features.
• **AreaAttention2D blocks** (regioned self-attention) injected into the neck.
• **R-ELAN-style residual efficient layer** aggregation for **fast multi-scale fusion**.
• Decoupled, anchor-free **YOLOv12-style detection heads** (cls/reg/obj branches).
• Modular design for custom datasets & flexible backbones.


**Trainable Parameters**: ~41M  

---

## ⚡ Quick Start

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/YourUsername/BrainTumorDetection-YOLOv12Swin.git
cd BrainTumorDetection-YOLOv12Swin
```

### 📜 License

This project is licensed under the MIT License.

### 🤝 Contributors

**Usama Jabar** – Lead Developer, Model Architect
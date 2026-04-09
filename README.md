# 🔬 Skin Disease Classification using VGG19 & Minority Class Oversampling

> Intelligent skin disease prediction system based on **VGG19 transfer learning** with two-phase training strategy, **minority class oversampling**, and publication-ready evaluation.

**Reference Paper:** [Intelligent skin disease prediction system using transfer learning and explainable artificial intelligence](https://www.nature.com/articles/s41598-024-83966-4) — *Scientific Reports, 2024*

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture & Technical Flow](#architecture--technical-flow)
- [Dataset & Balancing](#dataset--balancing)
- [Training Pipeline](#training-pipeline)
- [Project Structure](#project-structure)
- [Setup & Execution Guide](#setup--execution-guide)
- [Output & Artifacts](#output--artifacts)
- [Performance Metrics](#performance-metrics)
- [Troubleshooting](#troubleshooting)
- [Reproducibility](#reproducibility)

---

## Overview

This project implements a **multi-class skin disease classification system** that identifies four types of skin conditions from clinical images:

| Class | Description |
|:------|:------------|
| **Chickenpox** | Varicella skin lesions |
| **Measles** | Measles rash patterns |
| **Monkeypox** | Monkeypox skin lesions |
| **Normal** | Healthy skin (no disease) |

The system uses **VGG19** (pre-trained on ImageNet) as the backbone feature extractor. To address the significant dataset imbalance (specifically for Chickenpox and Measles), we implement **Minority Class Oversampling** in the training set before feeding it into the model.

### Key Features
- 🏗️ **Transfer Learning** — VGG19 pre-trained on ImageNet (~20M base parameters)
- ⚖️ **Advanced Balancing** — Physical oversampling of minority classes + Class-weight balancing
- 🔄 **Two-Phase Training** — Frozen feature extraction → Fine-tuning last 3 layers
- 📊 **Strong Data Augmentation** — Online rotation, flip, zoom, shear, and brightness adjustment
- 📉 **Local Evaluation Script** — Dedicated script (`run_local_evaluation.py`) for offline validation
- ☁️ **Colab-Ready** — Auto-detects environment and adjusts paths for Google Drive

---

## Architecture & Technical Flow

### System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    TRAINING PIPELINE                            │
│                                                                 │
│  ┌──────────┐    ┌──────────┐    ┌──────────────┐    ┌──────────┐│
│  │ Raw Data │───▶│ Split &  │───▶│ Minority     │───▶│ Augment  ││
│  │ (770 img)│    │ Preprocess│    │ Oversampling │    │ (Online) ││
│  └──────────┘    └──────────┘    └──────────────┘    └──────────┘│
│                                                                 │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │              Modified VGG19 Model                          │  │
│  │                                                            │  │
│  │  ┌─────────┐   ┌─────────┐   ┌────┐   ┌────────┐           │  │
│  │  │ VGG19   │──▶│ Flatten │──▶│BN +│──▶│Dense   │           │  │
│  │  │ (frozen/│   │         │   │Drop│   │(512,   │           │  │
│  │  │  unfroze│   │         │   │0.6)│   │ ReLU)  │           │  │
│  │  │  n)     │   │         │   │    │   │        │           │  │
│  │  └─────────┘   └─────────┘   └────┘   └───┬────┘           │  │
│  │                                            │               │  │
│  │  ┌────────┐   ┌───────────┐   ┌────────────▼───────────┐   │  │
│  │  │Dense   │◀──│BN +       │◀──│                        │   │  │
│  │  │(4,     │   │Dropout 0.4│   │   Dense(256, ReLU)     │   │  │
│  │  │softmax)│   │           │   │                        │   │  │
│  │  └───┬────┘   └───────────┘   └────────────────────────┘   │  │
│  │      │                                                     │  │
│  │      ▼                                                     │  │
│  │  [Chickenpox, Measles, Monkeypox, Normal]                  │  │
│  └────────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐    │
│  │                TWO-PHASE TRAINING                        │    │
│  │                                                          │    │
│  │  Phase 1: Frozen Base          Phase 2: Fine-tuning      │    │
│  │  ┌─────────────────┐          ┌─────────────────┐       │    │
│  │  │ VGG19 FROZEN    │          │ Last 3 Layers   │       │    │
│  │  │ LR = 1e-4       │  ────▶   │ LR = 5e-6        │       │    │
│  │  │ Epochs ≤ 20     │          │ Epochs ≤ 30      │       │    │
│  │  │ Train head only │          │ Unfrozen Block5 │       │    │
│  │  └─────────────────┘          └─────────────────┘       │    │
│  └──────────────────────────────────────────────────────────┘    │
└──────────────────────────────────────────────────────────────────┘
```

### Model Details

| Component | Specification |
|:----------|:-------------|
| **Base Model** | VGG19 (pre-trained on ImageNet, 20,024,384 params) |
| **Input Shape** | 224 × 224 × 3 (RGB) |
| **Classification Head** | Flatten → Dense(512, ReLU) → BN → Dropout(0.6) → Dense(256, ReLU) → BN → Dropout(0.4) → Dense(4, Softmax) |
| **Head Parameters** | ~12.98M trainable |
| **Total Parameters** | ~33.0M |
| **Optimizer** | Adam |
| **Loss Function** | Categorical Crossentropy |

---

## Dataset & Balancing

### Source
Open-source **Monkeypox Skin Image Dataset** containing 770 clinical images across 4 classes.

### Balancing Strategy: Minority Class Oversampling
Significant class imbalance exists (Measles and Chickenpox labels are scarce). We address this by:
1. **Splitting** the data into Train (80%) and Test (20%).
2. **Oversampling** the minority classes *only in the training set* by cloning random existing images until they match the count of the majority class (**Normal**: 198 images).
3. This ensures the model encounters an equal number of samples for each disease during the gradient descent steps.

| Class | Original Count | Train (Before) | Train (After Oversampling) |
|:------|:--------------:|:--------------:|:--------------------------:|
| Chickenpox | 107 | 72 | **198** |
| Measles | 91 | 61 | **198** |
| Monkeypox | 279 | 189 | **198** |
| Normal | 293 | 198 | **198** |

---

## Training Pipeline

### Phase 1: Feature Extraction
- **Base:** VGG19 frozen (acting as a fixed feature extractor).
- **Goal:** Train the custom classification head to interpret ImageNet features for skin diseases.
- **Learning Rate:** `1e-4`.

### Phase 2: Fine-Tuning
- **Base:** Last 3 layers of VGG19 (Block 5) are un-frozen.
- **Goal:** Adapt high-level visual features specifically to the textures and patterns of skin rashes.
- **Learning Rate:** `5e-6` (Ultra-low to prevent catastrophic forgetting).

---

## Project Structure

```
d:\Projects\major\
│
├── Monkeypox Skin Image Dataset\     # 📁 Original raw dataset
├── split_dataset\                    # 📁 Auto-generated balanced splits
│
├── skin_classification_research.ipynb  # 📓 Main training notebook (VGG19 + Oversampling)
├── run_local_evaluation.py             # 🚀 Local script to test a saved model
├── data_pipeline.py                    # 🔧 Data loading & generation logic
├── model_factory.py                    # 🔧 Model architecture definitions
├── evaluate.py                         # 📊 Plotting and metric utilities
├── requirements.txt                    # 📦 Dependencies
│
├── skin_disease_best_model.keras       # 💾 Current best trained model
└── confusion_matrix.png                # 📊 Latest evaluation result
```

---

## Setup & Execution Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Training (Recommended on Colab)
Open `skin_classification_research.ipynb` in Google Colab.
- Ensure the dataset is in your Drive at `/MyDrive/major/`.
- Change Runtime to **T4 GPU**.
- Run all cells to perform splitting, oversampling, and two-phase training.

### 3. Local Evaluation
If you have a `skin_disease_best_model.keras` file, you can evaluate it locally without re-training:
```bash
python run_local_evaluation.py
```

---

## Performance Metrics

### Current Results (VGG19 + Oversampling)

| Metric | Value |
|:-------|:-----:|
| **Test Accuracy** | **~71-74%** |
| **Validation Accuracy** | **~71.3%** |

*Note: Oversampling provides more stable training compared to class weights alone, especially for the Measles class which previously suffered from low recall.*

---

## Troubleshooting

- **OOM (Out of Memory):** VGG19 is larger than VGG16. If training fails on a local GPU, reduce `BATCH_SIZE` to 16.
- **Dataset Not Found:** Ensure the folder name `Monkeypox Skin Image Dataset` exactly matches the path in the notebook/scripts.
- **Low Accuracy:** Check if the oversampling step was triggered. Training images should total around 792 (198 per class * 4).

---

## License

Derived from academic research for educational purposes. Use with attribution to the [reference paper](https://www.nature.com/articles/s41598-024-83966-4).

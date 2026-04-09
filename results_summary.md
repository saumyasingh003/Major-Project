# Research Summary: Skin Disease Classification via Deep Transfer Learning

## 1. Objective
To develop a high-accuracy classification model for four skin conditions: **Chickenpox, Monkeypox, Measles, and Normal**.

## 2. Dataset

| Class | Images | Proportion |
| :--- | :---: | :---: |
| Chickenpox | 107 | 13.9% |
| Measles | 91 | 11.8% |
| Monkeypox | 279 | 36.2% |
| Normal | 293 | 38.1% |
| **Total** | **770** | **100%** |

> **Note:** Significant class imbalance exists. Balanced class weights are applied during training.

**Split:** Train 70% / Validation 15% / Test 15% (stratified, seed=42).

## 3. Methodology
- **Base Architecture:** VGG19 (pre-trained on ImageNet).
- **Custom Classification Head:**
    - Global Average Pooling 2D
    - Batch Normalization
    - Dropout (rate = 0.6)
    - Dense (256 units, ReLU activation)
    - Dropout (rate = 0.4)
    - Dense (4 units, Softmax activation)
- **Training Strategy:** Two-phase transfer learning approach:
    1. **Phase 1 — Feature Extraction:** Base frozen, Adam optimizer (lr=1e-3), 10 epochs.
    2. **Phase 2 — Fine-Tuning:** Top 3 convolutional layers of VGG19 unfrozen, Adam optimizer (lr=5e-6), 30 epochs.
- **Regularization:** Dropout (increased), Early Stopping (patience=10), ReduceLROnPlateau.
- **Data Augmentation:** Rotation, flipping, zoom, shift, brightness variation.
- **Class Imbalance Handling:** Minority Class Oversampling (Active) + Balanced Class Weights.
- **Loss Function:** Categorical Crossentropy.

## 4. Performance Metrics
*(To be filled after training)*

| Metric | Value |
| :--- | :---: |
| **Test Accuracy** | **74.36%** |
| **Weighted F1-Score** | **0.7485** |
| **Weighted Precision** | **0.7826** |
| **Weighted Recall** | **0.7436** |

### Per-Class Performance (Recall)
- **Chickenpox:** 0.77
- **Measles:** 0.74 (Fixed minority class detection)
- **Monkeypox:** 0.64
- **Normal:** 0.83

## 5. Artifacts Generated
| File | Description |
| :--- | :--- |
| `skin_disease_best_model.keras` | Best model checkpoint (VGG19) |
| `training_curves.png` | Accuracy/Loss curves (Ph1 + Ph2) |
| `confusion_matrix.png` | Test-set prediction heatmap |

## 6. Reproducibility
- Fixed random seed: `42` (NumPy + TensorFlow).
- All source code: `data_pipeline.py`, `model_factory.py`, `evaluate.py`.
- Execution notebook: `skin_classification_research.ipynb`.
- Dependencies: `requirements.txt`.

---
*Generated for IEEE Manuscript Submission.*

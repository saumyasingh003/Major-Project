"""
Local evaluation script for the skin disease classification model.
Works around the Windows/Python-3.13 temp-dir cleanup bug in Keras .keras loading.
"""
import os
import sys
import warnings
warnings.filterwarnings("ignore")          # suppress TF warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # suppress TF C++ logs

import numpy as np

# ── Configuration ──────────────────────────────────────────────────────────────
BASE_DIR    = "Monkeypox Skin Image Dataset"
TARGET_DIR  = "split_dataset"
MODEL_PATH  = "skin_disease_best_model_v2.keras"   # change to v1 if needed
CLASS_LABELS = ["Chickenpox", "Measles", "Monkeypox", "Normal"]
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32

# ── 1. Sanity checks ───────────────────────────────────────────────────────────
if not os.path.exists(TARGET_DIR):
    print(f"[ERROR] '{TARGET_DIR}' not found.")
    print("        Run Step 3 in the notebook to create the train/val/test split.")
    sys.exit(1)

if not os.path.exists(MODEL_PATH):
    print(f"[ERROR] Model file '{MODEL_PATH}' not found.")
    print(f"        Available models: {[f for f in os.listdir('.') if f.endswith(('.keras','.h5'))]}")
    sys.exit(1)

# ── 2. Build test generator ────────────────────────────────────────────────────
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

test_dir = os.path.join(TARGET_DIR, "test")
test_datagen = ImageDataGenerator(rescale=1.0 / 255)
test_gen = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False,
)

print(f"\n[INFO] Test set: {test_gen.samples} images across {len(CLASS_LABELS)} classes")
print(f"[INFO] Loading model: {MODEL_PATH} ...")

# ── 3. Load model — with Windows temp-cleanup workaround ─────────────────────
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as exc:
    # Attempt one retry with GC for Windows file lock issues
    import gc
    gc.collect()
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
    except Exception as e2:
        print(f"[ERROR] Could not load model: {e2}")
        sys.exit(1)

print("[INFO] Model loaded.\n")

# ── 4. Predict with TTA (Test Time Augmentation) ──────────────────────────────
def predict_with_tta(model, generator_dir, tta_steps=5):
    """Predict using Test Time Augmentation to boost accuracy."""
    print(f"[INFO] Running TTA with {tta_steps} variations per image...")
    
    # Original pass (no augmentation)
    clean_gen = ImageDataGenerator(rescale=1.0/255).flow_from_directory(
        generator_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE, 
        class_mode="categorical", shuffle=False
    )
    all_preds = []
    print("      Pass 1/N (Original) ...")
    all_preds.append(model.predict(clean_gen, verbose=1))
    
    # Augmented passes
    if tta_steps > 1:
        tta_datagen = ImageDataGenerator(
            rescale=1.0/255,
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            fill_mode='nearest'
        )
        for i in range(1, tta_steps):
            print(f"      Pass {i+1}/{tta_steps} (Augmented) ...")
            aug_gen = tta_datagen.flow_from_directory(
                generator_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE, 
                class_mode="categorical", shuffle=False
            )
            all_preds.append(model.predict(aug_gen, verbose=1))

    # Average the probabilities
    return np.mean(all_preds, axis=0)

print(" Starting Evaluation (with TTA)...")
y_pred_probs = predict_with_tta(model, test_dir, tta_steps=5)
y_pred  = np.argmax(y_pred_probs, axis=1)
y_true  = test_gen.classes[: len(y_pred)]

# ── 5. Metrics ────────────────────────────────────────────────────────────────
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score,
)

accuracy  = accuracy_score(y_true, y_pred)
f1        = f1_score(y_true, y_pred, average="weighted")
precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
recall    = recall_score(y_true, y_pred, average="weighted", zero_division=0)

# ── 6. Pretty output ──────────────────────────────────────────────────────────
SEP = "=" * 52
print(f"\n{SEP}")
print(f"  Model : {MODEL_PATH}")
print(f"  Test samples : {len(y_true)}")
print(SEP)
print(f"  Test Accuracy        : {accuracy:.4f}  ({accuracy:.2%})")
print(f"  Weighted F1-Score    : {f1:.4f}")
print(f"  Weighted Precision   : {precision:.4f}")
print(f"  Weighted Recall      : {recall:.4f}")
print(SEP)

print("\n--- Per-Class Report ---")
print(classification_report(y_true, y_pred, target_names=CLASS_LABELS, zero_division=0))

print("--- Confusion Matrix ---")
cm = confusion_matrix(y_true, y_pred)
col_w = max(len(c) for c in CLASS_LABELS) + 2
header = " " * (col_w + 2) + "  ".join(f"{c:^{col_w}}" for c in CLASS_LABELS)
print(header)
for i, row_label in enumerate(CLASS_LABELS):
    row = "  ".join(f"{cm[i, j]:^{col_w}}" for j in range(len(CLASS_LABELS)))
    print(f"  {row_label:<{col_w}}{row}")

print(f"\n[DONE] Evaluation complete.")

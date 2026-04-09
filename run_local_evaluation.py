import os
import tensorflow as tf
from data_pipeline import get_data_generators
from evaluate import evaluate_model_performance

# 1. Configuration
BASE_DIR = "Monkeypox Skin Image Dataset"
TARGET_DIR = "split_dataset"
MODEL_PATH = "skin_disease_best_model.keras"
CLASS_LABELS = ['Chickenpox', 'Measles', 'Monkeypox', 'Normal']

# 2. Check for local setup
if not os.path.exists(TARGET_DIR):
    print(f"❌ '{TARGET_DIR}' not found. Please run individual data split steps if necessary.")
    exit()

if not os.path.exists(MODEL_PATH):
    print(f"❌ Model file '{MODEL_PATH}' not found in current directory.")
    exit()

# 3. Load Data Generators
# We only need the test generator for evaluation
print(" Loading data split...")
_, _, test_gen = get_data_generators(TARGET_DIR)

# 4. Load the Model
print(f" Loading model from {MODEL_PATH}...")
model = tf.keras.models.load_model(MODEL_PATH)

# 5. Run Evaluation
print("\n Starting Evaluation on Local Test Set...")
results = evaluate_model_performance(model, test_gen, CLASS_LABELS)

print("\n✅ Local evaluation complete.")

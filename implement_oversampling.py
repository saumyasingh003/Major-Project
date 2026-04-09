import json

file_path = r'd:\Projects\major\skin_classification_research.ipynb'

with open(file_path, 'r', encoding='utf-8') as f:
    notebook = json.load(f)

# The target cell is number 12 (Data Splitting)
# We will append the oversampling function and its call.

oversampling_code = """
def oversample_minority_classes(target_dir):
    \"\"\"Oversample minority classes in the training set to match the majority class count.\"\"\"
    train_dir = os.path.join(target_dir, 'train')
    classes = sorted(os.listdir(train_dir))
    
    # Get current counts
    counts = {cls: len(os.listdir(os.path.join(train_dir, cls))) for cls in classes}
    max_count = max(counts.values())
    
    print(f"\\n⚖️ Oversampling to match majority class count ({max_count})...")
    
    for cls in classes:
        cls_path = os.path.join(train_dir, cls)
        images = sorted(os.listdir(cls_path))
        num_to_add = max_count - len(images)
        
        if num_to_add > 0:
            print(f"   Adding {num_to_add} images to {cls}...")
            for i in range(num_to_add):
                # Pick an image (cyclic or random) and copy with new name
                src_img = images[i % len(images)]
                dst_img = f"aug_{i}_{src_img}"
                shutil.copy2(os.path.join(cls_path, src_img), os.path.join(cls_path, dst_img))
    
    print("✅ Oversampling completed")

# Delete old split and recreate with 80/20
if os.path.exists(TARGET_DIR):
    shutil.rmtree(TARGET_DIR)
    print(\"🗑️ Removed old split dataset\")

if os.path.exists(BASE_DIR):
    setup_data_splits(BASE_DIR, TARGET_DIR)
    # --- Class Balancing Step ---
    oversample_minority_classes(TARGET_DIR)
else:
    print(\"❌ ERROR: Dataset folder not found!\")
"""

# Replace the original execution flow in Step 3
# Original lines 175-183 (approx) in the source list of cell index 5 (Step 3)

for cell in notebook['cells']:
    if any("setup_data_splits(BASE_DIR, TARGET_DIR)" in line for line in cell.get('source', [])):
        # This is our target cell.
        source = cell['source']
        # Find where setup_data_splits starts being defined/used
        new_source = []
        skip = False
        for line in source:
            if "# Delete old split" in line:
                skip = True # Stop adding old execution logic
                break
            new_source.append(line)
        
        # Add the function definition and new execution block
        new_source.append(oversampling_code)
        cell['source'] = new_source

with open(file_path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1)

print("Successfully injected oversampling logic into the notebook.")

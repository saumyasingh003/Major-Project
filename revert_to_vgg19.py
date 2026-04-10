import json
import os

NOTEBOOK_PATH = "skin_classification_research.ipynb"

def find_cell_index(cells, search_text):
    for i, cell in enumerate(cells):
        src = "".join(cell.get("source", []))
        if search_text in src:
            return i
    return -1

def main():
    if not os.path.exists(NOTEBOOK_PATH):
        print(f"[ERROR] {NOTEBOOK_PATH} not found.")
        return

    with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
        nb = json.load(f)

    cells = nb["cells"]

    # 1. Revert Step 2 Hyperparameters
    idx = find_cell_index(cells, "PHASE3_EPOCHS")
    if idx != -1:
        source = cells[idx]["source"]
        new_source = []
        for line in source:
            if "PHASE3_EPOCHS" not in line and "PHASE3_LR" not in line:
                new_source.append(line)
        cells[idx]["source"] = new_source
        print("[OK] Removed Phase 3 hyperparameters.")

    # 2. Revert Step 5: Restore VGG19
    idx = find_cell_index(cells, "🏗️  Building EfficientNetB0 backbone...")
    if idx != -1:
        cells[idx]["source"] = [
            "# Load VGG19 pre-trained on ImageNet, remove top classification layers\n",
            "base_model = VGG19(\n",
            "    weights='imagenet',\n",
            "    include_top=False,\n",
            "    input_shape=(*IMG_SIZE, 3)\n",
            ")\n",
            "\n",
            "base_model.trainable = False\n",
            "\n",
            "# --- Custom Classification Head ---\n",
            "model = models.Sequential([\n",
            "    base_model,\n",
            "    layers.Flatten(),\n",
            "    layers.Dense(512, activation='relu'),\n",
            "    layers.BatchNormalization(),\n",
            "    layers.Dropout(0.6),\n",
            "    layers.Dense(256, activation='relu'),\n",
            "    layers.BatchNormalization(),\n",
            "    layers.Dropout(0.4),\n",
            "    layers.Dense(4, activation='softmax')\n",
            "])\n",
            "\n",
            "model.compile(\n",
            "    optimizer=optimizers.Adam(learning_rate=PHASE1_LR),\n",
            "    loss='categorical_crossentropy', \n",
            "    metrics=['accuracy']\n",
            ")\n",
            "\n",
            "model.summary()"
        ]
        print("[OK] Restored VGG19 architecture in Step 5.")

    # 3. Step 7: Remove ReduceLROnPlateau
    for i in range(len(cells)):
        src = "".join(cells[i].get("source", []))
        if "ReduceLROnPlateau" in src and ("Phase 1" in src or "Phase 2" in src):
            new_source = [line for line in cells[i]["source"] if "ReduceLROnPlateau" not in line]
            cells[i]["source"] = new_source
            print(f"[OK] Removed ReduceLROnPlateau from cell {i}.")

    # 4. Remove Step 7.5 (Phase 3)
    idx_md = find_cell_index(cells, "### Step 7.5: Phase 3")
    if idx_md != -1:
        # Remove the MD cell and the following code cell
        cells.pop(idx_md + 1)
        cells.pop(idx_md)
        print("[OK] Removed Phase 3 sections.")

    # Save notebook
    nb["cells"] = cells
    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"\n[DONE] {NOTEBOOK_PATH} reverted to VGG19 state.")

if __name__ == "__main__":
    main()

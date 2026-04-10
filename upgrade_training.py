import json
import os
import sys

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

    # 1. Update Step 2: Add Phase 3 Hyperparameters
    idx = find_cell_index(cells, "PHASE2_LR")
    if idx != -1:
        source = cells[idx]["source"]
        if "PHASE3_EPOCHS" not in "".join(source):
            # Insert after PHASE2_LR
            for i, line in enumerate(source):
                if "PHASE2_LR" in line:
                    source.insert(i+1, "PHASE3_EPOCHS  = 20\n")
                    source.insert(i+2, "PHASE3_LR      = 1e-6   # Deep fine-tuning\n")
                    break
            cells[idx]["source"] = source
            print("[OK] Added Phase 3 hyperparameters to Step 2.")

    # 2. Update Step 5: Inject EfficientNetB0 Option
    idx = find_cell_index(cells, "Build Modified VGG19 Model")
    if idx != -1:
        # We'll rewrite the Step 5 code cell to include EfficientNetB0 as an option
        code_idx = idx + 1
        cells[code_idx]["source"] = [
            "from tensorflow.keras.applications import VGG19, EfficientNetB0\n",
            "\n",
            "USE_EFFICIENTNET = True  # Toggle this to False to go back to VGG19\n",
            "\n",
            "if USE_EFFICIENTNET:\n",
            "    print(\"🏗️  Building EfficientNetB0 backbone...\")\n",
            "    base_model = EfficientNetB0(\n",
            "        weights='imagenet',\n",
            "        include_top=False,\n",
            "        input_shape=(*IMG_SIZE, 3)\n",
            "    )\n",
            "else:\n",
            "    print(\"🏗️  Building VGG19 backbone...\")\n",
            "    base_model = VGG19(\n",
            "        weights='imagenet',\n",
            "        include_top=False,\n",
            "        input_shape=(*IMG_SIZE, 3)\n",
            "    )\n",
            "\n",
            "base_model.trainable = False\n",
            "\n",
            "model = models.Sequential([\n",
            "    base_model,\n",
            "    layers.GlobalAveragePooling2D() if USE_EFFICIENTNET else layers.Flatten(),\n",
            "    layers.Dense(512, activation='relu'),\n",
            "    layers.BatchNormalization(),\n",
            "    layers.Dropout(0.5),\n",
            "    layers.Dense(256, activation='relu'),\n",
            "    layers.BatchNormalization(),\n",
            "    layers.Dropout(0.3),\n",
            "    layers.Dense(4, activation='softmax')\n",
            "])\n",
            "\n",
            "model.compile(\n",
            "    optimizer=optimizers.Adam(learning_rate=PHASE1_LR),\n",
            "    loss='categorical_crossentropy',\n",
            "    metrics=['accuracy']\n",
            ")\n",
            "\n",
            "model.summary()"
        ]
        print("[OK] Updated Step 5 with EfficientNetB0 option.")

    # 3. Update Step 6/7: Add ReduceLROnPlateau to callbacks
    for step_name in ["Phase 1", "Phase 2"]:
        idx = find_cell_index(cells, step_name)
        if idx != -1:
            code_idx = idx + 1
            source = cells[code_idx]["source"]
            if "ReduceLROnPlateau" not in "".join(source):
                for i, line in enumerate(source):
                    if "callbacks =" in line or "callbacks_p" in line:
                        # Find the end of the list
                        j = i
                        while "]" not in source[j]:
                            j += 1
                        source.insert(j, "    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1),\n")
                        break
                cells[code_idx]["source"] = source
                print(f"[OK] Added ReduceLROnPlateau to {step_name} callbacks.")

    # 4. Add Step 7.5: Phase 3 (Deep Fine-Tuning)
    # Find position after Step 7
    s7_idx = find_cell_index(cells, "Step 7:")
    if s7_idx != -1:
        # Check if already added
        if find_cell_index(cells, "Step 7.5:") == -1:
            # We insert after the Step 7 code cell (s7_idx + 1)
            p3_md = {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Step 7.5: Phase 3 — Deep Fine-tuning\n",
                    "\n",
                    "Unfreeze more layers (or the whole network) with an extremely small learning rate\n",
                    "to capture the most subtle features of the skin lesions."
                ]
            }
            p3_code = {
                "cell_type": "code",
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Unfreeze more layers\n",
                    "base_model.trainable = True\n",
                    "\n",
                    "# For VGG19: unfreeze block4 as well\n",
                    "# For EfficientNet: unfreeze top 50 layers\n",
                    "if not USE_EFFICIENTNET:\n",
                    "    for layer in base_model.layers:\n",
                    "        if 'block4' in layer.name or 'block5' in layer.name:\n",
                    "            layer.trainable = True\n",
                    "        else:\n",
                    "            layer.trainable = False\n",
                    "else:\n",
                    "    # Unfreeze last 40 layers for EfficientNet\n",
                    "    for layer in base_model.layers[-40:]:\n",
                    "        layer.trainable = True\n",
                    "\n",
                    "model.compile(\n",
                    "    optimizer=optimizers.Adam(learning_rate=PHASE3_LR),\n",
                    "    loss='categorical_crossentropy',\n",
                    "    metrics=['accuracy']\n",
                    ")\n",
                    "\n",
                    "history_p3 = model.fit(\n",
                    "    train_gen,\n",
                    "    validation_data=val_gen,\n",
                    "    epochs=PHASE3_EPOCHS,\n",
                    "    class_weight=class_weight_dict,\n",
                    "    callbacks=[\n",
                    "        ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),\n",
                    "        EarlyStopping(monitor='val_accuracy', patience=7, restore_best_weights=True),\n",
                    "        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-8, verbose=1)\n",
                    "    ]\n",
                    ")"
                ]
            }
            cells.insert(s7_idx + 2, p3_md)
            cells.insert(s7_idx + 3, p3_code)
            print("[OK] Added Phase 3 cells.")

    # Save notebook
    nb["cells"] = cells
    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"\n[DONE] {NOTEBOOK_PATH} updated with advanced training options.")

if __name__ == "__main__":
    main()

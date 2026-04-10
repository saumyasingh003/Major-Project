"""
Script to add extensive offline data augmentation to the skin classification notebook.
This replaces the simple file-copy oversampling with a powerful augmentation pipeline
that generates visually diverse training images using multiple transformation techniques.

Run: python add_extensive_augmentation.py
"""

import json
import copy
import sys

NOTEBOOK_PATH = "skin_classification_research.ipynb"

# ─── New imports to add ───────────────────────────────────────────────────────
EXTRA_IMPORTS = [
    "from tensorflow.keras.preprocessing.image import load_img, img_to_array, array_to_img\n",
    "from PIL import Image, ImageEnhance, ImageFilter\n",
    "import random\n",
]

# ─── New augmentation step (inserted after Step 3, before Step 4) ─────────────
AUGMENTATION_MARKDOWN_CELL = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### Step 3.5: Extensive Offline Data Augmentation\n",
        "\n",
        "This step generates **physically new training images** using a diverse set of\n",
        "augmentation techniques. Unlike on-the-fly augmentation (which only varies\n",
        "images during each epoch), offline augmentation permanently expands the\n",
        "training set on disk.\n",
        "\n",
        "**Augmentation techniques applied:**\n",
        "- Random rotation (±45°)\n",
        "- Horizontal & vertical flips\n",
        "- Random zoom / crop & resize\n",
        "- Brightness, contrast, saturation & sharpness jitter\n",
        "- Gaussian noise injection\n",
        "- Gaussian & median blur\n",
        "- Color channel shifting\n",
        "- Random erasing / cutout\n",
        "- Elastic-style perspective transforms\n",
        "- Combined multi-augmentation pipeline\n",
        "\n",
        "Each class is expanded to at least `TARGET_PER_CLASS` images (default: 800),\n",
        "providing the model with a much richer and more varied training set."
    ]
}

AUGMENTATION_CODE_CELL = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# ──────────────────────────────────────────────────────────────────────\n",
        "# Extensive Offline Augmentation Pipeline\n",
        "# ──────────────────────────────────────────────────────────────────────\n",
        "\n",
        "TARGET_PER_CLASS = 800   # target number of training images per class\n",
        "AUGMENT_IMG_SIZE = (224, 224)  # match model input size\n",
        "\n",
        "# ── Individual augmentation functions ─────────────────────────────────\n",
        "\n",
        "def aug_random_rotation(img):\n",
        "    \"\"\"Random rotation between -45 and +45 degrees.\"\"\"\n",
        "    angle = random.uniform(-45, 45)\n",
        "    return img.rotate(angle, resample=Image.BICUBIC, fillcolor=(0, 0, 0))\n",
        "\n",
        "def aug_horizontal_flip(img):\n",
        "    \"\"\"Horizontal flip.\"\"\"\n",
        "    return img.transpose(Image.FLIP_LEFT_RIGHT)\n",
        "\n",
        "def aug_vertical_flip(img):\n",
        "    \"\"\"Vertical flip.\"\"\"\n",
        "    return img.transpose(Image.FLIP_TOP_BOTTOM)\n",
        "\n",
        "def aug_random_zoom(img):\n",
        "    \"\"\"Random zoom: crop a random sub-region and resize back.\"\"\"\n",
        "    w, h = img.size\n",
        "    zoom_factor = random.uniform(0.7, 1.0)\n",
        "    crop_w = int(w * zoom_factor)\n",
        "    crop_h = int(h * zoom_factor)\n",
        "    left = random.randint(0, w - crop_w)\n",
        "    top  = random.randint(0, h - crop_h)\n",
        "    cropped = img.crop((left, top, left + crop_w, top + crop_h))\n",
        "    return cropped.resize((w, h), Image.BICUBIC)\n",
        "\n",
        "def aug_brightness(img):\n",
        "    \"\"\"Random brightness adjustment.\"\"\"\n",
        "    factor = random.uniform(0.8, 1.2)\n",
        "    return ImageEnhance.Brightness(img).enhance(factor)\n",
        "\n",
        "def aug_contrast(img):\n",
        "    \"\"\"Random contrast adjustment.\"\"\"\n",
        "    factor = random.uniform(0.8, 1.2)\n",
        "    return ImageEnhance.Contrast(img).enhance(factor)\n",
        "\n",
        "def aug_saturation(img):\n",
        "    \"\"\"Random saturation (color intensity) adjustment.\"\"\"\n",
        "    factor = random.uniform(0.8, 1.2)\n",
        "    return ImageEnhance.Color(img).enhance(factor)\n",
        "\n",
        "def aug_sharpness(img):\n",
        "    \"\"\"Random sharpness adjustment.\"\"\"\n",
        "    factor = random.uniform(0.5, 2.0)\n",
        "    return ImageEnhance.Sharpness(img).enhance(factor)\n",
        "\n",
        "def aug_gaussian_noise(img):\n",
        "    \"\"\"Add Gaussian noise.\"\"\"\n",
        "    arr = np.array(img, dtype=np.float32)\n",
        "    sigma = random.uniform(2, 10)\n",
        "    noise = np.random.normal(0, sigma, arr.shape).astype(np.float32)\n",
        "    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)\n",
        "    return Image.fromarray(arr)\n",
        "\n",
        "def aug_gaussian_blur(img):\n",
        "    \"\"\"Apply Gaussian blur.\"\"\"\n",
        "    radius = random.uniform(0.2, 1.0)\n",
        "    return img.filter(ImageFilter.GaussianBlur(radius=radius))\n",
        "\n",
        "def aug_median_blur(img):\n",
        "    \"\"\"Apply median filter.\"\"\"\n",
        "    return img.filter(ImageFilter.MedianFilter(size=3))\n",
        "\n",
        "def aug_channel_shift(img):\n",
        "    \"\"\"Random per-channel intensity shift.\"\"\"\n",
        "    arr = np.array(img, dtype=np.float32)\n",
        "    for c in range(3):\n",
        "        shift = random.uniform(-15, 15)\n",
        "        arr[:, :, c] = np.clip(arr[:, :, c] + shift, 0, 255)\n",
        "    return Image.fromarray(arr.astype(np.uint8))\n",
        "\n",
        "def aug_random_erasing(img):\n",
        "    \"\"\"Random erasing / cutout: black out a random rectangle.\"\"\"\n",
        "    arr = np.array(img).copy()\n",
        "    h, w, _ = arr.shape\n",
        "    area_ratio = random.uniform(0.01, 0.05)\n",
        "    aspect = random.uniform(0.5, 2.0)\n",
        "    area = h * w * area_ratio\n",
        "    eh = int(np.sqrt(area * aspect))\n",
        "    ew = int(np.sqrt(area / aspect))\n",
        "    eh = min(eh, h - 1)\n",
        "    ew = min(ew, w - 1)\n",
        "    top  = random.randint(0, h - eh)\n",
        "    left = random.randint(0, w - ew)\n",
        "    arr[top:top+eh, left:left+ew, :] = 0\n",
        "    return Image.fromarray(arr)\n",
        "\n",
        "def aug_perspective(img):\n",
        "    \"\"\"Apply a slight random perspective (affine) transform.\"\"\"\n",
        "    w, h = img.size\n",
        "    # random shift for corners\n",
        "    d = int(min(w, h) * 0.1)\n",
        "    coeffs = [\n",
        "        random.randint(-d, d), random.randint(-d, d),\n",
        "        random.randint(-d, d), random.randint(-d, d),\n",
        "        random.randint(-d, d), random.randint(-d, d),\n",
        "        random.randint(-d, d), random.randint(-d, d),\n",
        "    ]\n",
        "    return img.transform((w, h), Image.PERSPECTIVE, coeffs, Image.BICUBIC)\n",
        "\n",
        "def aug_combined(img):\n",
        "    \"\"\"Apply 2-4 random augmentations in sequence.\"\"\"\n",
        "    single_augs = [\n",
        "        aug_random_rotation, aug_horizontal_flip, aug_vertical_flip,\n",
        "        aug_random_zoom, aug_brightness, aug_contrast,\n",
        "        aug_saturation, aug_sharpness, aug_gaussian_noise,\n",
        "        aug_gaussian_blur, aug_channel_shift, aug_random_erasing,\n",
        "    ]\n",
        "    n = random.randint(2, 4)\n",
        "    chosen = random.sample(single_augs, n)\n",
        "    for fn in chosen:\n",
        "        img = fn(img)\n",
        "    return img\n",
        "\n",
        "\n",
        "# Full augmentation catalogue\n",
        "ALL_AUGMENTATIONS = [\n",
        "    aug_random_rotation,\n",
        "    aug_horizontal_flip,\n",
        "    aug_vertical_flip,\n",
        "    aug_random_zoom,\n",
        "    aug_brightness,\n",
        "    aug_contrast,\n",
        "    aug_saturation,\n",
        "    aug_sharpness,\n",
        "    aug_gaussian_noise,\n",
        "    aug_gaussian_blur,\n",
        "    aug_median_blur,\n",
        "    aug_channel_shift,\n",
        "    aug_random_erasing,\n",
        "    aug_perspective,\n",
        "    aug_combined,      # multi-aug combos\n",
        "    aug_combined,      # duplicate to increase multi-combo probability\n",
        "    aug_combined,\n",
        "]\n",
        "\n",
        "\n",
        "def run_extensive_augmentation(target_dir, target_per_class=TARGET_PER_CLASS):\n",
        "    \"\"\"Generate augmented images on disk until each class has ≥ target_per_class images.\"\"\"\n",
        "    train_dir = os.path.join(target_dir, 'train')\n",
        "    classes = sorted(os.listdir(train_dir))\n",
        "\n",
        "    print(f\"\\n🔬 Extensive Offline Augmentation\")\n",
        "    print(f\"   Target: {target_per_class} images per class\")\n",
        "    print(f\"   Augmentation pool: {len(ALL_AUGMENTATIONS)} transforms\\n\")\n",
        "\n",
        "    for cls in classes:\n",
        "        cls_dir = os.path.join(train_dir, cls)\n",
        "        originals = [f for f in os.listdir(cls_dir)\n",
        "                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]\n",
        "        current_count = len(originals)\n",
        "        needed = max(0, target_per_class - current_count)\n",
        "\n",
        "        if needed == 0:\n",
        "            print(f\"   ✅ {cls}: already has {current_count} images (≥ {target_per_class})\")\n",
        "            continue\n",
        "\n",
        "        print(f\"   🔄 {cls}: {current_count} → {target_per_class}  \"\n",
        "              f\"(generating {needed} augmented images)\")\n",
        "\n",
        "        generated = 0\n",
        "        while generated < needed:\n",
        "            # cycle through originals\n",
        "            src_name = originals[generated % len(originals)]\n",
        "            src_path = os.path.join(cls_dir, src_name)\n",
        "\n",
        "            try:\n",
        "                img = Image.open(src_path).convert('RGB')\n",
        "                img = img.resize(AUGMENT_IMG_SIZE, Image.BICUBIC)\n",
        "\n",
        "                # pick a random augmentation\n",
        "                aug_fn = random.choice(ALL_AUGMENTATIONS)\n",
        "                aug_img = aug_fn(img)\n",
        "\n",
        "                # ensure correct size after aug\n",
        "                if aug_img.size != AUGMENT_IMG_SIZE:\n",
        "                    aug_img = aug_img.resize(AUGMENT_IMG_SIZE, Image.BICUBIC)\n",
        "\n",
        "                # save with unique name\n",
        "                base, ext = os.path.splitext(src_name)\n",
        "                out_name = f\"aug_{generated}_{aug_fn.__name__}_{base}{ext}\"\n",
        "                aug_img.save(os.path.join(cls_dir, out_name))\n",
        "                generated += 1\n",
        "\n",
        "            except Exception as e:\n",
        "                print(f\"      ⚠️  Skipped {src_name}: {e}\")\n",
        "                generated += 1  # skip to avoid infinite loop\n",
        "\n",
        "    # Print final counts\n",
        "    print(f\"\\n   📊 Final training set sizes:\")\n",
        "    total = 0\n",
        "    for cls in classes:\n",
        "        cls_dir = os.path.join(train_dir, cls)\n",
        "        count = len([f for f in os.listdir(cls_dir)\n",
        "                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))])\n",
        "        total += count\n",
        "        print(f\"      {cls:<15} → {count} images\")\n",
        "    print(f\"      {'TOTAL':<15} → {total} images\")\n",
        "    print(f\"\\n✅ Extensive augmentation complete!\")\n",
        "\n",
        "\n",
        "# ── Run the augmentation ──────────────────────────────────────────────\n",
        "if os.path.exists(TARGET_DIR):\n",
        "    run_extensive_augmentation(TARGET_DIR, target_per_class=TARGET_PER_CLASS)\n",
        "else:\n",
        "    print(\"❌ ERROR: Split dataset not found. Run Step 3 first.\")\n",
    ]
}


def find_cell_index(cells, search_text):
    """Find the index of a cell whose source contains `search_text`."""
    for i, cell in enumerate(cells):
        src = "".join(cell.get("source", []))
        if search_text in src:
            return i
    return -1


def main():
    # Read notebook
    with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
        nb = json.load(f)

    cells = nb["cells"]

    # ── 1. Add extra imports to the imports cell ──────────────────────────
    imports_idx = find_cell_index(cells, "import tensorflow as tf")
    if imports_idx == -1:
        print("[ERROR] Could not find imports cell!")
        sys.exit(1)

    imports_src = cells[imports_idx]["source"]
    # Check if already added
    if any("ImageEnhance" in line for line in imports_src):
        print("[INFO] Extra imports already present -- skipping.")
    else:
        # Insert after the line with `from tensorflow.keras.callbacks ...`
        insert_pos = None
        for j, line in enumerate(imports_src):
            if "from tensorflow.keras.callbacks" in line:
                insert_pos = j + 1
                break
        if insert_pos is None:
            insert_pos = len(imports_src)  # append at end

        for k, extra in enumerate(EXTRA_IMPORTS):
            imports_src.insert(insert_pos + k, extra)

        cells[imports_idx]["source"] = imports_src
        # Clear outputs so it re-runs cleanly
        cells[imports_idx]["outputs"] = []
        cells[imports_idx]["execution_count"] = None
        print("[OK] Added extra imports.")

    # ── 2. Remove old oversample call & function, keep data splitting ────
    split_idx = find_cell_index(cells, "setup_data_splits")
    if split_idx == -1:
        print("[ERROR] Could not find data splitting cell with setup_data_splits!")
        sys.exit(1)

    # Rewrite the data splitting cell: keep setup_data_splits, remove old oversample
    new_split_source = [
        "def setup_data_splits(base_dir, target_dir, train_size=0.80, test_size=0.20, seed=42):\n",
        "    \"\"\"Split dataset into train and test (80:20 as per reference paper).\n",
        "    A validation set (15% of train) is carved out for monitoring.\"\"\"\n",
        "    np.random.seed(seed)\n",
        "    classes = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])\n",
        "    print(f\"Found classes: {classes}\")\n",
        "    \n",
        "    for cls in classes:\n",
        "        cls_path = os.path.join(base_dir, cls)\n",
        "        images = [f for f in os.listdir(cls_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]\n",
        "        \n",
        "        # 80% train+val, 20% test\n",
        "        train_val_imgs, test_imgs = train_test_split(images, test_size=test_size, random_state=seed, shuffle=True)\n",
        "        # From the 80%, take 15% as validation\n",
        "        train_imgs, val_imgs = train_test_split(train_val_imgs, test_size=0.15, random_state=seed, shuffle=True)\n",
        "        \n",
        "        for split, imgs in [('train', train_imgs), ('val', val_imgs), ('test', test_imgs)]:\n",
        "            dest = os.path.join(target_dir, split, cls)\n",
        "            os.makedirs(dest, exist_ok=True)\n",
        "            for img in imgs:\n",
        "                shutil.copy2(os.path.join(cls_path, img), os.path.join(dest, img))\n",
        "        \n",
        "        print(f\"   {cls}: train={len(train_imgs)}, val={len(val_imgs)}, test={len(test_imgs)}\")\n",
        "    \n",
        "    print(\"Data splitting completed\")\n",
        "\n",
        "\n",
        "# Delete old split and recreate with 80/20\n",
        "if os.path.exists(TARGET_DIR):\n",
        "    shutil.rmtree(TARGET_DIR)\n",
        "    print(\"🗑️ Removed old split dataset\")\n",
        "\n",
        "if os.path.exists(BASE_DIR):\n",
        "    setup_data_splits(BASE_DIR, TARGET_DIR)\n",
        "else:\n",
        "    print(\"❌ ERROR: Dataset folder not found!\")\n",
    ]

    cells[split_idx]["source"] = new_split_source
    cells[split_idx]["outputs"] = []
    cells[split_idx]["execution_count"] = None
    print("[OK] Cleaned up data splitting cell (removed old oversampling).")

    # ── 3. Insert the new augmentation cells after the split cell ─────────
    # Check if augmentation cells already exist
    aug_check = find_cell_index(cells, "Extensive Offline Data Augmentation")
    if aug_check != -1:
        print("[INFO] Augmentation cells already present -- replacing them.")
        cells.pop(aug_check + 1)  # code cell
        cells.pop(aug_check)       # markdown cell

        # Re-find split_idx since indices may have shifted
        split_idx = find_cell_index(cells, "setup_data_splits")

    # Insert markdown cell
    cells.insert(split_idx + 1, copy.deepcopy(AUGMENTATION_MARKDOWN_CELL))
    # Insert code cell
    cells.insert(split_idx + 2, copy.deepcopy(AUGMENTATION_CODE_CELL))
    print("[OK] Inserted extensive augmentation cells.")

    # ── 4. Update the Step 4 markdown title to note the enhanced pipeline ─
    step4_md_idx = find_cell_index(cells, "Step 4")
    if step4_md_idx != -1:
        cells[step4_md_idx]["source"] = [
            "### Step 4: Data Generators with Online Augmentation & Class Weights\n",
            "\n",
            "On top of the offline augmentation above, `ImageDataGenerator` applies\n",
            "random transforms **on-the-fly** during each epoch, so the model\n",
            "effectively never sees the exact same image twice."
        ]
        print("[OK] Updated Step 4 markdown description.")

    # ── 5. Clear all remaining cell outputs for a clean notebook ──────────
    for cell in cells:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    # Write notebook back
    nb["cells"] = cells
    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

    print(f"\n[DONE] Notebook '{NOTEBOOK_PATH}' has been updated with extensive augmentation.")
    print("   Open it in Colab / Jupyter and run all cells.")
    print(f"\n   Summary of changes:")
    print(f"     - Added PIL, random imports for augmentation utilities")
    print(f"     - Removed old simple file-copy oversampling")
    print(f"     - Added 14 augmentation transforms + combined multi-aug pipeline")
    print(f"     - Each class will be expanded to 800 training images (TARGET_PER_CLASS)")
    print(f"     - Online augmentation via ImageDataGenerator is still active")
    print(f"     - All cell outputs cleared for a clean re-run")


if __name__ == "__main__":
    main()

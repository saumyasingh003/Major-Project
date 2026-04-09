"""
data_pipeline.py — Robust Data Splitting & Augmentation Pipeline
Handles stratified splitting, file filtering, and class-weight computation.
"""
import os
import logging
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import shutil

# ─── Logger Setup ───────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# Supported image extensions
VALID_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'}


def _filter_images(file_list):
    """Returns only files with valid image extensions."""
    filtered = [f for f in file_list if os.path.splitext(f)[1].lower() in VALID_EXTENSIONS]
    skipped = len(file_list) - len(filtered)
    if skipped > 0:
        logger.warning(f"Skipped {skipped} non-image file(s) during filtering.")
    return filtered


def setup_data_splits(base_dir, target_dir, train_size=0.70, val_size=0.15, test_size=0.15, seed=42, oversample=True):
    """
    Splits a class-folder dataset into Train/Val/Test with stratification.
    Also handles minority class oversampling if enabled.

    Args:
        base_dir:   Root of original dataset (one sub-folder per class).
        target_dir: Destination for the split folders.
        train_size: Fraction for training   (default 0.70).
        val_size:   Fraction for validation  (default 0.15).
        test_size:  Fraction for testing     (default 0.15).
        seed:       Random seed for reproducibility.
        oversample: Whether to balance the training set (default True).
    """
    assert abs(train_size + val_size + test_size - 1.0) < 1e-6, \
        "train_size + val_size + test_size must equal 1.0"

    logger.info(f"Starting data split pipeline (seed={seed})")
    logger.info(f"  Source:  {base_dir}")
    logger.info(f"  Target:  {target_dir}")
    logger.info(f"  Ratios:  Train={train_size:.0%}  Val={val_size:.0%}  Test={test_size:.0%}")

    np.random.seed(seed)
    classes = sorted([d for d in os.listdir(base_dir)
                      if os.path.isdir(os.path.join(base_dir, d))])

    logger.info(f"Found {len(classes)} classes: {classes}")
    summary = {}

    for cls in classes:
        cls_path = os.path.join(base_dir, cls)
        all_files = os.listdir(cls_path)
        images = _filter_images(all_files)
        logger.info(f"  [{cls}] {len(images)} valid images found (of {len(all_files)} total files)")

        # Stratified split: Train vs (Val + Test)
        train_imgs, temp_imgs = train_test_split(
            images, train_size=train_size, random_state=seed, shuffle=True
        )

        # Second split: Val vs Test (from the remaining 30%)
        val_ratio = val_size / (val_size + test_size)
        val_imgs, test_imgs = train_test_split(
            temp_imgs, train_size=val_ratio, random_state=seed, shuffle=True
        )

        # Copy files into split directories
        for split_name, split_imgs in [('train', train_imgs), ('val', val_imgs), ('test', test_imgs)]:
            split_path = os.path.join(target_dir, split_name, cls)
            os.makedirs(split_path, exist_ok=True)
            copied = 0
            for img in split_imgs:
                src = os.path.join(cls_path, img)
                dst = os.path.join(split_path, img)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)
                    copied += 1
            logger.debug(f"    {split_name}/{cls}: copied {copied} new files ({len(split_imgs)} total)")

        summary[cls] = {'train': len(train_imgs), 'val': len(val_imgs), 'test': len(test_imgs)}

    # Print split summary
    logger.info("─" * 55)
    logger.info(f"{'Class':<15} {'Train':>6} {'Val':>6} {'Test':>6} {'Total':>6}")
    logger.info("─" * 55)
    total_train = total_val = total_test = 0
    for cls, counts in summary.items():
        total = counts['train'] + counts['val'] + counts['test']
        total_train += counts['train']
        total_val += counts['val']
        total_test += counts['test']
        logger.info(f"{cls:<15} {counts['train']:>6} {counts['val']:>6} {counts['test']:>6} {total:>6}")
    logger.info("─" * 55)
    logger.info(f"{'TOTAL':<15} {total_train:>6} {total_val:>6} {total_test:>6} {total_train+total_val+total_test:>6}")
    logger.info(f"Data split complete → {target_dir}")

    # --- Class Balancing Step ---
    if oversample:
        _oversample_minority_classes(target_dir)


def _oversample_minority_classes(target_dir):
    """Oversample minority classes in the training set to match the majority class count."""
    train_dir = os.path.join(target_dir, 'train')
    if not os.path.exists(train_dir):
        logger.warning(f"Train directory not found for oversampling: {train_dir}")
        return

    classes = sorted([d for d in os.listdir(train_dir)
                      if os.path.isdir(os.path.join(train_dir, d))])

    # Get current counts
    summary = {cls: len(os.listdir(os.path.join(train_dir, cls))) for cls in classes}
    if not summary:
        return

    max_count = max(summary.values())
    logger.info("⚖️ Oversampling to match majority class count (%d)...", max_count)

    for cls in classes:
        cls_path = os.path.join(train_dir, cls)
        # Filter for files only
        images = sorted([f for f in os.listdir(cls_path)
                         if os.path.isfile(os.path.join(cls_path, f))])
        num_to_add = max_count - len(images)

        if num_to_add > 0:
            logger.info("   Adding %d images to %s...", num_to_add, cls)
            for i in range(num_to_add):
                src_img = images[i % len(images)]
                dst_img = f"aug_{i}_{src_img}"
                shutil.copy2(os.path.join(cls_path, src_img), os.path.join(cls_path, dst_img))

    logger.info("✅ Oversampling completed")


def get_data_generators(target_dir, target_size=(224, 224), batch_size=32):
    """
    Creates ImageDataGenerators for Train, Val, and Test.
    Training set uses robust augmentation; Val/Test use only rescaling.
    """
    logger.info("Creating data generators...")
    logger.info(f"  Target size: {target_size}  |  Batch size: {batch_size}")

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=25,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )
    logger.info("  Train augmentation: rotation=±25°, shift=±20%, zoom=±20%, flip=H, brightness=0.8–1.2")

    val_test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_generator = train_datagen.flow_from_directory(
        os.path.join(target_dir, 'train'),
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True,
        seed=42
    )
    logger.info(f"  Train generator: {train_generator.samples} images, {train_generator.num_classes} classes")

    val_generator = val_test_datagen.flow_from_directory(
        os.path.join(target_dir, 'val'),
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    logger.info(f"  Val generator:   {val_generator.samples} images")

    test_generator = val_test_datagen.flow_from_directory(
        os.path.join(target_dir, 'test'),
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    logger.info(f"  Test generator:  {test_generator.samples} images")

    return train_generator, val_generator, test_generator


def compute_class_weights(train_generator):
    """
    Computes balanced class weights to handle class imbalance.
    Returns a dict suitable for model.fit(class_weight=...).
    """
    logger.info("Computing class weights for imbalance correction...")
    labels = train_generator.classes
    class_labels = np.unique(labels)
    weights = compute_class_weight('balanced', classes=class_labels, y=labels)
    class_weight_dict = dict(zip(class_labels, weights))

    idx_to_class = {v: k for k, v in train_generator.class_indices.items()}
    for idx, w in class_weight_dict.items():
        logger.info(f"  {idx_to_class[idx]:<15} → weight = {w:.4f}")

    return class_weight_dict


if __name__ == "__main__":
    BASE_DIR = r"d:\Projects\major\Monkeypox Skin Image Dataset"
    TARGET_DIR = r"d:\Projects\major\split_dataset"

    if not os.path.exists(TARGET_DIR):
        setup_data_splits(BASE_DIR, TARGET_DIR)
    else:
        logger.info(f"Split dataset already exists at: {TARGET_DIR}")

    train_gen, _, _ = get_data_generators(TARGET_DIR)
    compute_class_weights(train_gen)
    logger.info("✓ Data pipeline test complete.")

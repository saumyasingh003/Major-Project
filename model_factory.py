"""
model_factory.py — Transfer Learning Model Builder
EfficientNetB3 base with custom classification head and optional fine-tuning.
"""
import logging
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG19

# ─── Logger Setup ───────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


def build_model(num_classes=4, input_shape=(224, 224, 3), dropout_rate=0.6):
    """
    Builds a transfer learning model using VGG19 as the base.
    Base layers are frozen initially for feature extraction.

    Architecture:
        VGG19 (frozen) → GAP → BN → Dropout(0.6) → Dense(256) → Dropout(0.4) → Softmax
    """
    logger.info("Building model...")
    logger.info(f"  Base:       VGG19 (ImageNet)")
    logger.info(f"  Input:      {input_shape}")
    logger.info(f"  Classes:    {num_classes}")
    logger.info(f"  Dropout:    {dropout_rate}")

    base_model = VGG19(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    base_model.trainable = False  # Freeze for initial training
    logger.info(f"  Base layers: {len(base_model.layers)} (all frozen)")

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dropout(dropout_rate),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax')
    ])

    total_params = model.count_params()
    trainable_params = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    non_trainable_params = total_params - trainable_params
    logger.info(f"  Total params:         {total_params:,}")
    logger.info(f"  Trainable params:     {trainable_params:,}")
    logger.info(f"  Non-trainable params: {non_trainable_params:,}")
    logger.info("✓ Model built successfully.")

    return model


def compile_model(model, learning_rate=1e-3):
    """
    Compiles the model with Adam optimizer and categorical crossentropy.
    """
    logger.info(f"Compiling model (Adam, lr={learning_rate}, loss=categorical_crossentropy)")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    logger.info("✓ Model compiled.")
    return model


def unfreeze_for_fine_tuning(model, num_layers_to_unfreeze=3, learning_rate=5e-6):
    """
    Unfreezes the top N layers of the base model for fine-tuning.
    Re-compiles with a lower learning rate.

    Args:
        model:                   The compiled Sequential model.
        num_layers_to_unfreeze:  Number of top base-model layers to unfreeze (default 3).
        learning_rate:           Lower LR for fine-tuning (default 5e-6).
    """
    logger.info("─" * 55)
    logger.info("Starting fine-tuning setup...")
    base_model = model.layers[0]  # VGG19 is the first layer
    total_layers = len(base_model.layers)

    base_model.trainable = True

    # Freeze all but the top N layers
    frozen_count = 0
    for layer in base_model.layers[:-num_layers_to_unfreeze]:
        layer.trainable = False
        frozen_count += 1

    trainable_count = total_layers - frozen_count
    logger.info(f"  Base model layers:  {total_layers}")
    logger.info(f"  Frozen layers:      {frozen_count}")
    logger.info(f"  Unfrozen layers:    {trainable_count}")
    logger.info(f"  Fine-tune LR:       {learning_rate}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    trainable_params = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    logger.info(f"  Trainable params now: {trainable_params:,}")
    logger.info("✓ Fine-tuning setup complete.")
    return model


if __name__ == "__main__":
    model = build_model()
    model = compile_model(model)
    model.summary()
    logger.info("✓ Model factory test complete.")

"""
evaluate.py — Evaluation & Visualization Utilities
Generates publication-ready plots and computes weighted classification metrics.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)


def plot_training_curves(history, save_path='training_curves.png'):
    """
    Plots and saves Accuracy and Loss curves.
    """
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs = range(1, len(acc) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(epochs, acc, 'b-o', markersize=3, label='Training Accuracy')
    axes[0].plot(epochs, val_acc, 'r-o', markersize=3, label='Validation Accuracy')
    axes[0].set_title('Training and Validation Accuracy', fontsize=13)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(epochs, loss, 'b-o', markersize=3, label='Training Loss')
    axes[1].plot(epochs, val_loss, 'r-o', markersize=3, label='Validation Loss')
    axes[1].set_title('Training and Validation Loss', fontsize=13)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
 
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Training curves saved → {save_path}")


def plot_confusion_matrix(y_true, y_pred, class_labels, save_path='confusion_matrix.png'):
    """
    Plots and saves a publication-ready Confusion Matrix via Seaborn.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 7))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_labels, yticklabels=class_labels,
        linewidths=0.5, linecolor='gray'
    )
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Confusion matrix saved → {save_path}")


def evaluate_model_performance(model, test_generator, class_labels):
    """
    Runs full evaluation on the test set.

    Returns:
        dict with f1_score, precision, recall, accuracy, and classification report.
    """
    # Reset generator to ensure full pass
    test_generator.reset()

    y_pred_probs = model.predict(test_generator, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = test_generator.classes[:len(y_pred)]  # Align lengths

    # Confusion Matrix
    plot_confusion_matrix(y_true, y_pred, class_labels)

    # Classification Report
    report = classification_report(y_true, y_pred, target_names=class_labels)
    print("\n--- Classification Report ---")
    print(report)

    # Weighted Metrics
    f1 = f1_score(y_true, y_pred, average='weighted')
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    accuracy = np.mean(y_pred == y_true)

    print("--- Summary Metrics ---")
    print(f"  Accuracy:           {accuracy:.4f}")
    print(f"  Weighted F1-Score:  {f1:.4f}")
    print(f"  Weighted Precision: {precision:.4f}")
    print(f"  Weighted Recall:    {recall:.4f}")

    return {
        'accuracy': accuracy,
        'f1_score': f1,
        'precision': precision,
        'recall': recall,
        'report': report
    }

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

# Configuration
CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent

DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
EVAL_DIR = BASE_DIR / "evaluation"

MODEL_PATH = MODELS_DIR / "grape_model_finetuned_final.h5"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.npy"
CONFUSION_MATRIX_PATH = EVAL_DIR / "confusion_matrix.png"

IMAGE_SIZE: Tuple[int, int] = (224, 224)
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2
SEED = 42

def load_validation_dataset() -> tf.data.Dataset:
    """Loads the validation split. Keep parameters synchronized with the training script."""
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset path missing: {DATASET_DIR}")

    return tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,  # Enforce deterministic behavior for consistent metrics evaluation
    ).prefetch(tf.data.AUTOTUNE)

def _load_class_names() -> np.ndarray:
    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(f"Class names file missing: {CLASS_NAMES_PATH}")
    class_names = np.load(CLASS_NAMES_PATH, allow_pickle=False)

    # np.save() round-trips as dtype=object; normalize to a clean string array
    return np.asarray(class_names).astype(str)

def _get_predictions(model: tf.keras.Model, dataset: tf.data.Dataset) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts true labels and model predictions efficiently using the tf.data pipeline."""
    # Unpack true labels directly from the prefetched validation dataset
    y_true = np.concatenate([labels.numpy() for _, labels in dataset], axis=0)
    
    # Run bulk inference across the pipeline instead of standard iterative loops
    probs = model.predict(dataset, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    
    return y_true.astype(np.int64), y_pred.astype(np.int64)

def _plot_confusion_matrix(cm: np.ndarray, class_names: np.ndarray) -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=class_names,
        yticklabels=class_names,
    )
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=300, bbox_inches="tight")
    plt.close()

def evaluate_model() -> None:
    """Main evaluation pipeline for parsing model metrics and generating visual matrices."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file missing: {MODEL_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH)
    class_names = _load_class_names()
    dataset = load_validation_dataset()

    y_true, y_pred = _get_predictions(model, dataset)

    print("\nClassification Report\n")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=class_names.tolist(),
            digits=4,
            zero_division=0,
        )
    )

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    _plot_confusion_matrix(cm, class_names)

    print(f"\nEvaluation complete. Plot saved to: {CONFUSION_MATRIX_PATH}")

if __name__ == "__main__":
    evaluate_model()
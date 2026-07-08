from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple, Any

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Configuration
CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
EVAL_DIR = BASE_DIR / "evaluation"

MODEL_STAGE1_PATH = MODELS_DIR / "grape_model_stage1.h5"
MODEL_FINAL_PATH = MODELS_DIR / "grape_model_finetuned_final.h5"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.npy"
TRAINING_PLOT_PATH = EVAL_DIR / "training_plot_combined.png"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2
SEED = 42

EPOCHS_STAGE1 = 10
EPOCHS_STAGE2 = 10

LR_STAGE1 = 1e-4
LR_STAGE2 = 1e-5
DROPOUT_RATE = 0.5
FINE_TUNE_FRACTION = 0.75


def ensure_directories() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)


def load_datasets() -> Tuple[tf.data.Dataset, tf.data.Dataset, np.ndarray]:
    """Loads dataset from directory and applies prefetching to optimize pipeline throughput."""
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset path missing: {DATASET_DIR}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR, validation_split=VALIDATION_SPLIT, subset="training",
        seed=SEED, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, label_mode="int"
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR, validation_split=VALIDATION_SPLIT, subset="validation",
        seed=SEED, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, label_mode="int"
    )

    class_names = np.array(train_ds.class_names)

    # Overlap data preprocessing and model execution to prevent GPU starvation
    autotune = tf.data.AUTOTUNE
    return train_ds.prefetch(autotune), val_ds.prefetch(autotune), class_names


def build_model(num_classes: int) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Builds the network architecture using MobileNetV2 with an integrated augmentation pipeline."""
    base_model = MobileNetV2(
        weights="imagenet", include_top=False,
        input_shape=(*IMAGE_SIZE, 3)
    )
    base_model.trainable = False

    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.1),
    ])

    inputs = layers.Input(shape=(*IMAGE_SIZE, 3))
    x = augmentation(inputs)
    x = preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(DROPOUT_RATE)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inputs, outputs), base_model


def plot_training_curves(histories: List[tf.keras.callbacks.History]) -> None:
    """Combines and plots loss/accuracy profiles for both training phases."""
    combined = {
        "accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []
    }

    for h in histories:
        for key in combined:
            combined[key].extend(h.history.get(key, []))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(combined["accuracy"], label="Train")
    ax1.plot(combined["val_accuracy"], label="Val")
    ax1.set_title("Accuracy")
    ax1.legend()

    ax2.plot(combined["loss"], label="Train")
    ax2.plot(combined["val_loss"], label="Val")
    ax2.set_title("Loss")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(TRAINING_PLOT_PATH, dpi=300)
    plt.close()


def train_pipeline() -> None:
    ensure_directories()
    train_ds, val_ds, class_names = load_datasets()
    model, base_model = build_model(len(class_names))

    # Phase 1: Feature extraction (classifier head training only)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR_STAGE1),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("Stage 1: Training classifier head...")
    hist1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_STAGE1)
    model.save(MODEL_STAGE1_PATH)

    # Phase 2: Partial fine-tuning of the pre-trained backbone
    # Unfreezing the top fraction allows the model to adapt high-level features
    # to specific grape morphological characteristics and textures.
    base_model.trainable = True
    fine_tune_at = int(len(base_model.layers) * FINE_TUNE_FRACTION)
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR_STAGE2),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("Stage 2: Fine-tuning backbone...")
    hist2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_STAGE2)

    model.save(MODEL_FINAL_PATH)
    np.save(CLASS_NAMES_PATH, class_names)
    plot_training_curves([hist1, hist2])

    print(f"Training finished. Model saved to {MODEL_FINAL_PATH}")


if __name__ == "__main__":
    train_pipeline()
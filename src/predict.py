from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from typing import Tuple

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps  # ImageOps added for aspect-ratio preserving padding
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
MODELS_DIR = BASE_DIR / "models"

MODEL_PATH = MODELS_DIR / "grape_model_finetuned_final.h5"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.npy"

IMAGE_SIZE: Tuple[int, int] = (224, 224)


@lru_cache(maxsize=1)
def load_model_and_classes() -> Tuple[tf.keras.Model, np.ndarray]:
    """Load the trained model and class labels once per process."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(f"Class names file not found: {CLASS_NAMES_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH)
    class_names = np.load(CLASS_NAMES_PATH, allow_pickle=False)
    return model, np.asarray(class_names).astype(str)


def preprocess_image(image_path: Path) -> np.ndarray:
    """Convert an image file into a MobileNetV2-ready batch tensor with padding to maintain aspect ratio."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")

    # Resizes image while maintaining aspect ratio, padding the remaining areas with black pixels
    image = ImageOps.pad(image, IMAGE_SIZE, method=Image.Resampling.BICUBIC, color=(0, 0, 0))

    image_array = np.asarray(image, dtype=np.float32)
    image_array = preprocess_input(image_array)

    # Model expects a batch dimension even for single-image inference.
    return np.expand_dims(image_array, axis=0)


def predict_image(image_path: Path) -> Tuple[str, float]:
    """Return the top class label and its confidence score."""
    model, class_names = load_model_and_classes()
    image_batch = preprocess_image(image_path)

    probabilities = model.predict(image_batch, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))

    if predicted_index >= len(class_names):
        raise IndexError(
            f"Prediction index {predicted_index} is out of range for {len(class_names)} classes"
        )

    return class_names[predicted_index], float(probabilities[predicted_index])


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict grape variety from an image.")
    parser.add_argument("image", type=str, help="Path to the input image")
    args = parser.parse_args()

    image_path = Path(args.image)
    predicted_class, confidence = predict_image(image_path)

    print("\nPrediction Result")
    print("-----------------")
    print(f"Image: {image_path}")
    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence:.4f}")


if __name__ == "__main__":
    main()
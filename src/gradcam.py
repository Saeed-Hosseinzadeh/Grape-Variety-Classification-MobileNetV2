from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent

MODELS_DIR = BASE_DIR / "models"
EVAL_DIR = BASE_DIR / "evaluation"

MODEL_PATH = MODELS_DIR / "grape_model_finetuned_final.h5"
INPUT_IMAGE = BASE_DIR / "assets" / "test_grape_1.jpeg"
OUTPUT_PATH = EVAL_DIR / "gradcam_result.png"

IMAGE_SIZE: Tuple[int, int] = (224, 224)


def preprocess_image(image_path: Path) -> tuple[Image.Image, np.ndarray]:
    """Load an image and prepare a batch tensor for inference."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.asarray(image, dtype=np.float32)
    image_array = preprocess_input(image_array)

    return image, np.expand_dims(image_array, axis=0)


def find_last_conv_layer(model: tf.keras.Model) -> str:
    """Return the name of the last Conv2D layer in the model."""
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError("No Conv2D layer found in the model.")

def make_gradcam_heatmap(
    image_batch: np.ndarray,
    model: tf.keras.Model,
    last_conv_layer_name: str,
) -> np.ndarray:
    """Compute a normalized Grad-CAM heatmap for the predicted class."""
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(image_batch, training=False)
        class_index = tf.argmax(predictions[0])
        target_score = predictions[:, class_index]

    # Gradients w.r.t. the conv feature map tell us which spatial regions
    # contribute most to the selected class score.
    gradients = tape.gradient(target_score, conv_output)
    channel_weights = tf.reduce_mean(gradients, axis=(0, 1, 2))

    conv_output = conv_output[0]
    heatmap = conv_output @ channel_weights[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Clamp negatives so the map only highlights supportive evidence, then
    # normalize to a stable 0..1 range for visualization.
    heatmap = tf.maximum(heatmap, 0)
    max_value = tf.reduce_max(heatmap)

    if tf.equal(max_value, 0):
        return np.zeros_like(heatmap.numpy())

    return (heatmap / max_value).numpy()


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray, output_path: Path) -> None:
    """Overlay the heatmap on the original image and save the result."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    heatmap_image = Image.fromarray(np.uint8(255 * heatmap)).resize(image.size)
    heatmap_array = np.asarray(heatmap_image)

    plt.figure(figsize=(6, 6))
    plt.imshow(image)
    plt.imshow(heatmap_array, cmap="jet", alpha=0.4)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close()


def run_gradcam(
    image_path: Path = INPUT_IMAGE,
    output_path: Path = OUTPUT_PATH,
) -> None:
    """Generate and save a Grad-CAM overlay for a single image."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH)
    last_conv_layer_name = find_last_conv_layer(model)

    image, image_batch = preprocess_image(image_path)
    heatmap = make_gradcam_heatmap(image_batch, model, last_conv_layer_name)
    overlay_heatmap(image, heatmap, output_path)

    print(f"Grad-CAM result saved to: {output_path}")


if __name__ == "__main__":
    run_gradcam()

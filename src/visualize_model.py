from __future__ import annotations

from pathlib import Path

import tensorflow as tf
from tensorflow.keras.utils import plot_model


CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent

MODELS_DIR = BASE_DIR / "models"
EVAL_DIR = BASE_DIR / "evaluation"

MODEL_PATH = MODELS_DIR / "grape_model_finetuned_final.h5"
OUTPUT_PATH = EVAL_DIR / "model_architecture.png"


def visualize_model(output_path: Path = OUTPUT_PATH) -> None:
    """Render the saved model architecture to an image file."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = tf.keras.models.load_model(MODEL_PATH)

    plot_model(
        model,
        to_file=str(output_path),
        show_shapes=True,
        show_layer_names=True,
        dpi=300,
        expand_nested=True,  # useful here since the backbone is a nested application model
    )

    print(f"Model architecture saved to: {output_path}")


if __name__ == "__main__":
    visualize_model()

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# Enforce clean integration with the local prediction module
from src.predict import predict_image

CURRENT_DIR = Path(__file__).resolve().parent
MODELS_DIR = CURRENT_DIR / "models"

MODEL_PATH = MODELS_DIR / "grape_model_finetuned_final.h5"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.npy"

st.set_page_config(
    page_title="Grape Variety Classifier",
    page_icon="🍇",
    layout="centered",
)


@st.cache_resource
def load_model_resources() -> tuple[tf.keras.Model, np.ndarray]:
    """Cache the computational graph and class mappings to minimize inference latency."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file missing: {MODEL_PATH}")
    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(f"Class names file missing: {CLASS_NAMES_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH)
    class_names = np.load(CLASS_NAMES_PATH, allow_pickle=False)
    return model, np.asarray(class_names).astype(str)


st.title("🍇 Grape Variety Classification via ANN")
st.write("Upload a grape cluster image to identify its variety.")

try:
    model, class_names = load_model_resources()
except Exception as e:
    st.error(f"Failed to load engine resources: {e}")
    st.stop()

uploaded_file = st.file_uploader(
    "Select Grape Image",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    # Fixed width applied to maintain consistent UI rendering without distortion
    st.image(image, caption="Target Input Image", width=350)

    # Use a secure temp file context manager to bridge Streamlit bytes stream to CLI prediction layer
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        image.save(tmp.name)
        tmp_path = Path(tmp.name)

    try:
        with st.spinner("Analyzing morphological features..."):
            predicted_class, confidence = predict_image(tmp_path)

        st.markdown("---")
        st.subheader("Classification Output")
        st.success(f"Identified Variety: **{predicted_class}**")
        st.metric("Model Confidence", f"{confidence * 100:.2f}%")
        st.markdown("---")
    except Exception as e:
        st.error(f"Inference pipeline execution failed: {e}")
    finally:
        # Cleanup temporary path to prevent residual file accumulation
        if tmp_path.exists():
            tmp_path.unlink()
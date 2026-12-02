import streamlit as st
from PIL import UnidentifiedImageError

from src.leaf_disease import ROOT, predict

LABELS_FA = {
    "Black_rot": "پوسیدگی سیاه",
    "Esca": "اِسکا",
    "Healthy": "سالم",
    "Leaf_blight": "سوختگی برگ",
}

st.set_page_config(page_title="بررسی برگ انگور", page_icon="🍃")
st.title("بررسی علائم بیماری برگ انگور")
st.write("یک عکس واضح از برگ انگور بارگذاری کنید. مدل فقط چهار وضعیت را بررسی می‌کند.")
if not (ROOT / "models/leaf_multisource.npz").is_file():
    st.info("برای آماده‌سازی مدل، دستور python -m src.train_leaf_multisource را اجرا کنید.")
    st.stop()

leaf = st.file_uploader("عکس برگ انگور", type=["jpg", "jpeg", "png", "webp"])
if leaf is not None:
    try:
        label, score = predict(leaf)
    except (UnidentifiedImageError, OSError):
        st.error("خواندن تصویر یا منابع مدل ممکن نشد.")
    else:
        st.image(leaf.getvalue(), width=320)
        st.subheader(LABELS_FA[label])
        st.metric("امتیاز مدل برای این دسته", f"{score:.1%}")


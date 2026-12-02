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
st.title("🍃 بررسی علائم بیماری برگ انگور")
st.write("یک عکس از برگ انگور بارگذاری کنید یا یکی از نمونه‌های آزمون را ببینید.")
mode = st.radio("انتخاب ورودی", ["تصویر من", "نمونه‌های آزمون"], horizontal=True)
if mode == "تصویر من":
    leaf = st.file_uploader("عکس برگ انگور", type=["jpg", "jpeg", "png", "webp"])
else:
    example = st.selectbox("برچسب مرجع نمونه", LABELS_FA, format_func=LABELS_FA.get)
    leaf = ROOT / "assets" / "leaf-demo" / f"{example}.jpg"

if leaf is not None:
    try:
        label, score = predict(leaf)
    except (UnidentifiedImageError, OSError):
        st.error("خواندن تصویر یا منابع مدل ممکن نشد. در اجرای اول اتصال اینترنت را بررسی کنید.")
    else:
        preview = leaf.getvalue() if hasattr(leaf, "getvalue") else str(leaf)
        st.image(preview, width=320)
        st.subheader(LABELS_FA[label])
        st.metric("امتیاز مدل برای این دسته", f"{score:.1%}")
        st.caption("مدل میان چهار دسته انتخاب می‌کند. علائم ناشناخته یا ترکیبی هم ممکن است امتیاز بالا بگیرند.")

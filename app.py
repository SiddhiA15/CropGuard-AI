"""
CropGuard AI : Streamlit web app
Upload a photo of a crop leaf and get an instant disease diagnosis
plus a farmer-friendly treatment recommendation.
"""
import os

import streamlit as st
from PIL import Image

from utils import MODEL_PATH, format_class_name, load_class_names, load_treatments, predict

st.set_page_config(page_title="CropGuard AI", page_icon="🌿", layout="centered")


@st.cache_resource
def get_model():
    import tensorflow as tf

    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def get_class_names():
    return load_class_names()


@st.cache_data
def get_treatments():
    return load_treatments()


def render_result(raw_class_name: str, confidence: float, treatments: dict):
    info = treatments.get(raw_class_name)
    pretty_name = format_class_name(raw_class_name)

    if info and info.get("is_healthy"):
        st.success(f"✅ **{pretty_name}** : {confidence * 100:.1f}% confidence")
    else:
        st.error(f"⚠️ **{pretty_name}** : {confidence * 100:.1f}% confidence")

    if not info:
        st.warning("No treatment information found for this class.")
        return

    st.subheader("🩺 Symptoms")
    st.write(info["symptoms"])

    if not info["is_healthy"]:
        st.subheader("💊 Recommended Treatment")
        for step in info["treatment"]:
            st.markdown(f"- {step}")

    st.subheader("🛡️ Prevention Tips")
    for tip in info["prevention"]:
        st.markdown(f"- {tip}")


def main():
    st.title("🌿 CropGuard AI")
    st.caption("Deep Learning-Based Crop Disease Detection & Treatment Recommendation System")

    st.markdown(
        "Upload a clear photo of a single crop leaf. The model will identify the crop, "
        "detect signs of disease, and recommend an actionable treatment."
    )

    if not os.path.exists(MODEL_PATH):
        st.error(
            "No trained model found at `model/cropguard_model.h5`.\n\n"
            "Train the model using `notebooks/train_model.ipynb` (recommended: run it on "
            "Google Colab with a free GPU), then download `cropguard_model.h5` and "
            "`class_indices.json` into the `model/` folder."
        )
        st.stop()

    uploaded_file = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])

    col1, col2 = st.columns(2)
    with col1:
        use_sample = st.checkbox("Use a sample image instead")

    image = None
    if use_sample:
        sample_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sample_images")
        samples = [f for f in os.listdir(sample_dir)] if os.path.isdir(sample_dir) else []
        samples = [f for f in samples if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if samples:
            chosen = st.selectbox("Choose a sample image", samples)
            image = Image.open(os.path.join(sample_dir, chosen))
        else:
            st.info("No sample images found in `sample_images/`. Add some or upload your own image.")
    elif uploaded_file is not None:
        image = Image.open(uploaded_file)

    if image is not None:
        st.image(image, caption="Uploaded leaf image", use_container_width=True)

        if st.button("🔍 Detect Disease", type="primary"):
            with st.spinner("Analyzing leaf image..."):
                model = get_model()
                class_names = get_class_names()
                treatments = get_treatments()
                results = predict(model, class_names, image, top_k=3)

            top_class, top_confidence = results[0]
            render_result(top_class, top_confidence, treatments)

            with st.expander("See other possible matches"):
                for class_name, confidence in results[1:]:
                    st.write(f"{format_class_name(class_name)} : {confidence * 100:.1f}%")


if __name__ == "__main__":
    main()

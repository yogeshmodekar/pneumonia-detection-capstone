
# ============================================================
# PNEUMONIA DETECTION USING VGG16 TRANSFER LEARNING
# STREAMLIT WEB APPLICATION
# ============================================================

from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

from app_utils import prepare_vgg16_input


# ------------------------------------------------------------
# 1. Application Configuration
# ------------------------------------------------------------

st.set_page_config(
    page_title="Pneumonia Detection",
    page_icon="🩺",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_DIR / "models" / "best_pneumonia_model.keras"
)

THRESHOLD = 0.50


# ------------------------------------------------------------
# 2. Load Trained VGG16 Model
# ------------------------------------------------------------

@st.cache_resource
def load_trained_model():

    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        safe_mode=False,
        compile=False
    )

    return model


# ------------------------------------------------------------
# 3. Application Header
# ------------------------------------------------------------

st.title("🩺 Pneumonia Detection System")

st.subheader("Deep Learning Based Chest X-ray Classification")

st.markdown("""
This application uses a trained VGG16 Transfer Learning
model to classify chest X-ray DICOM images.

**Classification categories:**
- No Pneumonia
- Pneumonia
""")

st.info(
    "Educational capstone demonstration only. "
    "This application is not a medical diagnostic tool."
)

st.divider()


# ------------------------------------------------------------
# 4. Load Model
# ------------------------------------------------------------

try:

    if not MODEL_PATH.exists():
        st.error("Trained model file was not found.")
        st.stop()

    model = load_trained_model()

    if model.input_shape[1:] != (224, 224, 3):
        st.error("Unexpected model input dimensions.")
        st.stop()

    if model.output_shape[-1] != 1:
        st.error("Unexpected model output dimensions.")
        st.stop()

    st.success("VGG16 model loaded successfully!")

except Exception as e:

    st.error(f"Model loading failed: {e}")
    st.stop()


# ------------------------------------------------------------
# 5. DICOM Image Upload
# ------------------------------------------------------------

st.header("Upload Chest X-ray Image")

uploaded_file = st.file_uploader(
    "Select a DICOM image",
    type=["dcm"]
)


# ------------------------------------------------------------
# 6. Image Processing and Prediction
# ------------------------------------------------------------

if uploaded_file is not None:

    try:

        # Prepare model input using training preprocessing
        image_batch, preview_image = prepare_vgg16_input(
            uploaded_file
        )

        st.subheader("Uploaded X-ray Image")

        st.image(
            preview_image,
            caption="Preprocessed Grayscale Chest X-ray",
            width=350,
            clamp=True
        )

        st.write(
            "Model input shape:",
            image_batch.shape
        )

        # Generate prediction
        with st.spinner("Analyzing X-ray image..."):

            prediction = model.predict(
                image_batch,
                verbose=0
            )

        pneumonia_probability = float(prediction[0][0])

        if not np.isfinite(pneumonia_probability):
            raise ValueError("Model returned an invalid prediction.")

        if not 0 <= pneumonia_probability <= 1:
            raise ValueError(
                "Model output is outside the expected probability range."
            )

        # Convert probability into percentage
        probability_percentage = (
            pneumonia_probability * 100
        )

        st.divider()

        st.header("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            if pneumonia_probability >= THRESHOLD:

                st.error("Prediction: Pneumonia")

            else:

                st.success("Prediction: No Pneumonia")

        with col2:

            st.metric(
                "Pneumonia Probability",
                f"{probability_percentage:.2f}%"
            )

        st.progress(pneumonia_probability)

        st.caption(
            f"Classification threshold: {THRESHOLD:.2f}"
        )

    except Exception as e:

        st.error(f"Image processing or prediction failed: {e}")


# ------------------------------------------------------------
# 7. Application Disclaimer
# ------------------------------------------------------------

st.divider()

st.warning("""
This application is developed exclusively for academic
and educational purposes. Predictions are not medical
diagnoses and must not be used to guide patient care.
""")

st.caption(
    "Great Learning | Pneumonia Detection Capstone Project"
)

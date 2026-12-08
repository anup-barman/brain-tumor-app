from io import BytesIO
from pathlib import Path
import joblib
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "best_cnn_mobilenetv2.keras"
ENCODER_PATH = APP_DIR / "label_encoder.joblib"
SAMPLE_DIR = APP_DIR / "sample_mris"

TEAM_MEMBERS = [
    ("Sumona Sharmin Riya", "232-15-429", "Problem statement, background, related work"),
    ("Nusrat Jahan Sheen", "232-15-313", "Dataset, EDA, preprocessing & feature engineering"),
    ("Afia Fahmida", "232-15-758", "8-model development & evaluation"),
    ("Anup Barman", "232-15-868", "Hyperparameter tuning & explainability"),
    ("Arpita Rahman", "232-15-778", "Working Streamlit application & final testing"),
]

SAMPLE_DESCRIPTIONS = {
    "sample_1_brain_tumor.png": "Sample 1 (Brain Tumor)",
    "sample_2_brain_tumor.png": "Sample 2 (Brain Tumor)",
    "sample_3_brain_tumor.png": "Sample 3 (Brain Tumor)",
    "sample_4_healthy.png": "Sample 4 (Healthy)",
    "sample_5_healthy.png": "Sample 5 (Healthy)",
}

st.set_page_config(
    page_title="Brain Tumor MRI Decision Support",
    page_icon="🧠",
    layout="wide",
)


@st.cache_resource
def load_inference_assets():
    """Load the fine-tuned MobileNetV2 model and label encoder once per session."""
    model = tf.keras.models.load_model(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    return model, encoder


def find_last_conv_layer_name(model):
    """Return the final 4D convolutional activation layer for Grad-CAM."""
    try:
        return model.get_layer("out_relu").name
    except Exception:
        for layer in reversed(model.layers):
            if hasattr(layer, "output") and len(layer.output.shape) == 4:
                return layer.name
    raise ValueError("No 4D convolutional feature layer found in model.")


def compute_gradcam_and_predict(model, img_rgb_224, alpha=0.42):
    """Run MobileNetV2 prediction and compute Grad-CAM heatmap overlay."""
    img_batch = img_rgb_224.astype(np.float32)[None, ...]
    last_conv_name = find_last_conv_layer_name(model)
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model([img_batch], training=False)
        pred_idx = int(tf.argmax(predictions[0]).numpy())
        class_channel = predictions[:, pred_idx]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = conv_map @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap_np = heatmap.numpy()

    hm_uint8 = np.uint8(255 * heatmap_np)
    hm_resized = np.asarray(
        Image.fromarray(hm_uint8).resize((224, 224), Image.Resampling.BILINEAR)
    ) / 255.0

    jet_cmap = matplotlib.colormaps["jet"]
    jet_rgb = np.uint8(jet_cmap(hm_resized)[:, :, :3] * 255)
    overlay = np.uint8(np.clip(img_rgb_224 * (1.0 - alpha) + jet_rgb * alpha, 0, 255))

    return predictions[0].numpy(), pred_idx, overlay


def render_sidebar():
    """Render model metrics, dataset context, and team details in the sidebar."""
    with st.sidebar:
        st.header("Model & Evaluation Summary")
        st.markdown(
            "**Model:** Fine-Tuned MobileNetV2 CNN  \n"
            "**Input Size:** 224 × 224 RGB MRI  \n"
            "**Explainability:** Grad-CAM (`out_relu`)  \n"
            "**Dataset:** 4,056 deduplicated MRI scans (544 exact duplicates removed)"
        )

        col1, col2 = st.columns(2)
        col1.metric("Test Accuracy", "97.70%")
        col2.metric("Test ROC-AUC", "0.9976")
        col3, col4 = st.columns(2)
        col3.metric("Macro F1", "0.9767")
        col4.metric("Macro Recall", "0.9793")

        st.caption(
            "Compared against 7 classical/neural tabular models (SVM RBF reached "
            "98.19% accuracy after tuning; MobileNetV2 achieved the highest ROC-AUC "
            "and direct spatial Grad-CAM interpretability)."
        )

        st.divider()
        st.subheader("CSE431 Project Team (Fall 2026)")
        for name, sid, role in TEAM_MEMBERS:
            st.markdown(f"**{name}** (`{sid}`)  \n_{role}_")


def main():
    render_sidebar()

    st.title("Brain Tumor MRI Classification & Explainable Decision Support")
    st.caption(
        "CSE431 Machine Learning (Fall 2026) — Explainable Deep Learning-Based "
        "Brain Tumor Classification and Decision Support System Using MRI Images"
    )

    st.warning(
        "**Medical Disclaimer:** This tool is an academic machine learning prototype "
        "built for educational decision-support research. It is **not** a certified "
        "medical device and must not be used as a substitute for clinical diagnosis by "
        "a qualified radiologist or physician."
    )

    if not MODEL_PATH.exists() or not ENCODER_PATH.exists():
        st.error("Model or label encoder artifact is missing from the app directory.")
        st.stop()

    model, label_encoder = load_inference_assets()
    class_names = list(label_encoder.classes_)

    if "selected_image_bytes" not in st.session_state:
        st.session_state["selected_image_bytes"] = None
        st.session_state["selected_image_name"] = None

    st.subheader("1. Select a Sample Unseen MRI Scan or Upload Your Own")

    sample_files = sorted(SAMPLE_DIR.glob("*.png")) if SAMPLE_DIR.exists() else []
    if sample_files:
        btn_cols = st.columns(len(sample_files))
        for col, sample_path in zip(btn_cols, sample_files):
            label = SAMPLE_DESCRIPTIONS.get(sample_path.name, sample_path.name)
            if col.button(label, use_container_width=True):
                st.session_state["selected_image_bytes"] = sample_path.read_bytes()
                st.session_state["selected_image_name"] = sample_path.name

    uploaded_file = st.file_uploader(
        "Upload a brain MRI image (JPG, JPEG, PNG, TIF)",
        type=["jpg", "jpeg", "png", "tif", "tiff"],
    )

    alpha = st.slider("Grad-CAM Overlay Opacity", min_value=0.15, max_value=0.75, value=0.42, step=0.05)

    active_image = None
    source_name = None

    if uploaded_file is not None:
        active_image = Image.open(uploaded_file).convert("RGB")
        source_name = uploaded_file.name
    elif st.session_state["selected_image_bytes"] is not None:
        active_image = Image.open(BytesIO(st.session_state["selected_image_bytes"])).convert("RGB")
        source_name = st.session_state["selected_image_name"]
    elif sample_files:
        active_image = Image.open(sample_files[0]).convert("RGB")
        source_name = sample_files[0].name

    if active_image is None:
        st.info("Upload an MRI image or click one of the sample buttons above to run analysis.")
        return

    resized_224 = np.asarray(
        active_image.resize((224, 224), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )

    with st.spinner("Running MobileNetV2 inference and Grad-CAM attribution..."):
        probs, pred_idx, gradcam_overlay = compute_gradcam_and_predict(
            model, resized_224, alpha=alpha
        )

    pred_label = class_names[pred_idx]
    confidence_pct = float(probs[pred_idx]) * 100.0

    st.divider()
    st.subheader(f"2. Analysis Results — `{source_name}`")

    m1, m2 = st.columns(2)
    m1.metric("Predicted Class", pred_label)
    m2.metric("Model Confidence", f"{confidence_pct:.2f}%")

    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.image(resized_224, caption="Original MRI Scan (224 × 224 RGB)", use_container_width=True)
    with img_col2:
        st.image(
            gradcam_overlay,
            caption=f"Grad-CAM Activation Overlay ({pred_label})",
            use_container_width=True,
        )

    st.subheader("3. Class Probability Breakdown")
    prob_df = pd.DataFrame({
        "Class": class_names,
        "Probability (%)": [round(float(p) * 100.0, 2) for p in probs],
    }).set_index("Class")
    st.bar_chart(prob_df)


if __name__ == "__main__":
    main()

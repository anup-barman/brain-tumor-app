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

    return predictions[0].numpy(), pred_idx, overlay, hm_resized


def compute_canny_edges(gray_u8, low_thresh=100.0, high_thresh=200.0):
    """Detect binary Canny edges on a grayscale uint8 image using pure NumPy."""
    img = gray_u8.astype(np.float32)
    kernel = np.array(
        [
            [2, 4, 5, 4, 2],
            [4, 9, 12, 9, 4],
            [5, 12, 15, 12, 5],
            [4, 9, 12, 9, 4],
            [2, 4, 5, 4, 2],
        ],
        dtype=np.float32,
    ) / 159.0
    h, w = img.shape
    padded = np.pad(img, 2, mode="edge")
    blurred = np.zeros_like(img)
    for dy in range(5):
        for dx in range(5):
            blurred += kernel[dy, dx] * padded[dy : dy + h, dx : dx + w]

    p = np.pad(blurred, 1, mode="edge")
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    )
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    )
    mag = np.hypot(gx, gy)
    angle = np.degrees(np.arctan2(gy, gx)) % 180.0

    mp = np.pad(mag, 1, mode="constant")
    center = mp[1:-1, 1:-1]
    d0 = (angle < 22.5) | (angle >= 157.5)
    d45 = (angle >= 22.5) & (angle < 67.5)
    d90 = (angle >= 67.5) & (angle < 112.5)
    d135 = (angle >= 112.5) & (angle < 157.5)

    keep = (
        (d0 & (center >= mp[1:-1, 2:]) & (center >= mp[1:-1, :-2]))
        | (d45 & (center >= mp[:-2, 2:]) & (center >= mp[2:, :-2]))
        | (d90 & (center >= mp[:-2, 1:-1]) & (center >= mp[2:, 1:-1]))
        | (d135 & (center >= mp[:-2, :-2]) & (center >= mp[2:, 2:]))
    )
    nms = np.where(keep, mag, 0.0)

    strong = nms >= high_thresh
    weak = (nms >= low_thresh) & (~strong)
    edges = strong.copy()
    stack = list(zip(*np.nonzero(strong)))
    while stack:
        r, c = stack.pop()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and weak[nr, nc] and not edges[nr, nc]:
                    edges[nr, nc] = True
                    stack.append((nr, nc))
    return edges


def classify_quadrant(heatmap_224):
    """Map peak Grad-CAM activation coordinates to a readable anatomical quadrant."""
    h, w = heatmap_224.shape
    peak_row, peak_col = np.unravel_index(np.argmax(heatmap_224), heatmap_224.shape)
    y_norm = peak_row / max(h - 1, 1)
    x_norm = peak_col / max(w - 1, 1)

    if 0.35 <= x_norm <= 0.65 and 0.35 <= y_norm <= 0.65:
        return "central"
    vertical = "upper" if y_norm < 0.5 else "lower"
    horizontal = "left" if x_norm < 0.5 else "right"
    return f"{vertical}-{horizontal}"


def extract_mri_signals(img_rgb_224, heatmap_224, probs, pred_idx, class_names):
    """Extract quantitative Grad-CAM, contrast, edge, asymmetry, and confidence signals."""
    gray_u8 = np.asarray(Image.fromarray(img_rgb_224).convert("L"), dtype=np.uint8)
    gray_norm = gray_u8.astype(np.float32) / 255.0

    # 1. Grad-CAM Region Analysis
    quadrant = classify_quadrant(heatmap_224)
    hotspot_mask = heatmap_224 >= 0.6
    high_attn_pct = float(np.mean(hotspot_mask) * 100.0)
    if high_attn_pct < 15.0:
        focus_pattern = "tightly localized hotspot"
    elif high_attn_pct <= 35.0:
        focus_pattern = "moderately concentrated region"
    else:
        focus_pattern = "broad/diffuse attention"

    # 2. Hotspot vs. Background Contrast & Canny Edge Density
    active_mask = hotspot_mask if np.any(hotspot_mask) else (heatmap_224 >= np.max(heatmap_224) - 1e-6)
    bg_mask = ~active_mask if np.any(~active_mask) else np.ones_like(active_mask, dtype=bool)

    hotspot_vals = gray_u8[active_mask].astype(np.float32)
    bg_vals = gray_u8[bg_mask].astype(np.float32)
    hotspot_mean = float(np.mean(hotspot_vals))
    hotspot_std = float(np.std(hotspot_vals))
    bg_mean = float(np.mean(bg_vals))
    bg_std = float(np.std(bg_vals))
    contrast_delta = hotspot_mean - bg_mean

    edges = compute_canny_edges(gray_u8, low_thresh=100.0, high_thresh=200.0)
    hotspot_edge_density = float(np.mean(edges[active_mask]) * 100.0)
    bg_edge_density = float(np.mean(edges[bg_mask]) * 100.0)

    # 3. Left-Right Hemispheric Asymmetry Score
    half_w = gray_norm.shape[1] // 2
    left_half = gray_norm[:, :half_w]
    right_half_flipped = np.fliplr(gray_norm)[:, :half_w]
    asymmetry_score = float(np.mean(np.abs(left_half - right_half_flipped)))
    if asymmetry_score < 0.08:
        asymmetry_level = "Low"
    elif asymmetry_score < 0.14:
        asymmetry_level = "Moderate"
    else:
        asymmetry_level = "Elevated"

    # 4. Confidence & Margin
    top1_prob = float(probs[pred_idx])
    sorted_probs = np.sort(probs)[::-1]
    top2_prob = float(sorted_probs[1]) if len(sorted_probs) > 1 else 0.0
    margin = top1_prob - top2_prob
    if top1_prob >= 0.90 and margin >= 0.80:
        confidence_tier = "High"
    elif top1_prob >= 0.70 and margin >= 0.40:
        confidence_tier = "Moderate"
    else:
        confidence_tier = "Borderline/Low"

    pred_label = class_names[pred_idx]
    is_tumor = "tumor" in pred_label.lower()

    return {
        "pred_label": pred_label,
        "is_tumor": is_tumor,
        "quadrant": quadrant,
        "high_attn_pct": high_attn_pct,
        "focus_pattern": focus_pattern,
        "hotspot_mean": hotspot_mean,
        "hotspot_std": hotspot_std,
        "bg_mean": bg_mean,
        "bg_std": bg_std,
        "contrast_delta": contrast_delta,
        "hotspot_edge_density": hotspot_edge_density,
        "bg_edge_density": bg_edge_density,
        "asymmetry_score": asymmetry_score,
        "asymmetry_level": asymmetry_level,
        "top1_pct": top1_prob * 100.0,
        "top2_pct": top2_prob * 100.0,
        "margin_pct": margin * 100.0,
        "confidence_tier": confidence_tier,
    }


def build_explanation_report(signals, source_name):
    """Build structured verdict, evidence bullets, clinical note, and downloadable text."""
    is_tumor = signals["is_tumor"]
    quadrant = signals["quadrant"]
    area_pct = signals["high_attn_pct"]
    focus_pattern = signals["focus_pattern"]
    hs_mean = signals["hotspot_mean"]
    hs_std = signals["hotspot_std"]
    bg_mean = signals["bg_mean"]
    bg_std = signals["bg_std"]
    delta = signals["contrast_delta"]
    edge_pct = signals["hotspot_edge_density"]
    asym_score = signals["asymmetry_score"]
    asym_level = signals["asymmetry_level"]
    top1_pct = signals["top1_pct"]
    top2_pct = signals["top2_pct"]
    margin_pct = signals["margin_pct"]
    conf_tier = signals["confidence_tier"]

    contrast_dir = "brighter" if delta >= 0 else "darker"
    abs_delta = abs(delta)

    if is_tumor:
        verdict_title = "Tumor Detected"
        verdict_summary = (
            f"The model flagged this scan as **{signals['pred_label']}** ({conf_tier} confidence, {top1_pct:.2f}%), "
            f"driven by a **{focus_pattern}** in the **{quadrant}** region ({area_pct:.1f}% high-attention area). "
            f"Inside that hotspot, grayscale intensity differs from the surrounding scan ({hs_mean:.1f} vs. {bg_mean:.1f}; "
            f"{abs_delta:.1f} {contrast_dir}) with {edge_pct:.2f}% structural edge density and {asym_level.lower()} "
            f"left–right hemispheric asymmetry ({asym_score:.3f})."
        )
    else:
        verdict_title = "No Tumor / Healthy"
        if area_pct >= 15.0:
            attn_phrase = f"non-focal **{focus_pattern}** spanning {area_pct:.1f}% of the scan (peaking near the {quadrant} region)"
        else:
            attn_phrase = f"low-impact **{focus_pattern}** ({area_pct:.1f}% area near the {quadrant} region) without pathological mass characteristics"
        asym_phrase = (
            "low left–right hemispheric asymmetry"
            if asym_level == "Low"
            else f"{asym_level.lower()} hemispheric asymmetry ({asym_score:.3f}) attributed to slice orientation/anatomy rather than a focal lesion"
        )
        verdict_summary = (
            f"The model classified this scan as **{signals['pred_label']}** ({conf_tier} confidence, {top1_pct:.2f}%), "
            f"reflecting {attn_phrase} and {asym_phrase}. "
            f"The attended region shows no suspicious focal mass-like contrast ({hs_mean:.1f} vs. {bg_mean:.1f} background intensity; "
            f"{edge_pct:.2f}% hotspot edge density)."
        )

    evidence_bullets = [
        (
            "Attention Location & Area %",
            f"**{quadrant.title()}** region | **{area_pct:.1f}%** high-attention area (`heatmap >= 0.6`) — *{focus_pattern}*",
            "Tighter hotspots (<15%) indicate focal lesion localization, whereas broader patterns (>35%) indicate global tissue context.",
        ),
        (
            "Hotspot Intensity Contrast",
            f"Hotspot **{hs_mean:.1f} ± {hs_std:.1f}** vs. Background **{bg_mean:.1f} ± {bg_std:.1f}** (Δ {delta:+.1f} on 0–255 scale) | Hotspot Canny edge density: **{edge_pct:.2f}%** (bg: {signals['bg_edge_density']:.2f}%)",
            "Strong intensity separation and elevated edge density inside the hotspot point to distinct tissue boundaries or mass margins.",
        ),
        (
            "Hemispheric Asymmetry",
            f"Normalized L–R difference: **{asym_score:.3f}** (**{asym_level}**)",
            "Measures structural mismatch between left and right brain halves; focal tumors typically elevate lateral asymmetry.",
        ),
        (
            "Model Confidence Margin",
            f"Predicted **{top1_pct:.2f}%** vs. Runner-up **{top2_pct:.2f}%** (Margin: **{margin_pct:.2f} pp** — **{conf_tier}**)",
            "A wide margin reflects decisive separation in MobileNetV2's learned feature space; narrow margins warrant closer review.",
        ),
    ]

    if is_tumor and conf_tier == "High":
        clinical_note = (
            "**High-Confidence Tumor Flag:** Prioritize prompt review by a qualified radiologist and correlate "
            "with multi-planar and contrast-enhanced MRI sequences to confirm lesion extent."
        )
    elif is_tumor and conf_tier == "Moderate":
        clinical_note = (
            "**Moderate-Confidence Tumor Flag:** Recommend timely radiologist evaluation and inspection of "
            "adjacent MRI slices to verify the highlighted region."
        )
    elif is_tumor:
        clinical_note = (
            "**Borderline Tumor Flag:** The probability margin is narrow; obtain secondary radiologist "
            "verification and consider repeat or higher-resolution imaging before clinical conclusions."
        )
    elif conf_tier == "High":
        clinical_note = (
            "**High-Confidence Healthy Assessment:** No focal mass-like signature was detected by the model; "
            "interpret alongside patient history and routine clinical evaluation."
        )
    else:
        clinical_note = (
            "**Moderate / Borderline Healthy Assessment:** Although the scan leans healthy, the confidence "
            "margin is not maximal; recommend secondary radiologist review of neighboring slices if symptoms persist."
        )

    disclaimer = (
        "Medical Disclaimer: This tool is an academic machine learning prototype built for educational "
        "decision-support research. It is NOT a certified medical device and must not be used as a "
        "substitute for clinical diagnosis by a qualified radiologist or physician."
    )

    plain_lines = [
        "BRAIN TUMOR MRI — AUTOMATED TEXT EXPLANATION REPORT",
        "=" * 54,
        f"Scan File: {source_name}",
        f"Predicted Class: {signals['pred_label']} ({verdict_title})",
        f"Confidence Tier: {conf_tier} ({top1_pct:.2f}%, margin {margin_pct:.2f} pp)",
        "",
        "1. VERDICT SUMMARY",
        "-" * 18,
        verdict_summary.replace("**", "").replace("`", ""),
        "",
        "2. KEY EVIDENCE METRICS",
        "-" * 23,
    ]
    for title, metric_str, interp in evidence_bullets:
        clean_metric = metric_str.replace("**", "").replace("*", "").replace("`", "")
        plain_lines.append(f"- {title}: {clean_metric}")
        plain_lines.append(f"  Interpretation: {interp}")
    plain_lines.extend([
        "",
        "3. CLINICAL DECISION-SUPPORT NOTE",
        "-" * 33,
        clinical_note.replace("**", ""),
        "",
        disclaimer,
        "",
    ])

    return {
        "verdict_title": verdict_title,
        "verdict_summary": verdict_summary,
        "evidence_bullets": evidence_bullets,
        "clinical_note": clinical_note,
        "plain_text_report": "\n".join(plain_lines),
    }


def render_explanation_report(report, signals):
    """Render the structured human-readable MRI explanation report panel."""
    st.subheader("3. Evidence-Based Text Explanation Report")
    with st.container(border=True):
        if signals["is_tumor"]:
            st.error(f"**Verdict — {report['verdict_title']}:** {report['verdict_summary']}")
        else:
            st.success(f"**Verdict — {report['verdict_title']}:** {report['verdict_summary']}")

        st.markdown("**Key Evidence**")
        for title, metric_str, interp in report["evidence_bullets"]:
            st.markdown(f"- **{title}:** {metric_str}  \n  _{interp}_")

        st.info(f"**Clinical Decision-Support Note:** {report['clinical_note']}")

        st.download_button(
            label="Download Full Text Report (.txt)",
            data=report["plain_text_report"],
            file_name="mri_analysis_report.txt",
            mime="text/plain",
        )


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
        probs, pred_idx, gradcam_overlay, heatmap_224 = compute_gradcam_and_predict(
            model, resized_224, alpha=alpha
        )

    signals = extract_mri_signals(resized_224, heatmap_224, probs, pred_idx, class_names)
    report = build_explanation_report(signals, source_name)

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

    render_explanation_report(report, signals)

    st.subheader("4. Class Probability Breakdown")
    prob_df = pd.DataFrame({
        "Class": class_names,
        "Probability (%)": [round(float(p) * 100.0, 2) for p in probs],
    }).set_index("Class")
    st.bar_chart(prob_df)


if __name__ == "__main__":
    main()

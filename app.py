import html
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
    "sample_1_brain_tumor.png": "Sample 1 — Brain Tumor",
    "sample_2_brain_tumor.png": "Sample 2 — Brain Tumor",
    "sample_3_brain_tumor.png": "Sample 3 — Brain Tumor",
    "sample_4_healthy.png": "Sample 4 — Healthy",
    "sample_5_healthy.png": "Sample 5 — Healthy",
}

SAMPLE_PLACEHOLDER = "Select a sample MRI case..."

st.set_page_config(
    page_title="NeuroScan AI | MRI Decision Support",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_clinical_css():
    """Apply clinical PACS visual system CSS variables and layout rules."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {
            --ns-bg: #F8FAFC;
            --ns-card: #FFFFFF;
            --ns-border: #E2E8F0;
            --ns-navy: #0F172A;
            --ns-slate: #475569;
            --ns-muted: #64748B;
            --ns-teal: #0D9488;
            --ns-teal-dark: #0F766E;
            --ns-teal-soft: #F0FDFA;
            --ns-red: #DC2626;
            --ns-red-bg: #FEF2F2;
            --ns-red-border: #FECACA;
            --ns-green: #059669;
            --ns-green-bg: #ECFDF5;
            --ns-green-border: #A7F3D0;
            --ns-amber: #B45309;
            --ns-amber-bg: #FFFBEB;
            --ns-amber-border: #FDE68A;
        }

        #MainMenu, footer, [data-testid="stDecoration"] {
            display: none !important;
        }

        header[data-testid="stHeader"] {
            background: transparent !important;
        }

        .stApp {
            background-color: var(--ns-bg);
            color: var(--ns-navy);
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            overflow-x: clip;
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }

        [data-testid="stSidebar"] {
            background-color: var(--ns-card);
            border-right: 1px solid var(--ns-border);
        }

        [data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem;
            padding-bottom: 1.5rem;
        }

        h1, h2, h3, h4 {
            color: var(--ns-navy);
            letter-spacing: -0.02em;
        }

        p, li, span, label {
            color: var(--ns-slate);
        }

        /* Elevated clinical card wrapper */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--ns-card);
            border: 1px solid var(--ns-border) !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 1px 2px rgba(15, 23, 42, 0.02);
            padding: 0.25rem;
        }

        /* Clean top-level tabs */
        [data-testid="stTabs"] [role="tablist"] {
            gap: 1.5rem;
            border-bottom: 1px solid var(--ns-border);
            margin-bottom: 1.25rem;
        }

        [data-testid="stTabs"] [role="tab"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            font-weight: 600;
            font-size: 0.95rem;
            color: var(--ns-muted);
            padding: 0.65rem 0.25rem;
            border-bottom: 2px solid transparent;
        }

        [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
            color: var(--ns-teal) !important;
            border-bottom: 2px solid var(--ns-teal) !important;
        }

        /* Primary download CTA in medical teal */
        .stDownloadButton > button {
            background-color: var(--ns-teal) !important;
            color: #FFFFFF !important;
            border: 1px solid var(--ns-teal) !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            font-size: 0.875rem !important;
            padding: 0.55rem 1rem !important;
            transition: background-color 0.15s ease, transform 0.1s ease;
        }

        .stDownloadButton > button:hover {
            background-color: var(--ns-teal-dark) !important;
            border-color: var(--ns-teal-dark) !important;
            color: #FFFFFF !important;
        }

        .stDownloadButton > button:active {
            transform: scale(0.99);
        }

        /* Sidebar typography & footer */
        .ns-sidebar-brand {
            padding-bottom: 0.9rem;
            margin-bottom: 1rem;
            border-bottom: 1px solid var(--ns-border);
        }

        .ns-sidebar-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: var(--ns-navy);
            letter-spacing: -0.025em;
            line-height: 1.2;
            margin: 0;
        }

        .ns-sidebar-sub {
            font-size: 0.8rem;
            font-weight: 500;
            color: var(--ns-muted);
            margin-top: 0.25rem;
        }

        .ns-sidebar-label {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--ns-muted);
            margin: 0.75rem 0 0.35rem 0;
        }

        .ns-team-footer {
            margin-top: 1.5rem;
            padding-top: 1rem;
            border-top: 1px solid var(--ns-border);
        }

        .ns-team-item {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.5rem;
            font-size: 0.76rem;
            line-height: 1.55;
            color: var(--ns-slate);
            flex-wrap: wrap;
        }

        .ns-team-id {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            color: var(--ns-muted);
        }

        /* Top clinical masthead */
        .ns-masthead {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            gap: 1rem;
            flex-wrap: wrap;
            margin-bottom: 0.75rem;
        }

        .ns-masthead-kicker {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--ns-teal);
            margin-bottom: 0.2rem;
        }

        .ns-masthead-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: var(--ns-navy);
            letter-spacing: -0.025em;
            margin: 0;
            line-height: 1.2;
        }

        /* Empty state card */
        .ns-empty-card {
            background: var(--ns-card);
            border: 1px solid var(--ns-border);
            border-radius: 14px;
            padding: 2.75rem 2rem;
            text-align: center;
            max-width: 660px;
            margin: 2rem auto;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        .ns-empty-badge {
            display: inline-block;
            background: var(--ns-teal-soft);
            color: var(--ns-teal-dark);
            border: 1px solid #CCFBF1;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.9rem;
        }

        .ns-empty-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: var(--ns-navy);
            margin: 0 0 0.55rem 0;
        }

        .ns-empty-text {
            font-size: 0.95rem;
            color: var(--ns-slate);
            line-height: 1.6;
            margin: 0 auto 1.4rem auto;
            max-width: 500px;
        }

        .ns-step-row {
            display: flex;
            justify-content: center;
            gap: 0.65rem;
            flex-wrap: wrap;
        }

        .ns-step-chip {
            background: var(--ns-bg);
            border: 1px solid var(--ns-border);
            color: var(--ns-slate);
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.35rem 0.75rem;
            border-radius: 8px;
        }

        /* Result status banner */
        .ns-banner-wrap {
            display: flex;
            align-items: center;
            gap: 0.85rem;
            flex-wrap: wrap;
            min-width: 0;
        }

        .ns-status-pill {
            display: inline-flex;
            align-items: center;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            padding: 0.32rem 0.75rem;
            border-radius: 999px;
            white-space: nowrap;
        }

        .ns-status-alert {
            background: var(--ns-red-bg);
            color: var(--ns-red);
            border: 1px solid var(--ns-red-border);
        }

        .ns-status-normal {
            background: var(--ns-green-bg);
            color: var(--ns-green);
            border: 1px solid var(--ns-green-border);
        }

        .ns-conf-pill {
            display: inline-flex;
            align-items: center;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            background: var(--ns-bg);
            color: var(--ns-navy);
            border: 1px solid var(--ns-border);
            white-space: nowrap;
        }

        .ns-conf-borderline {
            background: var(--ns-amber-bg);
            color: var(--ns-amber);
            border: 1px solid var(--ns-amber-border);
        }

        .ns-banner-title {
            font-size: 1.2rem;
            font-weight: 700;
            color: var(--ns-navy);
            margin: 0.35rem 0 0.15rem 0;
            line-height: 1.3;
        }

        .ns-banner-meta {
            font-size: 0.82rem;
            color: var(--ns-muted);
            overflow-wrap: anywhere;
        }

        .ns-mono {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.8rem;
            color: var(--ns-navy);
        }

        /* Imaging card header */
        .ns-card-header {
            font-size: 0.92rem;
            font-weight: 700;
            color: var(--ns-navy);
            margin-bottom: 0.15rem;
        }

        .ns-card-sub {
            font-size: 0.78rem;
            color: var(--ns-muted);
            margin-bottom: 0.65rem;
        }

        /* Clinical summary blocks */
        .ns-summary-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1.25rem;
            margin-top: 0.5rem;
        }

        @media (max-width: 900px) {
            .ns-summary-grid {
                grid-template-columns: 1fr;
            }
        }

        .ns-summary-block {
            background: var(--ns-bg);
            border: 1px solid var(--ns-border);
            border-radius: 10px;
            padding: 1rem 1.1rem;
            min-width: 0;
        }

        .ns-summary-kicker {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--ns-teal-dark);
            margin-bottom: 0.45rem;
        }

        .ns-summary-body {
            font-size: 0.89rem;
            color: var(--ns-slate);
            line-height: 1.6;
            margin: 0;
        }

        .ns-summary-list {
            margin: 0;
            padding-left: 1.05rem;
            font-size: 0.88rem;
            color: var(--ns-slate);
            line-height: 1.6;
        }

        .ns-summary-list li + li {
            margin-top: 0.35rem;
        }

        .ns-disclaimer-bar {
            margin-top: 1rem;
            padding-top: 0.8rem;
            border-top: 1px solid var(--ns-border);
            font-size: 0.78rem;
            color: var(--ns-muted);
            line-height: 1.5;
        }

        /* KPI cards on Model & System Info tab */
        .ns-kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
            margin: 0.75rem 0 1.25rem 0;
        }

        @media (max-width: 900px) {
            .ns-kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        .ns-kpi-card {
            background: var(--ns-card);
            border: 1px solid var(--ns-border);
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        .ns-kpi-label {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--ns-muted);
            margin-bottom: 0.35rem;
        }

        .ns-kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: var(--ns-navy);
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
        }

        .ns-kpi-sub {
            font-size: 0.76rem;
            color: var(--ns-muted);
            margin-top: 0.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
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


def compute_gradcam_and_predict(model, img_rgb_224, alpha=0.45):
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
        confidence_tier = "Borderline"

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
        "class_probs": [
            (cls_name, float(prob) * 100.0)
            for cls_name, prob in zip(class_names, probs)
        ],
    }


def build_explanation_report(signals, source_name):
    """Build a doctor-friendly clinical summary, technical appendix, and .txt export."""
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
    bg_edge_pct = signals["bg_edge_density"]
    asym_score = signals["asymmetry_score"]
    asym_level = signals["asymmetry_level"]
    margin_pct = signals["margin_pct"]
    conf_tier = signals["confidence_tier"]

    quadrant_phrase = (
        "central area of the scan"
        if quadrant == "central"
        else f"{quadrant} area of the scan"
    )

    if is_tumor:
        status_badge = "Suspicious Region Flagged"
        status_headline = "Possible Brain Tumor Detected"
    else:
        status_badge = "No Suspicious Mass Detected"
        status_headline = "Appears Normal"

    if is_tumor:
        if area_pct < 15.0:
            where_looked = (
                f"A focused region in the {quadrant_phrase} drew strong attention, "
                "pointing to a localized area of concern."
            )
        elif area_pct <= 35.0:
            where_looked = (
                f"A moderately sized region in the {quadrant_phrase} drew concentrated attention."
            )
        else:
            where_looked = (
                f"A broader region centered near the {quadrant_phrase} drew widespread attention "
                "across adjacent tissue."
            )
    else:
        if area_pct >= 25.0:
            where_looked = (
                "No single focal area stood out; attention was spread evenly across normal brain tissue."
            )
        else:
            where_looked = (
                f"No suspicious focal mass stood out; only mild, non-specific attention appeared "
                f"near the {quadrant_phrase}, consistent with normal brain structures."
            )

    if abs(delta) >= 20.0:
        tone = "brighter" if delta > 0 else "darker"
        border_note = ", with distinct structural borders" if edge_pct >= 4.0 else ""
        contrast_obs = (
            f"The highlighted area appears noticeably {tone} than surrounding brain tissue{border_note}."
        )
    elif edge_pct >= 4.0 and is_tumor:
        contrast_obs = (
            "The highlighted area shows distinct internal tissue boundaries compared with adjacent regions."
        )
    elif abs(delta) >= 8.0:
        if is_tumor:
            contrast_obs = (
                "The highlighted region shows mild contrast variation compared with surrounding tissue."
            )
        else:
            contrast_obs = (
                "The highlighted region shows mild brightness variation without sharp mass-like margins."
            )
    else:
        contrast_obs = (
            "Tissue brightness and texture across the highlighted area appear uniform and consistent "
            "with surrounding brain tissue."
        )

    if asym_level == "Elevated":
        symmetry_obs = "Noticeable difference in appearance compared to the opposite hemisphere."
    elif asym_level == "Moderate":
        symmetry_obs = (
            "Mild structural difference between the left and right sides of the scan, which may "
            "reflect scan slice angle or subtle regional variation."
        )
    else:
        symmetry_obs = "Left and right sides of the scan appear well-balanced."

    if is_tumor and conf_tier == "High":
        next_step = (
            "Recommend priority review by a qualified radiologist, along with correlation to "
            "multi-planar and contrast-enhanced MRI sequences."
        )
    elif is_tumor and conf_tier == "Moderate":
        next_step = (
            "Recommend timely review by a qualified radiologist and inspection of adjacent MRI "
            "slices to confirm the flagged region."
        )
    elif is_tumor:
        next_step = (
            "Borderline result — manual review by a qualified radiologist is strongly advised, and "
            "repeat or higher-resolution imaging may be helpful."
        )
    elif conf_tier == "High":
        next_step = (
            "Routine clinical correlation recommended alongside patient history and physical findings."
        )
    else:
        next_step = (
            "Scan leans normal, though certainty is borderline — manual review of adjacent MRI "
            "slices is advised if clinical symptoms persist."
        )

    disclaimer = (
        "Medical Disclaimer: This tool is an academic decision-support prototype and is NOT a "
        "certified medical device. All findings must be verified by a qualified radiologist or physician."
    )

    technical_items = [
        (
            "Grad-CAM Attention Region",
            f"Peak in {quadrant} quadrant | {area_pct:.1f}% high-attention area (heatmap >= 0.6) — {focus_pattern}",
        ),
        (
            "Hotspot vs. Background Contrast",
            f"Hotspot mean {hs_mean:.1f} ± {hs_std:.1f} vs. Background {bg_mean:.1f} ± {bg_std:.1f} (Δ {delta:+.1f}, 0–255 grayscale)",
        ),
        (
            "Canny Edge Density",
            f"Hotspot {edge_pct:.2f}% vs. Background {bg_edge_pct:.2f}%",
        ),
        (
            "Hemispheric Asymmetry Score",
            f"{asym_score:.3f} normalized L–R difference ({asym_level})",
        ),
        (
            "Class Probabilities & Margin",
            ", ".join(f"{cls}: {pct:.2f}%" for cls, pct in signals["class_probs"])
            + f" (Margin: {margin_pct:.2f} pp; Confidence: {conf_tier})",
        ),
    ]

    plain_lines = [
        "NEUROSCAN AI — CLINICAL MRI SCREENING REPORT",
        "=" * 46,
        f"Scan File: {source_name}",
        "",
        "CLINICAL SUMMARY",
        "-" * 16,
        f"Screening Result: {status_badge} — {status_headline}",
        f"Confidence Level: {conf_tier}",
        "",
        "Where the System Looked:",
        f"  {where_looked}",
        "",
        "Visual Observations:",
        f"  - Tissue Appearance: {contrast_obs}",
        f"  - Brain Symmetry: {symmetry_obs}",
        "",
        "Suggested Next Step:",
        f"  {next_step}",
        "",
        disclaimer,
        "",
        "TECHNICAL APPENDIX (FOR TECHNICAL REVIEW)",
        "-" * 42,
    ]
    for label, value in technical_items:
        plain_lines.append(f"- {label}: {value}")
    plain_lines.append("")

    return {
        "status_badge": status_badge,
        "status_headline": status_headline,
        "confidence_tier": conf_tier,
        "where_looked": where_looked,
        "contrast_obs": contrast_obs,
        "symmetry_obs": symmetry_obs,
        "next_step": next_step,
        "disclaimer": disclaimer,
        "technical_items": technical_items,
        "plain_text_report": "\n".join(plain_lines),
    }


def render_sidebar(sample_files):
    """Render minimal clinical controls and team footer in the left sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="ns-sidebar-brand">
                <div class="ns-sidebar-title">NeuroScan AI</div>
                <div class="ns-sidebar-sub">Brain MRI Decision Support</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="ns-sidebar-label">Scan Input</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload MRI Scan (JPG / PNG)",
            type=["jpg", "jpeg", "png", "tif", "tiff"],
            help="Upload an axial, coronal, or sagittal brain MRI image.",
        )

        sample_map = {
            SAMPLE_DESCRIPTIONS.get(p.name, p.name): p
            for p in sample_files
        }
        sample_options = [SAMPLE_PLACEHOLDER] + list(sample_map.keys())
        selected_sample_label = st.selectbox(
            "Or Load Preloaded Sample Case",
            options=sample_options,
            index=0,
        )

        st.markdown('<div class="ns-sidebar-label">Overlay Control</div>', unsafe_allow_html=True)
        alpha = st.slider(
            "Heatmap Overlay Opacity",
            min_value=0.15,
            max_value=0.75,
            value=0.45,
            step=0.05,
        )

        team_rows = "".join(
            f'<div class="ns-team-item"><span>{html.escape(name)}</span>'
            f'<span class="ns-team-id">{html.escape(sid)}</span></div>'
            for name, sid, _ in TEAM_MEMBERS
        )
        st.markdown(
            f"""
            <div class="ns-team-footer">
                <div class="ns-sidebar-label" style="margin-top:0;">CSE431 Project Team</div>
                {team_rows}
            </div>
            """,
            unsafe_allow_html=True,
        )

    selected_sample_path = sample_map.get(selected_sample_label)
    return uploaded_file, selected_sample_path, alpha


def render_empty_state():
    """Render clean centered instruction card when no scan has been loaded."""
    st.markdown(
        """
        <div class="ns-empty-card">
            <div class="ns-empty-badge">Ready for Screening</div>
            <h2 class="ns-empty-title">No MRI Scan Loaded</h2>
            <p class="ns-empty-text">
                Upload a brain MRI image (JPG or PNG) or select a preloaded sample case from
                the left sidebar to run automated screening and visual region analysis.
            </p>
            <div class="ns-step-row">
                <span class="ns-step-chip">1. Upload or Select MRI</span>
                <span class="ns-step-chip">2. Inspect AI Focus Map</span>
                <span class="ns-step-chip">3. Review Clinical Summary</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_screening_tab(model, class_names, uploaded_file, selected_sample_path, alpha):
    """Render Tab 1: MRI Screening workflow and clinical report."""
    active_image = None
    source_name = None

    if uploaded_file is not None:
        active_image = Image.open(uploaded_file).convert("RGB")
        source_name = uploaded_file.name
    elif selected_sample_path is not None:
        active_image = Image.open(selected_sample_path).convert("RGB")
        source_name = selected_sample_path.name

    if active_image is None:
        render_empty_state()
        return

    resized_224 = np.asarray(
        active_image.resize((224, 224), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )

    with st.spinner("Analyzing MRI scan and generating clinical summary..."):
        probs, pred_idx, gradcam_overlay, heatmap_224 = compute_gradcam_and_predict(
            model, resized_224, alpha=alpha
        )

    signals = extract_mri_signals(resized_224, heatmap_224, probs, pred_idx, class_names)
    report = build_explanation_report(signals, source_name)

    # 1. Top Result Banner (Card)
    status_cls = "ns-status-alert" if signals["is_tumor"] else "ns-status-normal"
    conf_cls = "ns-conf-pill ns-conf-borderline" if report["confidence_tier"] == "Borderline" else "ns-conf-pill"
    safe_source = html.escape(source_name)

    with st.container(border=True):
        banner_left, banner_right = st.columns([3.2, 1.3], vertical_alignment="center")
        with banner_left:
            st.markdown(
                f"""
                <div class="ns-banner-wrap">
                    <span class="ns-status-pill {status_cls}">{html.escape(report['status_badge'])}</span>
                    <span class="{conf_cls}">Confidence: {html.escape(report['confidence_tier'])}</span>
                </div>
                <div class="ns-banner-title">{html.escape(report['status_headline'])}</div>
                <div class="ns-banner-meta">Active Scan: <span class="ns-mono">{safe_source}</span></div>
                """,
                unsafe_allow_html=True,
            )
        with banner_right:
            st.download_button(
                label="Download Clinical Report (.txt)",
                data=report["plain_text_report"],
                file_name="mri_analysis_report.txt",
                mime="text/plain",
                use_container_width=True,
            )

    # 2. Imaging Comparison (2 Equal Columns inside clean cards)
    img_col1, img_col2 = st.columns(2, gap="medium")
    with img_col1:
        with st.container(border=True):
            st.markdown(
                """
                <div class="ns-card-header">Original MRI Scan</div>
                <div class="ns-card-sub">Standardized 224 x 224 RGB input</div>
                """,
                unsafe_allow_html=True,
            )
            st.image(resized_224, use_container_width=True)

    with img_col2:
        with st.container(border=True):
            st.markdown(
                """
                <div class="ns-card-header">AI Focus Map (Highlighted Region)</div>
                <div class="ns-card-sub">Warmer regions indicate areas driving the screening result</div>
                """,
                unsafe_allow_html=True,
            )
            st.image(gradcam_overlay, use_container_width=True)

    # 3. Doctor-Friendly Clinical Summary (Clean Structured Card)
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="ns-card-header" style="font-size:1.05rem;">Clinical Summary</div>
            <div class="ns-summary-grid">
                <div class="ns-summary-block">
                    <div class="ns-summary-kicker">Where the System Looked</div>
                    <p class="ns-summary-body">{html.escape(report['where_looked'])}</p>
                </div>
                <div class="ns-summary-block">
                    <div class="ns-summary-kicker">Visual Observations</div>
                    <ul class="ns-summary-list">
                        <li><strong>Tissue Contrast:</strong> {html.escape(report['contrast_obs'])}</li>
                        <li><strong>Left–Right Symmetry:</strong> {html.escape(report['symmetry_obs'])}</li>
                    </ul>
                </div>
                <div class="ns-summary-block">
                    <div class="ns-summary-kicker">Suggested Next Step</div>
                    <p class="ns-summary-body">{html.escape(report['next_step'])}</p>
                </div>
            </div>
            <div class="ns-disclaimer-bar">{html.escape(report['disclaimer'])}</div>
            """,
            unsafe_allow_html=True,
        )

    # 4. Collapsible Technical Section
    with st.expander("Technical AI Details (For Technical Review)", expanded=False):
        for label, value in report["technical_items"]:
            st.markdown(f"- **{label}:** {value}")
        prob_df = pd.DataFrame({
            "Class": [cls for cls, _ in signals["class_probs"]],
            "Probability (%)": [round(pct, 2) for _, pct in signals["class_probs"]],
        }).set_index("Class")
        st.bar_chart(prob_df)


def render_system_info_tab():
    """Render Tab 2: Model architecture summary, 4-metric KPI row, and team table."""
    with st.container(border=True):
        st.markdown(
            """
            <div class="ns-card-header" style="font-size:1.05rem;">Model Architecture &amp; Training Overview</div>
            <p class="ns-summary-body" style="margin-top:0.4rem;">
                NeuroScan AI runs a fine-tuned <strong>MobileNetV2</strong> convolutional neural network
                trained on <strong>4,056 deduplicated brain MRI scans</strong> (544 exact MD5 duplicates
                removed prior to splitting) across a stratified 70% / 15% / 15% train, validation, and
                held-out test partition. Spatial explanations are computed directly from the final
                convolutional activation layer (<span class="ns-mono">out_relu</span>) via Grad-CAM.
                Across 8 benchmarked models from 6 model families, tuned SVM (RBF) reached 98.19%
                accuracy on tabular features, while fine-tuned MobileNetV2 achieved the highest ROC-AUC
                and provides direct spatial interpretability on raw MRI slices.
            </p>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="ns-kpi-grid">
            <div class="ns-kpi-card">
                <div class="ns-kpi-label">Test Accuracy</div>
                <div class="ns-kpi-value">97.70%</div>
                <div class="ns-kpi-sub">Held-out test partition</div>
            </div>
            <div class="ns-kpi-card">
                <div class="ns-kpi-label">Macro F1</div>
                <div class="ns-kpi-value">97.67%</div>
                <div class="ns-kpi-sub">Balanced across classes</div>
            </div>
            <div class="ns-kpi-card">
                <div class="ns-kpi-label">ROC-AUC</div>
                <div class="ns-kpi-value">99.76%</div>
                <div class="ns-kpi-sub">Highest among 8 models</div>
            </div>
            <div class="ns-kpi-card">
                <div class="ns-kpi-label">Test Set</div>
                <div class="ns-kpi-value">609 scans</div>
                <div class="ns-kpi-sub">15% stratified split</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(
            '<div class="ns-card-header" style="font-size:1.05rem; margin-bottom:0.5rem;">'
            "CSE431 Project Team (Fall 2026)</div>",
            unsafe_allow_html=True,
        )
        team_df = pd.DataFrame(
            TEAM_MEMBERS,
            columns=["Member Name", "Student ID", "Primary Responsibility"],
        )
        st.dataframe(team_df, use_container_width=True, hide_index=True)


def main():
    inject_clinical_css()

    if not MODEL_PATH.exists() or not ENCODER_PATH.exists():
        st.error("Model or label encoder artifact is missing from the app directory.")
        st.stop()

    model, label_encoder = load_inference_assets()
    class_names = list(label_encoder.classes_)
    sample_files = sorted(SAMPLE_DIR.glob("*.png")) if SAMPLE_DIR.exists() else []

    uploaded_file, selected_sample_path, alpha = render_sidebar(sample_files)

    st.markdown(
        """
        <div class="ns-masthead">
            <div>
                <div class="ns-masthead-kicker">Clinical Radiology Decision Support</div>
                <h1 class="ns-masthead-title">NeuroScan AI — Brain Tumor MRI Screening</h1>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_screening, tab_system = st.tabs(["MRI Screening", "Model & System Info"])
    with tab_screening:
        render_screening_tab(model, class_names, uploaded_file, selected_sample_path, alpha)
    with tab_system:
        render_system_info_tab()


if __name__ == "__main__":
    main()

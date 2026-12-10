import hashlib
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

st.set_page_config(
    page_title="Brain MRI Screening Tool",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_minimal_styles(dark_mode=False):
    """Apply readable typography, restrained spacing, and light/dark theme colors."""
    if dark_mode:
        p = {
            "bg_main": "#18181B",
            "bg_sidebar": "#1E1E22",
            "bg_surface": "#27272A",
            "bg_hover": "#323236",
            "border": "#3F3F46",
            "text_primary": "#FAFAFA",
            "text_body": "#D4D4D8",
            "text_muted": "#A1A1AA",
            "accent": "#3B6EA5",
            "accent_hover": "#2F5A8A",
            "tumor": "#F87171",
            "normal": "#34D399",
            "tab_active": "#93C5FD",
        }
    else:
        p = {
            "bg_main": "#FFFFFF",
            "bg_sidebar": "#F3F4F6",
            "bg_surface": "#FFFFFF",
            "bg_hover": "#F9FAFB",
            "border": "#D1D5DB",
            "text_primary": "#111827",
            "text_body": "#374151",
            "text_muted": "#4B5563",
            "accent": "#1E3A5F",
            "accent_hover": "#162C49",
            "tumor": "#B91C1C",
            "normal": "#15803D",
            "tab_active": "#1E3A5F",
        }

    st.markdown(
        f"""
        <style>
        #MainMenu, footer, [data-testid="stDecoration"] {{
            display: none !important;
        }}
        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] svg {{
            color: {p['text_primary']} !important;
            fill: {p['text_primary']} !important;
        }}
        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background-color: {p['bg_main']} !important;
            color: {p['text_primary']} !important;
            font-size: 17px;
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1120px;
        }}
        [data-testid="stSidebar"],
        [data-testid="stSidebar"] > div {{
            background-color: {p['bg_sidebar']} !important;
            border-right: 1px solid {p['border']};
            color: {p['text_body']} !important;
        }}
        h1, h1 * {{
            color: {p['text_primary']} !important;
            font-size: 2.15rem !important;
        }}
        h2, h2 * {{
            color: {p['text_primary']} !important;
            font-size: 1.55rem !important;
        }}
        h3, h3 * {{
            color: {p['text_primary']} !important;
            font-size: 1.3rem !important;
        }}
        [data-testid="stMarkdownContainer"],
        [data-testid="stMarkdownContainer"] p:not(.status-line),
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] span:not(.status-line) {{
            color: {p['text_body']} !important;
            font-size: 1.08rem !important;
            line-height: 1.65 !important;
        }}
        [data-testid="stMarkdownContainer"] strong,
        [data-testid="stMarkdownContainer"] b {{
            color: {p['text_primary']} !important;
        }}
        [data-testid="stMarkdownContainer"] code {{
            background-color: {p['bg_surface']} !important;
            color: {p['text_primary']} !important;
            border: 1px solid {p['border']} !important;
            padding: 0.1rem 0.35rem !important;
            border-radius: 4px !important;
        }}
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p,
        [data-testid="stCaptionContainer"] span {{
            color: {p['text_muted']} !important;
            font-size: 0.95rem !important;
            line-height: 1.5 !important;
        }}
        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] span,
        [data-testid="stCheckbox"] label p {{
            color: {p['text_primary']} !important;
            font-size: 1rem !important;
            font-weight: 500 !important;
        }}
        [data-testid="stTabs"] [role="tablist"] {{
            border-bottom: 1px solid {p['border']};
        }}
        [data-testid="stTabs"] [role="tab"] p {{
            color: {p['text_muted']} !important;
            font-size: 1.08rem !important;
            font-weight: 600 !important;
        }}
        [data-testid="stTabs"] [role="tab"][aria-selected="true"] p {{
            color: {p['tab_active']} !important;
        }}
        [data-testid="stTabs"] [role="tab"][aria-selected="true"] {{
            border-bottom-color: {p['tab_active']} !important;
        }}
        [data-testid="stBaseButton-secondary"] {{
            border-radius: 4px !important;
            border: 1px solid {p['border']} !important;
            background-color: {p['bg_surface']} !important;
            color: {p['text_primary']} !important;
        }}
        [data-testid="stBaseButton-secondary"] p,
        [data-testid="stBaseButton-secondary"] span {{
            color: {p['text_primary']} !important;
            font-size: 1rem !important;
        }}
        [data-testid="stBaseButton-secondary"]:hover {{
            background-color: {p['bg_hover']} !important;
        }}
        [data-testid="stFileUploader"],
        [data-testid="stFileUploader"] section,
        [data-testid="stFileUploaderFile"],
        [data-testid="stFileUploaderFile"] * {{
            color: {p['text_body']} !important;
        }}
        [data-testid="stFileUploaderDropzone"] {{
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            text-align: center !important;
            background-color: {p['bg_surface']} !important;
            border: 1px dashed {p['border']} !important;
            color: {p['text_body']} !important;
        }}
        [data-testid="stFileUploaderDropzoneInstructions"] {{
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
            text-align: center !important;
            margin-right: 0 !important;
            width: 100% !important;
        }}
        [data-testid="stFileUploaderDropzoneInstructions"] > div {{
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            text-align: center !important;
            width: 100% !important;
        }}
        [data-testid="stFileUploaderDropzoneInstructions"] span,
        [data-testid="stFileUploaderDropzoneInstructions"] small {{
            text-align: center !important;
            width: 100% !important;
            display: block !important;
            color: {p['text_body']} !important;
        }}
        [data-testid="stFileUploaderDropzoneInstructions"] span {{
            font-size: 0.95rem !important;
        }}
        [data-testid="stFileUploaderDropzoneInstructions"] small {{
            font-size: 0.85rem !important;
            color: {p['text_muted']} !important;
        }}
        [data-testid="stFileUploaderDropzone"] button {{
            margin: 0.5rem auto 0 auto !important;
            display: block !important;
            background-color: {p['bg_main']} !important;
            color: {p['text_primary']} !important;
            border: 1px solid {p['border']} !important;
            font-size: 0.95rem !important;
        }}
        [data-testid="stFileUploaderDropzone"] button * {{
            color: {p['text_primary']} !important;
        }}
        [data-testid="stExpander"] {{
            background-color: {p['bg_surface']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 4px !important;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary * {{
            color: {p['text_primary']} !important;
            font-size: 1.05rem !important;
            font-weight: 500 !important;
        }}
        [data-testid="stExpanderDetails"] p,
        [data-testid="stExpanderDetails"] li {{
            color: {p['text_body']} !important;
        }}
        [data-testid="stFileUploader"] svg,
        [data-testid="stExpander"] svg,
        [data-testid="stSidebar"] svg {{
            color: {p['text_body']} !important;
            fill: {p['text_body']} !important;
        }}
        [data-testid="stSliderTickBarMin"],
        [data-testid="stSliderTickBarMax"],
        [data-testid="stSliderThumbValue"],
        [data-testid="stTickBarMin"],
        [data-testid="stTickBarMax"],
        [data-testid="stThumbValue"] {{
            color: {p['text_body']} !important;
            font-size: 0.92rem !important;
        }}
        .prob-bar-row {{
            margin-top: 0.65rem;
        }}
        .prob-bar-header {{
            display: flex;
            justify-content: space-between;
            font-size: 1rem;
            color: {p['text_body']};
            margin-bottom: 0.25rem;
        }}
        .prob-bar-track {{
            width: 100%;
            height: 10px;
            background-color: {p['bg_main']};
            border: 1px solid {p['border']};
            border-radius: 4px;
            overflow: hidden;
        }}
        .prob-bar-fill {{
            height: 100%;
            background-color: {p['accent']};
        }}
        [data-testid="stTable"],
        [data-testid="stTable"] table,
        [data-testid="stTable"] td,
        [data-testid="stTable"] td *,
        .stMarkdown table,
        .stMarkdown td {{
            background-color: {p['bg_surface']} !important;
            color: {p['text_body']} !important;
            border-color: {p['border']} !important;
            font-size: 1rem !important;
        }}
        [data-testid="stTable"] th,
        [data-testid="stTable"] th *,
        .stMarkdown th {{
            background-color: {p['bg_surface']} !important;
            color: {p['text_primary']} !important;
            border-color: {p['border']} !important;
            font-weight: 600 !important;
            font-size: 1rem !important;
        }}
        [data-testid="stAlert"],
        [data-testid="stAlertContainer"],
        div[role="alert"] {{
            background-color: {p['bg_surface']} !important;
            border: 1px solid {p['border']} !important;
            color: {p['text_body']} !important;
        }}
        [data-testid="stAlert"] *,
        [data-testid="stAlertContainer"] *,
        div[role="alert"] * {{
            color: {p['text_body']} !important;
            font-size: 1.05rem !important;
        }}
        [data-testid="stSpinner"] *,
        [data-testid="stImageCaption"],
        [data-testid="stImageCaption"] * {{
            color: {p['text_muted']} !important;
            font-size: 0.98rem !important;
        }}
        hr {{
            border-color: {p['border']} !important;
        }}
        .stDownloadButton button,
        [data-testid="stBaseButton-primary"] {{
            background-color: {p['accent']} !important;
            color: #FFFFFF !important;
            border: 1px solid {p['accent']} !important;
            border-radius: 4px !important;
            font-weight: 500 !important;
            white-space: nowrap !important;
        }}
        .stDownloadButton button *,
        [data-testid="stBaseButton-primary"] * {{
            color: #FFFFFF !important;
            font-size: 1rem !important;
        }}
        .stDownloadButton button:hover,
        [data-testid="stBaseButton-primary"]:hover {{
            background-color: {p['accent_hover']} !important;
            border-color: {p['accent_hover']} !important;
            color: #FFFFFF !important;
        }}
        p.status-line {{
            font-size: 1.4rem !important;
            font-weight: 600;
            margin: 0;
            line-height: 1.4;
        }}
        p.status-line.status-tumor {{
            color: {p['tumor']} !important;
        }}
        p.status-line.status-normal {{
            color: {p['normal']} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_inference_assets():
    """Load the MobileNetV2 model, compiled Grad-CAM runner, and label encoder once."""
    model = tf.keras.models.load_model(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    last_conv_name = find_last_conv_layer_name(model)
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_name).output, model.output],
    )

    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=(1, 224, 224, 3), dtype=tf.float32),
        ]
    )
    def gradcam_step(img_tensor):
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model([img_tensor], training=False)
            pred_idx = tf.argmax(predictions[0])
            # Differentiate centered log-probabilities (pre-softmax logit proxy) to avoid softmax saturation
            log_probs = tf.math.log(tf.clip_by_value(predictions[0], 1e-12, 1.0))
            class_channel = tf.gather(log_probs, pred_idx) - tf.reduce_mean(log_probs)

        grads = tape.gradient(class_channel, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.squeeze(conv_outputs[0] @ pooled_grads[..., tf.newaxis])
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        return predictions[0], pred_idx, heatmap

    return gradcam_step, encoder


def find_last_conv_layer_name(model):
    """Return the final 4D convolutional activation layer for Grad-CAM."""
    try:
        return model.get_layer("out_relu").name
    except Exception:
        for layer in reversed(model.layers):
            if hasattr(layer, "output") and len(layer.output.shape) == 4:
                return layer.name
    raise ValueError("No 4D convolutional feature layer found in model.")


@st.cache_data(show_spinner=False, max_entries=24)
def analyze_mri_cached(image_hash, _img_rgb_224, _gradcam_step, class_names):
    """Run MobileNetV2, Grad-CAM, and signal extraction once per unique image hash."""
    img_batch = tf.convert_to_tensor(_img_rgb_224.astype(np.float32)[None, ...])
    preds_t, pred_idx_t, heatmap_t = _gradcam_step(img_batch)
    probs = preds_t.numpy()
    pred_idx = int(pred_idx_t.numpy())
    heatmap_np = heatmap_t.numpy()

    hm_uint8 = np.uint8(255 * heatmap_np)
    hm_resized = np.asarray(
        Image.fromarray(hm_uint8).resize((224, 224), Image.Resampling.BILINEAR)
    ) / 255.0

    jet_cmap = matplotlib.colormaps["jet"]
    jet_rgb = np.uint8(jet_cmap(hm_resized)[:, :, :3] * 255)
    signals = extract_mri_signals(_img_rgb_224, hm_resized, probs, pred_idx, class_names)
    return jet_rgb, signals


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
    while True:
        ep = np.pad(edges, 1, mode="constant")
        neighbor_hit = (
            ep[:-2, :-2]
            | ep[:-2, 1:-1]
            | ep[:-2, 2:]
            | ep[1:-1, :-2]
            | ep[1:-1, 2:]
            | ep[2:, :-2]
            | ep[2:, 1:-1]
            | ep[2:, 2:]
        )
        promoted = weak & neighbor_hit & (~edges)
        if not np.any(promoted):
            break
        edges |= promoted
    return edges


def _detect_brain_bbox(gray_u8):
    """Find the foreground brain bounding box (r0, r1, c0, c1), ignoring frames/labels."""
    h, w = gray_u8.shape
    margin = 4
    inner = gray_u8[margin : h - margin, margin : w - margin]
    fg = inner > 25
    rows = np.flatnonzero(np.mean(fg, axis=1) >= 0.12)
    cols = np.flatnonzero(np.mean(fg, axis=0) >= 0.12)
    if len(rows) < 20 or len(cols) < 20:
        return 0, h - 1, 0, w - 1
    return int(rows[0] + margin), int(rows[-1] + margin), int(cols[0] + margin), int(cols[-1] + margin)


def classify_quadrant(heatmap_224, gray_u8=None):
    """Map attention-weighted hotspot centroid inside the brain box to an anatomical quadrant."""
    h, w = heatmap_224.shape
    weights = np.where(heatmap_224 >= 0.6, heatmap_224, 0.0)
    if float(np.sum(weights)) <= 1e-8:
        weights = np.where(heatmap_224 >= 0.4, heatmap_224, 0.0)

    total_w = float(np.sum(weights))
    if total_w > 1e-8:
        rr, cc = np.indices((h, w))
        cy = float(np.sum(rr * weights) / total_w)
        cx = float(np.sum(cc * weights) / total_w)
    else:
        peak_row, peak_col = np.unravel_index(np.argmax(heatmap_224), heatmap_224.shape)
        cy, cx = float(peak_row), float(peak_col)

    r0, r1, c0, c1 = _detect_brain_bbox(gray_u8) if gray_u8 is not None else (0, h - 1, 0, w - 1)
    y_norm = float(np.clip((cy - r0) / max(r1 - r0, 1), 0.0, 1.0))
    x_norm = float(np.clip((cx - c0) / max(c1 - c0, 1), 0.0, 1.0))

    if 0.42 <= x_norm <= 0.58 and 0.42 <= y_norm <= 0.58:
        return "central"
    vertical = "upper" if y_norm < 0.5 else "lower"
    horizontal = "left" if x_norm < 0.5 else "right"
    return f"{vertical}-{horizontal}"


def extract_mri_signals(img_rgb_224, heatmap_224, probs, pred_idx, class_names):
    """Extract quantitative Grad-CAM, contrast, edge, asymmetry, and confidence signals."""
    gray_u8 = np.asarray(Image.fromarray(img_rgb_224).convert("L"), dtype=np.uint8)
    gray_norm = gray_u8.astype(np.float32) / 255.0

    # 1. Grad-CAM Region Analysis
    quadrant = classify_quadrant(heatmap_224, gray_u8=gray_u8)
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
    """Build plain-English clinical summary, technical details, and .txt report."""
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
        "central part of the scan"
        if quadrant == "central"
        else f"{quadrant} part of the scan"
    )

    if is_tumor:
        result_line = f"Result: Possible Tumor Detected ({conf_tier} Confidence)"
    else:
        result_line = f"Result: No Tumor Detected ({conf_tier} Confidence)"

    # 1. Focus Area
    if is_tumor:
        if area_pct < 15.0:
            focus_area = (
                f"The model concentrated on a small, well-defined region in the {quadrant_phrase}."
            )
        elif area_pct <= 35.0:
            focus_area = (
                f"The model concentrated on a moderate region in the {quadrant_phrase}."
            )
        else:
            focus_area = (
                f"Attention covered a wider region around the {quadrant_phrase} and nearby tissue."
            )
    else:
        if area_pct >= 25.0:
            focus_area = (
                "No isolated focal region stood out; attention remained spread across normal brain tissue."
            )
        else:
            focus_area = (
                f"No suspicious focal mass stood out; mild attention near the {quadrant_phrase} "
                "matched normal anatomical structure."
            )

    # 2. Visual Notes
    if abs(delta) >= 20.0:
        tone = "brighter" if delta > 0 else "darker"
        border_text = " with visible tissue borders" if edge_pct >= 4.0 else ""
        contrast_note = (
            f"The highlighted area looks noticeably {tone} than surrounding tissue{border_text}."
        )
    elif edge_pct >= 4.0 and is_tumor:
        contrast_note = (
            "The highlighted area shows distinct internal tissue boundaries compared with surrounding tissue."
        )
    elif abs(delta) >= 8.0:
        if is_tumor:
            contrast_note = "The highlighted area shows moderate brightness difference from surrounding tissue."
        else:
            contrast_note = "The highlighted area shows mild brightness variation without sharp mass-like borders."
    else:
        contrast_note = "Tissue brightness and texture look uniform across the highlighted region."

    if asym_level == "Elevated":
        symmetry_note = "The left and right hemispheres show a noticeable difference in appearance."
    elif asym_level == "Moderate":
        symmetry_note = (
            "There is a mild difference between the left and right sides, which can come from slice "
            "angle or subtle regional variation."
        )
    else:
        symmetry_note = "The left and right sides of the scan appear well-balanced."

    visual_notes = f"{contrast_note} {symmetry_note}"

    # 3. Recommended Next Step
    if is_tumor and conf_tier == "High":
        next_step = (
            "Schedule priority review with a qualified radiologist and compare against full "
            "multi-planar and contrast-enhanced MRI sequences."
        )
    elif is_tumor and conf_tier == "Moderate":
        next_step = (
            "Have a qualified radiologist review this scan along with adjacent MRI slices to "
            "verify the flagged region."
        )
    elif is_tumor:
        next_step = (
            "Because the result is borderline, manual radiologist review is strongly advised; "
            "repeat or higher-resolution imaging may also help."
        )
    elif conf_tier == "High":
        next_step = (
            "No mass-like abnormality was flagged. Correlate with patient symptoms and routine clinical judgment."
        )
    else:
        next_step = (
            "The scan leans normal, though confidence is borderline. Review adjacent slices if "
            "clinical symptoms persist."
        )

    disclaimer = (
        "Disclaimer: Academic prototype for decision-support research only; not a certified "
        "medical device and not a substitute for radiologist diagnosis."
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
        "BRAIN MRI SCREENING TOOL — ANALYSIS REPORT",
        "=" * 43,
        f"Scan File: {source_name}",
        result_line,
        "",
        "CLINICAL SUMMARY",
        "-" * 16,
        f"Focus Area: {focus_area}",
        f"Visual Notes: {visual_notes}",
        f"Recommended Next Step: {next_step}",
        "",
        disclaimer,
        "",
        "TECHNICAL DETAILS",
        "-" * 17,
    ]
    for label, value in technical_items:
        plain_lines.append(f"- {label}: {value}")
    plain_lines.append("")

    return {
        "result_line": result_line,
        "confidence_tier": conf_tier,
        "focus_area": focus_area,
        "visual_notes": visual_notes,
        "next_step": next_step,
        "disclaimer": disclaimer,
        "technical_items": technical_items,
        "plain_text_report": "\n".join(plain_lines),
    }


def _select_sample(sample_name):
    """Switch active input to the clicked preloaded sample scan."""
    st.session_state["selected_sample_name"] = sample_name
    st.session_state["input_mode"] = "sample"


def _on_upload_change():
    """Switch active input to the uploaded file when the uploader changes."""
    st.session_state["input_mode"] = "upload"


def _toggle_dark_mode():
    """Toggle between light and dark themes."""
    st.session_state["dark_mode"] = not st.session_state.get("dark_mode", False)


def render_sidebar(sample_files):
    """Render strictly functional input controls in a single rerun pass."""
    if "selected_sample_name" not in st.session_state:
        st.session_state["selected_sample_name"] = None
    if "input_mode" not in st.session_state:
        st.session_state["input_mode"] = "sample"

    with st.sidebar:
        st.markdown("### Brain MRI Screening Tool")

        uploaded_file = st.file_uploader(
            "Upload MRI Scan",
            type=["jpg", "jpeg", "png", "tif", "tiff"],
            on_change=_on_upload_change,
        )

        sample_active = (
            st.session_state["input_mode"] == "sample" or uploaded_file is None
        )

        st.caption("Or load a sample scan")
        for p in sample_files:
            label = SAMPLE_DESCRIPTIONS.get(p.name, p.name)
            is_active = (
                sample_active
                and st.session_state["selected_sample_name"] == p.name
            )
            st.button(
                label,
                key=f"sample_btn_{p.name}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
                on_click=_select_sample,
                args=(p.name,),
            )

        alpha = st.slider(
            "Highlight opacity",
            min_value=0.15,
            max_value=0.75,
            value=0.45,
            step=0.05,
        )

    sample_map = {p.name: p for p in sample_files}
    selected_sample_path = sample_map.get(st.session_state["selected_sample_name"])
    use_upload = uploaded_file is not None and (
        st.session_state["input_mode"] == "upload" or selected_sample_path is None
    )
    return (uploaded_file if use_upload else None), selected_sample_path, alpha


def render_screening_tab(gradcam_step, class_names, uploaded_file, selected_sample_path, alpha):
    """Render Screening tab with cached per-image analysis and instant alpha blending."""
    active_image = None
    source_name = None

    if uploaded_file is not None:
        active_image = Image.open(uploaded_file).convert("RGB")
        source_name = uploaded_file.name
    elif selected_sample_path is not None:
        active_image = Image.open(selected_sample_path).convert("RGB")
        source_name = selected_sample_path.name

    if active_image is None:
        st.info("Upload an MRI scan or load a sample scan from the sidebar to run screening.")
        return

    resized_224 = np.asarray(
        active_image.resize((224, 224), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    image_hash = hashlib.sha256(resized_224.tobytes()).hexdigest()

    with st.spinner("Running screening and generating summary..."):
        jet_rgb, signals = analyze_mri_cached(
            image_hash, resized_224, gradcam_step, class_names
        )

    gradcam_overlay = np.uint8(
        np.clip(resized_224 * (1.0 - alpha) + jet_rgb * alpha, 0, 255)
    )
    report = build_explanation_report(signals, source_name)

    # 1. Top row: plain status line + download button
    status_class = "status-tumor" if signals["is_tumor"] else "status-normal"
    top_left, top_right = st.columns([2.6, 1.2], vertical_alignment="center")
    with top_left:
        st.markdown(
            f'<p class="status-line {status_class}">{html.escape(report["result_line"])}</p>',
            unsafe_allow_html=True,
        )
        st.caption(f"Scan file: {source_name}")
    with top_right:
        st.download_button(
            label="Download Report (.txt)",
            data=report["plain_text_report"],
            file_name="mri_analysis_report.txt",
            mime="text/plain",
            type="primary",
            use_container_width=True,
        )

    st.divider()

    # 2. Side-by-side images
    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.image(resized_224, caption="Original Scan", use_container_width=True)
    with img_col2:
        st.image(gradcam_overlay, caption="Highlighted Region", use_container_width=True)

    st.divider()

    # 3. Plain-English clinical summary
    st.markdown(
        f"- **Focus Area:** {report['focus_area']}\n"
        f"- **Visual Notes:** {report['visual_notes']}\n"
        f"- **Recommended Next Step:** {report['next_step']}"
    )
    st.caption(report["disclaimer"])

    # 4. Collapsed technical details
    with st.expander("Technical Details", expanded=False):
        for label, value in report["technical_items"]:
            st.markdown(f"- **{label}:** {value}")
        bars_html = "".join(
            f'<div class="prob-bar-row">'
            f'<div class="prob-bar-header"><span>{html.escape(cls)}</span><span>{pct:.2f}%</span></div>'
            f'<div class="prob-bar-track"><div class="prob-bar-fill" style="width:{min(max(pct, 0.0), 100.0):.2f}%;"></div></div>'
            f"</div>"
            for cls, pct in signals["class_probs"]
        )
        st.markdown(bars_html, unsafe_allow_html=True)


def render_about_tab():
    """Render About the Model tab with dataset/model notes, test metrics, and team table."""
    st.write(
        "This tool uses a fine-tuned MobileNetV2 convolutional neural network trained on 4,056 "
        "deduplicated brain MRI scans (after removing 544 exact duplicates) split 70% / 15% / 15% "
        "into training, validation, and test sets. Spatial highlights are generated from the "
        "model's final convolutional layer (`out_relu`) using Grad-CAM. Across 8 tested models from "
        "6 model families, MobileNetV2 achieved the highest ROC-AUC and supports direct region "
        "attribution on MRI images."
    )

    st.markdown(
        """
| Metric | Held-Out Test Score |
| :--- | :--- |
| Test Accuracy | 97.70% |
| Macro F1 | 97.67% |
| ROC-AUC | 99.76% |
| Test Set Size | 609 scans |
        """
    )

    st.subheader("Project Team")
    team_df = pd.DataFrame(
        TEAM_MEMBERS,
        columns=["Member", "Student ID", "Role"],
    )
    st.table(team_df)


def main():
    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = False

    apply_minimal_styles(dark_mode=st.session_state["dark_mode"])

    if not MODEL_PATH.exists() or not ENCODER_PATH.exists():
        st.error("Model or label encoder file is missing from the app directory.")
        st.stop()

    gradcam_step, label_encoder = load_inference_assets()
    class_names = list(label_encoder.classes_)
    sample_files = sorted(SAMPLE_DIR.glob("*.png")) if SAMPLE_DIR.exists() else []

    uploaded_file, selected_sample_path, alpha = render_sidebar(sample_files)

    header_left, header_right = st.columns([4, 1], vertical_alignment="center")
    with header_left:
        st.title("Brain MRI Screening Tool")
    with header_right:
        st.button(
            "Light mode" if st.session_state["dark_mode"] else "Dark mode",
            key="dark_mode_btn",
            type="secondary",
            use_container_width=True,
            on_click=_toggle_dark_mode,
        )

    tab_screening, tab_about = st.tabs(["Screening", "About the Model"])
    with tab_screening:
        render_screening_tab(gradcam_step, class_names, uploaded_file, selected_sample_path, alpha)
    with tab_about:
        render_about_tab()


if __name__ == "__main__":
    main()

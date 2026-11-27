import html
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "smokefree_model.keras"
IMG_SIZE = (224, 224)
OOD_REFERENCE_PATH = ROOT / "models" / "ood_reference.npz"
MIN_CONFIDENCE = 0.60
MIN_SIMILARITY = 0.60

st.set_page_config(page_title="SmokeFree", page_icon="🚭", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg-page: #F4F7FB;
  --bg-card: #FFFFFF;
  --navy: #1E356B;
  --navy-deep: #132247;
  --accent: #E56A00;
  --accent-hover: #CC5E00;
  --ink: #132247;
  --ink-muted: #4A5B82;
  --line: rgba(30, 53, 107, 0.14);
  --r-outer: 20px;
  --r-pad: 10px;
  --r-inner: 10px;
  --ease: cubic-bezier(0.22, 1, 0.36, 1);
}

html, body, [class*="css"] {
  font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
  font-style: normal;
  color: var(--ink);
}

.stApp, [data-testid="stAppViewContainer"] {
  background: var(--bg-page);
  color: var(--ink);
}

header[data-testid="stHeader"],
footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"] {
  display: none !important;
}

.block-container,
[data-testid="stAppViewBlockContainer"],
[data-testid="stMainBlockContainer"] {
  max-width: 1120px !important;
  padding-top: 7.25rem !important;
  padding-bottom: 4rem !important;
}

@keyframes revealCard {
  from { opacity: 0; transform: translateY(10px); }
  to   { opacity: 1; transform: translateY(0); }
}

@keyframes loadingSlide {
  0%   { transform: translateX(-100%); }
  100% { transform: translateX(320%); }
}

@keyframes splitSlideIn {
  from { transform: scaleX(0.92); opacity: 0.75; }
  to   { transform: scaleX(1); opacity: 1; }
}

/* Solid Deep Navy Topbar + Orange Bottom Accent */
.topbar {
  position: fixed; top: 0; left: 0; right: 0; height: 68px; z-index: 30;
  display: flex; align-items: center; justify-content: space-between;
  padding: 0 clamp(1.25rem, 4vw, 3rem);
  background: var(--navy);
  border-bottom: 3px solid var(--accent);
}
.brand-wordmark {
  font-size: 1.1rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: #FFFFFF;
}
.nav-trigger {
  display: inline-flex; align-items: center; gap: 0.65rem;
  padding: 0.48rem 0.8rem;
  border-radius: 8px;
  cursor: pointer;
  color: #FFFFFF;
  font-size: 0.74rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  user-select: none;
  transition: background-color 0.18s ease;
}
.nav-trigger:hover {
  background: rgba(255, 255, 255, 0.12);
}
.nav-trigger svg {
  display: block;
}

.drawer-toggle { position: absolute; opacity: 0; width: 0; height: 0; }
.drawer-toggle:focus-visible ~ .topbar .nav-trigger {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
.drawer-backdrop {
  position: fixed; inset: 0; z-index: 40;
  background: rgba(19, 34, 71, 0.42);
  opacity: 0; pointer-events: none;
  transition: opacity 0.28s var(--ease);
}
.drawer {
  position: fixed; top: 0; right: 0; z-index: 50; box-sizing: border-box;
  width: min(440px, 92vw); height: 100vh; overflow-y: auto;
  padding: 2.25rem 2rem;
  background: var(--bg-card);
  border-left: 3px solid var(--navy);
  transform: translateX(100%);
  transition: transform 0.32s var(--ease);
}
.drawer-toggle:checked ~ .drawer { transform: translateX(0); }
.drawer-toggle:checked ~ .drawer-backdrop { opacity: 1; pointer-events: auto; }
.drawer-close {
  position: absolute; top: 1.35rem; right: 1.5rem;
  width: 36px; height: 36px; border-radius: 8px;
  display: grid; place-items: center;
  cursor: pointer; color: var(--navy);
  transition: background-color 0.18s ease;
}
.drawer-close:hover {
  background: var(--bg-page);
}
.drawer-title {
  font-size: 1.5rem; font-weight: 700; letter-spacing: -0.025em;
  color: var(--navy); margin-bottom: 1.5rem;
}
.drawer-section {
  margin-top: 1.5rem;
}
.drawer-heading {
  font-size: 0.74rem; font-weight: 700; letter-spacing: 0.12em;
  text-transform: uppercase; color: var(--navy);
  margin-bottom: 0.45rem;
}
.drawer-body {
  font-size: 0.94rem; line-height: 1.65; color: var(--ink-muted);
  text-wrap: pretty;
}
.drawer-body code {
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 0.84em;
  background: var(--bg-page);
  color: var(--navy-deep);
  padding: 0.12rem 0.36rem;
  border-radius: 4px;
}
.drawer pre {
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  white-space: pre-wrap;
  font-size: 0.76rem; line-height: 1.6;
  font-variant-numeric: tabular-nums;
  color: var(--navy-deep);
  background: var(--bg-page);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 1rem;
  margin: 0.35rem 0 0;
}

/* Specific Hero Headline */
.hero {
  font-size: clamp(2rem, 3.6vw, 2.75rem);
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.12;
  color: var(--navy);
  max-width: 24ch;
  text-wrap: balance;
  margin: 0 0 1.5rem 0;
}

/* Uploader & Orange/White CTA Buttons (Inner radius = outer 20px - padding 14px = 6px) */
[data-testid="stFileUploader"] label {
  font-size: 0.88rem !important;
  font-weight: 700 !important;
  color: var(--navy) !important;
  margin-bottom: 0.45rem !important;
}
[data-testid="stFileUploader"] section {
  background: var(--bg-card) !important;
  border: 1.5px solid var(--line) !important;
  border-radius: var(--r-outer) !important;
  padding: 14px !important;
  transition: border-color 0.2s ease;
}
[data-testid="stFileUploader"] section:hover {
  border-color: var(--navy) !important;
}
[data-testid="stFileUploader"] small {
  color: var(--ink-muted) !important;
}
[data-testid="stFileUploader"] section button,
[data-testid="stFileUploaderDropzone"] button {
  background: var(--accent) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: 6px !important;
  font-weight: 700 !important;
  font-size: 0.85rem !important;
  padding: 0.55rem 1.15rem !important;
  transition: background-color 0.18s ease, transform 0.18s ease !important;
}
[data-testid="stFileUploader"] section button:hover,
[data-testid="stFileUploaderDropzone"] button:hover {
  background: var(--accent-hover) !important;
  color: #FFFFFF !important;
  transform: translateY(-1px);
}

/* Uploaded file row delete (X) button — crisp white icon on orange */
[data-testid="stFileUploaderDeleteBtn"] button,
[data-testid="stFileUploader"] [data-testid="stBaseButton-minimal"],
[data-testid="stFileUploader"] ul button {
  background: var(--accent) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: 8px !important;
  width: 34px !important;
  height: 34px !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  transition: background-color 0.18s ease, transform 0.18s ease !important;
}
[data-testid="stFileUploaderDeleteBtn"] button:hover,
[data-testid="stFileUploader"] [data-testid="stBaseButton-minimal"]:hover,
[data-testid="stFileUploader"] ul button:hover {
  background: var(--accent-hover) !important;
  transform: translateY(-1px);
}
[data-testid="stFileUploaderDeleteBtn"] button svg,
[data-testid="stFileUploader"] [data-testid="stBaseButton-minimal"] svg,
[data-testid="stFileUploader"] ul button svg {
  color: #FFFFFF !important;
  fill: #FFFFFF !important;
  stroke: #FFFFFF !important;
}

/* Primary Action Button */
[data-testid="stButton"] button {
  background: var(--accent) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: 10px !important;
  padding: 0.75rem 1.5rem !important;
  font-size: 0.92rem !important;
  font-weight: 700 !important;
  letter-spacing: 0.01em;
  margin-top: 1.35rem;
  transition: background-color 0.18s ease, transform 0.18s ease !important;
}
[data-testid="stButton"] button:hover {
  background: var(--accent-hover) !important;
  color: #FFFFFF !important;
  transform: translateY(-1px);
}
[data-testid="stButton"] button p {
  color: #FFFFFF !important;
  font-weight: 700 !important;
}

/* Side-by-Side Primary Image Frames (Inner radius = outer 20px - padding 10px = 10px) */
.img-label {
  font-size: 0.74rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--ink-muted);
  margin-top: 0.5rem;
  margin-bottom: 0.55rem;
}
[data-testid="stImage"] {
  background: var(--bg-card);
  border: 1px solid var(--line);
  border-radius: var(--r-outer);
  padding: var(--r-pad);
}
[data-testid="stImage"] img {
  border-radius: var(--r-inner);
  display: block;
}

/* Loading State */
.loading-card {
  margin-top: 1.5rem;
  padding: 1.5rem;
  border: 1px solid var(--line);
  border-radius: var(--r-outer);
  background: var(--bg-card);
}
.loading-title {
  font-size: 0.92rem;
  font-weight: 700;
  color: var(--navy);
  margin-bottom: 0.85rem;
}
.loading-track {
  height: 4px;
  border-radius: 4px;
  background: var(--bg-page);
  overflow: hidden;
  position: relative;
}
.loading-bar {
  width: 35%;
  height: 100%;
  background: var(--accent);
  border-radius: 4px;
  animation: loadingSlide 1.15s ease-in-out infinite;
}

/* Horizontal Architectural Split-Ratio Card */
.hsplit-card {
  display: flex;
  flex-direction: row;
  width: 100%;
  margin-top: 1.5rem;
  border-radius: var(--r-outer);
  border: 1.5px solid var(--navy);
  overflow: hidden;
  background: var(--bg-card);
  animation: revealCard 0.4s var(--ease) both;
}

.hsplit-primary {
  position: relative;
  background: var(--navy);
  color: #FFFFFF;
  padding: 1.75rem 2rem 2.35rem 2rem;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  transform-origin: left center;
  animation: splitSlideIn 0.45s var(--ease) both;
  transition: flex-grow 0.55s var(--ease);
}
.hsplit-primary.is-smoking {
  border-right: 5px solid var(--accent);
}
.hsplit-primary.is-clear {
  border-right: 1px solid var(--line);
}

.hsplit-secondary {
  position: relative;
  background: var(--bg-card);
  color: var(--navy);
  padding: 1.75rem 2rem 2.35rem 2rem;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  transition: flex-grow 0.55s var(--ease);
}

.hsplit-top-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  margin-bottom: 1.15rem;
}
.hsplit-meta {
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.14em;
  text-transform: uppercase;
}
.hsplit-primary .hsplit-meta { color: rgba(255, 255, 255, 0.72); }
.hsplit-secondary .hsplit-meta { color: var(--ink-muted); }

/* Optical cap-height alignment beside oversized tabular numeral */
.hsplit-metric {
  display: flex;
  align-items: flex-start;
  gap: 0.95rem;
}
.hsplit-primary .hsplit-num {
  font-size: clamp(3rem, 4.4vw, 4rem);
  font-weight: 500;
  line-height: 0.92;
  letter-spacing: -0.04em;
  font-variant-numeric: tabular-nums;
  color: #FFFFFF;
}
.hsplit-secondary .hsplit-num {
  font-size: clamp(2.4rem, 3.4vw, 3.1rem);
  font-weight: 400;
  line-height: 0.92;
  letter-spacing: -0.04em;
  font-variant-numeric: tabular-nums;
  color: var(--navy);
}
.hsplit-label {
  padding-top: 0.25rem;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.11em;
  line-height: 1.38;
  text-transform: uppercase;
  max-width: 15ch;
}
.hsplit-primary.is-smoking .hsplit-label {
  color: #FFB36B;
}
.hsplit-primary.is-clear .hsplit-label {
  color: rgba(255, 255, 255, 0.88);
}
.hsplit-secondary .hsplit-label {
  color: var(--navy);
}

.hsplit-verdict {
  margin-top: 1.1rem;
  font-size: 0.95rem;
  line-height: 1.5;
  color: rgba(255, 255, 255, 0.9);
  max-width: 40ch;
  text-wrap: pretty;
}
.hsplit-subnote {
  margin-top: 1.1rem;
  font-size: 0.86rem;
  line-height: 1.5;
  color: var(--ink-muted);
  text-wrap: pretty;
}
.hsplit-card.is-standby .hsplit-primary,
.hsplit-card.is-standby .hsplit-secondary {
  justify-content: center;
  min-height: 148px;
}

/* Signature Horizontal Ruler Ticks */
.hticks {
  position: absolute;
  left: 2rem;
  right: 2rem;
  bottom: 12px;
  display: flex;
  flex-direction: row;
  align-items: flex-end;
  justify-content: space-between;
  pointer-events: none;
}
.htick {
  width: 1px;
  height: 7px;
}
.htick.major {
  width: 2px;
  height: 13px;
}
.hsplit-primary .htick { background: rgba(255, 255, 255, 0.32); }
.hsplit-primary .htick.major { background: var(--accent); }
.hsplit-secondary .htick { background: rgba(30, 53, 107, 0.28); }
.hsplit-secondary .htick.major { background: var(--navy); }

/* Standby Horizontal Preview */
.standby-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 1.5rem;
  margin-top: 1rem;
}
.standby-box {
  background: var(--bg-card);
  border: 1px dashed var(--line);
  border-radius: var(--r-outer);
  padding: var(--r-pad);
  min-height: 220px;
  display: flex;
  align-items: center;
  justify-content: center;
}
.standby-inner {
  border-radius: var(--r-inner);
  padding: 1.5rem;
  text-align: center;
  font-size: 0.9rem;
  color: var(--ink-muted);
  max-width: 30ch;
  text-wrap: pretty;
}

@media (max-width: 768px) {
  .topbar { height: 60px; }
  .block-container,
  [data-testid="stAppViewBlockContainer"],
  [data-testid="stMainBlockContainer"] {
    padding-top: 6rem !important;
  }
  .hsplit-card { flex-direction: column; }
  .hsplit-primary.is-smoking {
    border-right: none;
    border-bottom: 5px solid var(--accent);
  }
  .hsplit-primary.is-clear {
    border-right: none;
    border-bottom: 1px solid var(--line);
  }
  .standby-grid { grid-template-columns: 1fr; }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
  }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

MENU_ICON = (
    '<svg width="20" height="14" viewBox="0 0 20 14" fill="none" aria-hidden="true">'
    '<line x1="1" y1="1.5" x2="19" y2="1.5" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>'
    '<line x1="1" y1="7" x2="14" y2="7" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>'
    '<line x1="1" y1="12.5" x2="19" y2="12.5" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>'
    '</svg>'
)

CLOSE_ICON = (
    '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">'
    '<line x1="2" y1="2" x2="14" y2="14" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>'
    '<line x1="14" y1="2" x2="2" y2="14" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>'
    '</svg>'
)


def render_hticks(count: int = 8, major_index: int = 7) -> str:
    items = []
    for i in range(count):
        cls = "htick major" if i == major_index else "htick"
        items.append(f'<span class="{cls}"></span>')
    return f'<div class="hticks" aria-hidden="true">{"".join(items)}</div>'


def render_chrome(report_text: str) -> None:
    """Solid navy top bar and slide-out model details drawer."""
    st.markdown(
        f"""
<input type="checkbox" id="info-toggle" class="drawer-toggle" aria-hidden="true">
<label class="drawer-backdrop" for="info-toggle" aria-label="Close model info"></label>
<header class="topbar">
  <span class="brand-wordmark">SmokeFree</span>
  <label class="nav-trigger" for="info-toggle" aria-label="Open model documentation">
    <span>Model Info</span>
    {MENU_ICON}
  </label>
</header>
<aside class="drawer" aria-label="Model documentation">
  <label class="drawer-close" for="info-toggle" aria-label="Close">{CLOSE_ICON}</label>
  <div class="drawer-title">Model Architecture</div>

  <div class="drawer-section">
    <div class="drawer-heading">Backbone</div>
    <div class="drawer-body">MobileNetV2 (ImageNet weights, <code>224 × 224</code> input),
    GlobalAveragePooling2D, Dropout <code>0.3</code>, and binary sigmoid head.</div>
  </div>

  <div class="drawer-section">
    <div class="drawer-heading">Dataset</div>
    <div class="drawer-body">1,120 images (<code>250 × 250</code>): 716 training, 180 validation,
    and 224 testing, balanced 50/50 between Smoking and NotSmoking.</div>
  </div>

  <div class="drawer-section">
    <div class="drawer-heading">Preprocessing</div>
    <div class="drawer-body">RGB resize to <code>224 × 224</code>, scaled via
    <code>mobilenet_v2.preprocess_input</code> to <code>[-1, 1]</code>. Classification threshold <code>0.5</code>.</div>
  </div>

  <div class="drawer-section">
    <div class="drawer-heading">Evaluation</div>
    <pre>{html.escape(report_text)}</pre>
  </div>

  <div class="drawer-section">
    <div class="drawer-heading">Safeguards</div>
    <div class="drawer-body">A label is shown only when confidence is at least
    <code>0.60</code> and similarity to the nearest training image is at least <code>0.60</code>.
    Otherwise the app withholds the decision and reports why.</div>
  </div>

  <div class="drawer-section">
    <div class="drawer-heading">Scope</div>
    <div class="drawer-body">Whole-image binary classification only; does not localize objects,
    identify individuals, or process video streams.</div>
  </div>
</aside>
""",
        unsafe_allow_html=True,
    )


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Convert PIL image to 224x224 MobileNetV2 input batch."""
    from keras.applications.mobilenet_v2 import preprocess_input

    image = image.convert("RGB").resize(IMG_SIZE, Image.Resampling.BICUBIC)
    array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(preprocess_input(array), axis=0)


@st.cache_resource
def get_model():
    from keras.models import load_model

    if not MODEL_PATH.exists():
        return None
    return load_model(MODEL_PATH)


def predict(model, image: Image.Image):
    probability_smoking = float(model.predict(preprocess_image(image), verbose=0)[0][0])
    probabilities = {
        "Smoking": probability_smoking,
        "NotSmoking": 1.0 - probability_smoking,
    }
    label = "Smoking" if probability_smoking >= 0.5 else "NotSmoking"
    return label, probabilities[label], probabilities


@st.cache_resource
def get_ood_reference():
    """Normalized GAP embeddings of the training images, used as a domain reference."""
    if not OOD_REFERENCE_PATH.exists():
        return None
    with np.load(OOD_REFERENCE_PATH, allow_pickle=False) as data:
        return data["embeddings"].astype(np.float32)


@st.cache_resource
def get_feature_extractor():
    from keras import Model
    from keras.layers import GlobalAveragePooling2D

    model = get_model()
    if model is None:
        return None
    gap_layer = next(
        layer for layer in model.layers if isinstance(layer, GlobalAveragePooling2D)
    )
    return Model(model.input, gap_layer.output)


def assess_image(model, image: Image.Image) -> dict:
    """Predict and withhold the label when the input is uncertain or off-domain."""
    result = predict(model, image)
    label, confidence, probabilities = result
    reference = get_ood_reference()
    similarity = None

    if reference is not None:
        extractor = get_feature_extractor()
        if extractor is not None:
            vector = extractor.predict(preprocess_image(image), verbose=0)[0]
            norm = np.linalg.norm(vector)
            if norm > 0:
                vector = vector / norm
                similarity = float((reference @ vector).max())

    reasons = []
    if similarity is not None and similarity < MIN_SIMILARITY:
        reasons.append("OUT_OF_DISTRIBUTION")
    if confidence < MIN_CONFIDENCE:
        reasons.append("LOW_CONFIDENCE")

    return {
        "label": label,
        "confidence": confidence,
        "probabilities": probabilities,
        "similarity": similarity,
        "reasons": reasons,
        "accepted": not reasons,
    }


def annotate(
    image: Image.Image,
    label: str,
    confidence: float,
    accepted: bool = True,
    reason: str = "",
) -> Image.Image:
    """Return copy with a prediction banner, or a neutral abstention banner."""
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    width, height = output.size
    bar_height = max(28, int(height * 0.09))

    if accepted:
        color = (229, 106, 0) if label == "Smoking" else (30, 53, 107)
        text = f"{label.upper()}  {confidence * 100:.1f}%"
    else:
        color = (74, 91, 130)
        text = reason or "NO DECISION"
    box = draw.textbbox((0, 0), text)
    text_width = box[2] - box[0]
    text_height = box[3] - box[1]
    x = (width - text_width) / 2 - box[0]
    y = height - bar_height + (bar_height - text_height) / 2 - box[1]
    draw.text((x, y), text, fill=(255, 255, 255))
    return output


def render_horizontal_card(assessment: dict) -> None:
    """Render the split card, including a withheld-decision state."""
    accepted = assessment["accepted"]
    confidence = assessment["confidence"]
    probabilities = assessment["probabilities"]
    similarity = assessment["similarity"]
    label = assessment["label"]

    if accepted:
        other_label = "NotSmoking" if label == "Smoking" else "Smoking"
        other_pct = probabilities[other_label] * 100
        primary_pct = confidence * 100
        primary_flex = max(54, min(72, round(primary_pct)))
        secondary_flex = 100 - primary_flex
        primary_num = f"{primary_pct:.1f}%"
        primary_text = "SMOKING<br>SCORE" if label == "Smoking" else "NO SMOKING<br>SCORE"
        verdict = (
            "Smoking activity was detected in this photo."
            if label == "Smoking"
            else "No smoking activity was detected in this photo."
        )
        state_cls = "is-smoking" if label == "Smoking" else "is-clear"
        primary_meta = "RESULT"
        secondary_meta = "OTHER OUTCOME"
        secondary_num = f"{other_pct:.1f}%"
        secondary_text = (
            "NO SMOKING<br>CHANCE" if label == "Smoking" else "SMOKING<br>CHANCE"
        )
        subnote = "Chance of the opposite result for this photo."
    else:
        primary_flex, secondary_flex = 62, 38
        primary_num = "—"
        primary_text = "NO DECISION<br>ISSUED"
        reason_code = (
            "OUT_OF_DISTRIBUTION"
            if "OUT_OF_DISTRIBUTION" in assessment["reasons"]
            else "LOW_CONFIDENCE"
        )
        if reason_code == "OUT_OF_DISTRIBUTION":
            verdict = (
                "This photo is too far from the dataset context, so no label was assigned."
            )
        else:
            verdict = (
                "The model output is too close to a coin flip, so no label was assigned."
            )
        state_cls = "is-clear"
        primary_meta = "RESULT WITHHELD"
        secondary_meta = "DIAGNOSTICS"
        secondary_num = f"{confidence * 100:.1f}%"
        secondary_text = "RAW MODEL<br>CONFIDENCE"
        sim_text = (
            "unavailable"
            if similarity is None
            else f"{similarity:.2f} (minimum {MIN_SIMILARITY:.2f})"
        )
        subnote = (
            f"Reason: {reason_code}. Nearest-training similarity: {sim_text}. "
            "Raw scores are shown for transparency only."
        )

    ticks_left = render_hticks(count=9, major_index=8)
    ticks_right = render_hticks(count=5, major_index=0)

    st.markdown(
        f"""
<div class="hsplit-card">
  <div class="hsplit-primary {state_cls}" style="flex:{primary_flex} 1 0%;">
    <div class="hsplit-top-row">
      <span class="hsplit-meta">{primary_meta}</span>
    </div>
    <div class="hsplit-metric">
      <div class="hsplit-num">{primary_num}</div>
      <div class="hsplit-label">{primary_text}</div>
    </div>
    <div class="hsplit-verdict">{verdict}</div>
    {ticks_left}
  </div>
  <div class="hsplit-secondary" style="flex:{secondary_flex} 1 0%;">
    <div class="hsplit-top-row">
      <span class="hsplit-meta">{secondary_meta}</span>
    </div>
    <div class="hsplit-metric">
      <div class="hsplit-num">{secondary_num}</div>
      <div class="hsplit-label">{secondary_text}</div>
    </div>
    <div class="hsplit-subnote">{subnote}</div>
    {ticks_right}
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_standby_state() -> None:
    """Render side-by-side preview placeholders and horizontal standby bar."""
    ticks_left = render_hticks(count=9, major_index=8)
    ticks_right = render_hticks(count=5, major_index=0)
    st.markdown(
        f"""
<div class="standby-grid">
  <div class="standby-box"><div class="standby-inner">Your uploaded photo will appear here</div></div>
  <div class="standby-box"><div class="standby-inner">Result with label banner will appear here</div></div>
</div>
<div class="hsplit-card is-standby">
  <div class="hsplit-primary is-clear" style="flex:62 1 0%;">
    <div class="hsplit-metric">
      <div class="hsplit-num">READY</div>
      <div class="hsplit-label">WAITING FOR<br>PHOTO</div>
    </div>
    {ticks_left}
  </div>
  <div class="hsplit-secondary" style="flex:38 1 0%;">
    <div class="hsplit-metric">
      <div class="hsplit-num">AUTO</div>
      <div class="hsplit-label">ANY PHOTO<br>SIZE</div>
    </div>
    {ticks_right}
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


report_path = ROOT / "results" / "classification_report.txt"
report_text = (
    report_path.read_text(encoding="utf-8")
    if report_path.exists()
    else "Metrics unavailable. Run notebooks/smokefree.ipynb through evaluation."
)
render_chrome(report_text)

st.markdown('<h1 class="hero">Detect smoking activity in an image</h1>', unsafe_allow_html=True)

if "upload_key" not in st.session_state:
    st.session_state.upload_key = 0

uploaded = st.file_uploader(
    "Upload image",
    type=["jpg", "jpeg", "png"],
    key=f"uploader_{st.session_state.upload_key}",
    label_visibility="collapsed",
)

if uploaded is None:
    render_standby_state()
else:
    extension = uploaded.name.rsplit(".", 1)[-1].lower()
    if extension not in {"jpg", "jpeg", "png"}:
        st.error("Unsupported format. Please upload JPG, JPEG, or PNG.")
        st.stop()
    try:
        image = Image.open(uploaded).convert("RGB")
    except Exception:
        st.error("The selected file is not a valid image.")
        st.stop()

    loading_slot = st.empty()
    loading_slot.markdown(
        '<div class="loading-card">'
        '<div class="loading-title">Checking your photo...</div>'
        '<div class="loading-track"><div class="loading-bar"></div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    model = get_model()
    if model is None:
        loading_slot.empty()
        st.error(
            "Model weights not found. Run `notebooks/smokefree.ipynb` through "
            "the model export cell, then refresh this page."
        )
        st.stop()

    assessment = assess_image(model, image)
    banner = (
        "NO DECISION — OUT_OF_DISTRIBUTION"
        if "OUT_OF_DISTRIBUTION" in assessment["reasons"]
        else "NO DECISION — LOW_CONFIDENCE"
        if "LOW_CONFIDENCE" in assessment["reasons"]
        else ""
    )
    result_image = annotate(
        image,
        assessment["label"],
        assessment["confidence"],
        accepted=assessment["accepted"],
        reason=banner,
    )
    loading_slot.empty()

    orig_col, pred_col = st.columns(2, gap="large")
    with orig_col:
        st.markdown('<div class="img-label">Original</div>', unsafe_allow_html=True)
        st.image(image, use_column_width=True)
    with pred_col:
        st.markdown('<div class="img-label">Result</div>', unsafe_allow_html=True)
        st.image(result_image, use_column_width=True)

    render_horizontal_card(assessment)

    if st.button("Upload another image"):
        st.session_state.upload_key += 1
        st.rerun()

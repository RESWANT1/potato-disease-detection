import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os
from huggingface_hub import hf_hub_download

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Potato Disease Classifier",
    page_icon="🌿",
    layout="wide"
)

# ── Constants ────────────────────────────────────────────────────────────────
CLASS_NAMES = ["Potato Early Blight", "Potato Healthy", "Potato Late Blight"]
NUM_CLASSES = len(CLASS_NAMES)

HF_REPO = "reswant/potato-disease-detection"

MODEL_FILES = {
    "DenseNet-121":    "densenet121_field_adapted_best.pth",
    "DenseNet-201":    "densenet201_field_adapted_best.pth",
    "EfficientNet-B4": "efficientnetb4_field_adapted_best.pth",
    "ResNet-101":      "resnet101_field_adapted_best.pth",
}

# F1 scores from your experiments used for weighted ensemble
MODEL_WEIGHTS = {
    "DenseNet-121":    0.834,
    "DenseNet-201":    0.886,
    "EfficientNet-B4": 0.820,
    "ResNet-101":      0.810,
}

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Model builder ─────────────────────────────────────────────────────────────
def build_model(name):
    if name == "DenseNet-121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, NUM_CLASSES)
    elif name == "DenseNet-201":
        m = models.densenet201(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, NUM_CLASSES)
    elif name == "EfficientNet-B4":
        m = models.efficientnet_b4(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, NUM_CLASSES)
    elif name == "ResNet-101":
        m = models.resnet101(weights=None)
        m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    return m.to(DEVICE)


# ── Cached model loader ───────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    loaded = {}
    for name, filename in MODEL_FILES.items():
        try:
            path = hf_hub_download(repo_id=HF_REPO, filename=filename)
            m = build_model(name)
            ckpt = torch.load(path, map_location=DEVICE)
            state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            m.load_state_dict(state, strict=False)
            m.eval()
            loaded[name] = m
        except Exception as e:
            st.warning(f"Could not load {name}: {e}")
    return loaded


# ── Prediction ────────────────────────────────────────────────────────────────
def predict(image: Image.Image, loaded_models: dict):
    tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)
    predictions = {}
    with torch.no_grad():
        for name, model in loaded_models.items():
            out = model(tensor)
            probs = torch.softmax(out, dim=1).cpu().numpy()[0]
            predictions[name] = probs

    # Weighted ensemble
    ensemble_probs = np.zeros(NUM_CLASSES)
    total_w = 0.0
    for name, probs in predictions.items():
        w = MODEL_WEIGHTS.get(name, 1.0)
        ensemble_probs += w * probs
        total_w += w
    ensemble_probs /= total_w

    return predictions, ensemble_probs


# ── Plots ─────────────────────────────────────────────────────────────────────
def plot_individual(predictions):
    fig, ax = plt.subplots(figsize=(7, 4))
    names = list(predictions.keys())
    confs = [float(np.max(predictions[n])) for n in names]
    preds = [CLASS_NAMES[int(np.argmax(predictions[n]))] for n in names]
    colors = ['#4C9BE8', '#56C785', '#E87474', '#F5C542']

    bars = ax.bar(range(len(names)), confs, color=colors[:len(names)], width=0.5)
    ax.set_ylim(0, 1.25)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=15, ha='right', fontsize=9)
    ax.set_ylabel("Confidence")
    ax.set_title("Individual Model Confidence", fontsize=11, pad=12)

    for bar, conf, pred in zip(bars, confs, preds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{pred}\n{conf:.3f}", ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    return fig


def plot_ensemble(ensemble_probs, pred_class):
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ['#E87474', '#56C785', '#E8A74C']
    bars = ax.bar(range(NUM_CLASSES), ensemble_probs, color=colors[:NUM_CLASSES], width=0.5)
    ax.set_ylim(0, 1.25)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, rotation=15, ha='right', fontsize=9)
    ax.set_ylabel("Probability")
    ax.set_title(f"Ensemble Result: {pred_class}", fontsize=11, pad=12)

    for i, prob in enumerate(ensemble_probs):
        ax.text(i, prob + 0.02, f"{prob:.3f}", ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    return fig


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("Potato Disease Classifier")
st.markdown(
    "Upload a potato leaf image to detect whether it is **Healthy**, "
    "has **Early Blight**, or **Late Blight**. "
    "Predictions are made using an ensemble of 4 deep learning models trained on field images."
)
st.markdown("---")

with st.spinner("Loading models..."):
    loaded_models = load_models()

if not loaded_models:
    st.error("No models could be loaded. Check that model .pth files are present.")
    st.stop()

st.success(f"Loaded {len(loaded_models)} models: {', '.join(loaded_models.keys())}")
st.markdown("---")

uploaded = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png", "bmp"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")

    col1, col2, col3 = st.columns([1, 1.4, 1.2])

    with col1:
        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

    with st.spinner("Running predictions..."):
        predictions, ensemble_probs = predict(image, loaded_models)

    pred_idx = int(np.argmax(ensemble_probs))
    pred_class = CLASS_NAMES[pred_idx]
    pred_conf = float(ensemble_probs[pred_idx])

    CONFIDENCE_THRESHOLD = 0.60
    with col2:
        st.subheader("Individual Models")
        st.pyplot(plot_individual(predictions))

    with col3:
        st.subheader("Ensemble Result")
        st.pyplot(plot_ensemble(ensemble_probs, pred_class))

    st.markdown("---")
    st.subheader("Final Prediction")

    if pred_conf < CONFIDENCE_THRESHOLD:
        st.warning(f"Uncertain prediction: **{pred_class}** (confidence: {pred_conf:.1%}). "
                   "The model is not confident — this image may not be a potato leaf.")
    else:
        if pred_class == "Potato Healthy":
            st.success(f"**{pred_class}** — Confidence: {pred_conf:.1%}")
        else:
            st.error(f"**{pred_class}** — Confidence: {pred_conf:.1%}")

    # Per-model breakdown table
    st.markdown("**Per-model breakdown:**")
    table = {"Model": [], "Prediction": [], "Confidence": []}
    for name, probs in predictions.items():
        table["Model"].append(name)
        table["Prediction"].append(CLASS_NAMES[int(np.argmax(probs))])
        table["Confidence"].append(f"{float(np.max(probs)):.1%}")
    st.table(table)

    # Late blight warning
    if pred_class == "Potato Late Blight":
        st.warning(
            "**Note on Late Blight predictions:** "
            "Late blight detection is less reliable due to limited field training data "
            "(only 19 field images vs 73 for healthy). "
            "The model may sometimes misclassify late blight as healthy or early blight. "
            "If you suspect late blight, please consult an agricultural expert."
        )

st.markdown("---")
st.markdown("### Model Limitations")
st.markdown("""
- **Late blight** may be misclassified as healthy or early blight due to limited field training data (19 images vs 73 for healthy)
- Models are trained specifically on **potato leaves** — predictions on other plants or non-leaf images are unreliable
- If confidence is **below 60%**, treat the prediction as uncertain
""")

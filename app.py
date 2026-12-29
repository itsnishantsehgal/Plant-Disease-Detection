"""Streamlit app for plant leaf disease detection (EfficientNetB0)."""
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

ROOT = Path(__file__).parent
IMG_SIZE = 224

# Keyword in class name -> (description, recommended action)
INFO = {
    "scab": ("Fungal disease causing dark, rough spots.", "Remove fallen leaves, improve airflow and ask about a suitable fungicide."),
    "Black_rot": ("Fungal disease causing brown-black lesions.", "Prune infected parts, remove mummified fruit and consider a fungicide."),
    "rust": ("Fungal disease producing orange or brown pustules.", "Remove badly affected leaves, grow resistant varieties and consider a fungicide."),
    "Powdery_mildew": ("Fungal disease with a white powdery coating.", "Increase airflow, avoid excess nitrogen and consider a sulphur-based or other approved fungicide."),
    "Cercospora": ("Fungal leaf spot with long grey-tan lesions.", "Rotate crops, manage residue and consider a fungicide."),
    "Northern_Leaf_Blight": ("Fungal disease with long cigar-shaped lesions.", "Use resistant hybrids, rotate crops and consider a fungicide."),
    "Esca": ("Grapevine trunk disease that causes striped leaves.", "Prune and destroy infected wood and protect pruning wounds."),
    "Isariopsis": ("Fungal leaf blight causing dark irregular spots.", "Remove infected leaves and consider a fungicide."),
    "Haunglongbing": ("Bacterial disease spread by psyllid insects. It has no cure.", "Control psyllids, use clean planting material and report suspected trees to experts."),
    "Bacterial_spot": ("Bacterial disease causing small dark spots.", "Use clean seed, avoid overhead watering and ask about copper-based sprays."),
    "Early_blight": ("Fungal disease with ringed brown spots.", "Remove lower infected leaves, rotate crops and consider a fungicide."),
    "Late_blight": ("Fast-spreading disease caused by a water mould.", "Act quickly: remove infected plants and seek advice on an approved fungicide."),
    "Leaf_scorch": ("Fungal disease with purple-brown blotches.", "Remove old leaves, avoid wetting foliage and consider a fungicide."),
    "Leaf_Mold": ("Fungal disease favoured by high humidity.", "Lower humidity, improve ventilation and consider a fungicide."),
    "Septoria": ("Fungal disease with many small circular spots.", "Remove infected leaves, mulch the soil and consider a fungicide."),
    "Spider_mites": ("Mite pest causing yellow speckling.", "Spray water under leaves, use insecticidal soap or an approved miticide."),
    "Target_Spot": ("Fungal disease with ringed target-like spots.", "Improve airflow, remove debris and consider a fungicide."),
    "Curl_Virus": ("Viral disease spread by whiteflies. It has no cure.", "Remove infected plants and control whiteflies."),
    "mosaic_virus": ("Contagious viral disease causing mottled leaves. It has no cure.", "Remove infected plants and disinfect hands and tools."),
    "healthy": ("No disease pattern detected.", "Continue regular watering, nutrition and monitoring."),
}


@st.cache_resource
def load_assets():
    """Load the trained model and class names once."""
    model = tf.keras.models.load_model(ROOT / "best_model.keras", compile=False)
    class_names = json.loads((ROOT / "class_names.json").read_text())
    return model, class_names


def predict_with_gradcam(model, image):
    """Return class probabilities and a Grad-CAM map for the top class."""
    x = tf.image.resize(np.array(image, dtype="float32"), (IMG_SIZE, IMG_SIZE))[None]
    base = model.get_layer("efficientnetb0")
    head = model.layers[-1]
    with tf.GradientTape() as tape:
        features = base(x, training=False)
        tape.watch(features)
        probs = head(tf.reduce_mean(features, axis=(1, 2)))
        score = tf.reduce_max(probs, axis=1)
    grads = tape.gradient(score, features)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return probs[0].numpy(), cam.numpy()


def overlay(image, cam):
    """Blend the heatmap with the original image."""
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    heat = Image.fromarray((heat * 255).astype("uint8")).resize(image.size)
    return Image.blend(image, heat, 0.4)


st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿", layout="wide")
st.title("🌿 Automated Plant Disease Detection")
st.write("Upload a clear photo of a single leaf. The model recognises 38 healthy and diseased classes.")

with st.sidebar:
    st.header("About")
    st.write("Model: EfficientNetB0 (transfer learning)")
    st.write("Test accuracy on PlantVillage: 95.03%")
    st.info("Best results come from one leaf on a plain background.")

uploaded = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])

if uploaded:
    try:
        image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
    except Exception:
        st.error("This file is not a valid image. Please upload a JPG or PNG.")
        st.stop()

    model, class_names = load_assets()
    start = time.time()
    with st.spinner("Analysing..."):
        probs, cam = predict_with_gradcam(model, image)
    latency = time.time() - start

    top = int(probs.argmax())
    name = class_names[top]
    plant, condition = name.split("___")
    healthy = condition == "healthy"
    description, action = next(v for k, v in INFO.items() if k.lower() in condition.lower())

    left, right = st.columns(2)
    left.image(image, caption="Uploaded image", use_container_width=True)
    right.image(overlay(image, cam), caption="Grad-CAM: regions influencing the result",
                use_container_width=True)

    label = f"{plant.replace('_', ' ')}: {condition.replace('_', ' ').strip()}"
    (st.success if healthy else st.error)(f"{'Healthy' if healthy else 'Diseased'} | {label}")
    st.metric("Confidence", f"{probs[top]:.2%}")
    st.caption(f"Prediction time: {latency:.2f} seconds")
    if probs[top] < 0.6:
        st.warning("Low confidence. Please try a clearer image.")

    st.subheader("About this condition")
    st.write(description)
    st.subheader("Recommendation")
    st.write(action)

    st.subheader("Top 3 predictions")
    for i in probs.argsort()[::-1][:3]:
        st.write(f"{class_names[i].replace('___', ' - ').replace('_', ' ')}: {probs[i]:.2%}")

    st.caption("Educational tool only. Confirm with an agriculture expert before applying any treatment.")

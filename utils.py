"""Shared helpers for loading the trained model and running predictions."""
import json
import os

import numpy as np
from PIL import Image

IMG_SIZE = (224, 224)

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model")
MODEL_PATH = os.path.join(MODEL_DIR, "cropguard_model.h5")
CLASS_INDICES_PATH = os.path.join(MODEL_DIR, "class_indices.json")
TREATMENTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "treatments.json")


def load_class_names():
    with open(CLASS_INDICES_PATH, "r") as f:
        class_indices = json.load(f)
    # class_indices maps class_name -> index; invert it so we can look up by predicted index.
    index_to_class = {v: k for k, v in class_indices.items()}
    return [index_to_class[i] for i in range(len(index_to_class))]


def load_treatments():
    with open(TREATMENTS_PATH, "r") as f:
        return json.load(f)


def preprocess_image(image: Image.Image):
    """Resize/normalize a PIL image for MobileNetV2 input."""
    image = image.convert("RGB").resize(IMG_SIZE)
    array = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)


def format_class_name(raw_class_name: str) -> str:
    crop, _, disease = raw_class_name.partition("___")
    return f"{crop.replace('_', ' ')} - {disease.replace('_', ' ')}"


def predict(model, class_names, image: Image.Image, top_k: int = 3):
    """Run inference and return a list of (class_name, confidence) sorted by confidence desc."""
    batch = preprocess_image(image)
    predictions = model.predict(batch, verbose=0)[0]
    top_indices = np.argsort(predictions)[::-1][:top_k]
    return [(class_names[i], float(predictions[i])) for i in top_indices]

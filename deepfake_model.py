"""Loads the trained face-image CNN lazily, so the text detector still runs
when TensorFlow or deepfake_model.h5 is not installed."""
import json
import os

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "deepfake_model.h5")
CLASSES_PATH = os.path.join(BASE_DIR, "deepfake_classes.json")

# Keras numbers class folders alphabetically, so "training_fake" = 0 and
# "training_real" = 1. train_deepfake.py writes the real mapping to CLASSES_PATH.
DEFAULT_CLASS_INDICES = {"training_fake": 0, "training_real": 1}

_model = None
_fake_index = None


class ModelNotAvailable(RuntimeError):
    """Raised when the deepfake model has not been trained or installed."""


def _load():
    global _model, _fake_index
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise ModelNotAvailable(
                "deepfake model not found. Train it first with: python train_deepfake.py"
            )
        try:
            from tensorflow.keras.models import load_model
        except ImportError:
            raise ModelNotAvailable(
                "TensorFlow is not installed. Run: pip install -r requirements-deepfake.txt"
            )
        _model = load_model(MODEL_PATH)
        if os.path.exists(CLASSES_PATH):
            with open(CLASSES_PATH) as f:
                indices = json.load(f)
        else:
            indices = DEFAULT_CLASS_INDICES
        _fake_index = next(i for name, i in indices.items() if "fake" in name.lower())
    return _model


def predict_image(img_path):
    """Return (label, confidence_percent) for one image file."""
    model = _load()
    from tensorflow.keras.preprocessing import image

    img = image.load_img(img_path, target_size=(224, 224))
    batch = np.expand_dims(image.img_to_array(img), axis=0) / 255.0

    # The sigmoid output is the probability of class index 1.
    p_class_1 = float(model.predict(batch, verbose=0)[0][0])
    p_fake = p_class_1 if _fake_index == 1 else 1 - p_class_1

    if p_fake > 0.5:
        return "Fake ❌", round(p_fake * 100, 2)
    return "Real ✅", round((1 - p_fake) * 100, 2)

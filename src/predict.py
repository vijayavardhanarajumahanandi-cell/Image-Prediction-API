"""
src/predict.py
Prediction logic for both TensorFlow and PyTorch models.
Classes: TFImageClassifier, TorchImageClassifier
"""

import numpy as np
from PIL import Image

# ─── Class Labels ────────────────────────────────────────────────────────────
CLASS_NAMES = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']
IMG_SIZE = (150, 150)


def preprocess_image(image_path: str) -> np.ndarray:
    """Load and resize image to (150, 150), normalize to [0, 1]."""
    img = Image.open(image_path).convert('RGB')
    img = img.resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr


# ─── TensorFlow Classifier ───────────────────────────────────────────────────
class TFImageClassifier:
    def __init__(self, model_path: str):
        import tensorflow as tf
        self.model = tf.keras.models.load_model(model_path)
        self.class_names = CLASS_NAMES

    def predict(self, image_path: str):
        arr = preprocess_image(image_path)
        arr = np.expand_dims(arr, axis=0)          # shape: (1, 150, 150, 3)
        preds = self.model.predict(arr, verbose=0)  # shape: (1, 6)
        idx = int(np.argmax(preds[0]))
        label = self.class_names[idx]
        confidence = float(preds[0][idx])
        return label, confidence


# ─── PyTorch Classifier ───────────────────────────────────────────────────────
class TorchImageClassifier:
    def __init__(self, model_path: str):
        import torch
        from model.torch_model import build_model

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = build_model(num_classes=len(CLASS_NAMES))
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        self.class_names = CLASS_NAMES

    def predict(self, image_path: str):
        import torch

        arr = preprocess_image(image_path)                    # (150, 150, 3)
        tensor = torch.tensor(arr).permute(2, 0, 1)          # (3, 150, 150)
        tensor = tensor.unsqueeze(0).to(self.device)          # (1, 3, 150, 150)

        with torch.no_grad():
            outputs = self.model(tensor)                      # (1, 6) logits
            probs = torch.softmax(outputs, dim=1)
            idx = int(torch.argmax(probs, dim=1).item())
            confidence = float(probs[0][idx].item())

        label = self.class_names[idx]
        return label, confidence

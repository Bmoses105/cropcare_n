import io
import logging
from pathlib import Path
import cv2
import numpy as np
from django.conf import settings
from django.core.files.base import ContentFile

logger = logging.getLogger(__name__)

CLASS_LABELS = [
    "Cassava Mosaic Disease (CMD)",
    "Cassava Brown Streak Disease (CBSD)",
    "Healthy Cassava",
    "Southern Maize Rust",
    "Northern Corn Leaf Blight",
    "Healthy Maize",
    "Tomato Early Blight",
    "Tomato Late Blight",
    "Healthy Tomato",
]

_MODEL_CACHE = None


class ModelNotFoundError(Exception):
    pass


class InvalidLeafImageError(Exception):
    pass


def get_cnn_model():
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE

    model_path = Path(settings.BASE_DIR) / "ml_models" / "crop_disease_model.h5"
    if not model_path.exists():
        raise ModelNotFoundError(f"Trained CNN model not found at {model_path}.")

    from tensorflow.keras.models import load_model

    logger.info("Loading CNN model from %s", model_path)
    _MODEL_CACHE = load_model(str(model_path), compile=False)
    return _MODEL_CACHE


def decode_image_opencv(file_obj) -> np.ndarray:
    file_obj.seek(0)
    raw_bytes = np.frombuffer(file_obj.read(), dtype=np.uint8)
    bgr_img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if bgr_img is None or bgr_img.size == 0:
        raise InvalidLeafImageError("The uploaded file is not a valid leaf image.")
    return bgr_img


def compress_for_storage(file_obj, max_dim=1024, jpeg_quality=80) -> ContentFile:
    """Compresses high-res phone photos (~350 KB target) for fast rural 3G/2G storage & viewing."""
    bgr_img = decode_image_opencv(file_obj)
    h, w = bgr_img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        bgr_img = cv2.resize(bgr_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    ok, encoded = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise InvalidLeafImageError("Unable to encode leaf image.")
    return ContentFile(encoded.tobytes(), name="leaf_scan.jpg")


def preprocess_leaf_image(file_obj, target_size=(224, 224)) -> np.ndarray:
    bgr_img = decode_image_opencv(file_obj)
    # Mild Gaussian filter to reduce camera sensor noise from field captures
    denoised = cv2.GaussianBlur(bgr_img, (3, 3), 0)
    rgb_img = cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb_img, target_size, interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return np.expand_dims(normalized, axis=0)


def predict_leaf_disease(file_obj) -> dict:
    batch = preprocess_leaf_image(file_obj)
    model = get_cnn_model()
    preds = model.predict(batch, verbose=0)[0]

    class_idx = int(np.argmax(preds))
    confidence_pct = round(float(preds[class_idx]) * 100.0, 2)
    label = CLASS_LABELS[class_idx] if class_idx < len(CLASS_LABELS) else f"Class_{class_idx}"

    top_indices = np.argsort(preds)[::-1][:3]
    top_predictions = [
        {
            "class_index": int(idx),
            "label": CLASS_LABELS[int(idx)] if int(idx) < len(CLASS_LABELS) else f"Class_{int(idx)}",
            "confidence": round(float(preds[int(idx)]) * 100.0, 2),
        }
        for idx in top_indices
    ]

    return {
        "class_index": class_idx,
        "label": label,
        "confidence": confidence_pct,
        "top_predictions": top_predictions,
    }
"""OpenCV face detection and pretrained SFace deep learning feature extraction."""

import threading
from typing import Any

import cv2
import numpy as np

from config import BASE_DIR

PRETRAINED_DIR = BASE_DIR / "models" / "pretrained"
YUNET_MODEL_PATH = PRETRAINED_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL_PATH = PRETRAINED_DIR / "face_recognition_sface_2021dec.onnx"

MAX_IMAGE_SIDE = 1280

_lock = threading.Lock()
_detector: cv2.FaceDetectorYN | None = None
_recognizer: cv2.FaceRecognizerSF | None = None


class FaceEngineError(RuntimeError):
    """Raised when image decoding or OpenCV face models fail."""


def _get_detector() -> cv2.FaceDetectorYN:
    global _detector
    if _detector is None:
        if not YUNET_MODEL_PATH.exists():
            raise FaceEngineError(
                "OpenCV YuNet face detection model is missing."
            )
        _detector = cv2.FaceDetectorYN.create(
            str(YUNET_MODEL_PATH),
            "",
            (320, 320),
            score_threshold=0.60,
            nms_threshold=0.3,
            top_k=5000,
        )
    return _detector


def _get_recognizer() -> cv2.FaceRecognizerSF:
    global _recognizer
    if _recognizer is None:
        if not SFACE_MODEL_PATH.exists():
            raise FaceEngineError(
                "Pretrained SFace deep learning model is missing."
            )
        _recognizer = cv2.FaceRecognizerSF.create(str(SFACE_MODEL_PATH), "")
    return _recognizer


def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes into a resized BGR numpy array."""
    if not image_bytes:
        raise FaceEngineError("Empty image data.")

    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise FaceEngineError("Could not decode that image.")

    height, width = image.shape[:2]
    longest_side = max(height, width)
    if longest_side > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / float(longest_side)
        image = cv2.resize(
            image,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return image


def _detect_with_yunet(
    image_bgr: np.ndarray,
    score_threshold: float = 0.60,
) -> np.ndarray | None:
    height, width = image_bgr.shape[:2]
    detector = _get_detector()
    detector.setInputSize((width, height))
    detector.setScoreThreshold(score_threshold)
    _, faces = detector.detect(image_bgr)
    return faces


def detect_faces(image_bgr: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Detect faces with OpenCV FaceDetectorYN (with padded-border + sensitive retry).

    Returns (working_image_bgr, list_of_face_rows_sorted_by_area_desc).
    """
    with _lock:
        faces = _detect_with_yunet(image_bgr, score_threshold=0.60)
        working = image_bgr

        # Tightly cropped portraits can miss YuNet without margin; pad and retry.
        if faces is None or len(faces) == 0:
            height, width = image_bgr.shape[:2]
            pad_y = max(24, height // 5)
            pad_x = max(24, width // 5)
            padded = cv2.copyMakeBorder(
                image_bgr,
                pad_y,
                pad_y,
                pad_x,
                pad_x,
                cv2.BORDER_CONSTANT,
                value=(128, 128, 128),
            )
            padded_faces = _detect_with_yunet(padded, score_threshold=0.50)
            if padded_faces is not None and len(padded_faces) > 0:
                faces = padded_faces
                working = padded

        # Retry at a lower score threshold for caps, helmets, or side angles.
        if faces is None or len(faces) == 0:
            low_thresh_faces = _detect_with_yunet(image_bgr, score_threshold=0.42)
            if low_thresh_faces is not None and len(low_thresh_faces) > 0:
                faces = low_thresh_faces
                working = image_bgr

    if faces is None or len(faces) == 0:
        return working, []

    sorted_faces = sorted(
        list(faces),
        key=lambda row: float(row[2]) * float(row[3]),
        reverse=True,
    )
    return working, sorted_faces


def crop_face_bytes(
    image_bgr: np.ndarray,
    face_row: np.ndarray,
    padding_ratio: float = 0.45,
) -> bytes:
    """Crop a detected face with generous context padding as JPEG bytes for AI analysis."""
    height, width = image_bgr.shape[:2]
    x, y, w, h = (
        float(face_row[0]),
        float(face_row[1]),
        float(face_row[2]),
        float(face_row[3]),
    )
    pad_x = w * padding_ratio
    pad_y = h * padding_ratio
    x1 = max(0, int(x - pad_x))
    y1 = max(0, int(y - pad_y))
    x2 = min(width, int(x + w + pad_x))
    y2 = min(height, int(y + h + pad_y))

    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        crop = image_bgr
    success, encoded = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not success:
        raise FaceEngineError("Failed to encode cropped face.")
    return encoded.tobytes()


def extract_embedding(image_bgr: np.ndarray, face_row: np.ndarray) -> np.ndarray:
    """Extract an L2-normalized 128-D facial feature vector with SFace."""
    with _lock:
        recognizer = _get_recognizer()
        aligned = recognizer.alignCrop(image_bgr, face_row)
        feature = recognizer.feature(aligned)

    vector = np.asarray(feature, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector = vector / norm
    return vector


def annotate_faces(
    image_bgr: np.ndarray,
    predictions: list[dict[str, Any]],
) -> bytes:
    """Draw bounding boxes and player/confidence labels onto the image."""
    canvas = image_bgr.copy()
    height, width = canvas.shape[:2]
    thickness = max(2, min(height, width) // 250)
    font_scale = max(0.55, min(height, width) / 700.0)

    for pred in predictions:
        x, y, w, h = pred["bbox"]
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(width - 1, int(x + w))
        y2 = min(height - 1, int(y + h))

        is_known = bool(pred["is_known"])
        color = (46, 204, 113) if is_known else (0, 140, 255)
        label = (
            f"{pred['player_name']} ({pred['confidence']:.1f}%)"
            if is_known
            else f"Unknown ({pred['confidence']:.1f}%)"
        )

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        (text_w, text_h), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            max(1, thickness - 1),
        )
        label_y = max(text_h + baseline + 8, y1)
        cv2.rectangle(
            canvas,
            (x1, label_y - text_h - baseline - 8),
            (min(width - 1, x1 + text_w + 10), label_y),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (x1 + 5, label_y - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    success, encoded = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not success:
        raise FaceEngineError("Failed to encode annotated image.")
    return encoded.tobytes()

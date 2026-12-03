"""Shared face preprocessing: detect the main face with YuNet and return an
aligned 112x112 face crop. Both methods use the SAME crop, so the comparison
is about the representation only, not about preprocessing.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .paths import SFACE, YUNET


def imread(path) -> np.ndarray:
    """cv2.imread that also works with non-ASCII Windows paths."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return img


@lru_cache(maxsize=1)
def _detector():
    if not Path(YUNET).exists():
        raise FileNotFoundError(f"Missing {YUNET}. Run: python scripts/download_models.py")
    return cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.6, 0.3, 5000)


@lru_cache(maxsize=1)
def _aligner():
    # FaceRecognizerSF.alignCrop does the standard 5-landmark similarity
    # alignment to a 112x112 template (eyes/nose/mouth at fixed positions).
    return cv2.FaceRecognizerSF.create(str(SFACE), "")


def detect_main_face(img: np.ndarray):
    """Return the YuNet detection row (15 values) of the largest face, or None."""
    h, w = img.shape[:2]
    det = _detector()
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    if faces is None or len(faces) == 0:
        return None
    areas = faces[:, 2] * faces[:, 3]
    return faces[int(np.argmax(areas))]


def face_crop(img: np.ndarray) -> np.ndarray:
    """Aligned 112x112 BGR face crop. Falls back to a center crop if no face
    is found (LFW images are roughly centered on the face)."""
    face = detect_main_face(img)
    if face is not None:
        return _aligner().alignCrop(img, face)
    h, w = img.shape[:2]
    s = int(min(h, w) * 0.45)
    cy, cx = h // 2, w // 2
    crop = img[cy - s // 2: cy + s // 2, cx - s // 2: cx + s // 2]
    return cv2.resize(crop, (112, 112))


def load_face(path) -> np.ndarray:
    return face_crop(imread(path))


def detect_all_faces(img: np.ndarray):
    """All YuNet detections as (x1, y1, x2, y2) boxes, for group photos."""
    h, w = img.shape[:2]
    det = _detector()
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    if faces is None:
        return []
    return [(int(f[0]), int(f[1]), int(f[0] + f[2]), int(f[1] + f[3])) for f in faces]


def crop_box(img: np.ndarray, box, size: int = 112) -> np.ndarray:
    """Cut box (x1, y1, x2, y2), clipped to the image, and resize to size x size."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    return cv2.resize(img[y1:y2, x1:x2], (size, size))


def face_box_crop(img: np.ndarray, size: int = 112) -> np.ndarray:
    """Cut the detected face BOX (no landmark alignment) and resize to size x size.
    Simpler than face_crop(); enough for coarse-grid histogram methods.
    Falls back to a center crop if no face is found."""
    face = detect_main_face(img)
    if face is None:
        h, w = img.shape[:2]
        s = int(min(h, w) * 0.45)
        cy, cx = h // 2, w // 2
        return cv2.resize(img[cy - s // 2: cy + s // 2, cx - s // 2: cx + s // 2], (size, size))
    x, y, bw, bh = [int(v) for v in face[:4]]
    return crop_box(img, (x, y, x + bw, y + bh), size)

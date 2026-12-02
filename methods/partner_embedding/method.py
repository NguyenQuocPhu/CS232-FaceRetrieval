"""Method 2 (thành viên 2): deep face embedding.

Placeholder implementation so the pipeline runs end to end: SFace
(OpenCV Zoo, Apache-2.0), a MobileFaceNet-style CNN trained with an
ArcFace-family margin loss on a large face-identity dataset. It maps the
aligned 112x112 face to a 128-d vector; faces of the same person end up
close in cosine similarity.

Teammate: replace this folder's code with your own method (e.g. ArcFace/insightface,
FaceNet, CLIP / SigLIP2) keeping the same 3 members (name, embed(), similarity())
and exporting the class as `Method` in __init__.py.
"""
from functools import lru_cache

import cv2
import numpy as np

from faceret.paths import SFACE


@lru_cache(maxsize=1)
def _model():
    return cv2.FaceRecognizerSF.create(str(SFACE), "")


class SFaceEmbedding:
    name = "sface"

    def describe(self):
        return "SFace deep face embedding (128-d, cosine similarity)"

    def embed(self, face_bgr):
        f = _model().feature(face_bgr).flatten().astype(np.float32)
        return f / (np.linalg.norm(f) + 1e-8)

    def similarity(self, q, X):
        return X @ q  # vectors are L2-normalised -> dot product = cosine

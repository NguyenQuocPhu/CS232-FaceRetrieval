"""Method 2 (Lê Quang Trung): deep face embedding.

Placeholder implementation so the pipeline runs end to end: SFace
(OpenCV Zoo, Apache-2.0), a MobileFaceNet-style CNN trained with an
ArcFace-family margin loss on a large face-identity dataset. It maps the
aligned 112x112 face to a 128-d vector; faces of the same person end up
close in cosine similarity.

To swap in another model (ArcFace/insightface, FaceNet, CLIP, SigLIP2...):
write a new subclass of RetrievalMethod in this folder and export it as
`Method` in __init__.py. similarity() defaults to cosine (see faceret/base.py).
"""
from functools import lru_cache

import cv2
import numpy as np

from faceret.base import RetrievalMethod
from faceret.paths import SFACE


@lru_cache(maxsize=1)
def _model():
    return cv2.FaceRecognizerSF.create(str(SFACE), "")


class SFaceEmbedding(RetrievalMethod):
    name = "sface"

    def describe(self):
        return "SFace deep face embedding (128-d, cosine similarity)"

    def embed(self, face_bgr):
        return _model().feature(face_bgr).flatten().astype(np.float32)
    # similarity(): inherited cosine similarity

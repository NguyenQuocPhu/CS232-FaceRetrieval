"""Base class every retrieval method must inherit from.

Contract (used by retrieval.py, run_eval.py, demo.py):
    name        short id, used in result file names and the --methods flag
    describe()  one line for the results table
    embed(face) aligned 112x112 BGR uint8 face -> 1-D float32 feature vector
    similarity(q, X)  query vector (D,) vs matrix (N, D) -> scores (N,),
                      HIGHER = MORE SIMILAR. Default: cosine similarity.
"""
from abc import ABC, abstractmethod

import numpy as np


class RetrievalMethod(ABC):
    name: str = "base"

    def describe(self) -> str:
        return self.name

    @abstractmethod
    def embed(self, face_bgr: np.ndarray) -> np.ndarray:
        ...

    def embed_many(self, faces) -> np.ndarray:
        """Override if the model is faster in batches (e.g. a GPU / transformer model)."""
        return np.stack([self.embed(f) for f in faces])

    def similarity(self, q: np.ndarray, X: np.ndarray) -> np.ndarray:
        qn = q / (np.linalg.norm(q) + 1e-8)
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        return Xn @ qn

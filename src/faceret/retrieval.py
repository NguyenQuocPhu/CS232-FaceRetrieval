"""Common interface shared by every method.

A method is a class with:
    name: str                         short id used in file names
    describe() -> str                 one-line description for reports
    embed(face_bgr_112) -> np.ndarray feature vector of one aligned face
    similarity(q, X) -> np.ndarray    scores of query vector q vs matrix X
                                      (higher = more similar)

Index / search / evaluation code below is method-agnostic, so both team
members' methods are run on exactly the same images, queries and metric.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .face import load_face
from .paths import SEARCH_DIR, list_images


@dataclass
class Index:
    ids: list          # image ids (file stem, e.g. "P03_02")
    paths: list
    feats: np.ndarray  # (N, D)


def build_index(method, folder: Path = SEARCH_DIR) -> Index:
    paths = list_images(folder)
    feats = np.stack([method.embed(load_face(p)) for p in paths])
    return Index([p.stem for p in paths], paths, feats)


def search(method, index: Index, query_feat, k=5, exclude_id=None):
    """Return [(id, score), ...] top-k. `exclude_id` removes the query image
    itself if it happens to be in the search set."""
    scores = method.similarity(query_feat, index.feats)
    order = np.argsort(-scores)
    out = []
    for i in order:
        if exclude_id is not None and index.ids[i] == exclude_id:
            continue
        out.append((index.ids[i], float(scores[i])))
        if len(out) == k:
            break
    return out


def search_image(method, index: Index, image_path, k=5):
    q = method.embed(load_face(image_path))
    return search(method, index, q, k=k, exclude_id=Path(image_path).stem)

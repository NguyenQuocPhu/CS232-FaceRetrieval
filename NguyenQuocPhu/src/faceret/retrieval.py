"""Method-agnostic index / search code.

Every method is a subclass of faceret.base.RetrievalMethod (name, describe,
embed, similarity). Index, search and evaluation below are shared, so both
team members' methods run on exactly the same images, queries and metric.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .face import imread
from .paths import SEARCH_DIR, list_images


@dataclass
class Index:
    ids: list          # image ids (file stem, e.g. "P03_02")
    paths: list
    feats: np.ndarray  # (N, D)


def build_index(method, folder: Path = SEARCH_DIR) -> Index:
    paths = list_images(folder)
    feats = method.embed_many([method.preprocess(imread(p)) for p in paths])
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
    q = method.embed(method.preprocess(imread(image_path)))
    return search(method, index, q, k=k, exclude_id=Path(image_path).stem)

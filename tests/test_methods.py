"""Contract tests: run with  python -m pytest -q
Every registered method must satisfy the shared interface, and the dataset /
ground truth must stay consistent. Run before opening a Pull Request."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from faceret.base import RetrievalMethod  # noqa: E402
from faceret.face import imread  # noqa: E402
from faceret.paths import GROUND_TRUTH, QUERY_DIR, SEARCH_DIR, list_images  # noqa: E402
from faceret.retrieval import build_index, search  # noqa: E402
from methods import METHODS, get_method  # noqa: E402

IMAGES = [imread(p) for p in list_images(SEARCH_DIR)[:6]]


@pytest.mark.parametrize("name", list(METHODS))
def test_method_contract(name):
    m = get_method(name)
    assert isinstance(m, RetrievalMethod)
    assert m.name == name and isinstance(m.describe(), str)
    X = m.embed_many([m.preprocess(i) for i in IMAGES])
    assert X.ndim == 2 and X.shape[0] == len(IMAGES)
    assert np.isfinite(X).all()
    s = m.similarity(X[0], X)
    assert s.shape == (len(IMAGES),)
    assert int(np.argmax(s)) == 0, "an image must be most similar to itself"


@pytest.mark.parametrize("name", list(METHODS))
def test_query_image_excluded(name):
    m = get_method(name)
    idx = build_index(m)
    res = search(m, idx, idx.feats[3], k=5, exclude_id=idx.ids[3])
    assert len(res) == 5 and idx.ids[3] not in [i for i, _ in res]


def test_ground_truth_consistent():
    gt = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))
    search_ids = {p.stem for p in list_images(SEARCH_DIR)}
    assert len(search_ids) == 50 and len(gt["queries"]) == 10
    for q in gt["queries"]:
        assert (QUERY_DIR / f"{q['query_id']}.jpg").exists()
        assert q["query_id"] not in search_ids
        assert set(q["relevant_ids"]) <= search_ids and q["relevant_ids"]


def test_lbp_code_example():
    """The worked example from the README: one pixel -> LBP code 63."""
    from methods.lbp_histogram.method import LBPHistogram
    patch = np.array([[96, 98, 99], [88, 95, 101], [94, 100, 104]], np.uint8)
    assert LBPHistogram.lbp_codes(patch)[1, 1] == 63
    # global lighting change keeps the code (the reason LBP beats colour histograms)
    assert LBPHistogram.lbp_codes(patch + 30)[1, 1] == 63

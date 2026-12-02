"""Ablation for method 1 (color histogram): how much does each design choice matter?
Prints Hit@5 and mean P@5 for several variants on the same 10 queries.

NOTE: the default configuration was fixed BEFORE this ablation; these numbers
are for explaining the choices, not for picking the best variant on the test
queries (that would be overfitting to 10 queries).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from faceret.face import imread, load_face  # noqa: E402
from methods.color_histogram.method import ColorHistogram  # noqa: E402
from faceret.paths import GROUND_TRUTH, QUERY_DIR, SEARCH_DIR, list_images  # noqa: E402

gt = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))
search_paths = list_images(SEARCH_DIR)
ids = [p.stem for p in search_paths]

loaders = {
    "face crop": load_face,
    "whole image": lambda p: cv2.resize(imread(p), (112, 112)),
}
cache = {name: ({p: f(p) for p in search_paths},
                {q["query_id"]: f(QUERY_DIR / f"{q['query_id']}.jpg") for q in gt["queries"]})
         for name, f in loaders.items()}

variants = [
    ("DEFAULT: face, HSV 16x8, grid 2, intersection", "face crop", dict()),
    ("whole image instead of face crop", "whole image", dict()),
    ("RGB 8x8x8 instead of HSV", "face crop", dict(color_space="rgb", h_bins=8, s_bins=8, v_bins=8)),
    ("HSV + V channel (16x8x4)", "face crop", dict(v_bins=4)),
    ("no spatial grid (grid 1)", "face crop", dict(grid=1)),
    ("grid 3", "face crop", dict(grid=3)),
    ("chi-square distance", "face crop", dict(metric="chi2")),
    ("Bhattacharyya", "face crop", dict(metric="bhattacharyya")),
]

print(f"{'variant':50s} Hit@5  P@5")
for label, loader, kw in variants:
    m = ColorHistogram(**kw)
    faces_s, faces_q = cache[loader]
    X = np.stack([m.embed(faces_s[p]) for p in search_paths])
    hits, precs = 0, []
    for q in gt["queries"]:
        s = m.similarity(m.embed(faces_q[q["query_id"]]), X)
        top = [ids[i] for i in np.argsort(-s)[:5]]
        n = sum(t in q["relevant_ids"] for t in top)
        hits += n > 0
        precs.append(n / 5)
    print(f"{label:50s} {hits:2d}/10  {np.mean(precs):.2f}")
print("(random guessing: expected P@5 = 5/50 = 0.10)")

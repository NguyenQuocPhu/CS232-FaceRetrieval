"""Ablation for method 1: why each design choice of the LBP histogram.

Usage:  python methods/lbp_histogram/ablation.py   (output -> results/ablation_method1.txt)

NOTE: 10 queries only, so differences of 1 query are noise. These numbers
explain the choices; they were not used to fine-tune parameters (grid 4x4 and
chi-square follow the coarse-grid / Ahonen 2004 reasoning in method.py).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from faceret.face import face_crop, imread  # noqa: E402
from faceret.paths import GROUND_TRUTH, QUERY_DIR, RESULTS, SEARCH_DIR, list_images  # noqa: E402
from methods.lbp_histogram.hsv_histogram import ColorHistogram  # noqa: E402
from methods.lbp_histogram.method import LBPHistogram  # noqa: E402

gt = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))
search_paths = list_images(SEARCH_DIR)
ids = [p.stem for p in search_paths]
raw_s = [imread(p) for p in search_paths]
raw_q = [imread(QUERY_DIR / f"{q['query_id']}.jpg") for q in gt["queries"]]


def evaluate(method, preprocess=None):
    pre = preprocess or method.preprocess
    X = method.embed_many([pre(i) for i in raw_s])
    hits, precs = 0, []
    for q, img in zip(gt["queries"], raw_q):
        s = method.similarity(method.embed(pre(img)), X)
        top = [ids[i] for i in np.argsort(-s)[:5]]
        n = sum(t in q["relevant_ids"] for t in top)
        hits += n > 0
        precs.append(n / 5)
    return hits, float(np.mean(precs))


aligned_gray = lambda img: cv2.cvtColor(face_crop(img), cv2.COLOR_BGR2GRAY)  # noqa: E731
rows = [
    ("FINAL: box crop, gray LBP, grid 4x4, chi2", LBPHistogram(), None),
    ("-- grid --", None, None),
    ("grid 1x1 (no grid)", LBPHistogram(grid=1), None),
    ("grid 2x2", LBPHistogram(grid=2), None),
    ("grid 8x8", LBPHistogram(grid=8), None),
    ("grid 14x14", LBPHistogram(grid=14), None),
    ("-- similarity --", None, None),
    ("histogram intersection", LBPHistogram(metric="intersection"), None),
    ("-- preprocessing --", None, None),
    ("aligned face (eyes/nose/mouth) instead of box", LBPHistogram(), aligned_gray),
    ("-- first version (v0) --", None, None),
    ("HSV colour histogram 2x2, intersection", ColorHistogram(), None),
]

lines = [f"{'variant':48s} Hit@5  P@5"]
for label, m, pre in rows:
    if m is None:
        lines.append(label)
        continue
    h, p = evaluate(m, pre)
    lines.append(f"{label:48s} {h:2d}/10  {p:.2f}")
lines.append("(random guessing: P@5 = 0.10, Hit@5 ~ 4.2/10)")
print("\n".join(lines))
RESULTS.mkdir(exist_ok=True)
(RESULTS / "ablation_method1.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

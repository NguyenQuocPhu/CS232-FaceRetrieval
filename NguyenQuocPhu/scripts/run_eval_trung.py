"""Run method 1 on Lê Quang Trung's dataset (../LeQuangTrung), with HIS protocol,
so the Hit@5 is directly comparable with his ArcFace benchmark.

Dataset: 51 source photos (some are group photos), 10 query photos, and
../LeQuangTrung/ground_truth.json (written by Trung before this script existed;
read-only here, it is the source of truth).

Protocol (same as LeQuangTrung/benchmark.py):
  - gallery = EVERY face YuNet detects in every source photo (one photo can
    give several faces);
  - query = the face box labelled in ground_truth.json (a query photo can
    contain several people; the label says which one);
  - rank gallery faces, keep the top 5 faces;
  - a result face is correct if it comes from a relevant photo AND overlaps
    the labelled relevant face with IoU >= 0.5;
  - Hit@5 = queries with at least one correct face in the top 5.

Usage:  python scripts/run_eval_trung.py [--methods lbp_histogram hsv_histogram]
Output: results/trung_dataset/
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from faceret.face import crop_box, detect_all_faces, imread  # noqa: E402
from faceret.paths import list_images  # noqa: E402
from methods import METHODS, get_method  # noqa: E402

TRUNG = ROOT.parent / "LeQuangTrung"
SOURCE_DIR, QUERY_DIR, GT = TRUNG / "source-image", TRUNG / "query-image", TRUNG / "ground_truth.json"
OUT = ROOT / "results" / "trung_dataset"
K, IOU = 5, 0.5


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def is_correct(face, query):
    """face = (image_name, box). Correct if it matches one labelled relevant face."""
    return any(face[0] == r["image"] and iou(face[1], r["bbox"]) >= IOU for r in query["relevant_faces"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    args = ap.parse_args()
    gt = json.loads(GT.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)

    # Detect every face once (shared by all methods).
    images = {p.name: imread(p) for p in list_images(SOURCE_DIR)}
    gallery = [(name, box) for name, img in images.items() for box in detect_all_faces(img)]
    n_rel = sum(len(q["relevant_faces"]) for q in gt["queries"])
    n_found = sum(any(is_correct(f, {"relevant_faces": [r]}) for f in gallery)
                  for q in gt["queries"] for r in q["relevant_faces"])
    print(f"{len(images)} source photos -> {len(gallery)} detected faces; "
          f"YuNet found {n_found}/{n_rel} labelled relevant faces")

    queries = [(q, imread(QUERY_DIR / q["query_image"])) for q in gt["queries"]]
    summary = []
    for name in args.methods:
        m = get_method(name)
        X = m.embed_many([m.preprocess_box(images[img], box) for img, box in gallery])
        rows = []
        for q, qimg in queries:
            s = m.similarity(m.embed(m.preprocess_box(qimg, q["query_bbox"])), X)
            top = [(gallery[i], float(s[i])) for i in np.argsort(-s)[:K]]
            n_ok = sum(is_correct(f, q) for f, _ in top)
            rows.append((q, top, n_ok))
        hits = sum(n > 0 for *_, n in rows)
        p5 = np.mean([n / K for *_, n in rows])
        summary.append((m, rows, hits, p5))
        print(f"{name:14s} Hit@5 = {hits}/{len(rows)}   (mean Precision@5 = {p5:.2f})")

        with open(OUT / f"top5_{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["person", "rank", "image", "box_x1y1x2y2", "score", "correct"])
            for q, top, _ in rows:
                for r, ((img, box), sc) in enumerate(top, 1):
                    w.writerow([q["person"], r, img, " ".join(map(str, box)), f"{sc:.4f}", int(is_correct((img, box), q))])

        # Visual grid: query face | top-5 face crops (green = correct, red = wrong)
        S = 110
        lines = []
        for (q, top, _), (_, qimg) in zip(rows, queries):
            tiles = [cv2.copyMakeBorder(crop_box(qimg, q["query_bbox"], S), 4, 4, 4, 20,
                                        cv2.BORDER_CONSTANT, value=(255, 255, 255))]
            for (img, box), sc in top:
                t = crop_box(images[img], box, S)
                color = (0, 170, 0) if is_correct((img, box), q) else (0, 0, 220)
                t = cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=color)
                cv2.putText(t, Path(img).stem[:14], (5, S - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                            (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(t)
            lines.append(np.hstack(tiles))
        cv2.imencode(".jpg", np.vstack(lines))[1].tofile(str(OUT / f"grid_{name}.jpg"))

    md = ["# Method 1 on Lê Quang Trung's dataset (his protocol, face-level, IoU >= 0.5)", "",
          f"{len(images)} source photos, {len(gallery)} faces detected by YuNet; "
          f"{n_found}/{n_rel} labelled relevant faces detected (an undetected face can never be retrieved).", "",
          "| Person | Query | " + " | ".join(f"{m.name} top-5 (correct/5)" for m, *_ in summary) + " |",
          "|---|---|" + "---|" * len(summary)]
    for i, q in enumerate(gt["queries"]):
        cells = []
        for m, rows, *_ in summary:
            _, top, n_ok = rows[i]
            cells.append(", ".join((f"**{Path(img).stem}**" if is_correct((img, box), q) else Path(img).stem)
                                   for (img, box), _ in top) + f" ({n_ok}/5)")
        md.append(f"| {q['person']} | {q['query_image']} | " + " | ".join(cells) + " |")
    md += ["", "| Method | Hit@5 | mean P@5 |", "|---|---|---|"]
    md += [f"| {m.describe()} | {h}/10 | {p:.2f} |" for m, _, h, p in summary]
    (OUT / "results_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()

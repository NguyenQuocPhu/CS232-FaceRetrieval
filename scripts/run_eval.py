"""Run every method on the 10 queries, save top-5, compute Hit@5 and write
results/results_table.md + per-method CSV + a visual grid per method.

Usage:  python scripts/run_eval.py [--methods lbp_histogram sface hsv_histogram]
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
from faceret.face import imread  # noqa: E402
from methods import METHODS, get_method  # noqa: E402
from faceret.paths import GROUND_TRUTH, QUERY_DIR, RESULTS, SEARCH_DIR  # noqa: E402
from faceret.retrieval import build_index, search_image  # noqa: E402

K = 5


def evaluate(method, gt):
    index = build_index(method)
    rows = []
    for q in gt["queries"]:
        top = search_image(method, index, QUERY_DIR / f"{q['query_id']}.jpg", k=K)
        rel = set(q["relevant_ids"])
        n_correct = sum(i in rel for i, _ in top)
        rows.append({"query_id": q["query_id"], "person": q["person"], "top5": top,
                     "n_correct": n_correct, "hit": int(n_correct > 0)})
    return rows


def save_grid(method_name, rows, gt):
    """One row per query: query image | top-5 (green border = correct, red = wrong)."""
    rel = {q["query_id"]: set(q["relevant_ids"]) for q in gt["queries"]}
    S = 110
    lines = []
    for r in rows:
        tiles = [cv2.copyMakeBorder(cv2.resize(imread(QUERY_DIR / f"{r['query_id']}.jpg"), (S, S)),
                                    4, 4, 4, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255))]
        for img_id, score in r["top5"]:
            t = cv2.resize(imread(SEARCH_DIR / f"{img_id}.jpg"), (S, S))
            color = (0, 170, 0) if img_id in rel[r["query_id"]] else (0, 0, 220)
            t = cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=color)
            cv2.putText(t, f"{img_id} {score:.2f}", (6, S - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        line = np.hstack(tiles)
        cv2.putText(line, r["query_id"], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
        lines.append(line)
    out = RESULTS / f"grid_{method_name}.jpg"
    ok, buf = cv2.imencode(".jpg", np.vstack(lines))
    buf.tofile(str(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    args = ap.parse_args()

    if not GROUND_TRUTH.exists():
        sys.exit("ground_truth.json missing: write the relevant IDs BEFORE evaluating.")
    gt = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))
    RESULTS.mkdir(exist_ok=True)

    all_res = {}
    for name in args.methods:
        m = get_method(name)
        rows = evaluate(m, gt)
        all_res[name] = (m, rows)
        with open(RESULTS / f"top5_{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["query_id", "rank", "image_id", "score", "correct"])
            relmap = {q["query_id"]: set(q["relevant_ids"]) for q in gt["queries"]}
            for r in rows:
                for rank, (i, s) in enumerate(r["top5"], 1):
                    w.writerow([r["query_id"], rank, i, f"{s:.4f}", int(i in relmap[r["query_id"]])])
        save_grid(name, rows, gt)
        hits = sum(r["hit"] for r in rows)
        p5 = np.mean([r["n_correct"] / K for r in rows])
        print(f"{name:12s} Hit@5 = {hits}/10   (mean Precision@5 = {p5:.2f})")

    # Markdown table
    md = ["# Results (top-5, Hit@5)", "",
          f"Criterion: {gt['criterion']}", "",
          "Correct results are marked with **bold**; `n/5` = number of correct images in the top 5.", ""]
    header = "| Query | Person | Relevant IDs | " + " | ".join(
        f"{n} top-5" for n in all_res) + " |"
    md += [header, "|" + "---|" * (3 + len(all_res))]
    for qi, q in enumerate(gt["queries"]):
        rel = set(q["relevant_ids"])
        cells = []
        for name, (_, rows) in all_res.items():
            r = rows[qi]
            ids = ", ".join(f"**{i}**" if i in rel else i for i, _ in r["top5"])
            cells.append(f"{ids} ({r['n_correct']}/5)")
        md.append(f"| {q['query_id']} | {q['person']} | {', '.join(q['relevant_ids'])} | " + " | ".join(cells) + " |")
    md += ["", "| Method | Hit@5 | mean P@5 |", "|---|---|---|"]
    for name, (m, rows) in all_res.items():
        md.append(f"| {m.describe()} | {sum(r['hit'] for r in rows)}/10 | "
                  f"{np.mean([r['n_correct'] / K for r in rows]):.2f} |")
    (RESULTS / "results_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", RESULTS / "results_table.md")


if __name__ == "__main__":
    main()

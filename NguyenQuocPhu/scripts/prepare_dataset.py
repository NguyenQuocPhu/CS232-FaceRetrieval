"""Build the 50-image search set + 10 queries from an extracted LFW folder and
write data/sources.csv and data/ground_truth.json.

Ground truth is written HERE, before any method is run (see run_eval.py, which
refuses to run without it). Similarity criterion: SAME PERSON (identity).
A search image is relevant for a query iff it shows the same person.

Usage:  python scripts/prepare_dataset.py <path/to/lfw>   (folder containing Name/Name_0001.jpg)
"""
import csv
import json
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from faceret.face import detect_main_face, imread  # noqa: E402
from faceret.paths import DATA, GROUND_TRUTH, QUERY_DIR, SEARCH_DIR, SOURCES_CSV  # noqa: E402

# 10 identities: 5 men, 5 women, varied skin tone / age. Serena & Venus
# Williams are sisters -> deliberately hard pair for any method.
PEOPLE = [
    "George_W_Bush", "Colin_Powell", "Junichiro_Koizumi", "Vladimir_Putin", "Hugo_Chavez",
    "Serena_Williams", "Venus_Williams", "Laura_Bush", "Jennifer_Capriati", "Gloria_Macapagal_Arroyo",
]
PER_PERSON_SEARCH = 5
SEED = 232

LFW_URL = "http://vis-www.cs.umass.edu/lfw/"
LICENSE = ("No explicit license. LFW images were collected from news websites; "
           "used here only for non-commercial academic coursework. Cite: Huang et al., "
           "'Labeled Faces in the Wild', UMass Amherst TR 07-49, 2007.")


def main(lfw: Path):
    if GROUND_TRUTH.exists():
        sys.exit(f"{GROUND_TRUTH} already exists - refusing to overwrite the frozen ground truth.")
    rng = random.Random(SEED)
    for d in (SEARCH_DIR, QUERY_DIR):
        d.mkdir(parents=True, exist_ok=True)

    rows, gt_queries = [], []
    for pi, person in enumerate(PEOPLE, start=1):
        files = sorted((lfw / person).glob("*.jpg"))
        rng.shuffle(files)
        # keep only images where YuNet finds a face, so both methods get a real face crop
        chosen = []
        for f in files:
            if detect_main_face(imread(f)) is not None:
                chosen.append(f)
                if len(chosen) == PER_PERSON_SEARCH + 1:
                    break
        assert len(chosen) == PER_PERSON_SEARCH + 1, person
        pid = f"P{pi:02d}"
        relevant = []
        for k, f in enumerate(chosen[:PER_PERSON_SEARCH], start=1):
            img_id = f"{pid}_{k:02d}"
            shutil.copy2(f, SEARCH_DIR / f"{img_id}.jpg")
            relevant.append(img_id)
            rows.append([img_id, "search", person.replace("_", " "), pid, f"lfw/{person}/{f.name}", LFW_URL, LICENSE])
        qid = f"Q{pi:02d}"
        qf = chosen[-1]
        shutil.copy2(qf, QUERY_DIR / f"{qid}.jpg")
        rows.append([qid, "query", person.replace("_", " "), pid, f"lfw/{person}/{qf.name}", LFW_URL, LICENSE])
        gt_queries.append({"query_id": qid, "person": person.replace("_", " "), "relevant_ids": relevant})

    with open(SOURCES_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "split", "person", "person_id", "original_file", "source_url", "license"])
        w.writerows(rows)

    gt = {
        "criterion": "same person (identity). A search image is relevant iff it shows the same person as the query.",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "note": "Written before running any retrieval method. Query images are NOT in the search set.",
        "queries": gt_queries,
    }
    GROUND_TRUTH.write_text(json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"search: {len(list(SEARCH_DIR.glob('*.jpg')))} images, queries: {len(gt_queries)}")
    print("wrote", SOURCES_CSV, "and", GROUND_TRUTH)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

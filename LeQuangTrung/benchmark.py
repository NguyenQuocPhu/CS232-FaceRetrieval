"""Measure face-level Hit@5 from ground_truth.json, source-image and query-image."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "source-image"
QUERY = BASE / "query-image"
DATA = BASE / "index-data"
MODEL_REPO = "MonsterMMORPG/tools"
MODEL_REVISION = "2cc250d767e22019bef3ae1aefaa1ad8a73ef64c"
DEVICE = "cuda"


def configure_device(description=__doc__):
    """Select the execution device once, before either entry point loads models."""
    global DEVICE
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--cpu", action="store_true",
                        help="Run both face models on CPU only; no CUDA or GPU required.")
    args = parser.parse_args()
    DEVICE = "cpu" if args.cpu else "cuda"
    print(f"Inference device: {DEVICE.upper()}", flush=True)


def read_image(path):
    """Decode by file contents; apply camera orientation before detecting faces."""
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))[:, :, ::-1].copy()


def image_paths(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            try:
                with Image.open(path) as im:
                    im.verify()
                yield path
            except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
                print(f"Skipping unreadable/non-image file: {path.name}")


@lru_cache(maxsize=1)
def models():
    import onnxruntime as ort
    import onnx
    from huggingface_hub import hf_hub_download
    from insightface.model_zoo.retinaface import RetinaFace
    from insightface.model_zoo.arcface_onnx import ArcFaceONNX

    options = ort.SessionOptions()
    if DEVICE == "cpu":
        providers = ["CPUExecutionProvider"]
        options.intra_op_num_threads = min(8, os.cpu_count() or 1)
    else:
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("CUDA is unavailable. Run with --cpu, or install requirements.txt for GPU support.")
        # CPU mode never loads the CUDA libraries or requests a CUDA session.
        ort.preload_dlls(directory="")
        providers = [("CUDAExecutionProvider", {
            "device_id": 0,
            "gpu_mem_limit": 2 * 1024**3,  # Per session; two models share the GPU.
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "cudnn_conv_use_max_workspace": "0",
        })]
    loaded = []
    for name in ("scrfd_10g_bnkps.onnx", "glintr100.onnx"):
        path = hf_hub_download(MODEL_REPO, name, revision=MODEL_REVISION,
                               cache_dir=DATA / "models", token=os.getenv("HF_TOKEN"))
        if name.startswith("scrfd"):
            graph = onnx.load(path)
            # This export accepts dynamic input sizes but labels its outputs
            # with 640px counts. Correct metadata for multiscale inference.
            for output in graph.graph.output:
                output.type.tensor_type.shape.dim[0].dim_param = f"anchors_{output.name}"
            session = ort.InferenceSession(graph.SerializeToString(), sess_options=options, providers=providers)
            model = RetinaFace(model_file=path, session=session)
        else:
            session = ort.InferenceSession(path, sess_options=options, providers=providers)
            model = ArcFaceONNX(model_file=path, session=session)
        if DEVICE == "cuda" and "CUDAExecutionProvider" not in model.session.get_providers():
            raise RuntimeError("CUDA could not start. Run with --cpu, or check your GPU installation.")
        loaded.append(model)
    detector, recognizer = loaded
    detector.prepare(ctx_id=0, input_size=(1280, 1280), det_thresh=0.5)
    recognizer.prepare(ctx_id=0)
    return detector, recognizer


def analyze(image):
    from insightface.utils.face_align import norm_crop

    detector, recognizer = models()
    detections = [detector.detect(image, input_size=(size, size), max_num=0)
                  for size in (320, 640, 1280)]
    boxes = np.concatenate([b for b, _ in detections])
    if not len(boxes):
        return []
    landmarks = np.concatenate([k for b, k in detections if len(b)])
    keep = detector.nms(boxes)
    boxes, landmarks = boxes[keep], landmarks[keep]
    faces = []
    height, width = image.shape[:2]
    for box, points in zip(boxes, landmarks if landmarks is not None else []):
        x1, y1 = np.maximum(np.floor(box[:2]), 0).astype(int)
        x2, y2 = np.minimum(np.ceil(box[2:4]), [width, height]).astype(int)
        if x2 <= x1 or y2 <= y1:
            continue
        # Display the exact detector box. Align its landmarks to the model's
        # expected 112px input before embedding (same preprocessing for queries).
        aligned = norm_crop(image, landmark=points, image_size=112)
        embedding = recognizer.get_feat(aligned).reshape(-1).astype(np.float32)
        length = np.linalg.norm(embedding)
        if not np.isfinite(length) or length == 0:
            raise RuntimeError("Model returned an invalid embedding")
        faces.append({"bbox": [int(x1), int(y1), int(x2), int(y2)],
                      "embedding": embedding / length})
    return sorted(faces, key=lambda f: (f["bbox"][0], f["bbox"][1]))


def iou(a, b):
    """Intersection over union of two [left, top, right, bottom] boxes."""
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap)


def main():
    configure_device(__doc__)
    cases = json.loads((BASE / "ground_truth.json").read_text())["queries"]
    if not cases:
        raise SystemExit("No labeled queries in ground_truth.json.")
    paths = list(image_paths(SOURCE))
    names = {p.relative_to(SOURCE).as_posix() for p in paths}
    for case in cases:
        if not (QUERY / case["query_image"]).is_file():
            raise SystemExit(f"Missing query image: {case['query_image']}")
        if not case["relevant_faces"]:
            raise SystemExit(f"No relevant faces labeled for {case['person']}")
        for label in case["relevant_faces"]:
            if label["image"] not in names:
                raise SystemExit(f"Missing source image: {label['image']}")

    gallery = []
    vectors = []
    for path in paths:
        for face in analyze(read_image(path)):
            gallery.append((path.relative_to(SOURCE).as_posix(), face["bbox"]))
            vectors.append(face["embedding"])
    if not paths:
        raise SystemExit("No source images found.")
    embeddings = np.asarray(vectors, dtype=np.float32)
    print(f"Gallery: {len(gallery)} faces in {len(paths)} images", flush=True)

    hits = 0
    matched_total = 0
    full_top_fives = 0
    query_faces = {}
    for case in cases:
        name = case["query_image"]
        if name not in query_faces:
            query_faces[name] = analyze(read_image(QUERY / name))
        target = case["query_bbox"]
        face = max(query_faces[name], key=lambda f: iou(f["bbox"], target), default=None)
        if face is None or iou(face["bbox"], target) < 0.5:
            print(f"{case['person']} ({name}): MISS (query face undetected)")
            continue

        # Both models' inputs use the same pipeline; normalized vectors give cosine by dot product.
        order = np.argsort(-(embeddings @ face["embedding"]), kind="stable")[:5] if gallery else []
        labels = case["relevant_faces"]
        remaining = set(range(len(labels)))
        print(f"{case['person']} ({name})")
        for rank, idx in enumerate(order, 1):
            image, box = gallery[idx]
            candidates = [(iou(labels[i]["bbox"], box), i) for i in remaining
                          if labels[i]["image"] == image]
            overlap, label = max(candidates, default=(0, None))
            matched = overlap >= 0.5
            if matched:
                remaining.remove(label)
            print(f"  {rank}. {image} {box} {'MATCH' if matched else 'MISS'}")
        count = len(labels) - len(remaining)
        hits += count > 0
        full_top_fives += count == 5
        matched_total += count
        print(f"  Retrieved {count}/{len(labels)} labeled faces")
        for i in sorted(remaining):
            print(f"  Missing: {labels[i]['image']} {labels[i]['bbox']}")
    total_labels = sum(len(case["relevant_faces"]) for case in cases)
    print(f"Hit@5 (at least one match): {hits}/{len(cases)} = {hits / len(cases):.2%}")
    print(f"Queries with five correct results: {full_top_fives}/{len(cases)}")
    print(f"Recall@5 (pooled): {matched_total}/{total_labels} = {matched_total / total_labels:.2%}")


if __name__ == "__main__":
    main()

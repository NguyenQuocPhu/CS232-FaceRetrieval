"""Build the local face index. Shared image/model helpers are also used by app.py."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import sqlite_vec

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "source-image"
QUERY = BASE / "query-image"
DATA = BASE / "index-data"
DB = DATA / "faces.sqlite3"
MODEL_REPO = "MonsterMMORPG/tools"
MODEL_REVISION = "2cc250d767e22019bef3ae1aefaa1ad8a73ef64c"
MODEL_ID = f"{MODEL_REPO}@{MODEL_REVISION}:scrfd10g-glintr100:320-640-1280:v2"
MODEL_LOCK = threading.Lock()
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


def jpeg(image):
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise ValueError("Could not encode image")
    return encoded.tobytes()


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

    with MODEL_LOCK:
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
                          "confidence": float(box[4]), "embedding": embedding / length,
                          "crop": jpeg(image[y1:y2, x1:x2])})
        return sorted(faces, key=lambda f: (f["bbox"][0], f["bbox"][1]))


def connect(path=DB):
    connection = sqlite3.connect(str(path))
    connection.enable_load_extension(True)
    sqlite_vec.load(connection)
    connection.enable_load_extension(False)
    connection.row_factory = sqlite3.Row
    return connection


def search(embedding, limit=10):
    if not DB.exists():
        raise ValueError("No index yet. Run index.py first.")
    connection = connect()
    try:
        if connection.execute("SELECT value FROM metadata WHERE key='model'").fetchone()[0] != MODEL_ID:
            raise ValueError("Models changed. Run index.py again.")
        rows = connection.execute("""
            SELECT f.id, f.source_id, f.bbox, s.name, v.distance
            FROM vectors v JOIN faces f ON f.id=v.rowid JOIN sources s ON s.id=f.source_id
            WHERE v.embedding MATCH ? AND k = ? ORDER BY v.distance
        """, (np.asarray(embedding, dtype=np.float32).tobytes(), limit)).fetchall()
        return [{"id": r["id"], "source_id": r["source_id"], "name": r["name"],
                 "bbox": json.loads(r["bbox"]), "score": round(1 - r["distance"], 4)} for r in rows]
    finally:
        connection.close()


def main(progress=None):
    DATA.mkdir(parents=True, exist_ok=True)
    paths = list(image_paths(SOURCE))
    if not paths:
        raise SystemExit(f"No readable images in {SOURCE}. Existing index was kept.")
    if progress:
        progress(0, len(paths), 0, "Loading face models…")
    # Publish only a complete build; running apps never read a half-built index.
    descriptor, temporary = tempfile.mkstemp(prefix="build-", suffix=".sqlite3", dir=DATA)
    os.close(descriptor)
    connection = connect(temporary)
    try:
        connection.executescript("""
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE sources (id INTEGER PRIMARY KEY, name TEXT, original BLOB);
            CREATE TABLE faces (id INTEGER PRIMARY KEY, source_id INTEGER, bbox TEXT,
                                confidence REAL, crop BLOB);
            CREATE VIRTUAL TABLE vectors USING vec0(embedding float[512] distance_metric=cosine);
        """)
        connection.execute("INSERT INTO metadata VALUES ('model', ?)", (MODEL_ID,))
        face_count = 0
        for i, path in enumerate(paths, 1):
            image = read_image(path)
            faces = analyze(image)
            source_id = connection.execute("INSERT INTO sources(name, original) VALUES (?, ?)",
                                           (str(path.relative_to(SOURCE)), jpeg(image))).lastrowid
            for face in faces:
                face_id = connection.execute(
                    "INSERT INTO faces(source_id,bbox,confidence,crop) VALUES (?,?,?,?)",
                    (source_id, json.dumps(face["bbox"]), face["confidence"], face["crop"])).lastrowid
                connection.execute("INSERT INTO vectors(rowid, embedding) VALUES (?, ?)",
                                   (face_id, face["embedding"].tobytes()))
            face_count += len(faces)
            print(f"[{i}/{len(paths)}] {path.name}: {len(faces)} faces", flush=True)
            if progress:
                progress(i, len(paths), face_count, path.name)
        connection.commit()
        connection.close()
        os.replace(temporary, DB)
        print(f"Ready: {face_count} faces from {len(paths)} images → {DB}")
        return {"images": len(paths), "faces": face_count}
    finally:
        connection.close()
        Path(temporary).unlink(missing_ok=True)


if __name__ == "__main__":
    configure_device()
    main()

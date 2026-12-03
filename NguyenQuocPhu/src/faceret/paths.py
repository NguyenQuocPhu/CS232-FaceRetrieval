from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
SEARCH_DIR = DATA / "search"
QUERY_DIR = DATA / "queries"
GROUND_TRUTH = DATA / "ground_truth.json"
SOURCES_CSV = DATA / "sources.csv"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

YUNET = MODELS / "face_detection_yunet_2023mar.onnx"
SFACE = MODELS / "face_recognition_sface_2021dec.onnx"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder: Path):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)

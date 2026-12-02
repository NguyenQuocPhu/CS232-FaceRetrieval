"""Download YuNet (face detector) and SFace (face recognizer) from OpenCV Zoo.
Both are Apache-2.0. Total ~39 MB."""
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from faceret.paths import MODELS, SFACE, YUNET  # noqa: E402

BASE = "https://github.com/opencv/opencv_zoo/raw/main/models/"
FILES = {
    YUNET: BASE + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    SFACE: BASE + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

MODELS.mkdir(exist_ok=True)
for dst, url in FILES.items():
    if dst.exists():
        print("exists:", dst.name)
        continue
    print("downloading", url)
    urllib.request.urlretrieve(url, dst)
    print("  ->", dst, dst.stat().st_size, "bytes")

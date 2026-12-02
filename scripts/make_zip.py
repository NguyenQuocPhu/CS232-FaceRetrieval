"""Build the submission ZIP: dist/CS232_FaceRetrieval.zip
Contains source, README, 50 search images + 10 queries with sources.csv,
ground truth, and results. Excludes .venv and the ONNX models (downloaded by
scripts/download_models.py, ~39 MB)."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["README.md", "requirements.txt", "demo.py", "CONTRIBUTING.md", "src", "methods", "scripts", "tests", "data", "results"]
out = ROOT / "dist" / "CS232_FaceRetrieval.zip"
out.parent.mkdir(exist_ok=True)

n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for item in INCLUDE:
        p = ROOT / item
        files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
        for f in files:
            if "__pycache__" in f.parts:
                continue
            z.write(f, Path("CS232_FaceRetrieval") / f.relative_to(ROOT))
            n += 1
print(f"wrote {out} ({n} files, {out.stat().st_size / 1e6:.1f} MB)")

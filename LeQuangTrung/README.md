# Face retrieval

Two Python source files: `index.py` builds the index and contains the shared model
helpers; `app.py` serves the desktop interface. All paths are relative to these
files, so the commands work from any working directory.

## Setup

From the repository root, with [uv](https://docs.astral.sh/uv/) installed:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r LeQuangTrung/requirements.txt
source .venv/bin/activate
```

The default mode targets an NVIDIA GPU. The dependencies include CUDA runtime
libraries; an NVIDIA driver is required for GPU mode. GPU initialization failures
are reported instead of silently switching the models to CPU.

For a CPU-only machine, install `LeQuangTrung/requirements-cpu.txt` instead of
`LeQuangTrung/requirements.txt` in the setup command. This installs the CPU runtime
without NVIDIA CUDA packages. Use only one requirements variant per environment:
`onnxruntime` and `onnxruntime-gpu` share the same Python module.

## Run

1. Put source photos in `LeQuangTrung/source-image/`.
2. Put query photos in `LeQuangTrung/query-image/`.
3. Run:

```bash
python LeQuangTrung/index.py
python LeQuangTrung/app.py
```

To run entirely on CPU, add `--cpu` to each command:

```bash
python LeQuangTrung/index.py --cpu
python LeQuangTrung/app.py --cpu
```

`--cpu` also works with the existing GPU environment. CPU mode uses the same
models, detection scales, and embeddings, so existing indexes work across both
modes without rebuilding. It requires no VRAM, but inference is slower. Stop a
running app before restarting it with a different mode.

Open **http://127.0.0.1:8000**. Select a single face by clicking its bounding box
or thumbnail, then click **Predict →**. Hover or keyboard-focus a result to view
the full source photo. Navigate query photos with the bottom bar. The upload
button saves additional queries; **Refresh folders** discovers files added on disk.

JPEG, PNG, WebP, and other Pillow-supported formats are decoded by their contents,
regardless of extension or capitalization. Camera EXIF rotation is applied.
For animated/multipage files, only the first frame/page is used. Browser uploads
are limited to 30 MB per file and saved as normalized JPEGs.

Click **Index** in the app after adding, changing, or deleting source photos
(or rerun `index.py`). The button rebuilds from scratch using the app's CPU or GPU
mode, shows progress, and refreshes the face count when finished. Only one
app-triggered build can run at a time; refreshing the page reconnects to its progress.
The indexer rebuilds
the index in a temporary file, then atomically replaces the previous database.
An unsuccessful build keeps the previous index. Refresh the app after a command-line rebuild.
Images with no detected faces contribute no retrieval candidates.

## Models and storage

- Detector: **SCRFD-10GF**, at 320, 640, and 1280 pixels to cover close-up portraits
  and small faces in group photos, with non-maximum suppression to remove duplicates.
- Embeddings: **ArcFace ResNet100 / Glint360K** (`glintr100`, antelopev2), 512 dimensions.
- Display crops use the detector bounding boxes. Embedding inputs use the model's
  five-landmark alignment to 112 × 112, consistently for source and query faces.
- Vector database: **SQLite + sqlite-vec**, with exact cosine nearest-neighbor search.
  Scores indicate similarity, not identity probabilities. Results rank face crops;
  multiple crops from one source photo may appear.
- `index-data/faces.sqlite3` holds vectors, crop coordinates, crop images, and full
  normalized source photos. `index-data/models/` holds the Hugging Face cache.

The two ONNX weights download on first use from the pinned
[Hugging Face model mirror](https://huggingface.co/MonsterMMORPG/tools/tree/2cc250d767e22019bef3ae1aefaa1ad8a73ef64c).
Subsequent runs reuse local files. Downloads are public; if authentication is
needed, set `HF_TOKEN` in the environment. No token is stored in source code.

[InsightFace](https://github.com/deepinsight/insightface/tree/master/python-package)
specifies that its pretrained models are for non-commercial research use.
## Benchmark

From the repository root with the project environment active, run
`python LeQuangTrung/benchmark.py` (or add `--cpu`). The runner reads
`ground_truth.json`, embeds every detected source face in memory, and evaluates
each labeled query face against the complete gallery. It uses the project's
model weights and does not require a running app or a prebuilt SQLite index.

A query is a hit when any of its top five face crops has the labeled source
filename and at least 0.5 intersection over union with a relevant face box.
The same overlap threshold selects the query face. An undetected query face
counts as a miss. Hit@5 is the fraction of labeled queries with a hit.

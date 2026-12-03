"""Demo: query the 50-image search set with any face image.

  Web UI : python demo.py                      (opens http://127.0.0.1:7860)
  CLI    : python demo.py --cli path/to/img.jpg [--method lbp_histogram|sface|hsv_histogram|all]
"""
import argparse
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "src")]
sys.stdout.reconfigure(encoding="utf-8")  # Vietnamese messages on Windows console
import cv2  # noqa: E402

from faceret.face import detect_main_face, imread  # noqa: E402
from methods import METHODS, get_method  # noqa: E402
from faceret.paths import SEARCH_DIR  # noqa: E402
from faceret.retrieval import build_index, search  # noqa: E402

_cache = {}


def get(name):
    if name not in _cache:
        m = get_method(name)
        _cache[name] = (m, build_index(m))
    return _cache[name]


def query(path, name, k=5):
    m, index = get(name)
    q = m.embed(m.preprocess(imread(path)))
    return search(m, index, q, k=k, exclude_id=Path(path).stem)


def cli(path, method):
    names = list(METHODS) if method == "all" else [method]
    if detect_main_face(imread(path)) is None:
        print("! Không phát hiện được khuôn mặt -> dùng center crop")
    for n in names:
        print(f"\n[{get(n)[0].describe()}]")
        for rank, (i, s) in enumerate(query(path, n), 1):
            print(f"  {rank}. {i}  score={s:.4f}")


def ui():
    import gradio as gr

    def run(img_path, name):
        if img_path is None:
            return None, None, "Hãy chọn một ảnh."
        img = imread(img_path)
        note = "Phát hiện được khuôn mặt." if detect_main_face(img) is not None else \
            "Không phát hiện được khuôn mặt -> dùng center crop (kết quả có thể kém)."
        face = get(name)[0].preprocess(img)
        face = face if face.ndim == 2 else cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        res = query(img_path, name)
        gallery = [(str(SEARCH_DIR / f"{i}.jpg"), f"{i}  ({s:.3f})") for i, s in res]
        return face, gallery, note

    with gr.Blocks(title="CS232 Face Retrieval") as app:
        gr.Markdown("## CS232 – Truy vấn ảnh khuôn mặt (tiêu chí: cùng một người)\n"
                    "Tải ảnh lên, chọn phương pháp, xem top-5 ảnh giống nhất trong 50 ảnh.")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="filepath", label="Ảnh truy vấn")
                meth = gr.Radio(list(METHODS), value="lbp_histogram", label="Phương pháp")
                btn = gr.Button("Tìm kiếm", variant="primary")
                face = gr.Image(label="Ảnh mặt sau tiền xử lý (input của phương pháp đã chọn)", height=160)
                note = gr.Markdown()
            gal = gr.Gallery(label="Top-5", columns=5, height=300)
        btn.click(run, [inp, meth], [face, gal, note])
    app.launch()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", metavar="IMAGE")
    ap.add_argument("--method", default="all", choices=list(METHODS) + ["all"])
    a = ap.parse_args()
    cli(a.cli, a.method) if a.cli else ui()

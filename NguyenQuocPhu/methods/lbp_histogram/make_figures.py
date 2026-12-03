"""Illustration figures for the report / video -> methods/lbp_histogram/example/
    1_pipeline.png   the 4 steps on query Q01
    2_one_pixel.png  how one pixel becomes one LBP code (real pixel values)
    3_top5_Q01.png   top-5 for Q01 with chi-square distances

Usage:  python methods/lbp_histogram/make_figures.py   (needs: pip install matplotlib)
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from faceret.face import detect_main_face, imread  # noqa: E402
from faceret.paths import QUERY_DIR, SEARCH_DIR, list_images  # noqa: E402
from methods.lbp_histogram.method import NEIGHBOURS, LBPHistogram  # noqa: E402

OUT = Path(__file__).parent / "example"
OUT.mkdir(exist_ok=True)
m = LBPHistogram()
G, S = m.grid, m.size

# ---------- 1. pipeline ----------
img = imread(QUERY_DIR / "Q01.jpg")
x, y, w, h = [int(v) for v in detect_main_face(img)[:4]]
gray = m.preprocess(img)
code = m.lbp_codes(gray)
fig, ax = plt.subplots(1, 5, figsize=(17, 3.8))
ax[0].imshow(img[..., ::-1])
ax[0].add_patch(Rectangle((x, y), w, h, fill=False, ec="lime", lw=2))
ax[0].set_title("① Ảnh gốc + khung mặt (YuNet)")
ax[1].imshow(gray, cmap="gray")
ax[1].set_title("② Cắt, resize 112×112, ảnh xám")
ax[2].imshow(code, cmap="nipy_spectral")
ax[2].set_title("③ Ảnh mã LBP (0–255)")
ax[3].imshow(code, cmap="nipy_spectral")
for k in range(1, G):
    ax[3].axhline(k * S / G, c="w", lw=1.5)
    ax[3].axvline(k * S / G, c="w", lw=1.5)
ax[3].add_patch(Rectangle((S / G - .5, S / G - .5), S / G, S / G, fill=False, ec="red", lw=3))
ax[3].set_title(f"④ Chia lưới {G}×{G} = {G * G} ô")
cell = code[S // G:2 * S // G, S // G:2 * S // G]
ax[4].bar(range(256), np.bincount(cell.ravel(), minlength=256), width=1.0, color="tab:red")
ax[4].set_xlim(0, 256)
ax[4].set_xlabel("mã LBP")
ax[4].set_ylabel("số pixel")
ax[4].set_title(f"⑤ Histogram ô đỏ (vùng mắt)\n→ {G * G} ô × 256 = {G * G * 256} số")
for a in ax[:4]:
    a.axis("off")
plt.tight_layout()
plt.savefig(OUT / "1_pipeline.png", dpi=110)
plt.close()

# ---------- 2. one pixel -> one code ----------
cy, cx = 40, 38
patch = gray[cy - 1:cy + 2, cx - 1:cx + 2].astype(int)
bits = [int(patch[1 + dy, 1 + dx] >= patch[1, 1]) for dy, dx in NEIGHBOURS]
val = sum(b << k for k, b in enumerate(bits))
assert val == code[cy, cx]
fig, ax = plt.subplots(1, 2, figsize=(8, 4.4))
for a, show_values, title in [(ax[0], True, f"Độ sáng 3×3 quanh pixel ({cy},{cx})"),
                              (ax[1], False, "So với tâm: ≥ → 1, < → 0")]:
    a.set_xlim(0, 3)
    a.set_ylim(3, 0)
    a.set_xticks([])
    a.set_yticks([])
    a.set_title(title)
    for r in range(3):
        for c in range(3):
            a.add_patch(Rectangle((c, r), 1, 1, fill=(r, c) == (1, 1), fc="#ffe9a8", ec="k"))
            if show_values:
                txt = str(patch[r, c])
            elif (r, c) == (1, 1):
                txt = "tâm"
            else:
                txt = str(bits[NEIGHBOURS.index((r - 1, c - 1))])
            a.text(c + .5, r + .5, txt, ha="center", va="center", fontsize=16)
fig.text(0.5, 0.04, "Đọc theo chiều kim đồng hồ từ góc trên-trái: "
         f"{''.join(map(str, bits))} (bit 0 trước) → mã LBP = {val}", ha="center", fontsize=10.5)
plt.tight_layout(rect=(0, 0.1, 1, 1))
plt.savefig(OUT / "2_one_pixel.png", dpi=110)
plt.close()

# ---------- 3. top-5 for Q01 ----------
paths = list_images(SEARCH_DIR)
ids = [p.stem for p in paths]
grays = [m.preprocess(imread(p)) for p in paths]
X = m.embed_many(grays)
dist = -m.similarity(m.embed(gray), X)          # chi-square distance, smaller = closer
top5 = np.argsort(dist)[:5]
fig, ax = plt.subplots(1, 6, figsize=(17, 3.6))
ax[0].imshow(gray, cmap="gray")
ax[0].set_title("Query Q01\n(George W Bush)")
ax[0].axis("off")
for k, i in enumerate(top5, 1):
    ok = ids[i].startswith("P01")
    ax[k].imshow(grays[i], cmap="gray")
    ax[k].axis("off")
    ax[k].set_title(f"#{k} {ids[i]}  χ²={dist[i]:.3f}\n{'✓ cùng người' if ok else '✗ người khác'}",
                    color="green" if ok else "red")
plt.tight_layout()
plt.savefig(OUT / "3_top5_Q01.png", dpi=110)
plt.close()
print("wrote figures to", OUT)

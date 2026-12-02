# CS232 – Truy vấn ảnh khuôn mặt (Face Image Retrieval)

**Đề tài:** Cho một ảnh khuôn mặt, tìm trong bộ 50 ảnh những ảnh **của cùng một người**.
So sánh hai cách biểu diễn ảnh: **color histogram** (đặc trưng cổ điển) và **deep face embedding**.

**Thành viên**

| Thành viên | MSSV | Phụ trách |
|---|---|---|
| Nguyễn Quốc Phú | `<MSSV>` | Phương pháp 1 – Color histogram (`methods/color_histogram/`) |
| Lê Quang Trung (@lqtrng) | `<MSSV>` | Phương pháp 2 – Deep embedding (`methods/deep_embedding/`) |

Hạn nộp: 23:59 thứ Bảy 05/12/2026. Mỗi người làm trong folder của mình — quy trình nhóm: [CONTRIBUTING.md](CONTRIBUTING.md).

---

## 1. Nhu cầu và tiêu chí tương đồng

- **Nhu cầu thực tế:** tìm lại các ảnh của một người trong kho ảnh (ví dụ gom ảnh theo người trong album, tìm ảnh một nhân vật trong kho ảnh báo chí).
- **Tiêu chí “tương đồng”:** *cùng danh tính (cùng một người)*. Một ảnh trong search set là **đúng (relevant)** với query nếu và chỉ nếu đó là cùng người với ảnh query — không xét biểu cảm, góc chụp, phông nền, quần áo.

## 2. Dữ liệu

- **Search set:** 50 ảnh = 10 người × 5 ảnh (`data/search/P01_01.jpg … P10_05.jpg`, `Pxx` = mã người).
- **Queries:** 10 ảnh, mỗi người 1 ảnh **khác** với 5 ảnh trong search set (`data/queries/Q01.jpg … Q10.jpg`). Vì query không nằm trong search set nên không có ảnh trùng; code vẫn loại ảnh query khỏi kết quả nếu demo với một ảnh có trong search set.
- 10 người: George W Bush, Colin Powell, Junichiro Koizumi, Vladimir Putin, Hugo Chavez, Serena Williams, Venus Williams, Laura Bush, Jennifer Capriati, Gloria Macapagal Arroyo (5 nam, 5 nữ; **Serena & Venus là chị em** → cặp khó có chủ đích).
- **Nguồn & giấy phép:** trích từ bộ **Labeled Faces in the Wild (LFW)**, http://vis-www.cs.umass.edu/lfw/ (tải qua mirror figshare của scikit-learn). LFW **không có license tường minh** (ảnh gốc lấy từ báo điện tử); chỉ dùng cho mục đích học thuật phi thương mại. Trích dẫn: G. B. Huang, M. Ramesh, T. Berg, E. Learned-Miller, *Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments*, UMass Amherst TR 07-49, 2007.
  Chi tiết từng ảnh (file gốc, nguồn, license): `data/sources.csv`.
- Ảnh được chọn ngẫu nhiên (seed 232) trong số ảnh mà bộ dò mặt YuNet tìm được khuôn mặt — `scripts/prepare_dataset.py`.

## 3. Ground truth (ghi TRƯỚC khi chạy so sánh)

`data/ground_truth.json` liệt kê ID ảnh đúng cho từng query (5 ảnh cùng người). File được tạo bởi `prepare_dataset.py` và **commit vào git trước khi chạy bất kỳ phương pháp nào** (commit đầu tiên `Dataset … and frozen ground truth`; `git log` chứng minh thứ tự). Script tự từ chối ghi đè ground truth, và `run_eval.py` từ chối chạy nếu thiếu file này.

## 4. Pipeline chung

```
ảnh ──► YuNet (dò mặt + 5 điểm mốc) ──► căn chỉnh về mặt 112×112 ──► [Phương pháp] ──► vector
                                                                      │
query vector ──► so độ tương đồng với 50 vector ──► sắp xếp ──► loại chính ảnh query ──► top-5
```

- **Cùng một bước tiền xử lý** cho cả hai phương pháp (dò mặt bằng YuNet, căn chỉnh theo mắt/mũi/miệng về 112×112) → so sánh công bằng, khác biệt chỉ nằm ở **cách biểu diễn**.
- Interface chung: mỗi phương pháp là một class con của `RetrievalMethod` (`src/faceret/base.py`), chỉ bắt buộc viết `embed(face) -> vector`; `similarity(q, X)` mặc định là cosine, phương pháp nào cần metric khác thì override (color histogram dùng histogram intersection). Index, search, đánh giá dùng chung (`src/faceret/retrieval.py`).

### Phương pháp 1 – Color histogram (Nguyễn Quốc Phú) · [`methods/color_histogram/`](methods/color_histogram/)
- Chuyển mặt đã căn chỉnh sang **HSV**, histogram 2 chiều **H×S = 16×8 bin**, bỏ kênh V (độ sáng) để bớt nhạy với ánh sáng.
- **Lưới 2×2**: tính histogram cho 4 ô (trên-trái, trên-phải, …) rồi nối lại → giữ một chút thông tin vị trí (tóc ở trên, da ở giữa, miệng/râu ở dưới). Vector 4 × 128 = 512 chiều, mỗi ô chuẩn hoá L1.
- Độ tương đồng: **histogram intersection** Σ min(q, x).

### Phương pháp 2 – Deep face embedding (Lê Quang Trung) · [`methods/deep_embedding/`](methods/deep_embedding/)
- Bản hiện tại (placeholder để pipeline chạy hết): **SFace** (OpenCV Zoo, Apache-2.0) — CNN huấn luyện với hàm mất mát dạng ArcFace trên dữ liệu nhận diện mặt, ra vector 128 chiều; so bằng **cosine similarity**.
- Trung có thể thay bằng ArcFace/FaceNet/CLIP/SigLIP2… chỉ cần sửa trong folder của mình, giữ `name`, `embed()`, `similarity()` và export class tên `Method` (xem README trong folder).

## 5. Kết quả (Hit@5)

Hit@5 = số query (trên 10) có **ít nhất 1** ảnh đúng trong top-5. Bảng đầy đủ: `results/results_table.md`; top-5 từng phương pháp: `results/top5_*.csv`; ảnh minh hoạ: `results/grid_*.jpg` (viền xanh = đúng, đỏ = sai).

| Query | Người | ID đúng | Color histogram top-5 | SFace top-5 |
|---|---|---|---|---|
| Q01 | George W Bush | P01_01–P01_05 | P03_04, P08_04, P04_03, P05_01, P09_01 (0/5) ✗ | **P01_01, P01_03, P01_04, P01_05, P01_02** (5/5) ✓ |
| Q02 | Colin Powell | P02_01–P02_05 | P04_02, P03_01, P05_03, P03_03, P09_01 (0/5) ✗ | **P02_02, P02_04, P02_01, P02_03, P02_05** (5/5) ✓ |
| Q03 | Junichiro Koizumi | P03_01–P03_05 | P04_01, P02_05, **P03_04**, P01_01, P10_02 (1/5) ✓ | **P03_03, P03_04, P03_02, P03_01, P03_05** (5/5) ✓ |
| Q04 | Vladimir Putin | P04_01–P04_05 | **P04_05, P04_01**, P01_02, P10_02, P03_02 (2/5) ✓ | **P04_04, P04_05, P04_01, P04_02, P04_03** (5/5) ✓ |
| Q05 | Hugo Chavez | P05_01–P05_05 | P03_04, P01_01, **P05_02**, P10_02, P09_01 (1/5) ✓ | **P05_02, P05_05, P05_04, P05_01, P05_03** (5/5) ✓ |
| Q06 | Serena Williams | P06_01–P06_05 | P03_01, P03_03, P10_05, P05_05, P09_05 (0/5) ✗ | **P06_02, P06_01, P06_05, P06_03, P06_04** (5/5) ✓ |
| Q07 | Venus Williams | P07_01–P07_05 | **P07_01**, P04_03, P09_01, P02_03, P09_03 (1/5) ✓ | **P07_05, P07_03, P07_04, P07_01, P07_02** (5/5) ✓ |
| Q08 | Laura Bush | P08_01–P08_05 | **P08_05**, P04_05, P09_03, P04_01, P10_05 (1/5) ✓ | **P08_05, P08_02, P08_01, P08_04, P08_03** (5/5) ✓ |
| Q09 | Jennifer Capriati | P09_01–P09_05 | P03_01, P08_02, **P09_05**, P03_03, P10_03 (1/5) ✓ | **P09_04, P09_05, P09_02, P09_01, P09_03** (5/5) ✓ |
| Q10 | Gloria Macapagal Arroyo | P10_01–P10_05 | P04_02, P03_03, P03_01, **P10_05**, P05_03 (1/5) ✓ | **P10_01, P10_02, P10_04, P10_03, P10_05** (5/5) ✓ |

| Phương pháp | **Hit@5** | Precision@5 trung bình |
|---|---|---|
| Color histogram (HSV 16×8, lưới 2×2, intersection) | **7/10** | 0.16 |
| SFace deep face embedding (128-d, cosine) | **10/10** | 1.00 |

(Đoán ngẫu nhiên: Precision@5 kỳ vọng = 5/50 = 0.10, Hit@5 kỳ vọng = 10 × (1 − C(45,5)/C(50,5)) ≈ 4.2/10.)

### Nhận xét một trường hợp thất bại – Q06 (Serena Williams), color histogram 0/5
Ảnh query chụp ngoài sân tennis, ánh sáng ấm làm khuôn mặt ngả hồng/cam. Color histogram chỉ mô tả **phân bố màu**, không mô tả **hình dạng** mắt, mũi, miệng, nên nó trả về những khuôn mặt **có tông màu ấm tương tự** của người khác (Koizumi chụp trước nền gỗ nâu, Hugo Chavez, Gloria Arroyo) thay vì Serena ở các ảnh có ánh sáng khác. Nói cách khác: màu sắc phụ thuộc ánh sáng và môi trường nhiều hơn là phụ thuộc danh tính. SFace thì 5/5 vì nó học các đặc trưng hình học của khuôn mặt bất biến với ánh sáng. Đáng chú ý: khi truy vấn bằng ảnh Venus (P07_02) SFace xếp một ảnh của Serena ở hạng 5 — chị em ruột giống nhau là giới hạn ngay cả với deep embedding.

### Ablation cho color histogram (`methods/color_histogram/ablation.py`, `results/ablation_color.txt`)
Cấu hình mặc định được **chốt trước**; bảng này chỉ để giải thích các lựa chọn, không dùng để chọn cấu hình theo 10 query (sẽ bị overfit).

| Biến thể | Hit@5 | P@5 |
|---|---|---|
| **Mặc định**: mặt căn chỉnh, HSV 16×8, lưới 2×2, intersection | 7/10 | 0.16 |
| Cả ảnh thay vì vùng mặt | 6/10 | 0.16 |
| Không lưới (1 histogram toàn cục) | 4/10 | 0.10 |
| Lưới 3×3 | 8/10 | 0.18 |
| Thêm kênh V (16×8×4) | 8/10 | 0.22 |
| RGB 8×8×8 | 8/10 | 0.22 |
| Chi-square / Bhattacharyya | 7/10 | 0.16 |

Kết luận: (1) **lưới không gian** là quan trọng nhất — bỏ đi thì ngang mức đoán ngẫu nhiên; (2) giữ lại độ sáng (V) lại *tốt hơn* một chút — độ sáng của da cũng là thông tin nhận dạng, không chỉ là nhiễu ánh sáng; (3) với 10 query, chênh lệch 1 query là nhỏ, không nên kết luận mạnh.

## 6. Cách chạy

Yêu cầu: Windows/Linux/macOS, Python 3.11, CPU là đủ.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py          # YuNet + SFace từ OpenCV Zoo (~39 MB)
python scripts/run_eval.py                 # chạy cả 2 phương pháp, ghi results/
python methods/color_histogram/ablation.py  # (tuỳ chọn) ablation color histogram
python demo.py                             # giao diện web: http://127.0.0.1:7860
python demo.py --cli duong/dan/anh.jpg     # truy vấn bằng dòng lệnh
python -m pytest -q                        # kiểm tra interface + ground truth
python scripts/make_zip.py                 # tạo dist/CS232_FaceRetrieval.zip để nộp
```

Dữ liệu (`data/`) đã có sẵn trong bài nộp. Để tạo lại từ đầu: tải và giải nén LFW (`lfw.tgz`), xoá `data/` rồi chạy `python scripts/prepare_dataset.py <thư_mục>/lfw`.

## 7. Cấu trúc thư mục

```
README.md, requirements.txt, demo.py
CONTRIBUTING.md   quy trình làm việc nhóm (ai sửa folder nào, nhánh, PR)
.github/          CODEOWNERS (người phụ trách từng folder), mẫu Pull Request
src/faceret/      PHẦN CHUNG: base.py (class cha RetrievalMethod), face.py (dò mặt YuNet
                  + căn chỉnh 112×112), retrieval.py (build_index / search, loại ảnh query), paths.py
methods/
  __init__.py             registry: gom class `Method` của từng folder
  color_histogram/        ★ Phú — Phương pháp 1 (method.py, ablation.py, README.md)
  deep_embedding/      ★ Trung — Phương pháp 2 (method.py, README.md)
scripts/  prepare_dataset.py, download_models.py, run_eval.py, make_zip.py
tests/    test_methods.py — kiểm tra mọi phương pháp đúng interface, ground truth hợp lệ
data/     search/ (50 ảnh), queries/ (10 ảnh), sources.csv, ground_truth.json
results/  results_table.md, top5_<method>.csv, grid_<method>.jpg, ablation_color.txt
```

Tham khảo: baseline của môn https://github.com/Hungquan5/retrievalBaseline (chỉ phần retrieval bằng embedding).

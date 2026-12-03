# CS232 – Truy vấn ảnh khuôn mặt (Face Image Retrieval)

**Đề tài:** Cho một ảnh khuôn mặt, tìm trong bộ 50 ảnh những ảnh **của cùng một người**.
So sánh hai cách biểu diễn ảnh: **LBP histogram** (đặc trưng thủ công cổ điển) và **deep face embedding**.

**Thành viên**

| Thành viên | MSSV | Phụ trách |
|---|---|---|
| Nguyễn Quốc Phú | `<MSSV>` | Phương pháp 1 – LBP histogram (`methods/lbp_histogram/`) |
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
ảnh ──► YuNet dò mặt ──► [tiền xử lý riêng của phương pháp] ──► [biểu diễn] ──► vector
                                                                                  │
query vector ──► so độ tương đồng với 50 vector ──► sắp xếp ──► loại chính ảnh query ──► top-5
```

- **Cùng bộ dò mặt (YuNet), cùng dữ liệu, cùng query, cùng thước đo Hit@5** cho cả hai phương pháp. Mỗi phương pháp tự chọn cách cắt mặt phù hợp với nó: LBP chỉ cắt khung mặt, còn deep embedding cần mặt được căn chỉnh theo mắt/mũi/miệng vì mô hình được huấn luyện như vậy.
- Interface chung: mỗi phương pháp là một class con của `RetrievalMethod` (`src/faceret/base.py`): `preprocess(img)` (mặc định: mặt căn chỉnh 112×112), `embed(face) -> vector` (bắt buộc), `similarity(q, X)` (mặc định cosine). Index, search, đánh giá dùng chung (`src/faceret/retrieval.py`).

### Phương pháp 1 – LBP histogram (Nguyễn Quốc Phú) · [`methods/lbp_histogram/`](methods/lbp_histogram/)
Dựa trên Ahonen, Hadid, Pietikäinen, *Face Recognition with Local Binary Patterns*, ECCV 2004 (bản rút gọn). 4 bước:
1. **Cắt mặt:** cắt khung mặt YuNet tìm được, resize 112×112, chuyển ảnh xám. Không căn chỉnh (với lưới thô 4×4 thì căn chỉnh không giúp gì, đã kiểm tra).
2. **LBP:** mỗi pixel so với 8 điểm xung quanh (≥ → 1, < → 0) → mã 8 bit (0–255), mô tả pixel nằm trên cạnh, góc, đốm hay vùng phẳng. Mã chỉ phụ thuộc *sáng hơn hay tối hơn* nên **không đổi khi ánh sáng thay đổi đều** — điểm yếu chính của histogram màu.
3. **Histogram theo lưới 4×4:** mỗi ô (~28×28 px, cỡ một con mắt) một histogram 256 bin, nối lại → vector 4096 chiều. Lưới giữ thông tin *vị trí*: so ô mắt với ô mắt, ô miệng với ô miệng.
4. **χ² (chi-square):** Σ (qᵢ − xᵢ)² / (qᵢ + xᵢ). Chia độ lệch cho độ lớn của bin → lệch ở bin hiếm (viền mắt, khoé miệng — mang danh tính) bị phạt nặng hơn lệch ở bin phổ biến (da phẳng — ai cũng có).

Hình minh hoạ từng bước: [`methods/lbp_histogram/example/`](methods/lbp_histogram/example/). Code có comment giải thích từng lựa chọn: [`method.py`](methods/lbp_histogram/method.py).

**Quá trình đi tới phương pháp này.** Phiên bản đầu (v0, chốt trước khi đánh giá) là **HSV colour histogram** (lưới 2×2, histogram intersection; Swain & Ballard 1991): Hit@5 7/10, thất bại khi ánh sáng làm lệch màu (Q06, 0/5). Sau khi khảo sát các hướng cải tiến histogram (xem [`RELATED_WORK.md`](methods/lbp_histogram/RELATED_WORK.md)) tụi em chuyển sang histogram của mã LBP — phương pháp kinh điển cho nhận diện mặt. Lưu ý trung thực: lựa chọn này được đưa ra *sau* khi đã thấy kết quả v0 trên 10 query; tham số (lưới thô, χ²) lấy theo lập luận và paper, không dò theo kết quả test. Kết quả v0 vẫn được giữ trong bảng để so sánh.

### Phương pháp 2 – Deep face embedding (Lê Quang Trung) · [`methods/deep_embedding/`](methods/deep_embedding/)
- Bản hiện tại (placeholder để pipeline chạy hết): **SFace** (OpenCV Zoo, Apache-2.0) — CNN huấn luyện với hàm mất mát dạng ArcFace trên dữ liệu nhận diện mặt, ra vector 128 chiều; so bằng **cosine similarity**.
- Trung có thể thay bằng ArcFace/FaceNet/CLIP/SigLIP2… chỉ cần sửa trong folder của mình (xem README trong folder).

## 5. Kết quả (Hit@5)

Hit@5 = số query (trên 10) có **ít nhất 1** ảnh đúng trong top-5. Bảng đầy đủ (kèm cột v0): `results/results_table.md`; top-5 từng phương pháp: `results/top5_*.csv`; ảnh minh hoạ: `results/grid_*.jpg` (viền xanh = đúng, đỏ = sai).

| Query | Người | ID đúng | PP1 – LBP histogram top-5 | PP2 – SFace top-5 |
|---|---|---|---|---|
| Q01 | George W Bush | P01_01–P01_05 | **P01_02**, P02_02, **P01_01**, P09_05, P09_03 (2/5) ✓ | **P01_01, P01_03, P01_04, P01_05, P01_02** (5/5) ✓ |
| Q02 | Colin Powell | P02_01–P02_05 | **P02_04**, P01_02, **P02_01**, **P02_05**, P05_04 (3/5) ✓ | **P02_02, P02_04, P02_01, P02_03, P02_05** (5/5) ✓ |
| Q03 | Junichiro Koizumi | P03_01–P03_05 | **P03_03**, **P03_04**, P02_01, P01_03, P02_04 (2/5) ✓ | **P03_03, P03_04, P03_02, P03_01, P03_05** (5/5) ✓ |
| Q04 | Vladimir Putin | P04_01–P04_05 | P03_02, P02_01, **P04_04**, **P04_05**, P03_04 (2/5) ✓ | **P04_04, P04_05, P04_01, P04_02, P04_03** (5/5) ✓ |
| Q05 | Hugo Chavez | P05_01–P05_05 | **P05_02**, P02_03, P06_03, P07_05, P07_01 (1/5) ✓ | **P05_02, P05_05, P05_04, P05_01, P05_03** (5/5) ✓ |
| Q06 | Serena Williams | P06_01–P06_05 | **P06_03**, P02_03, **P06_02**, P07_05, P07_02 (2/5) ✓ | **P06_02, P06_01, P06_05, P06_03, P06_04** (5/5) ✓ |
| Q07 | Venus Williams | P07_01–P07_05 | **P07_05**, P06_03, **P07_02**, P06_02, **P07_01** (3/5) ✓ | **P07_05, P07_03, P07_04, P07_01, P07_02** (5/5) ✓ |
| Q08 | Laura Bush | P08_01–P08_05 | P04_05, P10_05, **P08_05**, P03_04, P03_03 (1/5) ✓ | **P08_05, P08_02, P08_01, P08_04, P08_03** (5/5) ✓ |
| Q09 | Jennifer Capriati | P09_01–P09_05 | **P09_05**, P01_04, P02_02, P01_02, P05_01 (1/5) ✓ | **P09_04, P09_05, P09_02, P09_01, P09_03** (5/5) ✓ |
| Q10 | Gloria Macapagal Arroyo | P10_01–P10_05 | P02_01, P03_03, P03_04, **P10_01**, P02_04 (1/5) ✓ | **P10_01, P10_02, P10_04, P10_03, P10_05** (5/5) ✓ |

| Phương pháp | **Hit@5** | Precision@5 trung bình |
|---|---|---|
| **PP1 – LBP histogram** (ảnh xám, 256 mã, lưới 4×4, χ²) | **10/10** | 0.36 |
| **PP2 – SFace deep face embedding** (128-d, cosine) | **10/10** | 1.00 |
| *PP1 phiên bản đầu (v0) – HSV colour histogram (lưới 2×2, intersection)* | *7/10* | *0.16* |

(Đoán ngẫu nhiên: Precision@5 kỳ vọng = 5/50 = 0.10, Hit@5 kỳ vọng = 10 × (1 − C(45,5)/C(50,5)) ≈ 4.2/10.)

Hit@5 của hai phương pháp bằng nhau (10/10) nhưng **Precision@5 cách nhau xa** (0.36 so với 1.00): LBP thường chỉ có 1–3 ảnh đúng lẫn giữa ảnh người khác, SFace thì cả 5 ảnh đều đúng ở mọi query. Hit@5 là thước đo dễ (chỉ cần 1 ảnh đúng), nên P@5 cho thấy khác biệt rõ hơn.

### Nhận xét một trường hợp thất bại – Q10 (Gloria Macapagal Arroyo), LBP 1/5
Ảnh đúng đầu tiên chỉ ở hạng 4; ba hạng đầu là ảnh của **đàn ông** (Colin Powell, Koizumi ×2) với khoảng cách χ² gần như bằng ảnh đúng (0.35–0.37). Lý do: LBP chỉ mô tả **thống kê các kiểu cạnh/góc trong từng ô**, không có khái niệm "đây là ai" hay thậm chí "nam hay nữ". Hai ảnh khác người nhưng có phân bố cạnh tương tự trong các ô tương ứng (cùng hướng mặt, cùng kiểu chiếu sáng) sẽ được xếp gần nhau — bất kể danh tính; khoảng cách giữa "cùng người" và "khác người" của LBP rất sát nhau nên chỉ cần lệch nhỏ là thứ hạng đảo. Khi mặt nghiêng hay đổi biểu cảm, mắt/miệng rơi sang ô khác nên so "ô với ô" không còn khớp. SFace xử lý được (5/5) vì mạng đã học đặc trưng bất biến với tư thế và biểu cảm từ hàng triệu ảnh. Một quan sát khác: ở Q06/Q07, LBP lẫn **Serena và Venus** (chị em ruột) với nhau — các ảnh của người kia chiếm 2/5 top-5.

### Ablation cho phương pháp 1 (`methods/lbp_histogram/ablation.py`, `results/ablation_method1.txt`)
Bảng này để giải thích các lựa chọn; với 10 query, chênh lệch 1 query là nhiễu.

| Biến thể | Hit@5 | P@5 |
|---|---|---|
| **Chọn**: cắt khung mặt, LBP xám, lưới 4×4, χ² | 10/10 | 0.36 |
| Không chia lưới (1×1) | 6/10 | 0.14 |
| Lưới 2×2 | 9/10 | 0.28 |
| Lưới 8×8 | 10/10 | 0.32 |
| Lưới 14×14 | 8/10 | 0.24 |
| Histogram intersection thay χ² | 10/10 | 0.38 |
| Căn chỉnh mặt thay vì chỉ cắt khung | 9/10 | 0.32 |
| v0: HSV colour histogram | 7/10 | 0.16 |

Kết luận: (1) **lưới là quan trọng nhất** — không chia lưới thì gần mức ngẫu nhiên; lưới quá mịn thì mỗi ô quá ít pixel cho 256 bin, histogram nhiễu và nhạy với lệch vị trí; (2) χ² và intersection tương đương trên dữ liệu này; (3) căn chỉnh mặt không cần cho lưới thô. Khảo sát thêm 11 cách đo similarity và các biến thể khác: [`RELATED_WORK.md`](methods/lbp_histogram/RELATED_WORK.md).

## 6. Cách chạy

Yêu cầu: Windows/Linux/macOS, Python 3.11, CPU là đủ.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py          # YuNet + SFace từ OpenCV Zoo (~39 MB)
python scripts/run_eval.py                 # chạy 2 phương pháp (+ v0), ghi results/
python methods/lbp_histogram/ablation.py   # (tuỳ chọn) ablation phương pháp 1
python methods/lbp_histogram/make_figures.py  # (tuỳ chọn) hình minh hoạ, cần matplotlib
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
src/faceret/      PHẦN CHUNG: base.py (class cha RetrievalMethod), face.py (dò mặt YuNet,
                  cắt khung / căn chỉnh 112×112), retrieval.py (build_index / search, loại ảnh query), paths.py
methods/
  __init__.py             registry: gom class `Method` của từng folder
  lbp_histogram/          ★ Phú — Phương pháp 1: method.py (LBP), hsv_histogram.py (v0),
                          ablation.py, make_figures.py, example/, README.md, RELATED_WORK.md
  deep_embedding/         ★ Trung — Phương pháp 2 (method.py, README.md)
scripts/  prepare_dataset.py, download_models.py, run_eval.py, make_zip.py
tests/    test_methods.py — kiểm tra mọi phương pháp đúng interface, ground truth hợp lệ
data/     search/ (50 ảnh), queries/ (10 ảnh), sources.csv, ground_truth.json
results/  results_table.md, top5_<method>.csv, grid_<method>.jpg, ablation_method1.txt
```

Tham khảo: baseline của môn https://github.com/Hungquan5/retrievalBaseline (chỉ phần retrieval bằng embedding).

# CS232 – Truy vấn ảnh khuôn mặt · Phương pháp 1: LBP histogram (Nguyễn Quốc Phú)

**Đề tài chung của nhóm:** cho một ảnh khuôn mặt, tìm các ảnh **của cùng một người**. Hai phương pháp:

| Thành viên | MSSV | Phương pháp | Folder |
|---|---|---|---|
| Nguyễn Quốc Phú | `<MSSV>` | **PP1 – LBP histogram** (đặc trưng thủ công cổ điển) | `NguyenQuocPhu/` (folder này) |
| Lê Quang Trung (@lqtrng) | `<MSSV>` | PP2 – Deep embedding (ArcFace) | [`LeQuangTrung/`](../LeQuangTrung/) |

Hai phương pháp được chạy trên **cả hai bộ dữ liệu** của nhóm (mục 5). Hạn nộp: 23:59 thứ Bảy 05/12/2026.

---

## 1. Tiêu chí tương đồng
*Cùng danh tính (cùng một người).* Một ảnh/khuôn mặt là **đúng** với query nếu và chỉ nếu đó là cùng người — không xét biểu cảm, góc chụp, phông nền, quần áo.

## 2. Hai bộ dữ liệu

| | **Bộ LFW** (Phú chuẩn bị) | **Bộ của Trung** |
|---|---|---|
| Vị trí | `NguyenQuocPhu/data/` | `LeQuangTrung/source-image/`, `query-image/` |
| Search set | 50 ảnh = 10 người × 5 ảnh, mỗi ảnh 1 khuôn mặt | 51 ảnh, có ảnh chụp nhóm → 226 khuôn mặt |
| Queries | 10 ảnh, khác 5 ảnh trong search set | 10 ảnh; query là một khuôn mặt được đánh dấu |
| Ground truth | `data/ground_truth.json` (theo ảnh) | `LeQuangTrung/ground_truth.json` (theo khuôn mặt, IoU ≥ 0.5) |
| Nguồn / license | Labeled Faces in the Wild (Huang et al. 2007); **không có license tường minh**, chỉ dùng học thuật — chi tiết `data/sources.csv` | Ảnh người nổi tiếng từ Wikimedia Commons (license CC, xem `LeQuangTrung/ATTRIBUTIONS.md`) + ảnh do nhóm tự thu thập |

**Bộ LFW:** 10 người (Bush, Powell, Koizumi, Putin, Chavez, Serena & Venus Williams — chị em, cặp khó có chủ đích —, Laura Bush, Capriati, Arroyo), chọn ngẫu nhiên (seed 232) bằng `scripts/prepare_dataset.py`.

## 3. Ground truth ghi TRƯỚC khi chạy so sánh
- LFW: `data/ground_truth.json` được commit **trước khi chạy bất kỳ phương pháp nào** (commit `Dataset … and frozen ground truth`, xem `git log`); script từ chối ghi đè.
- Bộ của Trung: `LeQuangTrung/ground_truth.json` được Trung commit trước khi LBP chạy trên bộ này; `scripts/run_eval_trung.py` chỉ đọc, không sửa.

## 4. Phương pháp 1 – LBP histogram
Dựa trên Ahonen, Hadid, Pietikäinen, *Face Recognition with Local Binary Patterns*, ECCV 2004 (bản rút gọn). 4 bước:

1. **Cắt mặt:** YuNet dò khung mặt → cắt, resize 112×112, ảnh xám. Không căn chỉnh theo mắt/mũi (với lưới thô thì không cần — đã kiểm tra).
2. **LBP:** mỗi pixel so với 8 điểm xung quanh (≥ → 1, < → 0) → mã 8 bit (0–255), mô tả pixel nằm trên cạnh, góc, đốm hay vùng phẳng. Mã chỉ phụ thuộc *sáng hơn hay tối hơn* nên **không đổi khi ánh sáng thay đổi đều** — điểm yếu chính của histogram màu.
3. **Histogram theo lưới 4×4:** mỗi ô (~28×28 px, cỡ một con mắt) một histogram 256 bin → vector 4096 chiều. Lưới giữ thông tin *vị trí*: so ô mắt với ô mắt, ô miệng với ô miệng.
4. **χ²:** Σ (qᵢ − xᵢ)² / (qᵢ + xᵢ) — chia độ lệch cho độ lớn của bin, nên lệch ở mẫu hiếm (viền mắt, khoé miệng) bị phạt nặng hơn lệch ở vùng da phẳng mà ai cũng có.

Code có comment giải thích từng lựa chọn: [`methods/lbp_histogram/method.py`](methods/lbp_histogram/method.py). Hình minh hoạ từng bước: [`methods/lbp_histogram/example/`](methods/lbp_histogram/example/). Câu hỏi vấn đáp hay gặp: [`methods/lbp_histogram/README.md`](methods/lbp_histogram/README.md).

**Quá trình đi tới phương pháp này.** Phiên bản đầu (v0, chốt trước khi đánh giá) là **HSV colour histogram** (lưới 2×2, histogram intersection; Swain & Ballard 1991): thất bại khi ánh sáng làm lệch màu. Sau khi khảo sát các hướng cải tiến histogram ([`RELATED_WORK.md`](methods/lbp_histogram/RELATED_WORK.md)) chuyển sang histogram của mã LBP. Trung thực: lựa chọn này đưa ra *sau* khi thấy kết quả v0 trên 10 query LFW; tham số (lưới thô, χ²) lấy theo lập luận/paper, không dò theo kết quả. Bộ của Trung là dữ liệu LBP **chưa từng thấy** khi chọn phương pháp — kết quả trên đó khách quan hơn.

## 5. Kết quả

Hit@5 = số query (trên 10) có **ít nhất 1** kết quả đúng trong top-5. P@5 = tỉ lệ kết quả đúng trong top-5, trung bình 10 query.

| Phương pháp | Bộ LFW: Hit@5 · P@5 | Bộ của Trung: Hit@5 · P@5 |
|---|---|---|
| **PP1 – LBP histogram** | **10/10 · 0.36** | **5/10 · 0.22** |
| PP1 phiên bản đầu (v0) – HSV histogram | 7/10 · 0.16 | 3/10 · 0.08 |
| PP2 – ArcFace (Trung) | *chờ Trung chạy* | *xem `LeQuangTrung/benchmark.py`* |

Bảng chi tiết: [`results/results_table.md`](results/results_table.md) (LFW), [`results/trung_dataset/results_table.md`](results/trung_dataset/results_table.md); ảnh top-5 (viền xanh = đúng, đỏ = sai): `results/grid_*.jpg`, `results/trung_dataset/grid_*.jpg`.

### Bộ LFW – top-5 của LBP (10 query)

| Query | Người | ID đúng | LBP histogram top-5 |
|---|---|---|---|
| Q01 | George W Bush | P01_01–05 | **P01_02**, P02_02, **P01_01**, P09_05, P09_03 (2/5) |
| Q02 | Colin Powell | P02_01–05 | **P02_04**, P01_02, **P02_01**, **P02_05**, P05_04 (3/5) |
| Q03 | Junichiro Koizumi | P03_01–05 | **P03_03**, **P03_04**, P02_01, P01_03, P02_04 (2/5) |
| Q04 | Vladimir Putin | P04_01–05 | P03_02, P02_01, **P04_04**, **P04_05**, P03_04 (2/5) |
| Q05 | Hugo Chavez | P05_01–05 | **P05_02**, P02_03, P06_03, P07_05, P07_01 (1/5) |
| Q06 | Serena Williams | P06_01–05 | **P06_03**, P02_03, **P06_02**, P07_05, P07_02 (2/5) |
| Q07 | Venus Williams | P07_01–05 | **P07_05**, P06_03, **P07_02**, P06_02, **P07_01** (3/5) |
| Q08 | Laura Bush | P08_01–05 | P04_05, P10_05, **P08_05**, P03_04, P03_03 (1/5) |
| Q09 | Jennifer Capriati | P09_01–05 | **P09_05**, P01_04, P02_02, P01_02, P05_01 (1/5) |
| Q10 | Gloria Macapagal Arroyo | P10_01–05 | P02_01, P03_03, P03_04, **P10_01**, P02_04 (1/5) |

### Bộ của Trung – top-5 của LBP (theo khuôn mặt)
Gallery = mọi khuôn mặt YuNet tìm được trong 51 ảnh (226 khuôn mặt; tìm được 50/52 khuôn mặt cần tìm). Đúng cách đánh giá của Trung: kết quả đúng nếu cùng ảnh và IoU ≥ 0.5 với khuôn mặt được đánh dấu.

| Người | LBP top-5 (ảnh chứa khuôn mặt) |
|---|---|
| Jackie Chan | KeanuReeves5, KeanuReeves2, LeQuangTrung1, KeanuReeves3, KeanuReeves4 (0/5) |
| Jensen Huang | **JensenHuang5**, JensenHuang5, JackieChan1, JackieChan5, JackieChan3 (1/5) |
| Keanu Reeves | **KeanuReeves2, 1, 5, 3, 4** (5/5) |
| Lê Quang Trung | JensenHuang4, JackieChan4, JensenHuang5 ×3 (0/5) |
| Ngô Bảo Uyên | NgoBaoUyen4, VoBaThong5, NgoBaoUyen4, VoBaThong5, NgoBaoUyen4 (0/5) |
| Nguyễn Quỳnh Nhi | NgoBaoUyen4, NgoBaoUyen3, VoBaThong1, VoBaThong4, NgoBaoUyen4 (0/5) |
| Taylor Swift | **TaylorSwift3**, **TaylorSwift1**, JensenHuang5, VoBaThong3 ×2 (2/5) |
| Trần Nguyễn Anh Giang | EmmaWatson2, TaylorSwift4, EmmaWatson3, JensenHuang4, VoBaThong3 (0/5) |
| Võ Bá Thông | JensenHuang4, JackieChan4, EmmaWatson2, **VoBaThong3**, LeQuangTrung1 (1/5) |
| Emma Watson | **EmmaWatson3**, JackieChan4, KeanuReeves4, **EmmaWatson1**, KeanuReeves5 (2/5) |

(JensenHuang5, NgoBaoUyen4… xuất hiện nhiều lần vì đó là ảnh chụp nhóm: mỗi lần là một khuôn mặt *khác* trong cùng ảnh.)

### Nhận xét
- **LBP tốt hơn rõ rệt so với v0** trên cả hai bộ (LFW 7 → 10/10; bộ Trung 3 → 5/10).
- **Bộ của Trung khó hơn nhiều:** 226 khuôn mặt thay vì 50, nhiều khuôn mặt nhỏ/mờ trong ảnh nhóm, ảnh chụp đời thường đủ góc độ. LBP rơi xuống 5/10 — đúng giới hạn của đặc trưng thủ công.
- **Lưu ý dữ liệu:** query của Keanu Reeves là bản *cắt* từ chính ảnh `KeanuReeves2` (cùng ảnh gốc trên Wikimedia), và query của Emma Watson nhiều khả năng là bản cắt từ `EmmaWatson3` (cùng ảnh của David Shankbone, 2012). Hai query này gần như trùng ảnh trong search set nên dễ hơn thực tế (cả hai đều trả về đúng ở hạng 1).

### Trường hợp thất bại 1 – LFW Q10 (Gloria Macapagal Arroyo): ảnh đúng chỉ ở hạng 4
Ba hạng đầu là ảnh **đàn ông** (Colin Powell, Koizumi ×2), khoảng cách χ² gần như bằng ảnh đúng (0.35–0.37). LBP chỉ mô tả **thống kê các kiểu cạnh/góc trong từng ô**, không có khái niệm "đây là ai" hay "nam hay nữ": hai khuôn mặt khác người nhưng có phân bố cạnh tương tự trong các ô tương ứng (cùng hướng mặt, cùng kiểu chiếu sáng) sẽ được xếp gần nhau. Khi mặt nghiêng hay đổi biểu cảm, mắt/miệng rơi sang ô khác nên so "ô với ô" không còn khớp.

### Trường hợp thất bại 2 – bộ Trung, Jensen Huang: "người đeo kính" thay vì "Jensen Huang"
Query (Jensen Huang đeo kính) trả về 3 ảnh **Jackie Chan đeo kính**. Gọng kính tạo ra rất nhiều cạnh mạnh ở đúng ô vùng mắt, lấn át mọi chi tiết khác → LBP ghép theo "có kính" chứ không theo danh tính. Tương tự, query Jackie Chan trả về 4 ảnh **Keanu Reeves** và không ảnh nào của Jackie Chan. Đây là minh hoạ rõ nhất cho câu: *LBP so sánh texture cục bộ, không học được thế nào là "cùng một người"* — điều mà deep embedding học được từ hàng triệu ảnh.

### Ablation (LFW, `methods/lbp_histogram/ablation.py` → `results/ablation_method1.txt`)
| Biến thể | Hit@5 | P@5 |
|---|---|---|
| **Chọn**: cắt khung mặt, LBP xám, lưới 4×4, χ² | 10/10 | 0.36 |
| Không chia lưới (1×1) | 6/10 | 0.14 |
| Lưới 2×2 / 8×8 / 14×14 | 9/10 / 10/10 / 8/10 | 0.28 / 0.32 / 0.24 |
| Histogram intersection thay χ² | 10/10 | 0.38 |
| Căn chỉnh mặt thay vì chỉ cắt khung | 9/10 | 0.32 |
| v0: HSV colour histogram | 7/10 | 0.16 |

Lưới là yếu tố quan trọng nhất: không chia thì gần mức ngẫu nhiên (P@5 ngẫu nhiên = 0.10); quá mịn thì mỗi ô quá ít pixel cho 256 bin. Với 10 query, chênh lệch 1 query là nhiễu.

## 6. Cách chạy
Python 3.11, CPU là đủ. Dùng venv riêng trong folder này (tách khỏi môi trường của Trung):

```powershell
cd NguyenQuocPhu
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py               # YuNet (+ SFace cho bước căn chỉnh của v0), ~39 MB
python scripts/run_eval.py                      # bộ LFW -> results/
python scripts/run_eval_trung.py                # bộ của Trung -> results/trung_dataset/
python methods/lbp_histogram/ablation.py        # (tuỳ chọn) ablation
python methods/lbp_histogram/make_figures.py    # (tuỳ chọn) hình minh hoạ, cần matplotlib
python demo.py                                  # giao diện web: http://127.0.0.1:7860
python demo.py --cli duong/dan/anh.jpg          # truy vấn bằng dòng lệnh
python -m pytest -q                             # kiểm tra interface + ground truth
```

## 7. Cấu trúc thư mục
```
NguyenQuocPhu/
  README.md, requirements.txt, demo.py, CONTRIBUTING.md
  src/faceret/      base.py (class cha RetrievalMethod), face.py (dò mặt YuNet, cắt khung /
                    căn chỉnh), retrieval.py (index / search, loại ảnh query), paths.py
  methods/lbp_histogram/
                    method.py (LBP – phương pháp chính), hsv_histogram.py (v0), ablation.py,
                    make_figures.py, example/, README.md, RELATED_WORK.md
  scripts/          prepare_dataset.py, download_models.py, run_eval.py (LFW),
                    run_eval_trung.py (bộ của Trung), make_zip.py
  tests/            test_methods.py
  data/             search/ (50 ảnh), queries/ (10 ảnh), sources.csv, ground_truth.json
  results/          LFW: results_table.md, top5_*.csv, grid_*.jpg, ablation_method1.txt
                    trung_dataset/: results_table.md, top5_*.csv, grid_*.jpg
```

# Cách làm việc nhóm

## Ai sửa gì
| Folder | Người phụ trách | Ghi chú |
|---|---|---|
| `methods/color_histogram/` | Nguyễn Quốc Phú | Phương pháp 1 |
| `methods/deep_embedding/` | Lê Quang Trung | Phương pháp 2 |
| `src/faceret/`, `scripts/`, `demo.py` | Cả nhóm | Pipeline chung — đổi thì báo người kia |
| `data/ground_truth.json` | **Không ai sửa** | Đã chốt trước khi đánh giá |
| `results/` | Sinh tự động | Chạy `python scripts/run_eval.py`, không sửa tay |

## Quy trình
1. Lần đầu: clone repo, tạo venv, cài thư viện, tải model (xem README mục “Cách chạy”).
2. Mỗi lần làm việc, tạo nhánh riêng từ `main`:
   ```powershell
   git switch main
   git pull
   git switch -c phu/ten-viec          # hoặc trung/ten-viec
   ```
3. Chỉ sửa trong folder của mình. Chạy `python -m pytest -q` (phải pass) rồi commit, push, mở Pull Request vào `main`; người kia review rồi merge.
   ```powershell
   git push -u origin phu/ten-viec
   gh pr create --fill
   ```
4. Sau khi merge, chạy lại `python scripts/run_eval.py` trên `main` để cập nhật `results/`, rồi `python scripts/make_zip.py` khi nộp.

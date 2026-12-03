# Cách làm việc nhóm

## Ai sửa gì
| Folder | Người phụ trách | Ghi chú |
|---|---|---|
| `NguyenQuocPhu/` | Nguyễn Quốc Phú | Phương pháp 1 (LBP histogram), bộ dữ liệu LFW |
| `LeQuangTrung/` | Lê Quang Trung | Phương pháp 2 (ArcFace), bộ dữ liệu của Trung |
| `*/ground_truth.json` | **Không ai sửa** | Đã chốt trước khi đánh giá |
| `NguyenQuocPhu/results/` | Sinh tự động | Chạy `scripts/run_eval.py`, `scripts/run_eval_trung.py`, không sửa tay |

Mỗi phương pháp chạy trên **cả hai bộ dữ liệu**; code của người này chỉ *đọc* dữ liệu trong folder người kia.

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
4. Sau khi merge, chạy lại các script đánh giá trên `main` để cập nhật kết quả.

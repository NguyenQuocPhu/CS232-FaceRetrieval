# Phương pháp 2 – Deep embedding · Lê Quang Trung

Folder này do **Lê Quang Trung** (@lqtrng) phụ trách (xem `.github/CODEOWNERS`).

Hiện tại `method.py` là **bản tạm** dùng SFace (OpenCV Zoo, Apache-2.0, 128-d, cosine) để pipeline chạy được — Hit@5 = 10/10. Bạn có thể giữ hoặc thay bằng mô hình khác (ArcFace/insightface, FaceNet, CLIP, SigLIP2…).

## Để thay phương pháp, chỉ sửa trong folder này
1. Viết class con của `RetrievalMethod` (`src/faceret/base.py`) trong `method.py`:
   - `name: str` — tên ngắn, dùng cho tên file kết quả (vd `"siglip2"`)
   - `describe() -> str` — mô tả một dòng cho bảng kết quả
   - `embed(face_bgr) -> np.ndarray` — **bắt buộc**; input là mặt đã căn chỉnh 112×112 (BGR, uint8)
   - `similarity(q, X)` — không cần viết: mặc định cosine. Chỉ override nếu dùng metric khác (**cao = giống**)
   - `embed_many(faces)` — không cần viết; override nếu mô hình chạy theo batch nhanh hơn
2. Export class đó trong `__init__.py`: `from .method import TenClass as Method`
3. Thêm thư viện cần thiết vào `requirements.txt`, chạy:

```powershell
python -m pytest -q                 # kiểm tra class đúng interface
python scripts/run_eval.py --methods <name>
python scripts/run_eval.py          # cả 2 phương pháp -> cập nhật results/
```

Nếu mô hình cần ảnh lớn hơn 112×112 hoặc ảnh gốc (CLIP thường dùng 224×224), có thể resize bên trong `embed()`.

## Lựa chọn kỹ thuật cần trình bày khi vấn đáp
- Vì sao chọn mô hình này (huấn luyện cho nhận diện mặt hay VLM tổng quát?)
- Vì sao dùng cosine similarity / chuẩn hoá L2
- Một kết quả đáng chú ý: query bằng ảnh Venus (P07_02) → SFace xếp 1 ảnh Serena (chị em) ở hạng 5.

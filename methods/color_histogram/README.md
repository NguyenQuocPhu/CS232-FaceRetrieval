# Phương pháp 1 – Color histogram · Nguyễn Quốc Phú

Folder này do **Phú** phụ trách (xem `.github/CODEOWNERS`).

| File | Nội dung |
|---|---|
| `method.py` | class `ColorHistogram(RetrievalMethod)` — HSV H×S 16×8 bin, lưới 2×2, histogram intersection |
| `ablation.py` | so sánh các biến thể (vùng mặt/cả ảnh, HSV/RGB, có/không lưới, metric) |
| `__init__.py` | export class dưới tên `Method` cho registry chung |

Chạy riêng phần của mình:

```powershell
python scripts/run_eval.py --methods color_histogram
python methods/color_histogram/ablation.py
```

## Các lựa chọn kỹ thuật cần trình bày được khi vấn đáp
1. **Chỉ lấy vùng mặt đã căn chỉnh** (dùng chung với phương pháp 2) → phông nền, quần áo không chi phối histogram.
2. **HSV thay vì RGB**: H, S tách màu sắc khỏi độ sáng; bỏ V để giảm ảnh hưởng ánh sáng. (Ablation cho thấy giữ V lại hơi tốt hơn — độ sáng da cũng là thông tin.)
3. **Lưới 2×2**: histogram toàn cục mất hết thông tin vị trí; bỏ lưới thì Hit@5 rơi 7 → 4/10.
4. **Histogram intersection**: Σ min(q, x), tự nhiên cho histogram đã chuẩn hoá; chi-square/Bhattacharyya cho kết quả như nhau.
5. **Giới hạn**: màu không mã hoá hình dạng mắt/mũi/miệng → thất bại ở Q06 (ánh sáng ấm, trả về mặt người khác cùng tông màu).

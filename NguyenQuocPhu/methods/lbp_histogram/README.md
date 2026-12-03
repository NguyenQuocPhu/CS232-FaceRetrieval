# Phương pháp 1 – LBP histogram · Nguyễn Quốc Phú

Folder này do **Phú** phụ trách (xem `.github/CODEOWNERS`).

| File | Nội dung |
|---|---|
| `method.py` | **Phương pháp chính**: class `LBPHistogram(RetrievalMethod)`, có comment giải thích từng lựa chọn |
| `hsv_histogram.py` | Phiên bản đầu (v0): HSV colour histogram, giữ lại để so sánh |
| `ablation.py` | So sánh các biến thể: lưới, cách đo, căn chỉnh, v0 → `results/ablation_method1.txt` |
| `make_figures.py` | Tạo hình minh hoạ cho báo cáo/video → `example/` |
| `example/` | `1_pipeline.png` (4 bước), `2_one_pixel.png` (tính 1 mã LBP), `3_top5_Q01.png` |
| `RELATED_WORK.md` | Khảo sát paper về cải tiến histogram + các thử nghiệm đã làm |
| `__init__.py` | Export `Method` (LBP) và `BaselineV0` (HSV) cho registry chung |

```powershell
python scripts/run_eval.py --methods lbp_histogram
python scripts/run_eval_trung.py --methods lbp_histogram
python methods/lbp_histogram/ablation.py
python methods/lbp_histogram/make_figures.py
```

## Phương pháp trong 4 bước
1. **Cắt mặt:** cắt khung mặt YuNet tìm được → 112×112 → ảnh xám.
2. **LBP:** mỗi pixel so với 8 điểm xung quanh (≥ → 1, < → 0) → mã 8 bit (0–255).
   Ví dụ (`example/2_one_pixel.png`, số liệu thật ở vùng mắt):
   ```
    96  98  99        1  1  1
    88 [95] 101   →   0  ·  1     đọc theo chiều kim đồng hồ từ góc trên-trái
    94 100 104        0  1  1     → 1,1,1,1,1,1,0,0 → mã 63 (cạnh dọc: viền mắt)
   ```
3. **Histogram theo lưới 4×4:** mỗi ô một histogram 256 bin → 16 × 256 = 4096 số.
4. **χ²:** Σ (qᵢ − xᵢ)² / (qᵢ + xᵢ), nhỏ = giống.

Kết quả: bộ LFW **Hit@5 10/10, P@5 0.36** (v0 HSV: 7/10, 0.16); bộ của Trung **5/10, P@5 0.22** (v0: 3/10, 0.08).

## Câu hỏi vấn đáp hay gặp
- **LBP là gì, sao tốt hơn histogram màu?** Mã LBP chỉ ghi *sáng hơn hay tối hơn* hàng xóm, không ghi *sáng bao nhiêu* → ánh sáng thay đổi đều cả vùng thì mã không đổi (`tests/test_methods.py::test_lbp_code_example` kiểm tra đúng điều này). Histogram màu đổi hoàn toàn khi ánh sáng đổi (v0 thất bại ở Q06).
- **Sao phải chia lưới, sao 4×4?** Không chia thì mất thông tin vị trí (Hit@5 6/10). Lưới quá mịn (14×14) thì mỗi ô 64 pixel cho 256 bin → histogram nhiễu, lại nhạy với lệch vị trí (8/10). 4×4: mỗi ô ~28×28 px ≈ một con mắt.
- **Sao dùng χ²?** Chia độ lệch cho độ lớn bin → lệch ở mẫu hiếm (viền mắt, khoé miệng) bị phạt nặng hơn lệch ở vùng da phẳng mà ai cũng có. Theo paper Ahonen 2004. Intersection cho kết quả tương đương.
- **Sao không căn chỉnh mặt?** Với lưới thô, lệch vài pixel không làm đặc trưng nhảy sang ô khác; đã thử căn chỉnh: không tốt hơn (9/10).
- **Sao ảnh xám?** LBP so độ sáng; chạy LBP trên từng kênh R, G, B cho cùng Hit@5 với gấp 3 số chiều.
- **Hạn chế?** Không bền khi mặt nghiêng/đổi biểu cảm (mắt, miệng rơi sang ô khác); khoảng cách "cùng người" và "khác người" rất sát (LFW Q10 chỉ đúng ở hạng 4); ghép theo texture nổi bật như gọng kính chứ không theo danh tính (bộ của Trung: Jensen Huang → Jackie Chan đeo kính). Deep embedding giải quyết được nhờ học từ hàng triệu ảnh.
- **Có phải chọn phương pháp theo kết quả test không?** v0 (HSV) được chốt trước; việc chuyển sang LBP dựa trên khảo sát literature sau khi thấy v0 thất bại. Tham số lấy theo lập luận/paper, không dò theo 10 query; cả v0 lẫn bản cuối đều được báo cáo.

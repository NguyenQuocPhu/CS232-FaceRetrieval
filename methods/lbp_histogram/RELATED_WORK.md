# Related work: cải tiến biểu diễn dựa trên histogram cho truy vấn khuôn mặt

> **Kết quả của khảo sát này:** phương pháp 1 cuối cùng là **LBP histogram** (ảnh xám, cắt khung mặt, lưới 4×4, χ²) — xem `method.py` và mục 5 bên dưới. Các mục 1–4 ghi lại quá trình khảo sát.

Phiên bản đầu (v0: HSV histogram theo lưới 2×2 + histogram intersection) đúng là **baseline kinh điển**: Swain & Ballard (1991). Có nhiều hướng nâng cấp mà **vẫn là histogram**, chỉ khác ở chỗ *đếm cái gì*, *đếm ở đâu*, *chuẩn hoá ra sao* và *so sánh thế nào*.

## 1. Bản đồ các hướng (paper đã kiểm tra)

| Hướng | Ý tưởng | Paper gốc |
|---|---|---|
| **Gốc** | Histogram màu + histogram intersection | Swain & Ballard, *Color Indexing*, IJCV 7:11–32, 1991. [doi:10.1007/BF00130487](https://doi.org/10.1007/bf00130487) |
| **Đếm cái gì: texture thay cho màu** | Histogram của mã **LBP** (so mỗi pixel với 8 điểm lân cận → mã 8 bit), chia mặt thành lưới ô, nối histogram các ô, so bằng χ² | Ahonen, Hadid, Pietikäinen, *Face Recognition with Local Binary Patterns*, ECCV 2004. [doi:10.1007/978-3-540-24670-1_36](https://www.doi.org/10.1007/978-3-540-24670-1_36). OpenCV có sẵn: [`LBPHFaceRecognizer`](https://docs.opencv.org/4.x/df/d25/classcv_1_1face_1_1LBPHFaceRecognizer.html) (mặc định lưới 8×8) |
| **Màu + texture** | LBP tính **trên từng kênh màu** rồi ghép (color LBP); tốt hơn chỉ màu hoặc chỉ texture, nhất là khi ánh sáng khắc nghiệt | Choi, Ro, Plataniotis, *Color Local Texture Features for Color Face Recognition*, IEEE TIP 21(3):1366–1380, 2012. [dblp](https://dblp.uni-trier.de/rec/journals/tip/ChoiRP12.html) |
| **Đếm ở đâu: thông tin không gian** | *Correlogram*: xác suất gặp cặp màu (c₁, c₂) ở khoảng cách d | Huang et al., *Image Indexing Using Color Correlograms*, CVPR 1997. [mlanthology](https://mlanthology.org/cvpr/1997/huang1997cvpr-image) |
| | *Spatiogram*: mỗi bin lưu thêm trung bình và hiệp phương sai vị trí pixel | Birchfield & Rangarajan, *Spatiograms Versus Histograms for Region-Based Tracking*, CVPR 2005. [mlanthology](https://mlanthology.org/cvpr/2005/birchfield2005cvpr-spatiograms) |
| **Chuẩn hoá ánh sáng trước khi đếm** | Comprehensive colour normalization (khử hình học ánh sáng và màu nguồn sáng) | Finlayson, Schiele, Crowley, ECCV 1998. [doi:10.1007/BFb0055685](https://link.springer.com/content/pdf/10.1007/BFb0055685.pdf) |
| | Chuỗi tiền xử lý gamma → DoG → masking → cân bằng tương phản, + LTP (LBP 3 mức, bền nhiễu hơn) | Tan & Triggs, *Enhanced Local Texture Feature Sets for Face Recognition Under Difficult Lighting Conditions*, AMFG 2007 / IEEE TIP 2010. [HAL](https://hal.archives-ouvertes.fr/hal-00565029) |
| | Phân loại các descriptor màu theo mức bất biến (opponent, transformed color histogram…) | van de Sande, Gevers, Snoek, *Evaluating Color Descriptors for Object and Scene Recognition*, TPAMI 32(9), 2010. [PDF](https://staff.fnwi.uva.nl/th.gevers/pub/GeversPAMI10.pdf) |
| **So sánh thế nào** | Lấy căn bậc hai histogram rồi dùng cosine ⇔ khoảng cách Hellinger (“RootSIFT”) | Arandjelović & Zisserman, *Three Things Everyone Should Know to Improve Object Retrieval*, CVPR 2012. [PDF](https://projet.liris.cnrs.fr/imagine/pub/proceedings/CVPR2012/data/papers/368_P3B-01.pdf) |
| **Một hệ thống truy vấn người hoàn chỉnh dựa trên histogram** | Retinex (chuẩn hoá sáng) → histogram màu HSV + texture (SILTP) theo dải ngang → lấy **max** theo dải (bền với góc nhìn) → học metric (XQDA) | Liao et al., *Person Re-Identification by Local Maximal Occurrence Representation and Metric Learning*, CVPR 2015. [CVF](https://openaccess.thecvf.com/content_cvpr_2015/html/Liao_Person_Re-Identification_by_2015_CVPR_paper.html) |

## 2. Thử nhanh trên dữ liệu của mình

Cùng tập 50 ảnh, 10 query, cùng bước căn chỉnh mặt 112×112. **Chỉ mang tính tham khảo**: 10 query là quá ít, và nếu chọn biến thể dựa trên chính các query này thì là overfit.

| Biến thể | Hit@5 | P@5 |
|---|---|---|
| Baseline hiện tại (HSV 16×8, lưới 2×2, intersection) | 7/10 | 0.16 |
| + gray-world colour constancy | 6/10 | 0.16 |
| + comprehensive colour normalization (Finlayson 1998) | 5/10 | 0.14 |
| + CLAHE trên kênh V | 7/10 | 0.16 |
| Hellinger (căn bậc hai + cosine) | 7/10 | 0.16 |
| Spatial pyramid 1×1 + 2×2 + 4×4 | 7/10 | 0.16 |
| HSV 16×8×4, lưới 3×3 | 8/10 | 0.24 |
| **LBP xám, lưới 7×7, χ² (Ahonen 2004)** | **9/10** | **0.32** |
| **Color LBP trên R, G, B, lưới 7×7, χ² (kiểu Choi 2012)** | **9/10** | **0.34** |
| Color LBP trên H, S, V, lưới 7×7, χ² | 9/10 | 0.34 |
| Ghép HSV histogram + LBP xám, χ² | 9/10 | 0.30 |

(Ngẫu nhiên: P@5 = 0.10. SFace: 10/10, P@5 = 1.00.)

## 2b. Giữ nguyên đặc trưng, chỉ đổi cách đo similarity

Ba nhóm cách đo trong literature:
- **So từng bin với chính nó (bin-to-bin):** intersection, χ², Bhattacharyya/Hellinger, Jensen–Shannon, L1, L2, cosine.
- **Cho phép so lệch bin (cross-bin):** hai màu gần nhau (vd cam và đỏ cam) được tính là giống một phần.
  - Quadratic-form distance: Hafner et al., *Efficient Color Histogram Indexing for Quadratic Form Distance Functions*, IEEE TPAMI 17(7), 1995.
  - Earth Mover's Distance (EMD), tức chi phí nhỏ nhất để “dời” histogram này thành histogram kia: Rubner, Tomasi, Guibas, IJCV 40:99–121, 2000. [doi:10.1023/A:1026543900054](https://www.doi.org/10.1023/A:1026543900054)
- **Có trọng số hoặc học từ dữ liệu:**
  - χ² có trọng số theo vùng, vùng mắt và miệng quan trọng hơn má: Ahonen 2004.
  - Học metric từ các cặp ảnh cùng người / khác người, đã thử trên chính LFW: KISSME, Köstinger et al., CVPR 2012. [PDF](https://www.tugraz.at/fileadmin/user_upload/Institute/ICG/Documents/lrs/pubs/koestinger_cvpr_2012.pdf)
  - XQDA: Liao 2015.

| Cách đo | HSV histogram 2×2 (hiện tại) | Color LBP 7×7 |
|---|---|---|
| Histogram intersection | 7/10 · 0.16 | 9/10 · 0.34 |
| χ² | 7/10 · 0.16 | 9/10 · 0.34 |
| Bhattacharyya | 7/10 · 0.16 | – |
| Hellinger | 7/10 · 0.16 | 9/10 · 0.32 |
| Jensen–Shannon | 6/10 · 0.14 | – |
| L1 | 7/10 · 0.16 | – |
| L2 | 7/10 · 0.18 | 9/10 · 0.32 |
| Cosine | 5/10 · 0.12 | – |
| Quadratic-form, cross-bin | 7/10 · 0.16 | – |
| EMD, cross-bin | 7/10 · 0.18 | – |
| χ² có trọng số vùng | 6/10 · 0.14 (mắt ×2) | **9/10 · 0.38** (bản đồ trọng số 7×7 của Ahonen) |

(Ô dạng Hit@5 · P@5.)

**Nhận xét:**
- Với cùng một đặc trưng, đổi cách đo chỉ làm P@5 dao động trong khoảng 0.12–0.18. Trong khi đó, đổi đặc trưng làm P@5 tăng từ 0.16 lên 0.34. Nghĩa là **đặc trưng quyết định là chính, cách đo chỉ ảnh hưởng phụ.** Cách đo không thể tạo ra thông tin danh tính mà histogram màu vốn không có.
- Cosine tệ nhất, vì nó bị chi phối bởi vài bin rất lớn (màu da chiếm phần lớn khuôn mặt). Các cách đo dành riêng cho histogram (intersection, χ²) xử lý điều này tốt hơn.
- Cross-bin (EMD) chỉ nhích nhẹ, nhưng chậm hơn intersection hàng trăm lần.
- Trọng số vùng có ích với LBP lưới mịn (0.34 → 0.38) vì có ô đúng vùng mắt. Với lưới 2×2 thô thì không có ích.
- Cách đo **học từ dữ liệu** (KISSME, XQDA) mới có thể tạo khác biệt lớn, vì nó học được bin nào phân biệt người. Muốn làm vậy cần tập huấn luyện gồm *người khác* với 10 người trong bài (LFW có hơn 5.000 người), để không lẫn dữ liệu test.

## 3. Rút ra gì

1. **Chuẩn hoá màu làm tệ đi.** Các phương pháp colour constancy được thiết kế cho *nhận dạng vật thể*, nơi màu nguồn sáng là nhiễu. Với khuôn mặt, **màu da và độ sáng da chính là thông tin danh tính**; khử đi là mất thông tin. Điều này khớp với ablation trước đó: giữ kênh V lại thì tốt hơn.
2. **Đổi thứ được đếm thì có tác dụng nhất.** Histogram mã LBP mô tả *cấu trúc cục bộ* (cạnh, góc, nếp nhăn quanh mắt, mũi, miệng), nên ít phụ thuộc ánh sáng hơn histogram màu. P@5 tăng khoảng gấp đôi (0.16 → 0.32–0.34). Đây vẫn là **“histogram + đo similarity”**, chỉ là histogram của mã texture thay vì của màu.
3. Đổi cách đo similarity (11 cách, mục 2b) hay tinh chỉnh không gian (pyramid) gần như không giúp gì; chỉ trọng số vùng trên LBP và metric học từ dữ liệu là đáng kể.
4. Khoảng cách tới deep embedding vẫn rất lớn (0.34 so với 1.00). Histogram thủ công không học được đặc trưng bất biến với tư thế và biểu cảm.

## 4. Gợi ý cho báo cáo và vấn đáp

- Báo cáo cả v0 (HSV, chốt trước khi đánh giá) và bản cuối (LBP), nói rõ việc chuyển phương pháp dựa trên literature (Ahonen 2004) sau khi thấy v0 thất bại.
- Câu trả lời mẫu cho câu hỏi “tại sao không chuẩn hoá màu?”: *“Tụi em thử gray-world và comprehensive normalization (Finlayson 1998), cả hai đều giảm Hit@5, vì với mặt người thì màu da là đặc trưng danh tính chứ không phải nhiễu.”*

## 5. Phương pháp chọn cuối cùng: rút gọn để dễ hiểu, dễ trình bày

Từ color LBP lưới 7×7 trên mặt đã căn chỉnh, rút gọn từng bước và đo lại (cùng 10 query):

| Bỏ / đổi | Hit@5 · P@5 |
|---|---|
| Color LBP R,G,B, 59 mã uniform, lưới 7×7, mặt căn chỉnh | 9/10 · 0.34 |
| → chỉ cắt khung mặt (bỏ căn chỉnh), ảnh xám, lưới 4×4 | 10/10 · 0.38 |
| → dùng thẳng 256 mã (bỏ khái niệm "uniform pattern") | **10/10 · 0.36** ← chọn |

Bản gọn không kém bản đầy đủ: mỗi bước bỏ đi chỉ thay đổi trong mức nhiễu của 10 query. Chọn bản đơn giản nhất mà vẫn dùng được với ảnh thật (vẫn giữ bước dò mặt; cắt giữa ảnh cũng cho 10/10 nhưng chỉ vì ảnh LFW đã căn sẵn mặt ở giữa, không áp dụng được cho ảnh bất kỳ trong demo).

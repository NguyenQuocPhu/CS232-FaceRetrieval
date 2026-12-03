# Method 1 on Lê Quang Trung's dataset (his protocol, face-level, IoU >= 0.5)

51 source photos, 226 faces detected by YuNet; 50/52 labelled relevant faces detected (an undetected face can never be retrieved).

| Person | Query | lbp_histogram top-5 (correct/5) | hsv_histogram top-5 (correct/5) |
|---|---|---|---|
| JackieChan | JackieChan_query.jpg | KeanuReeves5, KeanuReeves2, LeQuangTrung1, KeanuReeves3, KeanuReeves4 (0/5) | JensenHuang2, VoBaThong1, NgoBaoUyen5, JensenHuang3, VoBaThong1 (0/5) |
| JensenHuang | JensenHuang_query.jpg | **JensenHuang5**, JensenHuang5, JackieChan1, JackieChan5, JackieChan3 (1/5) | VoBaThong4, VoBaThong5, NguyenQuynhNhi5, LeQuangTrung2, TranNguyenAnhGiang5 (0/5) |
| KeanuReeves | KeanuReeves_query.jpg | **KeanuReeves2**, **KeanuReeves1**, **KeanuReeves5**, **KeanuReeves3**, **KeanuReeves4** (5/5) | **KeanuReeves2**, **KeanuReeves1**, NguyenQuynhNhi5, JensenHuang5, NgoBaoUyen5 (2/5) |
| LeQuangTrung | LeQuangTrung_query.jpg | JensenHuang4, JackieChan4, JensenHuang5, JensenHuang5, JensenHuang5 (0/5) | VoBaThong5, VoBaThong5, VoBaThong5, VoBaThong5, VoBaThong5 (0/5) |
| NgoBaoUyen | NgoBaoUyen_query.jpg | NgoBaoUyen4, VoBaThong5, NgoBaoUyen4, VoBaThong5, NgoBaoUyen4 (0/5) | VoBaThong5, VoBaThong5, VoBaThong5, VoBaThong5, VoBaThong5 (0/5) |
| NguyenQuynhNhi | NguyenQuynhNhi_query.jpg | NgoBaoUyen4, NgoBaoUyen3, VoBaThong1, VoBaThong4, NgoBaoUyen4 (0/5) | NgoBaoUyen3, NgoBaoUyen3, NgoBaoUyen3, JensenHuang5, NgoBaoUyen3 (0/5) |
| TaylorSwift | TaylorSwift_query.jpg | **TaylorSwift3**, **TaylorSwift1**, JensenHuang5, VoBaThong3, VoBaThong3 (2/5) | **TaylorSwift3**, TranNguyenAnhGiang3, TranNguyenAnhGiang3, NguyenQuynhNhi2, NgoBaoUyen3 (1/5) |
| TranNguyenAnhGiang | TranNguyenAnhGiang_query.jpg | EmmaWatson2, TaylorSwift4, EmmaWatson3, JensenHuang4, VoBaThong3 (0/5) | VoBaThong2, JackieChan4, LeQuangTrung3, TranNguyenAnhGiang5, LeQuangTrung2 (0/5) |
| VoBaThong | VoBaThong_query.jpg | JensenHuang4, JackieChan4, EmmaWatson2, **VoBaThong3**, LeQuangTrung1 (1/5) | LeQuangTrung2, NgoBaoUyen3, LeQuangTrung2, NguyenQuynhNhi4, NgoBaoUyen5 (0/5) |
| EmmaWatson | EmmaWatson_query.jpg | **EmmaWatson3**, JackieChan4, KeanuReeves4, **EmmaWatson1**, KeanuReeves5 (2/5) | **EmmaWatson3**, VoBaThong5, VoBaThong1, VoBaThong5, VoBaThong1 (1/5) |

| Method | Hit@5 | mean P@5 |
|---|---|---|
| LBP histogram (gray, 256 codes, 4x4 grid, chi2) | 5/10 | 0.22 |
| Color histogram (HSV 16x8x1 bins, 2x2 grid, intersection) | 3/10 | 0.08 |

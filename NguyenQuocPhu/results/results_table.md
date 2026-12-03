# Results (top-5, Hit@5)

Criterion: same person (identity). A search image is relevant iff it shows the same person as the query.

Correct results are marked with **bold**; `n/5` = number of correct images in the top 5.

| Query | Person | Relevant IDs | lbp_histogram top-5 | hsv_histogram top-5 |
|---|---|---|---|---|
| Q01 | George W Bush | P01_01, P01_02, P01_03, P01_04, P01_05 | **P01_02**, P02_02, **P01_01**, P09_05, P09_03 (2/5) | P03_04, P08_04, P04_03, P05_01, P09_01 (0/5) |
| Q02 | Colin Powell | P02_01, P02_02, P02_03, P02_04, P02_05 | **P02_04**, P01_02, **P02_01**, **P02_05**, P05_04 (3/5) | P04_02, P03_01, P05_03, P03_03, P09_01 (0/5) |
| Q03 | Junichiro Koizumi | P03_01, P03_02, P03_03, P03_04, P03_05 | **P03_03**, **P03_04**, P02_01, P01_03, P02_04 (2/5) | P04_01, P02_05, **P03_04**, P01_01, P10_02 (1/5) |
| Q04 | Vladimir Putin | P04_01, P04_02, P04_03, P04_04, P04_05 | P03_02, P02_01, **P04_04**, **P04_05**, P03_04 (2/5) | **P04_05**, **P04_01**, P01_02, P10_02, P03_02 (2/5) |
| Q05 | Hugo Chavez | P05_01, P05_02, P05_03, P05_04, P05_05 | **P05_02**, P02_03, P06_03, P07_05, P07_01 (1/5) | P03_04, P01_01, **P05_02**, P10_02, P09_01 (1/5) |
| Q06 | Serena Williams | P06_01, P06_02, P06_03, P06_04, P06_05 | **P06_03**, P02_03, **P06_02**, P07_05, P07_02 (2/5) | P03_01, P03_03, P10_05, P05_05, P09_05 (0/5) |
| Q07 | Venus Williams | P07_01, P07_02, P07_03, P07_04, P07_05 | **P07_05**, P06_03, **P07_02**, P06_02, **P07_01** (3/5) | **P07_01**, P04_03, P09_01, P02_03, P09_03 (1/5) |
| Q08 | Laura Bush | P08_01, P08_02, P08_03, P08_04, P08_05 | P04_05, P10_05, **P08_05**, P03_04, P03_03 (1/5) | **P08_05**, P04_05, P09_03, P04_01, P10_05 (1/5) |
| Q09 | Jennifer Capriati | P09_01, P09_02, P09_03, P09_04, P09_05 | **P09_05**, P01_04, P02_02, P01_02, P05_01 (1/5) | P03_01, P08_02, **P09_05**, P03_03, P10_03 (1/5) |
| Q10 | Gloria Macapagal Arroyo | P10_01, P10_02, P10_03, P10_04, P10_05 | P02_01, P03_03, P03_04, **P10_01**, P02_04 (1/5) | P04_02, P03_03, P03_01, **P10_05**, P05_03 (1/5) |

| Method | Hit@5 | mean P@5 |
|---|---|---|
| LBP histogram (gray, 256 codes, 4x4 grid, chi2) | 10/10 | 0.36 |
| Color histogram (HSV 16x8x1 bins, 2x2 grid, intersection) | 7/10 | 0.16 |

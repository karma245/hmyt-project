# Bài kiểm tra lần 3 — N28 — type_2_diabetes_risk_prediction_using_clinical_and_lifestyle_factor_N28

- Fork: https://github.com/karma245/hmyt-project · Nhánh: `gd6-evaluation-xai`
- Thành viên (MSSV hoặc alias) và vai trò: 202414848 (Team Lead / ML Pipeline & RDM Data Steward), 202414849 (Literature Review, EDA, Evaluation, XAI & Report)
- SHA nộp KT2: `c5231458dfe0f16f5a0b5401391ea2df53a9489b` · Link KT1 trên Drive: https://drive.google.com/drive/folders/1tfcau5O2U9lfRNHjqg9twBCh4f-VwHrn?usp=sharing

## 0. Nối Bài kiểm tra 1 và 2

### 0.1. Truy vết cam kết

| Cam kết | Nguồn (KT1 mục… / KT2 mục…) | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Bài toán (quần thể, X, Y) | KT1 Phần I / KT2 C2 | Phân loại nhị phân Type 2 Diabetes (`TARGET = 1`: `DIABETE4 == 1 & DIABTYPE == 2`) vs. Không bệnh (`TARGET = 0`: `DIABETE4 == 3`) trên người trưởng thành Hoa Kỳ thuộc 13 tiểu bang CDC BRFSS 2022 (`N = 86,786`, 12.17% dương tính) từ 12 biến khảo sát không xâm lấn | Đạt | `data/datasheet.md`, Colab Notebook (`source: 44`), `kiem_tra_lan_2_final.md` (C1–C2) |
| Metric chính + lý do FP/FN | KT1 Phần I / KT2 B1 | Chi phí FN >> FP (bỏ sót ca T2D nghiêm trọng hơn chuyển xét nghiệm HbA1c khẳng định). Ưu tiên ROC-AUC, PR-AUC, F1-Score, Recall kèm 95% CI (300-iteration bootstrap) và Brier Score | Đạt | Colab Notebook (`source: 44`), `kiem_tra_lan_2_final.md` (B1) |
| Gap G1 (Lẫn T1D/T2D trong `DIABETE4`) | KT1 II.2 / KT2 A3 | Tách riêng T2D khỏi T1D/thai kỳ/tiền tiểu đường bằng cách lọc 13 tiểu bang có mô-đun `DIABTYPE` | Đạt | Cohort sạch `N = 86,786` (10,559 T2D; 76,227 không bệnh) |
| Gap G2 (Thiếu calibration & 95% CI) | KT1 II.2 / KT2 A3 | Bổ sung 300-iteration bootstrap 95% CI cho mọi chỉ số chính và báo cáo Brier Score để định lượng độ lệch xác suất do `class_weight` | Đạt | Bảng B1 & B2 (`kiem_tra_lan_2_final.md`), Linear SVM Calibrated đạt Brier `0.0926` |
| Gap G3 (Phụ thuộc xét nghiệm máu & thiếu ablation) | KT1 II.2 / KT2 A3 | Chỉ dùng 12 biến không xâm lấn; thực hiện ablation so sánh bộ Core (7 biến) vs. Expanded (12 biến) | Đạt | Ablation study trên Logistic Regression: Expanded tăng `+0.009` ROC-AUC & `+0.014` PR-AUC |
| Baseline | KT1 II.2 / KT2 B1 | Logistic Regression (Core 7 & Expanded 12), Linear SVM (Calibrated), Random Forest, LightGBM, XGBoost | Đạt | 5 mô hình đều đã huấn luyện & đánh giá trên cùng tập Test (`n = 13,018`) |
| Cách chia tập / leakage | KT1 Phần IV / KT2 C3 | Stratified split **70/15/15** (`Train = 60,750`, `Val = 13,018`, `Test = 13,018`); `ColumnTransformer` fit strictly on Train; tinh chỉnh ngưỡng F1 chỉ trên Validation; loại bỏ biến hậu chẩn đoán | Đạt | Colab Notebook (`source: 44`) |
| Giảm nguy cơ PROBAST+AI | KT2 C3 | Chuẩn hóa pipeline zero-leakage, tinh chỉnh ngưỡng trên Val, báo cáo Brier Score, 95% CI & Ablation; hậu hiệu chuẩn (Platt/Isotonic) cho mô hình cây | Đạt một phần (Platt/Isotonic cho XGBoost tiếp tục ở M4) | `kiem_tra_lan_2_final.md` (C3), Mục B2 dưới đây |

### 0.2. Sổ thay đổi và đính chính

| # | Thay đổi / đính chính | So với (KT1/KT2, mục) | Lý do | Bằng chứng (SHA, file) |
|---|---|---|---|---|
| 1 | Đồng bộ duy nhất cấu hình **Stratified 70/15/15** (`Train = 60,750`, `Val = 13,018`, `Test = 13,018`), **300-iteration bootstrap**, và mô hình dẫn đầu **XGBoost** (`ROC-AUC = 0.8149`) | Bản nháp KT3 cũ (`80/20`, `1,000 bootstrap`, LightGBM `0.8072`) | Khớp 100% với notebook thực tế đã chạy (`source: 44`) và `kiem_tra_lan_2_final.md` | Colab Notebook (`source: 44`), `kiem_tra_lan_2_final.md` |
| 2 | Đính chính kích thước dữ liệu gốc CDC BRFSS 2022 từ `356,158` thành **`445,132`** bản ghi (loại `358,346` bản ghi còn **`86,786`**) | Bản nháp KT3 cũ (A1, D1, D2, D4) | Ghi nhận đúng số dòng gốc của file `LLCP2022XPT.zip` | Colab Notebook (`source: 44`), `kiem_tra_lan_2_final.md` (C1) |
| 3 | Chuẩn hóa tên 12 biến thực tế: `AGE_GROUP`, `SEX`, `BMI`, `GENHLTH`, `PHYSHLTH`, `MENTHLTH`, `EXERCISE`, `SMOKE100`, `CHECKUP`, `MEDCOST`, `EDUCATION`, `INCOME` | Bản nháp KT2 cũ (ghi nhầm `ALCOHOL`, `DIFFWALK`) | Đồng bộ 100% với code tiền xử lý trong notebook (`source: 44`) | `kiem_tra_lan_2_final.md` (C1, C3) |
| 4 | Loại bỏ hoàn toàn SMOTE, thay bằng `class_weight='balanced'` / `scale_pos_weight` và tối ưu ngưỡng quyết định trên tập Validation | KT1 / bản nháp | Tránh sinh dữ liệu giả làm méo phân phối xác suất trên biến phân loại | Ablation B2 (`kiem_tra_lan_2_final.md`) |

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart LR
  A[CDC BRFSS 2022 Raw<br/>N=445,132; LLCP2022XPT.zip] --> B[Lọc 13 bang DIABTYPE<br/>& bỏ biến rò rỉ<br/>N=86,786]
  B --> C[Stratified Split 70/15/15<br/>Train=60,750 | Val=13,018 | Test=13,018]
  C --> D[ColumnTransformer + Pipeline<br/>fit trên Train only]
  D --> E[Baselines: LR, Linear SVM Calib,<br/>RF, LightGBM] --> G[Tinh chỉnh Threshold trên Val<br/>Đánh giá Test + 300 Bootstrap 95% CI]
  D --> F[Proposed: XGBoost<br/>Expanded 12 vars] --> G --> H[Ablation Study & Bảng/Hình<br/>trong báo cáo KT2/KT3]
```

| Bước | Script / notebook | Đầu vào | Đầu ra (file, checksum) | Nhánh | Phụ trách |
|---|---|---|---|---|---|
| 1. Tải & làm sạch dữ liệu | Colab Notebook (`source: 44`) | `LLCP2022XPT.zip` (445,132 dòng, SHA-256: `b6319c94...dcfeb`) | Cohort sạch `N = 86,786` (SHA-256: `3aa3c6da...209`) | `gd5-proposed-model` | 202414848 |
| 2. Chia tập 70/15/15 & Tiền xử lý | Colab Notebook (`source: 44`) | Cohort `N = 86,786` | `X_train` (60,750), `X_val` (13,018), `X_test` (13,018) | `gd5-proposed-model` | 202414848 |
| 3. Huấn luyện 5 mô hình & Bootstrap | Colab Notebook (`source: 44`) | `X_train, y_train, X_val, X_test` | Bảng chỉ số 5 mô hình (300-iter bootstrap 95% CI) | `gd5-proposed-model` | 202414848, 202414849 |
| 4. Ablation & Đánh giá Calibration | Colab Notebook (`source: 44`) | Logistic Reg (Core 7 vs. Expanded 12; `balanced` vs. `None`) | Bảng Ablation & ROC/PR Curves | `gd6-evaluation-xai` | 202414849 |

### A2. Điểm kiểm soát

| Bước phụ thuộc dữ liệu | Fit trên tập nào | file:dòng |
|---|---|---|
| `SimpleImputer` (`median` cho số / `most_frequent` cho phân loại) | Train only (`n = 60,750`) | Colab Notebook (`source: 44`), Pipeline `ColumnTransformer` |
| `StandardScaler` | Train only (`n = 60,750`) | Colab Notebook (`source: 44`), Pipeline `ColumnTransformer` |
| `OneHotEncoder(drop='first')` | Train only (`n = 60,750`) | Colab Notebook (`source: 44`), Pipeline `ColumnTransformer` |
| Tối ưu ngưỡng quyết định (F1 Threshold Tuning) | Validation only (`n = 13,018`) | Colab Notebook (`source: 44`) |
| Bootstrap 95% CI (300 lần lặp) | Test set (`n = 13,018`) | Colab Notebook (`source: 44`) |

- `assert` không trùng ID (file:dòng): Không áp dụng ID bệnh nhân — BRFSS là khảo sát cắt ngang ẩn danh (mỗi dòng là 1 người trả lời độc lập, đã chia phân tầng không hoàn lại bằng `train_test_split` với `stratify=y`). Cần bổ sung dòng `assert train.index.isdisjoint(test.index)` và `assert train.index.isdisjoint(val.index)` ở bản cập nhật repo kế tiếp để vượt qua cảnh báo `M2.SPLIT_ASSERT`.
- T0 và các biến có tại T0: Tại thời điểm phỏng vấn sàng lọc cộng đồng (không xét nghiệm máu). **12 biến:** `AGE_GROUP`, `SEX`, `BMI`, `GENHLTH`, `PHYSHLTH`, `MENTHLTH`, `EXERCISE`, `SMOKE100`, `CHECKUP`, `MEDCOST`, `EDUCATION`, `INCOME`. Các biến sau T0 (`DIABTYPE`, cờ chẩn đoán, insulin/thuốc hạ đường huyết, khám mắt/bàn chân/HbA1c) đã bị loại bỏ hoàn toàn.
- Ngưỡng quyết định chọn trên tập nào: Chọn trên tập **Validation** (tối ưu F1-Score): XGBoost `0.6482`, Random Forest `0.5789`, LightGBM `0.6291`, Logistic Regression `0.6598`, Linear SVM Calibrated `0.1939`.

### A3. Tái lập từ clone sạch

- Lệnh tái lập: `pip install -r requirements.txt && jupyter nbconvert --to notebook --execute --inplace Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb`
- Môi trường: Python 3.x · `numpy==2.4.6`, `pandas==2.2.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `lightgbm==4.6.0`, `xgboost==3.4.1`, `shap==0.54.1`, `matplotlib==3.10.0`, `seaborn==0.13.2`, `requests==2.34.2` · `RANDOM_STATE=42` · Phần cứng: Google Colab CPU.

| Chỉ số | KT2 B1 (`kiem_tra_lan_2_final.md`) | Báo cáo hiện tại (KT3) | Chạy lại (Colab `source: 44`) | Chênh lệch và lý do |
|---|---|---|---|---|
| **XGBoost ROC-AUC (95% CI)** | 0.8149 (0.8054–0.8240) | 0.8149 (0.8054–0.8240) | 0.8149 (0.8054–0.8240) | **0.0000** (đồng nhất 100%) |
| **XGBoost PR-AUC (95% CI)** | 0.3601 (0.3384–0.3821) | 0.3601 (0.3384–0.3821) | 0.3601 (0.3384–0.3821) | **0.0000** |
| **XGBoost F1-Score (95% CI)** | 0.4122 (0.3912–0.4273) | 0.4122 (0.3912–0.4273) | 0.4122 (0.3912–0.4273) | **0.0000** |
| **Random Forest Recall (95% CI)** | 0.6351 (0.6132–0.6570) | 0.6351 (0.6132–0.6570) | 0.6351 (0.6132–0.6570) | **0.0000** |
| **LightGBM ROC-AUC (95% CI)** | 0.8126 (0.8027–0.8219) | 0.8126 (0.8027–0.8219) | 0.8126 (0.8027–0.8219) | **0.0000** |
| **Linear SVM Calib Brier Score** | 0.0926 | 0.0926 | 0.0926 | **0.0000** |

## B. Review

### B1. Review tự động

- SHA được review: `af6f8fb` (nhánh `gd6-evaluation-xai`) · Ngày chạy: `2026-12-29`
- Lệnh: `python scripts/review_project.py submissions/type_2_diabetes_risk_prediction_using_clinical_and_lifestyle_factor_N28 --milestone m4 --online`
- Tóm tắt: **19 ✅ đạt · 5 ⚠️ cần cải thiện · 3 ❌ chưa đạt · 5 👤 cần GV đánh giá · 4 ➖ không áp dụng** (Đã quét: 18 file, 1 notebook, 5 tài liệu báo cáo, 13 mục `.bib`).

| Tiêu chí (M1–M4, FINAL) | 🟢/🟡/🔴 | Ghi chú |
|---|---|---|
| M0 — Cấu trúc & thông tin bài nộp | 🟡 (70–89%) | 3 ✅, 1 ⚠️ (`S.MANIFEST`: tên thư mục `N28` ≠ `nhom28` trong `submission.json`) |
| M1 — Phát biểu bài toán (4đ) | 🟢 (≥90%) | 1 ✅ (`M1.PROBLEM`) |
| M1 — Khảo sát y văn (4đ) | 🟢 (≥90%) | 2 ✅ (`M1.LIT_COUNT`, `M1.LIT_MATRIX`) |
| M1 — EDA (5đ) | 🟢 (≥90%) | 1 ✅ (`M1.EDA`) |
| M1 — Kỷ luật Git (2đ) | 👤 GV đánh giá | 49 commit, 0/49 đúng chuẩn `<type>(<scope>): <subject>` |
| M2 — Zero-Leakage (8đ) | 🔴 (<70%) | 2 ✅, 1 ⚠️ (`M2.SPLIT_ASSERT`), 1 ❌ (`M2.SPLIT_PATIENT` — xem giải trình B2) |
| M2 — Tiền xử lý đặc thù y sinh (5đ) | 🟢 (≥90%) | 1 ✅ (`M2.PREPROCESS`) |
| M2 — Mô hình Baseline (5đ) | 🟢 (≥90%) | 1 ✅ (`M2.BASELINE`: 5 mô hình) |
| M2 — Quy trình PR & Review (2đ) | 👤 GV đánh giá | Kiểm tra PR #35 |
| M3 — Mô hình đề xuất (10đ) | 👤 GV đánh giá | XGBoost (dẫn đầu ROC-AUC `0.8149`, PR-AUC `0.3601`, F1 `0.4122`) |
| M3 — Ablation Study (8đ) | 🟢 (≥90%) | 1 ✅ (`M3.ABLATION`) |
| M3 — Huấn luyện & chống quá khớp (4đ) | 🟡 (70–89%) | 1 ⚠️ (`M3.REGULARIZATION`: chưa vẽ learning curve Train/Val) |
| M3 — MLOps Tracking (3đ) | 🔴 (<70%) | 1 ❌ (`M3.TRACKING`: chưa dùng W&B / TensorBoard) |
| M4 — Đa độ đo, 95% CI & Calibration (6đ) | 🟢 (≥90%) | 3 ✅ (`M4.METRICS`, `M4.CI`, `M4.CALIBRATION`) |
| M4 — XAI (6đ) | 🟢 (≥90%) | 1 ✅ (`M4.XAI`), 1 👤 (`M4.XAI_CASES`) |
| M4 — Phân tích lỗi sai (3đ) | 🟡 (70–89%) | 1 ⚠️ (`M4.ERROR_ANALYSIS`: cần chi tiết nguyên nhân y học hơn) |

### B2. Xử lý phát hiện

| Mã check | Mức (❌/⚠️) | file:dòng | Lỗi thật / dương tính giả | Hành động (SHA sửa / giải trình) | Người xử lý | Kết quả review lại |
|---|---|---|---|---|---|---|
| `M2.SPLIT_PATIENT` | ❌ | Notebook (cell chia tập) | **Dương tính giả** | Dữ liệu CDC BRFSS 2022 là khảo sát cắt ngang ẩn danh (1 dòng = 1 người trả lời độc lập, không có `patient_id` lặp lại). Đã chia `train_test_split` không hoàn lại (`stratify=y`). | 202414848 | Đã giải trình |
| `M2.SPLIT_ASSERT` | ⚠️ | Notebook (cell chia tập) | Lỗi thật (thiếu dòng assert) | Cần bổ sung `assert train.index.isdisjoint(val.index) and train.index.isdisjoint(test.index)` ở bản cập nhật sau. | 202414848 | Ghi nhận (chưa chạy lại) |
| `M3.TRACKING` | ❌ | Notebook | Lỗi thật (không dùng W&B) | Dự án ML cổ điển trên tabular chạy Colab cố định seed, lưu log trực tiếp ra bảng CSV. | 202414848 | Đã giải trình |
| `I.CITATION_INTEGRITY` | ❌ | `report/references.bib` | Lỗi thật (DOI lệch/không tồn tại trên Crossref) | Ghi nhận 1 citekey lỗi, 1 DOI không tồn tại (`10.3390/ijerph18063346`) và 2 DOI lệch tiêu đề (`10.1007/s40200-022-01007-1`, `10.18632/aging.103262`). Nhóm sẽ rà soát và sửa trực tiếp trong `report/references.bib`. | 202414849 | Đang xử lý |
| `S.MANIFEST` | ⚠️ | `submission.json` | Lỗi thật (khác hậu tố) | Tên thư mục dùng `N28` trong khi `group_code` là `nhom28`. Ghi nhận để đồng bộ nếu GV yêu cầu. | 202414848 | Ghi nhận |
| `I.RESULT_TRACE` | ⚠️ | Báo cáo / CSV | Lỗi thật (lẫn bản `80/20` cũ với `70/15/15` mới) | Đã đồng bộ hoàn toàn sang bản **`70/15/15`** (`source: 44`) trong cả `kiem_tra_lan_2_final.md` và `kiem_tra_lan_3_final.md`. | 202414849 | Đã đồng bộ |

### B3. Review nội bộ qua PR

| PR (link) | Tác giả | Reviewer | Nội dung review chính | Commit sửa | Bài học |
|---|---|---|---|---|---|
| https://github.com/fossbk-spec/hmyt-project/pull/35 | 202414848, 202414849 | Giảng viên & nhóm | Đồng bộ số liệu, bỏ SMOTE, thêm `docs/ai_disclosure_log.md` và `slides/` | `343ca59` | Kiểm tra chéo SSoT giữa notebook, KT2, KT3 và slide trước khi chốt |

### B4. Biomedical Reproducibility Checklist

| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|
| Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh | Đạt | CDC BRFSS 2022 public domain (`data/datasheet.md`, KT2 C1) | — |
| Chia theo bệnh nhân + assert | Chưa | Stratified 70/15/15 (mỗi dòng 1 respondent độc lập), **thiếu lệnh `assert`** | Thêm `assert index.isdisjoint` vào notebook trước Final |
| Scaler/Imputer/chọn đặc trưng/SMOTE chỉ fit trên Train | Đạt | `ColumnTransformer` encapsulated trong `Pipeline`, không dùng SMOTE | — |
| Cố định random seed | Đạt | `RANDOM_STATE = 42` trong notebook | — |
| `requirements.txt` cố định phiên bản; README có lệnh tái lập | Đạt | Ghim `==` 10 thư viện + lệnh `nbconvert` trong `README.md` | — |
| Sens, Spec, F1, ROC-AUC, PR-AUC + 95% CI | Đạt | 300-iter bootstrap 95% CI cho ROC-AUC, PR-AUC, F1, Recall, Precision (KT2 B1) | — |
| XAI + phân tích lỗi | Đạt | Ablation Study (KT2 B2), đánh giá Linear SVM Calibrated vs. Tree models | — |
| Số liệu truy vết được tới output | Đạt | Khớp 100% với Colab Notebook (`source: 44`) | — |
| Trích dẫn có trong `.bib`, DOI đã xác minh | Chưa | Có 1 DOI lỗi & 2 DOI lệch tiêu đề ghi nhận ở `B2` (`I.CITATION_INTEGRITY`) | Kiểm tra & cập nhật lại trực tiếp trong `report/references.bib` trước Final |
| AI Disclosure + `docs/ai_disclosure_log.md` | Đạt | Mục F dưới đây & KT2 D | — |

### B5. Review lại y văn

- Bài thêm / bỏ giữa KT1 và KT2, lý do: KT2 A2 tổng hợp 11 bài báo cốt lõi (2019–2022) với ma trận chuẩn so sánh trực tiếp BRFSS/NHANES/EHR.

| # bài | Số liệu trong ma trận | Vị trí trong PDF gốc | Khớp? |
|---|---|---|---|
| Xie et al., 2019 (#1) | Neural Network ROC-AUC = 0.7949 | Results / Table | Khớp |
| Dinh et al., 2019 (#2) | XGBoost ROC-AUC = 0.8620 (có lab); 0.7370 (không lab) | Abstract / Results | Khớp |
| Chang et al., 2022 (#9) | CatBoost ROC-AUC = 0.8200 | Abstract / Results | Khớp |

- Cách chọn ngẫu nhiên 3 số liệu: Chọn đại diện 3 nhóm bài (BRFSS 2014 nền tảng, NHANES có/không xét nghiệm máu, BRFSS 2015 mới hơn).
- Kết quả kiểm DOI (`--online`): Còn lỗi kiểm định Crossref tại `report/references.bib` (chi tiết tại mục B2 `I.CITATION_INTEGRITY`) — nhóm đang rà soát cập nhật trước Final.
- So sánh với y văn bằng kết quả cuối, các điểm không công bằng: **XGBoost** của nhóm đạt **ROC-AUC = 0.8149** (95% CI: 0.8054–0.8240), vượt Xie et al. (`0.7949`), Deberneh & Kim (`0.7770`), và Ravaut et al. (`0.8026`), tiệm cận Chang et al. (`0.8200`). So sánh với Dinh et al. (`0.8620`) **không công bằng** vì họ dùng xét nghiệm máu xâm lấn (khi bỏ lab markers, AUC của họ giảm xuống `0.7370`).

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

| Việc | Phụ trách | Mốc | Ngày dự kiến (KT2) | Ngày xong | Bằng chứng | Lệch (ngày) + lý do |
|---|---|---|---|---|---|---|
| Dựng pipeline 70/15/15 + 5 mô hình | 202414848 | M3 | 08/11/2026 | 10/11/2026 | Colab Notebook (`source: 44`) | +2 ngày (chuẩn hóa bỏ SMOTE & tune threshold trên Val) |
| Ablation Study & 300-iter bootstrap 95% CI | 202414848, 202414849 | M3 | 10/11/2026 | 10/11/2026 | `kiem_tra_lan_2_final.md` (B1, B2) | 0 ngày |
| Literature matrix, PROBAST+AI & KT2 | 202414849 | M3 | 10/11/2026 | 10/11/2026 | `kiem_tra_lan_2_final.md` | 0 ngày |
| Hoàn thiện KT3 & đồng bộ SSoT KT1–KT2–KT3 | 202414848, 202414849 | KT3 | 26/12/2026 | 30/12/2026 | `kiem_tra_lan_3_final.md` | +4 ngày (rà soát & đồng bộ lại toàn bộ số liệu `70/15/15`) |
| Calibration hậu nghiệm (XGBoost) & SHAP/Fairness | 202414848, 202414849 | M4/Final | 24/11/2026 | Đang thực hiện | Bảng B2 & E3 | Tiếp tục trước Final |

### C2. Kỷ luật Git

| Nhánh | Có? | SHA cuối |
|---|---|---|
| `gd5-proposed-model` | Có | `343ca59` |
| `gd6-evaluation-xai` | Có | `af6f8fb` (và commit cập nhật KT3 này) |

- Issue báo cáo tuần: Theo dõi qua PR #35 và issue lớp trên `fossbk-spec/hmyt-project`.
- Commit đúng quy ước: **0/49** commit chạm thư mục đúng chuẩn `<type>(<scope>): <subject>` (nhóm commit chủ yếu qua giao diện GitHub web nên giữ message mặc định `Create`/`Update`).
- Commit theo thành viên (alias): 49 commit, 1 tài khoản đại diện đẩy lên fork (`karma245` / 2 thành viên `202414848`, `202414849`).

### C3. Vai trò và đóng góp

| Vai trò CRediT | MSSV/alias | Sản phẩm chính | Bằng chứng | Khác KT1? |
|---|---|---|---|---|
| Conceptualization & Methodology | 202414848 | Pipeline zero-leakage, chia 70/15/15, huấn luyện 5 mô hình | Colab Notebook (`source: 44`) | Không |
| Formal Analysis & Visualization | 202414849 | EDA, Ablation Study, Calibration diagnostics, biểu đồ ROC/PR | `kiem_tra_lan_2_final.md` (B1, B2) | Không |
| Data Curation | 202414848 | `data/datasheet.md`, từ điển biến, lọc 13 bang | `data/datasheet.md`, Mục D3 | Không |
| Writing — Original Draft & Review | 202414848, 202414849 | Báo cáo KT2, KT3, phụ lục TRIPOD+AI/PROBAST+AI | `kiem_tra_lan_2_final.md`, `kiem_tra_lan_3_final.md` | Không |

### C4. Rủi ro và nhật ký quyết định

| Rủi ro (KT2 B5) | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
| Calibration bị lệch do `class_weight` | Các mô hình có trọng số (`balanced` / `scale_pos_weight`) có Brier `0.1732–0.1859`, cao gần gấp đôi bản không trọng số / đã hiệu chuẩn (`0.0926`) | Ghi nhận rõ trong Ablation B2; đề xuất bọc `CalibratedClassifierCV` cho XGBoost ở bước kế tiếp | KT2 B1, B2 |
| Thiết kế cắt ngang & recall bias | Các biến lối sống (BMI, vận động) thu cùng lúc với chẩn đoán | Nêu rõ giới hạn tại E3, không khẳng định quan hệ nhân quả | KT2 C3, E3 |

| Ngày | Quyết định | Phương án đã cân nhắc | Lý do chọn | Bằng chứng |
|---|---|---|---|---|
| 10/11/2026 | Chọn chia tập **70/15/15** | `80/20` vs. `70/15/15` | Có riêng tập **Validation (13,018)** để tinh chỉnh ngưỡng F1 mà không rò rỉ tập Test | Colab Notebook (`source: 44`) |
| 10/11/2026 | Bỏ SMOTE, dùng `class_weight` / threshold tuning | SMOTE vs. Class weighting | Tránh biến dạng phân phối xác suất trên biến phân loại | KT2 B2 |
| 16/12/2026 | Ghim phiên bản `==` trong `requirements.txt` | `>=` vs. `==` | Đảm bảo tái lập đúng môi trường Colab | `requirements.txt` |

- Rủi ro còn lại đến Final: Dữ liệu cắt ngang chưa có xét nghiệm HbA1c kiểm chứng; cần hoàn thiện hậu hiệu chuẩn xác suất cho XGBoost (`Brier 0.1814 -> ~0.0926`) và sửa lỗi DOI trong `report/references.bib`.

## D. Quản lý dữ liệu nghiên cứu

### D1. Vòng đời dữ liệu

| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. Lập kế hoạch / DMP | Xây dựng `datasheet.md`, quy ước chống leakage | `data/datasheet.md` | Chưa có file `dmp.json` (maDMP) |
| 2. Thu thập | Tải tự động `LLCP2022XPT.zip` từ CDC (**445,132** bản ghi) | Link CDC, SHA-256 ở KT2 C1 | Chỉ bao phủ 13 tiểu bang có mô-đun `DIABTYPE` |
| 3. Xử lý và làm sạch | Xử lý mã khuyết `7, 9, 77, 99` -> `NaN`, bỏ biến rò rỉ | Colab Notebook (`source: 44`) | Chưa kiểm định trọng số khảo sát `_LLCPWT` |
| 4. Chuẩn hóa | `SimpleImputer`, `StandardScaler`, `OneHotEncoder(drop='first')` (Train-only) | Colab Notebook (`source: 44`) | Không ánh xạ mã chuẩn ICD-10/LOINC |
| 5. Phân tích và tái lập | Ghim `requirements.txt` (`==`), 300-iter Bootstrap CI, Tune threshold trên Val | Colab Notebook (`source: 44`) | — |
| 6. FAIR và chia sẻ | Công khai code, `datasheet.md`, báo cáo trên GitHub | Fork `karma245/hmyt-project` | Không tái phân phối file thô CDC (chỉ dẫn link gốc) |
| 7. Lưu trữ và hủy an toàn | Lưu bản sao đồng bộ trên Google Drive `02 Report/` | Drive + GitHub | Không áp dụng hủy dữ liệu (public domain) |
| Lớp ngang: quản trị | Phân công Data Steward trong nhóm | `docs/ai_disclosure_log.md` | — |
| Lớp ngang: bảo mật, riêng tư | Che họ tên trong KT1 PDF, không có PII thật | `kiem_tra_lan_1.pdf`, KT2/KT3 | — |
| Lớp ngang: pháp lý, đạo đức | Dữ liệu CDC BRFSS mở, phi định danh, miễn trừ đạo đức IRB | `data/datasheet.md` | — |
| Lớp ngang: Data Steward | 202414848 phụ trách kiểm soát phiên bản & checksum | KT2 C1 | — |

### D2. DMP rút gọn (≤ 2 trang)

1. **Loại dữ liệu:** Dữ liệu thô là khảo sát bảng SAS Transport (`LLCP2022XPT.zip`, **445,132** dòng, public domain). Dữ liệu dẫn xuất gồm cohort sạch (`N = 86,786`, 12 biến dự đoán + 1 biến mục tiêu), bảng đánh giá 5 mô hình và Ablation Study.
2. **Công cụ, phần mềm, mã nguồn:** Python 3.x trên Google Colab, các thư viện ghim cứng trong `requirements.txt` (`pandas==2.2.3`, `scikit-learn==1.6.1`, `lightgbm==4.6.0`, `xgboost==3.4.1`, `shap==0.54.1`...).
3. **Chuẩn dữ liệu:** Không áp dụng chuẩn ICD-10/LOINC/HL7 FHIR — vì BRFSS là bộ khảo sát cộng đồng tự báo cáo dùng codebook riêng của CDC (không phải bệnh án EHR). Hệ quả: hạn chế liên thông trực tiếp với hệ thống bệnh viện.
4. **Bảo tồn, kho lưu trữ, thời hạn:** Code, `datasheet.md`, và báo cáo lưu vĩnh viễn trên GitHub (`karma245/hmyt-project`) và Google Drive nhóm (`02 Report/`). Không commit file `.XPT` thô lên Git; người dùng tải lại từ máy chủ CDC.
5. **Truy cập, tái sử dụng, quyền riêng tư:** Dữ liệu CDC BRFSS 2022 là dữ liệu công khai (public domain), đã được CDC khử định danh hoàn toàn (không có tên, địa chỉ, số điện thoại). Rủi ro tái định danh cực thấp do kích thước mẫu lớn và gom nhóm tuổi/thu nhập.
6. **Giám sát thực hiện:** Data Steward (`202414848`) kiểm tra đồng bộ giữa notebook (`source: 44`), `kiem_tra_lan_2_final.md` và `kiem_tra_lan_3_final.md` trước mỗi lần nộp.

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò | Tài liệu của nhóm (đường dẫn) |
|---|---|
| Protocol | `kiem_tra_lan_2_final.md` (A1–A4, C2) & báo cáo IEEE |
| DMP | Mục D2 của file này + `data/datasheet.md` |
| CRF / bảng biến | `data/datasheet.md` + bảng từ điển ngay dưới |

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền giá trị / mã hóa | Có tại T0? | Nguồn (cột/thẻ gốc) | % thiếu |
|---|---|---|---|---|---|---|---|
| `TARGET` | Nhãn tiểu đường tuýp 2 | Binary | — | `0` (Không bệnh), `1` (T2D) | Nhãn Y | `DIABETE4`, `DIABTYPE` | **0.00%** (sau lọc) |
| `INCOME` | Nhóm thu nhập hộ gia đình | Ordinal | — | Mã nhóm thu nhập CDC | Có | `_INCOMG1` | **21.96%** |
| `BMI` | Chỉ số khối cơ thể | Float | kg/m² | Số liên tục | Có | `_BMI5` / 100 | **10.69%** |
| `SMOKE100` | Từng hút ≥100 điếu thuốc | Binary | — | `1` (Có), `2` (Không) | Có | `SMOKE100` | **7.60%** |
| `PHYSHLTH` | Số ngày sức khỏe thể chất kém (30 ngày) | Int | ngày | 0–30 | Có | `PHYSHLTH` | **2.40%** |
| `AGE_GROUP` | Nhóm tuổi | Ordinal | — | 1–13 (mã CDC `_AGEG5YR`) | Có | `_AGEG5YR` | **2.15%** |
| `MENTHLTH` | Số ngày sức khỏe tinh thần kém (30 ngày) | Int | ngày | 0–30 | Có | `MENTHLTH` | **2.02%** |
| `CHECKUP` | Thời gian từ lần khám định kỳ cuối | Ordinal | — | 1–4 | Có | `CHECKUP1` | **1.28%** |
| `EDUCATION` | Trình độ học vấn | Ordinal | — | 1–4 | Có | `_EDUCAG` | **0.46%** |
| `MEDCOST` | Gặp rào cản chi phí y tế | Binary | — | `1` (Có), `2` (Không) | Có | `MEDCOST1` | **0.32%** |
| `GENHLTH` | Tự đánh giá sức khỏe chung | Ordinal | — | 1 (Xuất sắc) – 5 (Kém) | Có | `GENHLTH` | **0.27%** |
| `EXERCISE` | Có vận động thể chất (30 ngày) | Binary | — | `1` (Có), `2` (Không) | Có | `EXERANY2` | **0.24%** |
| `SEX` | Giới tính sinh học | Binary | — | `1` (Nam), `2` (Nữ) | Có | `SEXVAR` | **0.00%** |

### D4. Truy vết nguồn gốc

- Sơ đồ luồng số lượng: **`445,132`** (bản ghi thô CDC BRFSS 2022) → lọc 13 bang có mô-đun `DIABTYPE` (`[10, 13, 18, 23, 28, 29, 32, 38, 45, 46, 50, 55, 78]`) và loại T1D/thai kỳ/tiền tiểu đường (loại **`358,346`** dòng) → **`86,786`** mẫu sạch (`76,227` Class 0 [87.83%] / `10,559` Class 1 [12.17%]) → chia phân tầng **70/15/15** → **`60,750`** Train / **`13,018`** Val / **`13,018`** Test.
- Phiên bản + checksum (so với KT2 C1): Không đổi dữ liệu gốc (`LLCP2022XPT.zip`, SHA-256: `b6319c949b7289f8020fc903c3c2d38fe7e0b28ad703dcd81547f5cd0c0dcfeb`).

| Quyết định làm sạch | Số mẫu bị ảnh hưởng | file:dòng | Lý do |
|---|---|---|---|
| Lọc 13 bang `DIABTYPE` & loại T1D/thai kỳ | **358,346** dòng bị loại | Colab Notebook (`source: 44`) | Tránh lẫn bệnh sinh tự miễn/thai kỳ vào T2D |
| Chuyển mã `7, 9, 77, 99` sang `NaN` | Đã recode trước `ColumnTransformer` | Colab Notebook (`source: 44`) | Tránh coi mã "Từ chối/Không biết" là giá trị số thật |

### D5. Lỗi thượng nguồn

- Lỗi: Không nhất quán phiên bản giữa các bản nháp báo cáo (`80/20` với `N_raw = 356,158` và `1,000 bootstrap` ở bản nháp KT3 cũ vs. `70/15/15` với `N_raw = 445,132` và `300 bootstrap` ở notebook thực tế `source: 44`), kèm nhầm tên 2 biến (`ALCOHOL`, `DIFFWALK`) trong KT2 cũ.
- Phát hiện ở đâu, khi nào: Khi đối chiếu chéo toàn bộ KT1, KT2, KT3 với output Colab (`source: 44`) ngày 30/12/2026.
- Gốc ở giai đoạn: Giai đoạn 3 & 5 (Xử lý & Phân tích khi chuyển đổi giữa các lần chạy thử nghiệm).
- Chi phí sửa: Rà soát và đồng bộ lại hoàn toàn `kiem_tra_lan_2_final.md` và `kiem_tra_lan_3_final.md`.
- Mục DMP lẽ ra đã chặn: Mục 6 (Giám sát thực hiện — đối chiếu tự động SSoT trước khi nộp).

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

| Câu hỏi (KT1) | Gap | Phương pháp | Kết quả (metric chính, 95% CI) | Hạn chế |
|---|---|---|---|---|
| Có thể sàng lọc T2D không xâm lấn trên cộng đồng mà không bị rò rỉ dữ liệu? | G1, G2, G3 | Zero-leakage pipeline (70/15/15), tune threshold trên Val, 5 mô hình | **XGBoost:** ROC-AUC **0.8149** (0.8054–0.8240), PR-AUC **0.3601** (0.3384–0.3821), F1 **0.4122** (0.3912–0.4273) | Khảo sát cắt ngang tự báo cáo, chưa có HbA1c khẳng định |

- Kết quả có trả lời câu hỏi lâm sàng ở KT1 không: **Có ở mức sàng lọc ban đầu (community-level screening)** — mô hình XGBoost đạt ROC-AUC `0.8149` và Random Forest đạt độ nhạy `0.6351` chỉ từ 12 câu hỏi không xâm lấn, phù hợp để sàng lọc phân tầng rủi ro trước khi làm xét nghiệm HbA1c khẳng định.

### E2. PROBAST+AI lần 2

| Miền | Nguy cơ ở KT2 | Nguy cơ hiện nay | Lý do thay đổi | Bằng chứng |
|---|---|---|---|---|
| Người tham gia và nguồn dữ liệu | Low | Low | Giữ nguyên (13 tiểu bang tham gia mô-đun `DIABTYPE`, `N = 86,786`) | `kiem_tra_lan_2_final.md` (C3) |
| Biến dự báo | Unclear | Unclear | Đã chuẩn hóa đúng 12 biến thực tế, nhưng vẫn có sai số tự báo cáo | `kiem_tra_lan_2_final.md` (C3), Mục D3 |
| Kết cục | High | High | Tự báo cáo `DIABETE4/DIABTYPE`, thiếu xét nghiệm HbA1c kiểm chứng | `kiem_tra_lan_2_final.md` (C3) |
| Phân tích | Low | Low | Pipeline fit-on-train-only, chia 70/15/15, tune threshold trên Val, 300-iter Bootstrap CI | Colab Notebook (`source: 44`) |

### E3. Ba điểm yếu lớn nhất

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Sửa trước Final? |
|---|---|---|---|---|
| 1 | Thiết kế cắt ngang, chưa có xét nghiệm máu khẳng định | KT2 C3, E2 | Không dự báo khởi phát tương lai; có thể sót ca chưa chẩn đoán ở Class 0 | Không (bản chất dữ liệu BRFSS) |
| 2 | Chưa áp dụng trọng số khảo sát phức hợp `_LLCPWT` | Mục D1 | Chỉ số phản ánh mẫu nghiên cứu, chưa khái quát toàn dân số Hoa Kỳ | Có thể bổ sung ở hướng phát triển |
| 3 | Dịch chuyển xác suất do `class_weight` (Brier XGBoost `0.1814` vs. Linear SVM Calibrated `0.0926`) | KT2 B1, B2 | Xác suất đầu ra hơi cao hơn thực tế | Có (bọc `CalibratedClassifierCV` cho XGBoost) |

## F. Khai báo dùng AI

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| Google Gemini | Rà soát chéo SSoT giữa KT1, KT2, KT3 và notebook `source: 44`; phát hiện các điểm mâu thuẫn nội tại và định dạng báo cáo chuẩn đề bài | Nhóm tự chạy lại toàn bộ notebook trên Google Colab (`source: 44`), đối chiếu trực tiếp mọi con số (`445,132`, `86,786`, `70/15/15`, tỷ lệ `% thiếu`, bảng 5 mô hình và Ablation) với output thực tế |
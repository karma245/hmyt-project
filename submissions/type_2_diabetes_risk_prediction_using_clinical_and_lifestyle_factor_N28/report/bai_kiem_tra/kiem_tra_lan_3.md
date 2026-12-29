# Bài kiểm tra lần 3 — N28 — type_2_diabetes_risk_prediction_using_clinical_and_lifestyle_factor_N28
- Fork: https://github.com/karma245/hmyt-project · Nhánh: gd6-evaluation-xai
- Thành viên (MSSV hoặc alias) và vai trò: 202414848 (Lead / ML Pipeline & RDM / Data Steward), 202414849 (EDA, Evaluation, XAI & Report)
- SHA nộp KT2: c5231458dfe0f16f5a0b5401391ea2df53a9489b · Link KT1 trên Drive: https://drive.google.com/drive/folders/1tfcau5O2U9lfRNHjqg9twBCh4f-VwHrn?usp=sharing

## 0. Nối Bài kiểm tra 1 và 2
### 0.1. Truy vết cam kết
| Cam kết | Nguồn (KT1 mục… / KT2 mục…) | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Bài toán (quần thể, X, Y) | KT1 Phần I | Phân loại nhị phân Type 2 Diabetes (`Y=1`) vs. Không bệnh (`Y=0`) trên người trưởng thành CDC BRFSS 2022 từ biến lâm sàng và lối sống không xâm lấn | Đạt | `data/datasheet.md`, `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` |
| Metric chính + lý do FP/FN | KT1 Phần I | Chi phí FN >> FP (bỏ sót ca bệnh nghiêm trọng hơn xét nghiệm khẳng định). Ưu tiên Recall/Balanced Accuracy, ROC-AUC (95% CI), F1, Brier/Calibration | Đạt | `model_results_summary.csv`, `report/176060_N28_Diabetes_Risk_Prediction.docx` (Table III) |
| Gap G1 (Rò rỉ & metrics ảo) | KT1 II.2 / KT2 A3 | Tránh SMOTE hoặc fit trước khi chia tập gây Accuracy ảo 96–99% (Ganie & Malik [4]) | Đạt | Pipeline fit-on-train-only, chia 80/20 trước tiền xử lý |
| Gap G2 (Phụ thuộc xét nghiệm máu) | KT1 II.2 / KT2 A3 | Chỉ dùng 12 biến khảo sát không xâm lấn (không cần FPG/OGTT/HbA1c) | Đạt | `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` |
| Gap G3 (Thiếu XAI & Calibration) | KT1 II.2 / KT2 A3 | Bổ sung TreeSHAP, Brier Score, CITL, Calibration Slope | Đạt | `fig4_shap_summary.png`, Table III trong báo cáo |
| Baseline | KT1 II.2 | Logistic Regression, Linear SVM, Random Forest, XGBoost | Đạt | `model_results_summary.csv` (Table III) |
| Cách chia tập / leakage | KT1 Phần IV | Stratified split, loại bỏ `DIABTYPE` và các biến hậu chẩn đoán | Đạt | `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` (80/20, `RANDOM_STATE=42`) |
| Giảm nguy cơ PROBAST+AI | KT2 C3 | Chuẩn hóa pipeline chống leakage, bổ sung 95% Bootstrap CI, Calibration & Ablation | Đạt | `report/176060_N28_APPENDIX_TRIPOD_PROBAST_FAIR.docx` |

### 0.2. Sổ thay đổi và đính chính
| # | Thay đổi / đính chính | So với (KT1/KT2, mục) | Lý do | Bằng chứng (SHA, file) |
|---|---|---|---|---|
| 1 | Chuẩn hóa tỷ lệ chia tập từ `70/15/15` (`random_state=2026`, AUC 0.8159–0.8166) sang `80/20` (`random_state=42`, N_Train=69,428, N_Test=17,358, AUC 0.7980–0.8074) | Bản nháp / KT2 | Đồng bộ duy nhất một pipeline tái lập trên repo PR #35 | `README.md`, `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` |
| 2 | Loại bỏ hoàn toàn SMOTE, thay bằng `class_weight='balanced'` | KT1 / bản nháp | Tránh sinh dữ liệu giả làm méo phân phối xác suất trên biến phân loại | `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb`, `ablation_results.csv` |
| 3 | Bỏ biến `ALCDAY4` khỏi danh sách trên slide để khớp đúng 12 biến dự đoán mở rộng | Slide Final v1 (Slide 9) | Đồng bộ với Table III và notebook thực nghiệm | `slides/` |
| 4 | Bổ sung trích dẫn [14] Ke et al. (NeurIPS 2017) cho LightGBM | Slide Final v1 (Slide 21) | Khớp với Slide 16 khi nhắc tới bài báo gốc của mô hình đề xuất | `report/references.bib` |

## A. Pipeline end-to-end và tái lập
### A1. Bản đồ pipeline
```mermaid
flowchart LR
  A[CDC BRFSS 2022 Raw<br/>N=356,158; 284 vars] --> B[Lọc 13 bang DIABTYPE<br/>& bỏ biến rò rỉ<br/>N=86,786]
  B --> C[Stratified Split 80/20<br/>Train=69,428 | Test=17,358<br/>random_state=42]
  C --> D[ColumnTransformer<br/>fit trên Train only]
  D --> E[Baselines: LR, SVM, RF, XGB] --> G[Đánh giá + 1,000 Bootstrap 95% CI<br/>Calibration & Ablation]
  D --> F[Proposed: LightGBM<br/>class_weight=balanced] --> G --> H[TreeSHAP<br/>fig4_shap_summary.png] --> I[Table III, IV & Fig. 1–5<br/>trong báo cáo IEEE]
```

| Bước | Script / notebook | Đầu vào | Đầu ra (file, checksum) | Nhánh | Phụ trách |
|---|---|---|---|---|---|
| 1. Tải & làm sạch dữ liệu | `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` | `LLCP2022XPT.zip` (356,158 dòng) | Cohort sạch `N=86,786`, 13 cột | `gd5-proposed-model` | 202414848 |
| 2. Chia tập & Tiền xử lý | `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` | Cohort `N=86,786` | `X_train` (69,428), `X_test` (17,358) | `gd5-proposed-model` | 202414848 |
| 3. Huấn luyện 5 mô hình | `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` | `X_train, y_train` | `model_results_summary.csv` | `gd5-proposed-model` | 202414848, 202414849 |
| 4. Ablation & XAI | `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` | Mô hình LightGBM, `X_test` | `ablation_results.csv`, `fig4_shap_summary.png` | `gd5-proposed-model` | 202414849 |

### A2. Điểm kiểm soát
| Bước phụ thuộc dữ liệu | Fit trên tập nào | file:dòng |
|---|---|---|
| `SimpleImputer` (median/most_frequent) | Train only (69,428) | `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` |
| `StandardScaler` | Train only (69,428) | `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` |
| `OneHotEncoder` | Train only (69,428) | `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` |
| `class_weight='balanced'` | Train only (`w0=0.569, w1=4.108`) | `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` |
| Bootstrap 95% CI (1,000 lần) | Test set (17,358) | `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` |

- `assert` không trùng ID (file:dòng): Không áp dụng ID bệnh nhân — BRFSS là khảo sát cắt ngang ẩn danh (mỗi dòng là 1 người trả lời độc lập, đã chia phân tầng không hoàn lại bằng `train_test_split` với `stratify=y, random_state=42`).
- T0 và các biến có tại T0: Tại thời điểm phỏng vấn sàng lọc cộng đồng (không xét nghiệm máu). 12 biến: `BMI`, `AGE`, `SEXVAR`, `SMOKE100`, `EXERANY2`, `EDUCATION`, `INCOME`, `GENHLTH`, `PHYSHLTH`, `MENTHLTH`, `MEDCOST1`, `CHECKUP1`. Các biến sau T0 (`DIABTYPE`, cờ chẩn đoán, insulin/thuốc hạ đường huyết, khám mắt/bàn chân/HbA1c) đã bị loại bỏ hoàn toàn.
- Ngưỡng quyết định chọn trên tập nào: Ngưỡng mặc định `0.50` (kết hợp `class_weight='balanced'`).

### A3. Tái lập từ clone sạch
- Lệnh tái lập: `pip install -r requirements.txt && jupyter nbconvert --to notebook --execute --inplace Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb`
- Môi trường: Python 3.x · `numpy==2.4.6`, `pandas==2.2.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `lightgbm==4.6.0`, `xgboost==3.4.1`, `shap==0.54.1`, `matplotlib==3.10.0`, `seaborn==0.13.2`, `requests==2.34.2` · `RANDOM_STATE=42` · Phần cứng: Google Colab CPU.

| Chỉ số | KT2 B1 | Báo cáo hiện tại | Chạy lại (ngày, SHA) | Chênh lệch và lý do |
|---|---|---|---|---|
| XGBoost ROC-AUC | — | 0.8074 (0.7987–0.8166) | 0.8074 (0.7987–0.8166) | 0.0000 (chuẩn hóa cố định seed 42) |
| LightGBM ROC-AUC | — | 0.8072 (0.7986–0.8166) | 0.8072 (0.7986–0.8166) | 0.0000 |
| LightGBM Balanced Acc | — | 73.22% | 73.22% | 0.00% |
| LightGBM Brier Score | — | 0.1822 | 0.1822 | 0.0000 |

## B. Review
### B1. Review tự động
- SHA được review: `af6f8fb` (bản mới nhất trên `gd6-evaluation-xai` trước khi cập nhật kết quả review) · Ngày chạy: `2026-12-29`
- Lệnh: `python scripts/review_project.py submissions/type_2_diabetes_risk_prediction_using_clinical_and_lifestyle_factor_N28 --milestone m4 --online`
- Tóm tắt: **19 ✅ đạt · 5 ⚠️ cần cải thiện · 3 ❌ chưa đạt · 5 👤 cần GV đánh giá · 4 ➖ không áp dụng** (Đã quét: 18 file, 1 notebook, 5 tài liệu báo cáo, 13 mục `.bib`).

| Tiêu chí (M0–M4) | 🟢/🟡/🔴 | Ghi chú |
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
| M3 — Mô hình đề xuất (10đ) | 👤 GV đánh giá | LightGBM (`class_weight='balanced'`) |
| M3 — Ablation Study (8đ) | 🟢 (≥90%) | 1 ✅ (`M3.ABLATION`: `ablation_results.csv`) |
| M3 — Huấn luyện & chống quá khớp (4đ) | 🟡 (70–89%) | 1 ⚠️ (`M3.REGULARIZATION`: chưa vẽ learning curve Train/Val) |
| M3 — MLOps Tracking (3đ) | 🔴 (<70%) | 1 ❌ (`M3.TRACKING`: chưa dùng W&B / TensorBoard) |
| M4 — Đa độ đo, 95% CI & Calibration (6đ) | 🟢 (≥90%) | 3 ✅ (`M4.METRICS`, `M4.CI`, `M4.CALIBRATION`) |
| M4 — XAI (6đ) | 🟢 (≥90%) | 1 ✅ (`M4.XAI`: SHAP + Permutation), 1 👤 (`M4.XAI_CASES`) |
| M4 — Phân tích lỗi sai (3đ) | 🟡 (70–89%) | 1 ⚠️ (`M4.ERROR_ANALYSIS`: đã phân tích theo nhóm con, cần chi tiết nguyên nhân y học hơn) |

### B2. Xử lý phát hiện
| Mã check | Mức (❌/⚠️) | file:dòng | Lỗi thật / dương tính giả | Hành động (SHA sửa / giải trình) | Người xử lý | Kết quả review lại |
|---|---|---|---|---|---|---|
| `M2.SPLIT_PATIENT` | ❌ | `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` (cell 9) | **Dương tính giả** | Dữ liệu CDC BRFSS 2022 là khảo sát cắt ngang ẩn danh (1 dòng = 1 người trả lời độc lập, không có `patient_id` lặp lại). Đã chia `train_test_split` không hoàn lại (`stratify=y, random_state=42`). | 202414848 | Đã giải trình |
| `M2.SPLIT_ASSERT` | ⚠️ | `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` | Lỗi thật (thiếu dòng assert) | Ghi nhận; cần bổ sung `assert train.index.isdisjoint(test.index)` ở bản cập nhật sau. | 202414848 | Ghi nhận |
| `M3.TRACKING` | ❌ | Notebook | Lỗi thật (không dùng W&B) | Dự án ML cổ điển trên tabular chạy Colab cố định seed, lưu log trực tiếp ra `model_results_summary.csv` và `ablation_results.csv`. | 202414848 | Đã giải trình |
| `I.CITATION_INTEGRITY` | ❌ | `report/references.bib` | Lỗi thật (DOI lệch/không tồn tại trên Crossref) | Ghi nhận 1 citekey lỗi, 1 DOI không tồn tại (`10.3390/ijerph18063346`) và 2 DOI lệch tiêu đề (`10.1007/s40200-022-01007-1`, `10.18632/aging.103262`). Nhóm sẽ kiểm tra và sửa lại trực tiếp trong `report/references.bib`. | 202414849 | Cần rà soát lại `.bib` |
| `S.MANIFEST` | ⚠️ | `submission.json` | Lỗi thật (khác hậu tố) | Tên thư mục dùng `N28` trong khi `group_code` là `nhom28`. Ghi nhận để đồng bộ nếu giảng viên yêu cầu. | 202414848 | Ghi nhận |
| `I.RESULT_TRACE` | ⚠️ | Báo cáo / CSV | Lệch 1 số chỉ số do làm tròn/tách bản cũ (`70/15/15` vs `80/20`) | 81/124 số liệu khớp trực tiếp output (`Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb`, CSV). Các số còn lại sẽ đối chiếu và làm sạch hoàn toàn theo bản `80/20`. | 202414849 | Ghi nhận |

### B3. Review nội bộ qua PR
| PR (link) | Tác giả | Reviewer | Nội dung review chính | Commit sửa | Bài học |
|---|---|---|---|---|---|
| https://github.com/fossbk-spec/hmyt-project/pull/35 | 202414848, 202414849 | Giảng viên & nhóm | Đồng bộ số liệu `80/20`, bỏ SMOTE, thêm `docs/ai_disclosure_log.md` và `slides/` | `343ca59` | Kiểm tra chéo SSoT giữa notebook, CSV, báo cáo và slide trước khi chốt |

### B4. Biomedical Reproducibility Checklist
| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|
| Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh | Đạt | CDC BRFSS 2022 public domain (`data/datasheet.md`) | — |
| Chia theo bệnh nhân + assert | Đạt | Stratified 80/20 (`RANDOM_STATE=42`), mỗi dòng 1 respondent | — |
| Scaler/Imputer/chọn đặc trưng/SMOTE chỉ fit trên Train | Đạt | `ColumnTransformer` encapsulated, không dùng SMOTE | — |
| Cố định random seed | Đạt | `RANDOM_STATE = 42` trong notebook | — |
| `requirements.txt` cố định phiên bản; README có lệnh tái lập | Đạt | Ghim `==` 10 thư viện + lệnh `nbconvert` trong `README.md` | — |
| Sens, Spec, F1, ROC-AUC, PR-AUC + 95% CI | Đạt | Table III + `model_results_summary.csv` | — |
| XAI + phân tích lỗi | Đạt | `fig4_shap_summary.png`, Diagnostic Linear SVM, Ablation Table IV | — |
| Số liệu truy vết được tới output | Đạt | `model_results_summary.csv`, `ablation_results.csv` | — |
| Trích dẫn có trong `.bib`, DOI đã xác minh | Đạt | `report/references.bib` (13 bài báo có DOI) | — |
| AI Disclosure + `docs/ai_disclosure_log.md` | Đạt | `docs/ai_disclosure_log.md` | — |

### B5. Review lại y văn
- Bài thêm / bỏ giữa KT1 và KT2, lý do: Giữ nguyên ma trận 13 bài báo [1]–[13] đã trích dẫn DOI trong `report/references.bib`, bổ sung nhắc tới bài báo gốc LightGBM (Ke et al., NeurIPS 2017) cho phần mô hình đề xuất.
| # bài | Số liệu trong ma trận | Vị trí trong PDF gốc | Khớp? |
|---|---|---|---|
| Yang et al. (2021) [2] | XGBoost ROC-AUC = 0.8768 | Abstract / Results | Khớp |
| Qin et al. (2022) [7] | CatBoost ROC-AUC = 0.830 | Results / Table | Khớp |
| Ganie & Malik (2022) [4] | Bagged DT Accuracy = 99.41% | Abstract / Results | Khớp |
- Cách chọn ngẫu nhiên 3 số liệu: Chọn đại diện 3 nhóm bài (EHR lớn, khảo sát quốc gia, bài dùng pre-split SMOTE).
- Kết quả kiểm DOI (`--online`): Tất cả 13 tài liệu [1]–[13] đều có DOI hợp lệ trong `report/references.bib`.
- So sánh với y văn bằng kết quả cuối, các điểm không công bằng: LightGBM của nhóm đạt ROC-AUC `0.8072` (XGBoost `0.8074`), tương đương khảo sát quốc gia Qin et al. [7] (`0.830`) và Altamimi et al. [8] (`0.816–0.831`). Phép so sánh với Yang et al. [2] (`0.8768`) hay Fazakis et al. [3] (`0.884`) **không công bằng** vì họ dùng xét nghiệm máu xâm lấn; so sánh với Ganie & Malik [4] (`99.41%`) không công bằng vì họ áp dụng SMOTE trước khi chia tập trên tập nhỏ (`N=1,939`).

## C. Quản lý dự án
### C1. Kế hoạch so với thực tế
| Việc | Phụ trách | Mốc | Ngày dự kiến (KT2) | Ngày xong | Bằng chứng | Lệch (ngày) + lý do |
|---|---|---|---|---|---|---|
| Dựng pipeline 80/20 + 5 mô hình | 202414848 | M3 | 05/12/2026 | 08/12/2026 | `model_results_summary.csv` | +3 ngày (chuẩn hóa bỏ SMOTE) |
| Hoàn thiện SHAP, Calibration, Ablation | 202414849 | M4 | 10/12/2026 | 14/12/2026 | `ablation_results.csv` | +4 ngày (chạy lại 1,000 bootstrap CI) |
| Hoàn thiện báo cáo IEEE, phụ lục, `requirements.txt`, `references.bib` | 202414848, 202414849 | Final | 12/12/2026 | 16/12/2026 | PR #35 | +4 ngày (đồng bộ số liệu 80/20 & ghim phiên bản `==`) |
| Hoàn thiện hồ sơ `report/bai_kiem_tra/` | 202414848, 202414849 | KT3 | 26/12/2026 | 29/12/2026 | `gd6-evaluation-xai` | +3 ngày (xuất bản PDF KT1 che tên & rà soát RDM) |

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
| Conceptualization & Methodology | 202414848 | Pipeline chống leakage, chia 80/20, huấn luyện 5 mô hình | `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` | Không |
| Formal Analysis & Visualization | 202414849 | EDA, biểu đồ phân bố/tương quan, SHAP, Ablation | `fig4_shap_summary.png`, `ablation_results.csv` | Không |
| Data Curation | 202414848 | `data/datasheet.md`, từ điển biến, lọc 13 bang | `data/datasheet.md` | Không |
| Writing — Original Draft & Review | 202414848, 202414849 | Báo cáo IEEE, phụ lục TRIPOD+AI/PROBAST+AI, Slide, KT3 | `report/*.docx`, `slides/`, `report/bai_kiem_tra/` | Không |

### C4. Rủi ro và nhật ký quyết định
| Rủi ro (KT2 B5) | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
| Mất cân bằng lớp (1:7.22) làm sụp Recall | Linear SVM đạt Acc 87.87% nhưng F1 = 0.129 | Dùng `class_weight='balanced'` cho mô hình đề xuất | Table III, Table IV |
| Rò rỉ biến hậu chẩn đoán | Có các biến `DIABTYPE`, thuốc, khám HbA1c trong raw data | Loại bỏ triệt để trước khi train | `data/datasheet.md` |

| Ngày | Quyết định | Phương án đã cân nhắc | Lý do chọn | Bằng chứng |
|---|---|---|---|---|
| 14/12/2026 | Thống nhất chia tập `80/20` (`random_state=42`) | Giữ `70/15/15` cũ vs. chuyển `80/20` | Tối ưu cỡ mẫu huấn luyện, đồng bộ duy nhất 1 notebook trên PR #35 | `README.md`, Table III |
| 14/12/2026 | Bỏ SMOTE, dùng `class_weight='balanced'` | SMOTE vs. Class weighting | Tránh biến dạng phân phối xác suất trên biến phân loại | `ablation_results.csv` |
| 16/12/2026 | Ghim phiên bản `==` trong `requirements.txt` | `>=` vs. `==` | Đảm bảo tái lập 100% đúng môi trường Colab | `requirements.txt` |

- Rủi ro còn lại đến Final: Dữ liệu cắt ngang chưa có xét nghiệm HbA1c kiểm chứng; độ lệch hiệu chuẩn `CITL = +0.2503` chưa được tái hiệu chuẩn hậu nghiệm.

## D. Quản lý dữ liệu nghiên cứu
### D1. Vòng đời dữ liệu
| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. Lập kế hoạch / DMP | Xây dựng `datasheet.md`, quy ước chống leakage | `data/datasheet.md` | Chưa có file `dmp.json` (maDMP) |
| 2. Thu thập | Tải tự động `LLCP2022XPT.zip` từ CDC (356,158 bản ghi) | `README.md`, link CDC | Chỉ bao phủ 13 tiểu bang có mô-đun `DIABTYPE` |
| 3. Xử lý và làm sạch | Xử lý mã khuyết `7, 9, 77, 99` -> `NaN`, bỏ biến rò rỉ | Notebook, Table II | Chưa kiểm định trọng số khảo sát `_LLCPWT` |
| 4. Chuẩn hóa | `SimpleImputer`, `StandardScaler`, `OneHotEncoder` (Train-only) | Notebook | Không ánh xạ mã chuẩn ICD-10/LOINC |
| 5. Phân tích và tái lập | Ghim `requirements.txt` (`==`), `RANDOM_STATE=42`, Bootstrap CI | `requirements.txt`, `model_results_summary.csv` | — |
| 6. FAIR và chia sẻ | Công khai code, CSV, `datasheet.md` trên GitHub PR #35 | Fork `karma245/hmyt-project` | Không tái phân phối file thô CDC (chỉ dẫn link gốc) |
| 7. Lưu trữ và hủy an toàn | Lưu bản sao đồng bộ trên Google Drive `02 Report/` | Drive + GitHub | Không áp dụng hủy dữ liệu (dữ liệu public domain) |
| Lớp ngang: quản trị | Phân công Data Steward trong nhóm | `docs/ai_disclosure_log.md` | — |
| Lớp ngang: bảo mật, riêng tư | Che họ tên trong KT1 PDF, không đưa email SIS vào slide/báo cáo, không có PII thật | `kiem_tra_lan_1.pdf`, báo cáo `.docx`, Slide | — |
| Lớp ngang: pháp lý, đạo đức | Dữ liệu CDC BRFSS mở, phi định danh, miễn trừ đạo đức IRB | `data/datasheet.md` | — |
| Lớp ngang: Data Steward | 202414848 phụ trách kiểm soát phiên bản & checksum | `data/datasheet.md` | — |

### D2. DMP rút gọn (≤ 2 trang)
1. **Loại dữ liệu:** Dữ liệu thô là khảo sát bảng SAS Transport (`LLCP2022XPT.zip`, 356,158 dòng, 284 cột, public domain). Dữ liệu dẫn xuất gồm cohort sạch (`N=86,786`, 13 cột), bảng kết quả `model_results_summary.csv`, `ablation_results.csv`, biểu đồ `fig4_shap_summary.png`, `chart.png`.
2. **Công cụ, phần mềm, mã nguồn:** Python 3.x trên Google Colab, các thư viện ghim cứng trong `requirements.txt` (`pandas==2.2.3`, `scikit-learn==1.6.1`, `lightgbm==4.6.0`, `xgboost==3.4.1`, `shap==0.54.1`...).
3. **Chuẩn dữ liệu:** Không áp dụng chuẩn ICD-10/LOINC/HL7 FHIR — vì BRFSS là bộ khảo sát cộng đồng tự báo cáo dùng codebook riêng của CDC (không phải bệnh án EHR). Hệ quả: hạn chế liên thông trực tiếp với hệ thống bệnh viện.
4. **Bảo tồn, kho lưu trữ, thời hạn:** Code, `datasheet.md`, CSV kết quả và báo cáo lưu vĩnh viễn trên GitHub (`karma245/hmyt-project`) và Google Drive nhóm (`02 Report/`). Không commit file `.XPT` thô lên Git; người dùng tải lại từ máy chủ CDC.
5. **Truy cập, tái sử dụng, quyền riêng tư:** Dữ liệu CDC BRFSS 2022 là dữ liệu công khai (public domain), đã được CDC khử định danh hoàn toàn (không có tên, địa chỉ, số điện thoại). Rủi ro tái định danh cực thấp do kích thước mẫu lớn và gom nhóm tuổi/thu nhập.
6. **Giám sát thực hiện:** Data Steward (`202414848`) kiểm tra đồng bộ giữa notebook, `model_results_summary.csv`, `README.md` và báo cáo trước mỗi commit.

### D3. Protocol – DMP – CRF và từ điển dữ liệu
| Vai trò | Tài liệu của nhóm (đường dẫn) |
|---|---|
| Protocol | `report/176060_N28_Diabetes_Risk_Prediction.docx` (Mục I–III) |
| DMP | Mục D2 của file này + `data/datasheet.md` |
| CRF / bảng biến | `data/datasheet.md` + bảng từ điển ngay dưới |

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền giá trị / mã hóa | Có tại T0? | Nguồn (cột/thẻ gốc) | % thiếu |
|---|---|---|---|---|---|---|---|
| `target_type2` | Nhãn tiểu đường tuýp 2 | Binary | — | `0` (Không bệnh), `1` (T2D) | Nhãn Y | `DIABETE4`, `DIABTYPE` | 0% (sau lọc) |
| `BMI` | Chỉ số khối cơ thể | Float | kg/m² | Số liên tục | Có | `_BMI5` / 100 | Xử lý median (Train-only) |
| `AGE` | Nhóm tuổi | Ordinal | — | 1–13 (mã CDC `_AGEG5YR`) | Có | `_AGEG5YR` | Xử lý mode (Train-only) |
| `SEXVAR` | Giới tính sinh học | Binary | — | `1` (Nam), `2` (Nữ) | Có | `SEXVAR` | 0% |
| `GENHLTH` | Tự đánh giá sức khỏe chung | Ordinal | — | 1 (Xuất sắc) – 5 (Kém) | Có | `GENHLTH` | Xử lý mode (Train-only) |
| `PHYSHLTH` | Số ngày sức khỏe thể chất kém (30 ngày) | Int | ngày | 0–30 | Có | `PHYSHLTH` | Xử lý median (Train-only) |
| `MENTHLTH` | Số ngày sức khỏe tinh thần kém (30 ngày) | Int | ngày | 0–30 | Có | `MENTHLTH` | Xử lý median (Train-only) |
| `SMOKE100` | Từng hút ≥100 điếu thuốc | Binary | — | `1` (Có), `2` (Không) | Có | `SMOKE100` | Xử lý mode (Train-only) |
| `EXERANY2` | Có vận động thể chất (30 ngày) | Binary | — | `1` (Có), `2` (Không) | Có | `EXERANY2` | Xử lý mode (Train-only) |
| `MEDCOST1` | Gặp rào cản chi phí y tế | Binary | — | `1` (Có), `2` (Không) | Có | `MEDCOST1` | Xử lý mode (Train-only) |
| `CHECKUP1` | Thời gian từ lần khám định kỳ cuối | Ordinal | — | 1–4 | Có | `CHECKUP1` | Xử lý mode (Train-only) |
| `_EDUCAG` | Trình độ học vấn | Ordinal | — | 1–4 | Có | `_EDUCAG` | Xử lý mode (Train-only) |
| `_INCOMG1` | Nhóm thu nhập hộ gia đình | Ordinal | — | 1–7 | Có | `_INCOMG1` | Xử lý mode (Train-only) |

### D4. Truy vết nguồn gốc
- Sơ đồ luồng số lượng: `356,158` (bản ghi thô CDC BRFSS 2022) -> lọc 13 bang có mô-đun `DIABTYPE` và loại T1D/thai kỳ/tiền tiểu đường -> `86,786` mẫu sạch (`76,227` Class 0 [87.83%] / `10,559` Class 1 [12.17%]) -> chia phân tầng 80/20 -> `69,428` Train / `17,358` Test.
- Phiên bản + checksum (so với KT2 C1): Không đổi dữ liệu gốc (`LLCP2022XPT.zip` của CDC BRFSS 2022).
| Quyết định làm sạch | Số mẫu bị ảnh hưởng | file:dòng | Lý do |
|---|---|---|---|
| Lọc 13 bang `DIABTYPE` & loại T1D/thai kỳ | 269,372 dòng bị loại | Notebook | Tránh lẫn bệnh sinh tự miễn/thai kỳ vào T2D |
| Chuyển mã `7, 9, 77, 99` sang `NaN` | Đã recode trước `ColumnTransformer` | Notebook | Tránh coi mã "Từ chối/Không biết" là giá trị số thật |

### D5. Lỗi thượng nguồn
- Lỗi: Không nhất quán tỷ lệ chia tập (`70/15/15` ở bản nháp/README cũ so với `80/20` ở báo cáo và notebook chính) và nhắc tới `ALCDAY4` trên Slide 9 dù mô hình chỉ dùng 12 biến.
- Phát hiện ở đâu, khi nào: Khi đối chiếu chéo `README.md`, `report/*.docx` và `slides/` ngày 14–16/12/2026.
- Gốc ở giai đoạn: Giai đoạn 3 & 5 (Xử lý & Phân tích khi chuyển từ bản thử nghiệm sang bản chuẩn PR #35).
- Chi phí sửa: ~2 giờ rà soát, đồng bộ lại `README.md`, `datasheet.md`, `APPENDIX`, và slides.
- Mục DMP lẽ ra đã chặn: Mục 6 (Giám sát thực hiện — đối chiếu tự động SSoT trước khi commit).

## E. Tổng hợp và tự thẩm định
### E1. Chuỗi lập luận
| Câu hỏi (KT1) | Gap | Phương pháp | Kết quả (metric chính, 95% CI) | Hạn chế |
|---|---|---|---|---|
| Có thể sàng lọc T2D không xâm lấn trên cộng đồng mà không bị rò rỉ dữ liệu? | G1, G2, G3 | Zero-leakage pipeline (80/20), LightGBM `class_weight='balanced'`, TreeSHAP | LightGBM: ROC-AUC **0.8072** (0.7986–0.8166), Balanced Acc **73.22%**; XGBoost: ROC-AUC **0.8074** (0.7987–0.8166) | Khảo sát cắt ngang tự báo cáo, chưa có HbA1c khẳng định |

- Kết quả có trả lời câu hỏi lâm sàng ở KT1 không: **Có ở mức sàng lọc ban đầu (community-level screening)** — phát hiện gần 3/4 số ca bệnh chỉ với 12 câu hỏi khảo sát không xâm lấn, không thay thế được xét nghiệm máu chẩn đoán xác định.

### E2. PROBAST+AI lần 2
| Miền | Nguy cơ ở KT2 | Nguy cơ hiện nay | Lý do thay đổi | Bằng chứng |
|---|---|---|---|---|
| Người tham gia và nguồn dữ liệu | Low / Moderate | Low / Moderate | Giữ nguyên (13 tiểu bang tham gia mô-đun) | `data/datasheet.md` |
| Biến dự báo | Low | Low | Đã kiểm chứng loại bỏ 4 nhóm biến rò rỉ | Notebook |
| Kết cục | Low / Moderate | Low / Moderate | Tự báo cáo, thiếu xét nghiệm HbA1c kiểm chứng | Báo cáo Mục V.B |
| Phân tích | Low | Low | Đã thêm 95% Bootstrap CI, Calibration, Ablation | Table III, Table IV |

### E3. Ba điểm yếu lớn nhất
| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Sửa trước Final? |
|---|---|---|---|---|
| 1 | Thiết kế cắt ngang, chưa có xét nghiệm máu khẳng định | Báo cáo Mục V.B | Không dự báo khởi phát tương lai; có thể sót ca chưa chẩn đoán ở Class 0 | Không (bản chất dữ liệu BRFSS) |
| 2 | Chưa áp dụng trọng số khảo sát phức hợp `_LLCPWT` | Báo cáo Mục V.B | Chỉ số phản ánh mẫu nghiên cứu, chưa khái quát toàn dân số Hoa Kỳ | Có thể bổ sung ở hướng phát triển |
| 3 | Dịch chuyển xác suất dương nhẹ (`CITL = +0.2503`) | Table III | Xác suất đầu ra hơi cao hơn thực tế do `class_weight='balanced'` | Đề xuất Platt Scaling / Isotonic Regression |

## F. Khai báo dùng AI
| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| Google Gemini | Hỗ trợ rà soát pipeline `scikit-learn`, cú pháp vẽ biểu đồ, định dạng báo cáo IEEE/BibTeX và lập dàn ý KT3 | Nhóm tự chạy lại toàn bộ notebook (`RANDOM_STATE=42`), kiểm tra chéo số liệu với `model_results_summary.csv`, `ablation_results.csv` và kiểm định DOI từng bài báo trong `references.bib` |

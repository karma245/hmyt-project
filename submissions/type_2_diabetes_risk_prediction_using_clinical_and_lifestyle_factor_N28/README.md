# Type 2 Diabetes Risk Prediction Using Clinical and Lifestyle Factors

Dự án nghiên cứu và xây dựng quy trình học máy (Machine Learning) không rò rỉ dữ liệu (**Zero-Leakage Pipeline**) nhằm sàng lọc nguy cơ mắc bệnh **tiểu đường tuýp 2 (Type 2 Diabetes)** trên cộng đồng dựa hoàn toàn vào các yếu tố lâm sàng và lối sống không xâm lấn từ khảo sát **CDC BRFSS 2022**.

- **Nhóm thực hiện:** N28 — MSSV: `202414848` (Lead / ML Pipeline & Data Steward), `202414849` (EDA, Evaluation, XAI & Report)
- **Giảng viên hướng dẫn:** TS. Hoàng Quang Huy
- **Môn học:** ET4248E (Lớp 176060)

---

## 1. Tóm tắt phương pháp & Kết quả nổi bật

- **Dữ liệu & Lọc cohort:** Từ dữ liệu gốc CDC BRFSS 2022 ($N = 356.158$ bản ghi, 284 biến), nhóm lọc 13 tiểu bang có mô-đun `DIABTYPE` để tách riêng chính xác bệnh tiểu đường tuýp 2 (`DIABETE4 == 1 & DIABTYPE == 2`) so với nhóm không bệnh (`DIABETE4 == 3`), loại bỏ hoàn toàn các ca T1D, tiểu đường thai kỳ và tiền tiểu đường. Cohort sạch gồm **$N = 86.786$** mẫu (`76.227` âm tính [87.83%] / `10.559` dương tính [12.17%], tỷ lệ mất cân bằng `1:7.22`).
- **Quy trình chống rò rỉ dữ liệu (Zero-Leakage):**
  - Chia phân tầng **80/20** (`train_test_split`, `stratify=y`, `RANDOM_STATE = 42`): $N_{\text{Train}} = 69.428$, $N_{\text{Test}} = 17.358$.
  - Toàn bộ bước tiền xử lý (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) được đóng gói trong `ColumnTransformer` / `Pipeline` và **chỉ `fit` trên tập Train**.
  - Không dùng SMOTE; xử lý mất cân bằng lớp bằng trọng số nhạy chi phí `class_weight='balanced'` nhằm giữ nguyên phân phối biến phân loại.
- **Đánh giá & Diễn giải:** Đánh giá bằng ROC-AUC (kèm **95% Bootstrap CI**), Balanced Accuracy, Accuracy, F1-score, hiệu chuẩn xác suất (**Brier Score**, **CITL**, **Calibration Slope**), nghiên cứu loại bỏ (**Ablation Study**) và giải thích mô hình bằng **TreeSHAP** (`fig4_shap_summary.png`).

### Bảng tóm tắt kết quả trên tập Test độc lập ($N_{\text{Test}} = 17.358$)

| Mô hình | Bộ biến | ROC-AUC (95% CI) | Balanced Acc | Accuracy | F1-score | Brier Score | Cal Slope |
|---|---|---|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression (Baseline) | Core (7 biến) | 0.7980 (0.7879–0.8081) | 72.30% | 70.39% | 0.3808 | 0.1894 | 0.9075 |
| Logistic Regression | Expanded (12 biến) | 0.8019 (0.7926–0.8116) | 72.54% | 70.64% | 0.3835 | 0.1876 | 0.9117 |
| Random Forest | Expanded (12 biến) | 0.8000 (0.7911–0.8093) | 72.20% | 73.48% | 0.3928 | 0.1633 | 1.1014 |
| Linear SVM Calibrated | Expanded (12 biến) | 0.8019 (0.7926–0.8116) | 53.20% | 87.87% | 0.1290 | 0.0924 | 1.0182 |
| **XGBoost** | Expanded (12 biến) | **0.8074** (0.7987–0.8166) | 73.00% | 69.48% | 0.3824 | 0.1829 | 0.9346 |
| **LightGBM (Mô hình đề xuất)** | Expanded (12 biến) | **0.8072** (0.7986–0.8166) | **73.22%** | 69.55% | 0.3842 | 0.1822 | 0.9285 |

*(Chi tiết đầy đủ xem trong `model_results_summary.csv`, `ablation_results.csv` và `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb`.)*

---

## 2. Cấu trúc thư mục

```text
type_2_diabetes_risk_prediction_using_clinical_and_lifestyle_factor_N28/
├── data/
│   └── datasheet.md                                  # Mô tả nguồn dữ liệu, quy trình làm sạch, checksum & từ điển biến
├── docs/
│   └── ai_disclosure_log.md                          # Nhật ký minh bạch việc sử dụng công cụ AI
├── report/
│   ├── bai_kiem_tra/                                 # Hồ sơ 3 bài kiểm tra môn học
│   │   ├── README.md                                 # Bảng mục lục tổng hợp KT1, KT2, KT3
│   │   ├── kiem_tra_lan_1.pdf                        # Bài kiểm tra lần 1 (đã che họ tên, dùng MSSV)
│   │   ├── kiem_tra_lan_2.md                         # Bài kiểm tra lần 2 (bản gốc nhánh gd5-proposed-model)
│   │   └── kiem_tra_lan_3.md                         # Bài kiểm tra lần 3 (báo cáo tổng hợp & RDM)
│   ├── 176060_N28_Diabetes_Risk_Prediction.docx      # Báo cáo khoa học định dạng IEEE
│   ├── 176060_N28_APPENDIX_TRIPOD_PROBAST_FAIR.docx  # Phụ lục kiểm định TRIPOD+AI, PROBAST+AI & FAIR
│   └── references.bib                                # Danh mục tài liệu tham khảo (13 mục)
├── slides/                                           # Slide thuyết trình bảo vệ đồ án cuối kỳ
├── Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb     # Notebook pipeline hoàn chỉnh (đã chạy sẵn output & biểu đồ)
├── model_results_summary.csv                         # Kết quả đánh giá 5 mô hình kèm 95% Bootstrap CI
├── ablation_results.csv                              # Kết quả thực nghiệm Ablation Study
├── fig4_shap_summary.png                             # Biểu đồ giải thích mô hình TreeSHAP Summary Plot
├── chart.png                                         # Biểu đồ trực quan hóa kết quả
├── requirements.txt                                  # Danh sách thư viện Python và phiên bản cố định
├── submission.json                                   # Thông tin khai báo bài nộp
└── README.md                                         # Tài liệu hướng dẫn này
```

---

## 3. Hướng dẫn chạy lại từ clone sạch (Reproducibility)

### Bước 1: Nguồn dữ liệu
Dữ liệu gốc là khảo sát công khai **CDC Behavioral Risk Factor Surveillance System (BRFSS) 2022** (`LLCP2022XPT.zip`, tải trực tiếp tại [https://www.cdc.gov/brfss/annual_data/2022/files/LLCP2022XPT.zip](https://www.cdc.gov/brfss/annual_data/2022/files/LLCP2022XPT.zip)).
- Không commit file `.XPT` thô lên Git.
- Mã nguồn trong notebook đã tích hợp sẵn lệnh tự động tải về, kiểm tra tính toàn vẹn và giải nén trực tiếp từ máy chủ CDC khi thực thi.

### Bước 2: Clone repo và cài đặt môi trường
```bash
git clone https://github.com/karma245/hmyt-project.git
cd hmyt-project
git checkout gd6-evaluation-xai
cd submissions/type_2_diabetes_risk_prediction_using_clinical_and_lifestyle_factor_N28
pip install -r requirements.txt
```

### Bước 3: Thực thi lại toàn bộ pipeline
```bash
jupyter nbconvert --to notebook --execute --inplace Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb
```

- **Seed cố định:** `RANDOM_STATE = 42`
- **Môi trường khuyến nghị:** Python 3.x (đã kiểm chứng trên Google Colab CPU với toàn bộ thư viện ghim `==` trong `requirements.txt`).
- **Kết quả đầu ra sau khi chạy:** Notebook sẽ tự động sinh lại `model_results_summary.csv`, `ablation_results.csv`, các biểu đồ EDA, ROC/Calibration curves và `fig4_shap_summary.png`.

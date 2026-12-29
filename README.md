# End-to-End Credit Card Fraud Detection 

Proyek *Machine Learning* untuk mendeteksi transaksi kartu kredit yang terindikasi *fraud* (penipuan) menggunakan dataset asli yang sangat tidak seimbang (*imbalanced dataset*). Proyek ini disusun sebagai portofolio untuk persiapan uji kompetensi **BNSP Data Scientist**.

## Ringkasan Dataset
* **Sumber:** Kaggle (`creditcardfraud` / `creditcard.csv`)
* **Jumlah Data:** 284.807 transaksi
* **Distribusi Kelas:** Sangat tidak seimbang (~99.83% transaksi Normal vs **~0.17% transaksi Fraud**)
* **Fitur:** `Time`, `Amount`, dan `V1`–`V28` (hasil transformasi PCA untuk menjaga anonimitas data nasabah)

## Metodologi
1. **Exploratory Data Analysis (EDA):** Audit *missing values*, duplikasi data, rasio *imbalanced class*, dan korelasi fitur terhadap `Class`.
2. **Preprocessing:**
   * Pembagian data latih dan uji (80:20) menggunakan **`stratify=y`** agar proporsi kelas *fraud* konsisten.
   * Scaling fitur `Time` dan `Amount` menggunakan **`RobustScaler`** hanya pada data latih (*fit_transform*) untuk mencegah *data leakage* dan menangani *outlier* ekstrem.
3. **Modeling:** Membandingkan *Logistic Regression* (baseline dengan `class_weight="balanced"`) melawan **XGBoost** (`scale_pos_weight`).
4. **Evaluasi:** Menghindari *Accuracy* karena *imbalanced dataset*, dan berfokus pada **Precision**, **Recall**, **F1-Score**, serta **PR-AUC**.
5. **Explainable AI (XAI):** Menggunakan **SHAP (SHapley Additive exPlanations)** untuk membedah fitur paling berpengaruh.

## Hasil Evaluasi Model (Kelas Fraud)

| Metrik | Logistic Regression (Baseline) | XGBoost (Terpilih) |
| :--- | :---: | :---: |
| **Precision** | 0.06 (6%) | **0.63 (63%)** |
| **Recall** | **0.92 (92%)** | 0.84 (84%) |
| **F1-Score** | 0.11 | **0.72** |
| **PR-AUC** | 0.7175 | **0.8534** |

**Kesimpulan Bisnis:** *Logistic Regression* memang menangkap lebih banyak *fraud* (Recall 92%), tetapi Precision-nya hanya 6% sehingga terlalu banyak memblokir transaksi nasabah yang sah (*false alarm*). **XGBoost** dipilih sebagai model terbaik karena jauh lebih seimbang (F1-Score naik ke **0.72** dan PR-AUC **0.8534**).

## Interpretasi Model (SHAP)
Berdasarkan *SHAP Summary Plot* pada model XGBoost, 4 fitur utama yang paling memengaruhi keputusan deteksi *fraud* adalah **`V14`**, **`V4`**, **`V10`**, dan **`V12`**.

## Menjalankan REST API (FastAPI)

Model XGBoost juga telah diintegrasikan ke dalam REST API menggunakan **FastAPI**.

### 1. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

## Struktur Folder
```text
fraud-detection-ml/
├── notebooks/
│   └── fraud_detection_simple.ipynb   # Eksperimen EDA, Modeling, Evaluasi & SHAP (Colab)
├── models/
│   ├── xgboost_fraud_model.joblib     # Model XGBoost terlatih
│   └── robust_scaler.joblib           # Scaler untuk Time & Amount
├── requirements.txt
├── .gitignore
└── README.md
import joblib
import pandas as pd
import warnings

# Sembunyikan peringatan beda versi XGBoost agar output bersih
warnings.filterwarnings("ignore")

# 1. Muat "otak" (model) dan "penggaris" (scaler)
model = joblib.load("models/xgboost_fraud_model.joblib")
scaler = joblib.load("models/robust_scaler.joblib")

# 2. Contoh data 2 transaksi dummy (urutan kolom harus sama persis dengan saat training: Time, V1..V28, Amount)
# Transaksi 1: Pola normal (V14, V4, V10, V12 mendekati 0)
# Transaksi 2: Pola mencurigakan/fraud (V14 sangat negatif, V4 sangat positif, V10 & V12 negatif)
data_dummy = [
    {
        "Time": 50000,
        "V1": 0.1, "V2": -0.2, "V3": 0.5, "V4": -0.3, "V5": 0.1,
        "V6": 0.0, "V7": 0.2, "V8": 0.0, "V9": 0.1, "V10": 0.2,
        "V11": -0.4, "V12": 0.3, "V13": 0.0, "V14": 0.5, "V15": 0.1,
        "V16": 0.0, "V17": 0.2, "V18": 0.0, "V19": 0.0, "V20": 0.0,
        "V21": 0.0, "V22": 0.0, "V23": 0.0, "V24": 0.0, "V25": 0.0,
        "V26": 0.0, "V27": 0.0, "V28": 0.0,
        "Amount": 50.0
    },
    {
        "Time": 85000,
        "V1": -2.5, "V2": 3.1, "V3": -4.2, "V4": 4.8, "V5": -1.5,
        "V6": -1.2, "V7": -3.0, "V8": 0.5, "V9": -2.0, "V10": -5.5,
        "V11": 3.5, "V12": -6.0, "V13": 0.0, "V14": -9.5, "V15": 0.0,
        "V16": -4.0, "V17": -5.0, "V18": -1.0, "V19": 0.5, "V20": 0.4,
        "V21": 0.6, "V22": 0.0, "V23": 0.0, "V24": 0.0, "V25": 0.0,
        "V26": 0.0, "V27": 0.3, "V28": 0.1,
        "Amount": 1250.0
    }
]

df_baru = pd.DataFrame(data_dummy)

# 3. Scaling hanya pada kolom 'Time' dan 'Amount' pakai scaler yang sudah disimpan
df_baru[["Time", "Amount"]] = scaler.transform(df_baru[["Time", "Amount"]])

# 4. Prediksi kelas & probabilitas fraud
prediksi = model.predict(df_baru)
probabilitas = model.predict_proba(df_baru)[:, 1]

# 5. Tampilkan hasil dengan rapi
for i in range(len(df_baru)):
    status = "FRAUD (MENCURIGAKAN)" if prediksi[i] == 1 else "NORMAL (AMAN)"
    print(f"Transaksi {i+1} -> Status: {status} | Peluang Fraud: {probabilitas[i]*100:.2f}%")
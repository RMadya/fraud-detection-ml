import warnings
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

warnings.filterwarnings("ignore")

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="REST API untuk mendeteksi transaksi kartu kredit Normal vs Fraud menggunakan model XGBoost.",
    version="1.0.0",
)

# Muat model dan scaler sekali saat server menyala
model = joblib.load("models/xgboost_fraud_model.joblib")
scaler = joblib.load("models/robust_scaler.joblib")


# Skema input JSON yang harus dikirim client
class TransactionData(BaseModel):
    Time: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float


@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "Fraud Detection API berjalan. Buka /docs untuk mencoba endpoint prediksi.",
    }


@app.post("/predict")
def predict_fraud(data: TransactionData):
    # Ubah input JSON menjadi DataFrame dengan urutan kolom sesuai training
    df_input = pd.DataFrame([data.model_dump()])

    # Scaling hanya pada kolom Time dan Amount
    df_input[["Time", "Amount"]] = scaler.transform(df_input[["Time", "Amount"]])

    # Prediksi kelas dan probabilitas fraud
    prediksi = int(model.predict(df_input)[0])
    probabilitas = float(model.predict_proba(df_input)[0][1])

    status = "FRAUD (MENCURIGAKAN)" if prediksi == 1 else "NORMAL (AMAN)"

    return {
        "prediction": prediksi,
        "status": status,
        "fraud_probability_percent": round(probabilitas * 100, 2),
    }
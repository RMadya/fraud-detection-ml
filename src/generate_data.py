import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

np.random.seed(42)

n_rows = 10000
n_users = 500

# Buat daftar user dan baseline rata-rata transaksi masing-masing
user_ids = [f"USR-{i:04d}" for i in range(1, n_users + 1)]
user_avg_amount = {uid: np.random.uniform(50_000, 500_000) for uid in user_ids}

categories = ["groceries", "food_beverage", "electronics", "transfer", "fashion", "travel"]
devices = ["android", "ios", "web"]
locations = ["Jakarta", "Yogyakarta", "Bandung", "Surabaya", "Medan", "Bali"]

start_date = datetime(2026, 1, 1)
rows = []

for i in range(1, n_rows + 1):
    uid = np.random.choice(user_ids)
    is_fraud = 1 if np.random.rand() < 0.02 else 0  # ~2% fraud

    # Waktu transaksi
    day_offset = np.random.randint(0, 90)
    if is_fraud:
        # Fraud lebih sering terjadi tengah malam / dini hari
        hour = np.random.choice([0, 1, 2, 3, 4, 23, 14, 15], p=[0.18, 0.2, 0.18, 0.15, 0.1, 0.09, 0.05, 0.05])
    else:
        hour = np.random.randint(6, 23)
    minute = np.random.randint(0, 60)
    tx_time = start_date + timedelta(days=day_offset, hours=int(hour), minutes=minute)

    # Nominal transaksi
    base_amt = user_avg_amount[uid]
    if is_fraud:
        amount = round(base_amt * np.random.uniform(3.0, 12.0), -2)
        category = np.random.choice(["electronics", "transfer", "travel"], p=[0.4, 0.45, 0.15])
        device = np.random.choice(devices, p=[0.2, 0.2, 0.6])
        tx_last_1h = np.random.randint(3, 10)
    else:
        amount = round(np.clip(np.random.normal(base_amt, base_amt * 0.35), 10_000, None), -2)
        category = np.random.choice(categories, p=[0.25, 0.3, 0.1, 0.15, 0.15, 0.05])
        device = np.random.choice(devices, p=[0.5, 0.35, 0.15])
        tx_last_1h = np.random.choice([0, 1, 2], p=[0.7, 0.25, 0.05])

    # Sengaja tambahkan sedikit missing values (~1.5%) agar kita bisa latihan data cleaning
    location = np.nan if np.random.rand() < 0.015 else np.random.choice(locations)

    rows.append({
        "transaction_id": f"TXN-{i:06d}",
        "user_id": uid,
        "timestamp": tx_time.strftime("%Y-%m-%d %H:%M:%S"),
        "amount": amount,
        "merchant_category": category,
        "device_type": device,
        "location": location,
        "tx_count_last_1h": tx_last_1h,
        "is_fraud": is_fraud,
    })

df = pd.DataFrame(rows)
os.makedirs("data", exist_ok=True)
output_path = "data/transactions.csv"
df.to_csv(output_path, index=False)

print(f"Dataset berhasil dibuat: {output_path}")
print(f"Total baris: {len(df)} | Fraud: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.2f}%)")
print(df.head())
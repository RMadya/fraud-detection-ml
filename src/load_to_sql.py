import pandas as pd
from sqlalchemy import create_engine

# Baca dataset CSV
df = pd.read_csv("data/transactions.csv")

# Buat koneksi database (SQLite lokal di folder data/)
# Jika nanti pindah ke PostgreSQL, cukup ganti URL ini:
# engine = create_engine("postgresql://user:password@localhost:5432/nama_db")
engine = create_engine("sqlite:///data/fraud.db")

# Simpan ke tabel SQL bernama 'transactions'
df.to_sql("transactions", engine, if_exists="replace", index=False)

print(f"Berhasil memuat {len(df)} baris ke tabel 'transactions' di data/fraud.db")

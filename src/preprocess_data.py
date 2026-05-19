import pandas as pd
import os


def clean_data(raw_path, processed_path):
    print("Membaca data raw...")
    df = pd.read_csv(raw_path)

    # Lakukan pembersihan data di sini (sesuai logika di Colab)
    df = df.dropna()
# 2. Perbaiki Format Tanggal
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, format='mixed')
        df = df.sort_values('Date').reset_index(drop=True)

    # 3. Perbaiki Format Volume
    if 'Volume' in df.columns and df['Volume'].dtype == 'object':
        df['Volume'] = df['Volume'].str.replace('.', '', regex=False)
        df['Volume'] = pd.to_numeric(df['Volume'], errors='coerce')

    # 4. Tambahkan Kolom Tomorrow & Target (Logika Machine Learning)
    # Menghasilkan harga penutupan esok hari
    df["Tomorrow"] = df["Close"].shift(-1)

    # Menghasilkan target binary: 1 jika harga besok > hari ini, 0 jika tidak
    df["Target"] = (df["Tomorrow"] > df["Close"]).astype(int)

    # Menghapus baris terakhir karena kolom 'Tomorrow' pasti NaN (tidak ada data besoknya)
    df = df.dropna()

    # Simpan hasil
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df.to_csv(processed_path, index=False)
    print(f"Data dengan kolom Target berhasil disimpan ke {processed_path}")
    return df

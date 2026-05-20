import pandas as pd
import os


def clean_data(raw_path, processed_path):
    print("Membaca data raw...")
    df = pd.read_csv(raw_path)

    # 1. Hapus baris kosong
    df = df.dropna()

    # 2. Format Tanggal & Standardisasi ke nama 'Date' (Sinkronisasi dengan app.py)
    if 'Tanggal' in df.columns:
        df = df.rename(columns={'Tanggal': 'Date'})

    if 'Date' in df.columns:
        # Ubah tipe data menjadi datetime murni
        df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, format='mixed')
        # WAJIB diurutkan dari tanggal terlama ke terbaru (Ascending)
        # Ini mengunci agar grafik Plotly rapi dan logika ML .shift(-1) bekerja dengan benar!
        df = df.sort_values('Date').reset_index(drop=True)

    # 3. Format Volume (Versi Kebal Eror)
    if 'Volume' in df.columns:
        df['Volume'] = df['Volume'].astype(
            str).str.replace('.', '', regex=False)
        df['Volume'] = pd.to_numeric(df['Volume'], errors='coerce')

    # 4. Kolom Tomorrow & Target (Logika Machine Learning)
    # Karena data sudah diurutkan dari terlama -> terbaru, shift(-1) akan mengambil data hari esok
    df["Tomorrow"] = df["Close"].shift(-1)

    # Menghasilkan target binary: 1 jika harga besok > hari ini, 0 jika tidak
    df["Target"] = (df["Tomorrow"] > df["Close"]).astype(int)

    # Menghapus baris terakhir karena kolom 'Tomorrow' pasti NaN (hari terakhir tidak punya hari esok)
    df = df.dropna()

    # Simpan hasil ke folder processed
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df.to_csv(processed_path, index=False)
    print(f"Data dengan kolom Target berhasil disimpan ke {processed_path}")
    return df

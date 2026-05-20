from src.preprocess_data import clean_data
import pandas as pd
import joblib
import os
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Memastikan Python bisa membaca folder src/
root_dir = Path(__file__).resolve().parent
src_dir = root_dir / "src"
if src_dir.exists():
    sys.path.insert(0, str(src_dir))

# Import fungsi pembersihan yang sudah dibuat sebelumnya

# --- KONFIGURASI FOLDER ---
RAW_DATA_PATH = 'data/raw/SAHAM - PT Telekomunikasi Indonesia Tbk (TLKM.JK) - Sheet1.csv'
PROCESSED_DATA_PATH = 'data/processed/saham_ready.csv'
MODEL_PATH = 'models/model_saham_telkom.pkl'

os.makedirs('models', exist_ok=True)


def train_model(df):
    print("Memulai pelatihan model klasifikasi...")

    # 1. Pisahkan Fitur (X) dan Target (y)
    # Kita gunakan fitur yang ada saat ini untuk memprediksi besok
    X = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    y = df['Target']  # Target sekarang berupa angka 0 (Turun) atau 1 (Naik)

    # 2. Split Data (Training & Testing)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # 3. Inisialisasi dan Latih Model
    # Menggunakan Logistic Regression (bisa diganti dengan KNeighborsClassifier nantinya)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # 4. Evaluasi Model (Menggunakan metrik Akurasi)
    prediksi_test = model.predict(X_test)
    akurasi = accuracy_score(y_test, prediksi_test)
    print(f"Pelatihan selesai. Tingkat Akurasi Model: {akurasi * 100:.2f}%")

    # 5. Simpan Model ke Folder models/
    joblib.dump(model, MODEL_PATH)
    print(f"Model berhasil disimpan ke {MODEL_PATH}")


if __name__ == "__main__":
    # Eksekusi pipeline: Bersihkan data dulu, lalu latih model
    data_bersih = clean_data(RAW_DATA_PATH, PROCESSED_DATA_PATH)
    train_model(data_bersih)

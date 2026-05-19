import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
from pathlib import Path
import sys

root_dir = Path(__file__).resolve().parent
src_dir = root_dir / "src"
if src_dir.exists():
    sys.path.insert(0, str(src_dir))

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Analisis Saham Telkom", layout="wide")
st.title("📈 Analisis Saham PT Telekomunikasi Indonesia Tbk (TLKM.JK) Berdasarkan data Kaggle")

# --- LOAD DATA LOKAL ---


@st.cache_data
def load_local_data():
    path = 'data/processed/saham_ready.csv'
    try:
        df = pd.read_csv(path)
        # Mengubah kolom Date menjadi Datetime
        df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, format='mixed')
        return df
    except FileNotFoundError:
        return None


data_saham = load_local_data()

if data_saham is not None:
    # --- SIDEBAR: FILTER TANGGAL BERDASARKAN DATA CSV ---
    st.sidebar.header("Filter Data")
    min_date = data_saham['Date'].min().to_pydatetime()
    max_date = data_saham['Date'].max().to_pydatetime()

    start_date = st.sidebar.date_input("Tanggal Awal", min_date)
    end_date = st.sidebar.date_input("Tanggal Akhir", max_date)

    # Filter data berdasarkan input user
    mask = (data_saham['Date'] >= pd.Timestamp(start_date)) & (
        data_saham['Date'] <= pd.Timestamp(end_date))
    filtered_df = data_saham.loc[mask]

    if not filtered_df.empty:
        # --- 1. GRAFIK CANDLESTICK ---
        fig = go.Figure(data=[go.Candlestick(
            x=filtered_df['Date'],
            open=filtered_df['Open'],
            high=filtered_df['High'],
            low=filtered_df['Low'],
            close=filtered_df['Close'],
            increasing_line_color='green',
            decreasing_line_color='red'
        )])

        fig.update_layout(xaxis_rangeslider_visible=False,
                          template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

        # --- 2. MENAMPILKAN TABEL DATA ---
        st.markdown("---")
        st.subheader("📊 Tabel Data Historis Saham Telkom")

        # Format tampilan dataframe agar lebih rapi dan terbaca
        st.dataframe(
            # Urutkan dari terbaru
            filtered_df.sort_values(by='Date', ascending=False),
            use_container_width=True,
            hide_index=True,  # Menyembunyikan nomor index agar lebih bersih
            column_config={
                "Date": st.column_config.DateColumn("Tanggal", format="DD/MM/YYYY"),
                "Open": st.column_config.NumberColumn("Open", format="Rp %.0f"),
                "High": st.column_config.NumberColumn("High", format="Rp %.0f"),
                "Low": st.column_config.NumberColumn("Low", format="Rp %.0f"),
                "Close": st.column_config.NumberColumn("Close", format="Rp %.0f"),
                "Adj Close": st.column_config.NumberColumn("Adj Close", format="Rp %.0f"),
                "Volume": st.column_config.NumberColumn("Volume", format="%.0f"), "Tomorrow": st.column_config.NumberColumn("Tomorrow", format="Rp %.0f"),
                "Target": st.column_config.NumberColumn("Target (Up=1)", format="%.0f"),
            }
        )

    else:
        st.warning("Tidak ada data pada rentang tanggal tersebut.")
else:
    st.error(
        "File 'data/processed/saham_ready.csv' tidak ditemukan. Jalankan 'train_model.py' dulu!")

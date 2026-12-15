"""Pemuatan dan validasi dataset rekomendasi tanaman pertanian."""
import pandas as pd
import streamlit as st
from config import DATA_PATH, FITUR_NUMERIK, KOLOM_TARGET


@st.cache_data
def load_data() -> pd.DataFrame:
    """Membaca berkas CSV Crop Recommendation dan memvalidasi kelengkapan kolom."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"File tidak ditemukan di '{DATA_PATH}'.")

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.astype(str).str.strip()

    kolom_wajib = [*FITUR_NUMERIK, KOLOM_TARGET]
    hilang = [c for c in kolom_wajib if c not in df.columns]
    if hilang:
        raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(hilang)}")

    return df


def ringkasan_dataset(df: pd.DataFrame) -> dict:
    """Menghitung ringkasan cepat kondisi dataset mentah."""
    distribusi = df[KOLOM_TARGET].value_counts()
    return {
        "n_baris": int(len(df)),
        "n_kolom": int(df.shape[1]),
        "n_fitur": len(FITUR_NUMERIK),
        "n_kelas": int(df[KOLOM_TARGET].nunique()),
        "sampel_per_kelas": int(distribusi.iloc[0]),
        "seimbang": bool(distribusi.nunique() == 1),
        "n_missing": int(df.isna().sum().sum()),
        "n_duplikat": int(df.duplicated().sum()),
    }

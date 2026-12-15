"""Tahapan preprocessing: cleaning, analisis outlier IQR, encoding label, dan profil kelas."""
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from config import FITUR_NUMERIK, KOLOM_TARGET, TERJEMAHAN_TANAMAN


def bersihkan_dataset(df_raw: pd.DataFrame):
    """Membersihkan dataset, mendeteksi outlier (IQR), dan memetakan label tanaman."""
    df = df_raw.copy()
    n_missing = int(df.isna().sum().sum())
    n_duplikat = int(df.duplicated().sum())

    if n_duplikat > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    df[KOLOM_TARGET] = df[KOLOM_TARGET].astype(str).str.strip()
    df["Nama Tanaman"] = df[KOLOM_TARGET].map(lambda c: TERJEMAHAN_TANAMAN.get(c, c.title()))

    # Analisis Outlier menggunakan metode Interquartile Range (IQR)
    # Nilai ekstrem alami per komoditas dipertahankan agar pola fisiologis tanaman tidak hilang
    ringkasan_outlier = []
    for col in FITUR_NUMERIK:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        n_out = int(((df[col] < low) | (df[col] > high)).sum())
        ringkasan_outlier.append({
            "Fitur": col,
            "Min": round(float(df[col].min()), 2),
            "Q1": round(q1, 2),
            "Median": round(float(df[col].median()), 2),
            "Q3": round(q3, 2),
            "Max": round(float(df[col].max()), 2),
            "Batas Bawah IQR": round(low, 2),
            "Batas Atas IQR": round(high, 2),
            "Jumlah Titik di Luar IQR": n_out,
            "Keputusan Preprocessing": "Dipertahankan (karakteristik alami spesies)",
        })

    encoder = LabelEncoder()
    df["target_encoded"] = encoder.fit_transform(df[KOLOM_TARGET])

    profil_kelas = df.groupby(KOLOM_TARGET)[FITUR_NUMERIK].mean().round(2).to_dict(orient="index")

    info = {
        "n_missing": n_missing,
        "n_duplikat": n_duplikat,
        "ringkasan_outlier": pd.DataFrame(ringkasan_outlier),
        "daftar_kelas": encoder.classes_.tolist(),
        "median_fitur": df[FITUR_NUMERIK].median().to_dict(),
        "min_fitur": df[FITUR_NUMERIK].min().to_dict(),
        "max_fitur": df[FITUR_NUMERIK].max().to_dict(),
        "profil_kelas": profil_kelas,
    }
    return df, info

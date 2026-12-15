"""Aplikasi Klasifikasi Rekomendasi Tanaman Pertanian (Gaussian Naive Bayes) — entry point.

Jalankan dengan: uv run streamlit run app.py
"""
import streamlit as st

st.set_page_config(
    page_title="Klasifikasi Rekomendasi Tanaman — Gaussian Naive Bayes",
    layout="wide",
    initial_sidebar_state="expanded",
)

from styles import inject_styles
from data_loader import load_data
from sidebar import render_sidebar
from algorithms.gnb import latih_semua_model
from assets import beranda, eksplorasi, eksperimen, klasifikasi, insight

inject_styles()

try:
    df = load_data()
except FileNotFoundError as exc:
    st.error(f"File dataset tidak ditemukan: {exc}")
    st.info("Pastikan file **Crop_recommendation.csv** berada di folder **data/**.")
    st.stop()
except Exception as exc:
    st.error(f"Dataset tidak dapat dimuat: {exc}")
    st.stop()

bundle = latih_semua_model(df)
halaman = render_sidebar(bundle)

st.markdown(
    '<div class="topbar">Sistem Klasifikasi Rekomendasi Tanaman Pertanian Menggunakan Gaussian Naive Bayes (GNB)</div>',
    unsafe_allow_html=True,
)

if halaman == "Beranda":
    beranda.render(df, bundle)
elif halaman == "Eksplorasi & Preprocessing":
    eksplorasi.render(df, bundle)
elif halaman == "Eksperimen Model GNB":
    eksperimen.render(df, bundle)
elif halaman == "Klasifikasi Tanaman":
    klasifikasi.render(df, bundle)
elif halaman == "Insight & Kesimpulan":
    insight.render(df, bundle)

st.markdown(
    '<div class="footer">Sistem Klasifikasi Rekomendasi Tanaman Pertanian &middot; Crop Recommendation Dataset (Kaggle, 2.200 Data, 22 Kelas) &middot; '
    'Metode Gaussian Naive Bayes (GaussianNB) &middot; Framework Streamlit</div>',
    unsafe_allow_html=True,
)
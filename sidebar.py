"""Sidebar navigasi utama aplikasi."""
import streamlit as st
from config import BRAND, LINE, TEXT, MUTED, MIST_2

HALAMAN = [
    "Beranda",
    "Eksplorasi & Preprocessing",
    "Eksperimen Model GNB",
    "Klasifikasi Tanaman",
    "Insight & Kesimpulan",
]


def render_sidebar(bundle: dict) -> str:
    best_name = bundle["model_terbaik"]
    best = next(r for r in bundle["hasil"] if r["Model"] == best_name)

    with st.sidebar:
        st.markdown(
            f"""
        <div style="display:flex;align-items:center;gap:11px;padding:5px 5px 20px;border-bottom:1px solid {LINE};margin-bottom:18px">
          <div style="width:42px;height:42px;border-radius:12px;background:{BRAND};color:white;display:flex;align-items:center;justify-content:center;font-size:13px;font-weight:800;letter-spacing:.5px">GNB</div>
          <div>
            <div style="font-weight:800;font-size:15px;color:{TEXT}">Tanaman & Lahan</div>
            <div style="font-size:11px;color:{BRAND};font-weight:600;letter-spacing:.4px">GNB Classification</div>
          </div>
        </div>
            """,
            unsafe_allow_html=True,
        )
        halaman = st.radio("NAVIGASI", HALAMAN, label_visibility="collapsed")

        st.markdown(
            f"""
        <div style="margin-top:22px;padding:13px 14px;background:{MIST_2};border:1px solid {LINE};border-radius:12px">
          <div style="font-size:10px;font-weight:700;letter-spacing:.8px;color:{MUTED};text-transform:uppercase;margin-bottom:6px">
            Ringkasan Model Aktif
          </div>
          <div style="font-size:12px;color:{TEXT};line-height:1.65">
            <b>Algoritma:</b> GaussianNB<br>
            <b>Konfigurasi:</b> {best_name} ({best['Teknik Scaling']})<br>
            <b>Dataset:</b> 2.200 data · 22 kelas<br>
            <b>Akurasi Uji:</b> <span style="color:{BRAND};font-weight:700">{best['Accuracy']*100:.2f}%</span>
          </div>
        </div>
            """,
            unsafe_allow_html=True,
        )
    return halaman

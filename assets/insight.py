"""Halaman Insight & Kesimpulan — Rangkuman Temuan Klasifikasi GNB."""
import pandas as pd
import plotly.express as px
import streamlit as st

from config import BRAND, BRAND_2, TEAL, ORANGE, KOLOM_TARGET, TERJEMAHAN_TANAMAN
from components import banner, metric_card, style_fig


def render(df, bundle):
    best_name = bundle["model_terbaik"]
    best = next(r for r in bundle["hasil"] if r["Model"] == best_name)
    df_clean = bundle["df_clean"]

    rata_hujan_padi = df_clean[df_clean[KOLOM_TARGET] == "rice"]["rainfall"].mean()
    rata_hujan_moth = df_clean[df_clean[KOLOM_TARGET] == "mothbeans"]["rainfall"].mean()
    rata_k_apel = df_clean[df_clean[KOLOM_TARGET] == "apple"]["K"].mean()
    rata_k_umum = df_clean["K"].mean()

    banner(
        "INSIGHT & KESIMPULAN",
        "Temuan Utama & Kesimpulan Model Gaussian Naive Bayes",
        "Ringkasan performa konfigurasi terbaik, pola pembeda agroklimat dan unsur hara antar tanaman, serta rekomendasi pengembangan sistem.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("CURAH HUJAN LAHAN PADI", f"{rata_hujan_padi:.1f} mm", f"vs {rata_hujan_moth:.1f} mm pada Kacang Moth")
    with c2:
        metric_card("KEBUTUHAN KALIUM APEL", f"{rata_k_apel:.1f} kg/ha", f"vs rata-rata umum {rata_k_umum:.1f} kg/ha")
    with c3:
        metric_card("KONFIGURASI OPTIMAL", best["Model"], f"{best['Teknik Scaling']} · vs={best['var_smoothing']}")
    with c4:
        metric_card("SKOR EVALUASI TERBAIK", f"{best['Accuracy']*100:.2f}%", f"F1-Score {best['F1-Score']*100:.2f}% · CV {best['CV Accuracy']*100:.2f}%", accent=True)

    st.write("")
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(
            f'<div class="insight-card">'
            f'<div class="insight-number">01 · PEMILIHAN MODEL TERBAIK</div>'
            f'<div class="insight-heading">{best["Model"]} ({best["Teknik Scaling"]}, vs={best["var_smoothing"]})</div>'
            f'<div class="insight-copy">Dari 3 skenario eksperimen pada split 80:20 dan <code>var_smoothing = 1e-2</code>, <b>{best["Model"]}</b> meraih akurasi uji tertinggi '
            f'<b>{best["Accuracy"]*100:.2f}%</b> ({best["Benar Uji"]}/{best["Total Uji"]} tepat) dan 5-Fold CV '
            f'<b>{best["CV Accuracy"]*100:.2f}%</b>. Penyetaraan varians dengan <code>StandardScaler</code> mencegah '
            f'distorsi <code>var_smoothing</code> akibat ketimpangan skala curah hujan terhadap pH tanah.</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="insight-card">'
            f'<div class="insight-number">02 · KARAKTERISTIK PEMBEDA TANAMAN</div>'
            f'<div class="insight-heading">Interaksi Hara NPK & Ketersediaan Air</div>'
            f'<div class="insight-copy">Setiap komoditas menempati ceruk ekologi tegas: tanaman buah subtropis '
            f'(<i>apple</i>, <i>grapes</i>) menuntut Kalium sangat tinggi (~200 kg/ha), <i>rice</i> & <i>coconut</i> '
            f'membutuhkan curah hujan tinggi, sedangkan kesalahan minor hanya terjadi pada tanaman berprofil serupa '
            f'(<i>rice</i> vs <i>jute</i> serta <i>maize</i> vs <i>cotton</i>).</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            '<div class="insight-card">'
            '<div class="insight-number">03 · SARAN PENGEMBANGAN</div>'
            '<div class="insight-heading">Integrasi Sensor IoT Tanah & Data Cuaca</div>'
            '<div class="insight-copy">Aplikasi dapat dikembangkan lebih lanjut dengan menghubungkan pembacaan sensor '
            'hara NPK-pH berbasis IoT secara langsung, menambahkan variabel tekstur tanah & ketinggian lahan (mdpl), '
            'serta estimasi dosis pemupukan berimbang.</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    rata_kelas = (
        df_clean.groupby(KOLOM_TARGET)[["N", "P", "K", "rainfall"]]
        .mean()
        .round(1)
        .reset_index()
    )
    rata_kelas["Tanaman"] = rata_kelas[KOLOM_TARGET].map(lambda k: TERJEMAHAN_TANAMAN.get(k, k.title()))
    df_melt = rata_kelas.melt(
        id_vars=[KOLOM_TARGET, "Tanaman"],
        value_vars=["N", "P", "K", "rainfall"],
        var_name="Parameter",
        value_name="Nilai Rata-Rata",
    )
    fig_prof = px.bar(
        df_melt,
        x=KOLOM_TARGET,
        y="Nilai Rata-Rata",
        color="Parameter",
        barmode="group",
        color_discrete_map={"N": BRAND, "P": BRAND_2, "K": TEAL, "rainfall": ORANGE},
        title="Profil Rata-Rata Unsur Hara Makro (N, P, K) dan Curah Hujan pada 22 Komoditas Tanaman",
    )
    fig_prof.update_layout(xaxis_tickangle=-35, xaxis_title="Kelas Tanaman")
    st.plotly_chart(style_fig(fig_prof, height=390, showlegend=True), width="stretch")

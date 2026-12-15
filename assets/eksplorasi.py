"""Halaman Eksplorasi Data & Tahapan Preprocessing."""
import plotly.express as px
import streamlit as st

from config import BRAND, BRAND_2, FITUR_NUMERIK, KOLOM_TARGET, NAMA_FITUR
from components import banner, metric_card, style_fig
from data_loader import ringkasan_dataset


def render(df, bundle):
    ring = ringkasan_dataset(df)
    df_clean = bundle["df_clean"]
    prep = bundle["prep_info"]

    banner(
        "DATA UNDERSTANDING & PREPROCESSING",
        "Eksplorasi Data & Pembersihan Dataset",
        "Inspeksi kualitas 2.200 data tanah dan agroklimat, pemeriksaan missing value, duplikat, analisis outlier (IQR), encoding, scaling, dan korelasi fitur.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("JUMLAH BARIS", f"{ring['n_baris']:,}".replace(",", "."), f"{ring['n_kolom']} kolom (7 fitur + 1 target)")
    with c2:
        metric_card("DATA DUPLIKAT", f"{prep['n_duplikat']}", "Diperiksa otomatis pada seluruh baris")
    with c3:
        metric_card("MISSING VALUE", f"{prep['n_missing']}", "Seluruh kolom lengkap tanpa nilai kosong")
    with c4:
        metric_card("RASIO SPLIT OPTIMAL", "80% : 20%", f"{bundle['n_train']} Train · {bundle['n_test']} Test (Stratified)", accent=True)

    st.write("")
    col1, col2 = st.columns([1.05, 1.25])

    with col1:
        dist = df_clean[KOLOM_TARGET].value_counts().reset_index()
        dist.columns = ["Kelas Tanaman", "Jumlah Sampel"]
        fig_bar = px.bar(
            dist,
            x="Kelas Tanaman",
            y="Jumlah Sampel",
            text="Jumlah Sampel",
            title="Distribusi Sampel pada 22 Kelas Tanaman Target",
        )
        fig_bar.update_traces(marker_color=BRAND, textposition="outside")
        fig_bar.update_layout(xaxis_tickangle=-45, yaxis_range=[0, 118])
        st.plotly_chart(style_fig(fig_bar, height=380), width="stretch")

    with col2:
        corr = df_clean[FITUR_NUMERIK].corr().round(2)
        fig_corr = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Heatmap Korelasi Pearson Antarfitur Tanah dan Iklim",
        )
        st.plotly_chart(style_fig(fig_corr, height=380), width="stretch")

    st.write("")
    fitur_pilih = st.selectbox(
        "Pilih Fitur untuk Melihat Distribusi Boxplot di Seluruh 22 Kelas Tanaman:",
        options=FITUR_NUMERIK,
        format_func=lambda k: NAMA_FITUR.get(k, k),
    )
    fig_box = px.box(
        df_clean,
        x=KOLOM_TARGET,
        y=fitur_pilih,
        title=f"Sebaran & Karakteristik Nilai {NAMA_FITUR[fitur_pilih]} per Jenis Tanaman",
    )
    fig_box.update_traces(marker_color=BRAND_2, line_color=BRAND)
    fig_box.update_layout(xaxis_tickangle=-35, xaxis_title="Kelas Tanaman", yaxis_title=NAMA_FITUR[fitur_pilih])
    st.plotly_chart(style_fig(fig_box, height=360), width="stretch")

    st.write("")
    st.markdown(
        '<div class="panel"><div class="panel-title">Ringkasan Analisis Outlier (Metode IQR) & Alur Preprocessing</div>'
        '<div class="panel-subtitle">Nilai tinggi pada Fosfor (P), Kalium (K), dan Curah Hujan (rainfall) merupakan karakteristik fisiologis alami spesies tertentu '
        '(seperti apel & anggur yang memerlukan K ~200 kg/ha, serta padi yang memerlukan curah hujan >200 mm), sehingga data dipertahankan agar pola kelas tidak hilang. '
        'Penyetaraan skala fitur dilakukan dengan StandardScaler / MinMaxScaler di dalam Pipeline bebas data leakage.</div></div>',
        unsafe_allow_html=True,
    )
    st.dataframe(prep["ringkasan_outlier"], width="stretch", hide_index=True)

    with st.expander("Lihat Cuplikan 15 Baris Pertama Dataset Mentah (Crop_recommendation.csv)"):
        st.dataframe(df.head(15), width="stretch")

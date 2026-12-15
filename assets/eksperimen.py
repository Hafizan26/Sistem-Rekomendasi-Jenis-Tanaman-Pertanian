"""Halaman Eksperimen & Perbandingan 3 Konfigurasi Model Gaussian Naive Bayes."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import BRAND, BRAND_2, ORANGE, MUTED
from components import banner, metric_card, style_fig


def render(df, bundle):
    hasil = bundle["hasil"]
    best_name = bundle["model_terbaik"]
    best = next(r for r in hasil if r["Model"] == best_name)
    df_hasil = pd.DataFrame(hasil)
    daftar_kelas = bundle["prep_info"]["daftar_kelas"]

    banner(
        "EKSPERIMEN & EVALUASI MODEL",
        "Perbandingan 3 Skenario Gaussian Naive Bayes",
        "Evaluasi kinerja tiga konfigurasi GaussianNB pada rasio split 80:20 dan var_smoothing = 1e-2 dengan variasi teknik scaling fitur (Tanpa Scaling, MinMaxScaler, dan StandardScaler).",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("MODEL TERBAIK", best["Model"], f"{best['Teknik Scaling']} · Split {best['Rasio Split']}")
    with c2:
        metric_card("TEST ACCURACY", f"{best['Accuracy']*100:.2f}%", f"Tepat {best['Benar Uji']} dari {best['Total Uji']} data uji")
    with c3:
        metric_card("F1-SCORE (MACRO)", f"{best['F1-Score']*100:.2f}%", f"Prec {best['Precision']*100:.2f}% · Rec {best['Recall']*100:.2f}%")
    with c4:
        metric_card("5-FOLD CV ACCURACY", f"{best['CV Accuracy']*100:.2f}%", f"var_smoothing = {best['var_smoothing']} (sama rata)", accent=True)

    st.write("")
    st.markdown(
        f'<div class="panel"><div class="panel-title">Formulasi & Parameter Metode Gaussian Naive Bayes</div>'
        f'<div class="panel-subtitle">Setiap fitur kontinu diasumsikan berdistribusi Gaussian per kelas dengan parameter rata-rata (&mu;<sub>y,i</sub>), '
        f'varians (&sigma;<sup>2</sup><sub>y,i</sub>), dan stabilisasi numerik &varepsilon; = var_smoothing &times; max<sub>j</sub> Var(X<sub>j</sub>).</div>'
        f'<div style="font-size:12px;color:{MUTED}">'
        f'<b>Mengapa StandardScaler Unggul pada var_smoothing = 1e-2?</b> Tanpa penyetaraan skala, fitur berskala besar seperti <code>rainfall</code> (varians &approx; 3.020) '
        f'membuat nilai &varepsilon; (&approx; 30,20) terlalu besar bagi fitur berskala sempit seperti <code>ph</code> (varians &approx; 0,60). '
        f'Dengan <code>StandardScaler</code> (&sigma;<sup>2</sup> = 1 pada seluruh fitur), nilai <code>var_smoothing = 1e-2</code> bekerja proporsional di semua fitur sehingga menghasilkan estimasi distribusi Gaussian paling presisi.</div></div>',
        unsafe_allow_html=True,
    )
    st.latex(
        r"\hat{y} = \arg\max_{y \in \{1..22\}} \; P(y) \prod_{i=1}^{7} \frac{1}{\sqrt{2\pi(\sigma_{y,i}^2 + \varepsilon)}} "
        r"\exp\left(-\frac{(x_i - \mu_{y,i})^2}{2(\sigma_{y,i}^2 + \varepsilon)}\right)"
    )

    st.write("")
    kolom_tabel = [
        "Model",
        "Rasio Split",
        "Data Train",
        "Data Test",
        "Teknik Scaling",
        "var_smoothing",
        "CV Accuracy",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
    ]
    st.dataframe(df_hasil[kolom_tabel], width="stretch", hide_index=True)

    st.write("")
    metrik_list = ["CV Accuracy", "Accuracy", "Precision", "Recall", "F1-Score"]
    fig_cmp = go.Figure()
    warna_model = [BRAND, BRAND_2, ORANGE]
    for idx, row in enumerate(hasil):
        fig_cmp.add_trace(go.Bar(
            name=f"{row['Model']} ({row['Teknik Scaling']}, vs={row['var_smoothing']})",
            x=metrik_list,
            y=[row[m] for m in metrik_list],
            text=[f"{row[m]:.4f}" for m in metrik_list],
            textposition="outside",
            marker_color=warna_model[idx % len(warna_model)],
        ))
    fig_cmp.update_layout(
        barmode="group",
        yaxis_range=[0.96, 1.008],
        title="Perbandingan Metrik Evaluasi 3 Skenario Konfigurasi Gaussian Naive Bayes",
    )
    st.plotly_chart(style_fig(fig_cmp, height=390, showlegend=True), width="stretch")

    st.write("")
    pilihan = st.selectbox(
        "Pilih Model untuk Melihat Confusion Matrix (22 x 22) & Performa F1-Score per Kelas:",
        options=[r["Model"] for r in hasil],
        index=[r["Model"] for r in hasil].index(best_name),
        format_func=lambda m: f"{m} (Model Terbaik)" if m == best_name else m,
    )
    sel = next(r for r in hasil if r["Model"] == pilihan)

    col_cm, col_cls = st.columns([1.15, 1])
    with col_cm:
        cm = np.array(sel["Confusion Matrix"])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale="Blues",
            x=daftar_kelas,
            y=daftar_kelas,
            labels=dict(x="Prediksi Model", y="Label Aktual", color="Jumlah"),
            title=f"Confusion Matrix — {sel['Model']} ({sel['Teknik Scaling']})",
        )
        fig_cm.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(style_fig(fig_cm, height=470), width="stretch")

    with col_cls:
        df_f1 = pd.DataFrame(sel["Performa Kelas"]).sort_values("F1-Score", ascending=True)
        fig_f1 = px.bar(
            df_f1,
            x="F1-Score",
            y="Kelas",
            orientation="h",
            text="F1-Score",
            title=f"Skor F1 per Kelas Tanaman — {sel['Model']}",
        )
        fig_f1.update_traces(marker_color=BRAND, texttemplate="%{text:.3f}", textposition="outside")
        fig_f1.update_layout(xaxis_range=[0.88, 1.04])
        st.plotly_chart(style_fig(fig_f1, height=470), width="stretch")

    df_salah = sel["Data Salah"]
    with st.expander(f"Lihat Detail {len(df_salah)} Sampel Data Uji yang Salah Klasifikasi pada {sel['Model']}"):
        if len(df_salah) == 0:
            st.success("Seluruh sampel data uji diklasifikasikan dengan tepat.")
        else:
            st.dataframe(df_salah, width="stretch", hide_index=True)

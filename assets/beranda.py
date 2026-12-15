"""Halaman Beranda — Ringkasan Sistem Klasifikasi Rekomendasi Tanaman GNB."""
import pandas as pd
import streamlit as st

from config import (
    BRAND,
    MUTED,
    FITUR_NUMERIK,
    NAMA_FITUR,
    KELOMPOK_KOMODITAS,
    REFERENSI_FITUR,
)
from components import metric_card
from data_loader import ringkasan_dataset


def render(df, bundle):
    ring = ringkasan_dataset(df)
    df_clean = bundle["df_clean"]
    best_name = bundle["model_terbaik"]
    best = next(r for r in bundle["hasil"] if r["Model"] == best_name)

    st.markdown(
        f"""<div style="margin:5px 0 22px">
          <div style="font-size:30px;line-height:1.25;font-weight:800;letter-spacing:-0.8px;color:{BRAND}">
            Dashboard Klasifikasi Rekomendasi Tanaman Pertanian<br>Gaussian Naive Bayes (GNB)
          </div>
          <div style="color:{MUTED};font-size:13px;margin-top:8px">
            Pengembangan aplikasi klasifikasi menggunakan <i>Crop Recommendation Dataset</i> (Ingle, 2020 — Kaggle)
            dengan 7 parameter tanah-agroklimat, 22 kelas komoditas tanaman, dan 3 skenario eksperimen konfigurasi GNB.
          </div>
        </div>""",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card(
            "TOTAL DATA OBSERVASI",
            f"{ring['n_baris']:,}".replace(",", "."),
            f"{ring['n_kelas']} kelas seimbang ({ring['sampel_per_kelas']} data/kelas)",
        )
    with c2:
        metric_card(
            "FITUR INPUT MODEL",
            f"{bundle['n_fitur']} Variabel",
            "4 parameter tanah · 3 parameter iklim",
        )
    with c3:
        metric_card(
            "MODEL TERBAIK",
            best_name,
            f"{best['Teknik Scaling']} · vs={best['var_smoothing']}",
        )
    with c4:
        metric_card(
            "AKURASI UJI TERBAIK",
            f"{best['Accuracy']*100:.2f}%",
            f"F1-Score {best['F1-Score']*100:.2f}% · 5-Fold CV {best['CV Accuracy']*100:.2f}%",
            accent=True,
        )

    st.write("")
    left, right = st.columns([1.55, 1.05])

    with left:
        bars_html = []
        for col in FITUR_NUMERIK:
            avg = float(df_clean[col].mean())
            mn, mx = float(df_clean[col].min()), float(df_clean[col].max())
            pct = (avg - mn) / max(mx - mn, 1e-6) * 100
            bars_html.append(
                f'<div class="bar-row">'
                f'<div class="bar-label"><span>&bull; &nbsp;{NAMA_FITUR[col]}</span>'
                f'<span>Rata-rata: <b>{avg:.2f}</b> <span style="color:{MUTED};font-weight:400">[{mn:.1f} – {mx:.1f}]</span></span></div>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>'
                f'</div>'
            )

        st.markdown(
            '<div class="panel">'
            '<div class="panel-title">Ringkasan Statistik Fitur Numerik Tanah & Agroklimat</div>'
            '<div class="panel-subtitle">Rata-rata serta rentang nilai minimum dan maksimum ketujuh parameter input pada 2.200 sampel lahan.</div>'
            + "".join(bars_html)
            + "</div>",
            unsafe_allow_html=True,
        )

    with right:
        grup_html = []
        for judul, warna, daftar_kode, ket in KELOMPOK_KOMODITAS:
            jumlah_sampel = len(daftar_kode) * ring["sampel_per_kelas"]
            persen = jumlah_sampel / ring["n_baris"] * 100
            grup_html.append(
                f'<div style="border-left:4px solid {warna};padding:8px 12px;margin:10px 0;background:#F8FBFD;border-radius:0 8px 8px 0">'
                f'<div style="font-weight:700;font-size:13px;color:{warna}">{judul} — {jumlah_sampel} data ({persen:.1f}%)</div>'
                f'<div style="font-size:12px;color:{MUTED};margin-top:3px">{ket}</div></div>'
            )

        st.markdown(
            '<div class="panel">'
            '<div class="eyebrow">TARGET KLASIFIKASI MULTIKELAS</div>'
            '<div class="panel-title">22 Komoditas Tanaman Pertanian</div>'
            + "".join(grup_html)
            + f'<div style="font-size:12px;color:{MUTED};margin-top:12px">'
            f'<b>Pembagian Data Optimal:</b> 80% Training ({bundle["n_train"]:,} data) · '
            f'20% Testing ({bundle["n_test"]:,} data) secara <i>stratified</i>.</div>'
            + "</div>",
            unsafe_allow_html=True,
        )

    st.write("")
    i1, i2, i3 = st.columns(3)
    with i1:
        st.markdown(
            '<div class="insight-card">'
            '<div class="insight-number">A1 · PERMASALAHAN & URGENSI</div>'
            '<div class="insight-heading">Ketidaksesuaian Pemilihan Komoditas</div>'
            '<div class="insight-copy">Penentuan tanaman secara konvensional tanpa mengintegrasikan kondisi hara makro '
            '(<code>N</code>, <code>P</code>, <code>K</code>, <code>ph</code>) dan agroklimat menyebabkan produktivitas '
            'rendah, pemborosan pupuk, serta risiko gagal panen.</div></div>',
            unsafe_allow_html=True,
        )
    with i2:
        st.markdown(
            '<div class="insight-card">'
            '<div class="insight-number">A2 · PENGGUNA SASARAN</div>'
            '<div class="insight-heading">Petani, Penyuluh (PPL), & Dinas Pertanian</div>'
            '<div class="insight-copy">Berfungsi sebagai sistem pendukung keputusan spesifik lokasi sebelum musim tanam '
            'berdasarkan hasil uji kesuburan tanah dan proyeksi cuaca wilayah.</div></div>',
            unsafe_allow_html=True,
        )
    with i3:
        st.markdown(
            '<div class="insight-card">'
            '<div class="insight-number">A3 · SUMBER DATASET KREDIBEL</div>'
            '<div class="insight-heading">Crop Recommendation Dataset (Kaggle)</div>'
            '<div class="insight-copy">Dipublikasikan oleh Atharva Ingle (2020) dari data agroklimat & kesuburan tanah '
            'pertanian (2.200 observasi bersih tanpa <i>missing value</i> maupun duplikat).</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown(
        '<div class="panel"><div class="panel-title">Daftar Fitur, Alasan Pemilihan, dan Referensi Ilmiah Pendukung</div>'
        '<div class="panel-subtitle">Penjelasan fungsi agronomi, satuan, alasan pemilihan, serta referensi ilmiah pendukung setiap variabel.</div></div>',
        unsafe_allow_html=True,
    )
    st.dataframe(pd.DataFrame(REFERENSI_FITUR), width="stretch", hide_index=True)

    with st.expander("Lihat Daftar Pustaka Lengkap Referensi Fitur & Dataset"):
        st.markdown(
            """
            1. **Allen, R. G., Pereira, L. S., Raes, D., & Smith, M. (1998).** *Crop evapotranspiration: Guidelines for computing crop water requirements* (FAO Irrigation and Drainage Paper No. 56). Rome: Food and Agriculture Organization of the United Nations (FAO).
            2. **Chana, A. M., Batchakui, B., & Nges, B. B. (2023).** Real-Time Crop Prediction Based on Soil Fertility and Weather Forecast Using IoT and a Machine Learning Algorithm. *Agricultural Sciences*, 14(5), 645–664.
            3. **FAO. (1976).** *A Framework for Land Evaluation* (FAO Soils Bulletin No. 32). Rome: Food and Agriculture Organization of the United Nations.
            4. **Ingle, A. (2020).** *Crop Recommendation Dataset*. Kaggle. https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
            5. **Pudumalar, S., Ramanujam, E., Rajashree, R. H., Kavya, C., Kiruthika, T., & Nisha, J. (2017).** Crop recommendation system for precision agriculture. *IEEE Eighth International Conference on Advanced Computing (ICoAC)*, 32–36.
            6. **Weil, R. R., & Brady, N. C. (2017).** *The Nature and Properties of Soils* (15th ed.). Pearson.
            """
        )

"""Halaman Demo Klasifikasi Tanaman (Input Tunggal & Prediksi Batch CSV/Excel)."""
import numpy as np
import pandas as pd
import streamlit as st

from config import (
    BRAND,
    MUTED,
    FITUR_NUMERIK,
    NAMA_FITUR,
    TERJEMAHAN_TANAMAN,
    PRESET_LAHAN,
)
from components import banner, kelas_badge


def render(df, bundle):
    best_name = bundle["model_terbaik"]
    prep = bundle["prep_info"]

    banner(
        "DEMO APLIKASI KLASIFIKASI",
        "Klasifikasi Rekomendasi Tanaman Pertanian (GNB)",
        "Masukkan 7 parameter unsur hara tanah dan agroklimat secara manual atau unggah berkas CSV/Excel untuk memperoleh rekomendasi tanaman terbaik.",
    )

    tab_single, tab_batch = st.tabs(["Input Parameter Lahan", "Klasifikasi Batch (CSV / Excel)"])

    # ── TAB 1: INPUT TUNGGAL ─────────────────────────────────────────────────
    with tab_single:
        if "preset_lahan" not in st.session_state:
            st.session_state.preset_lahan = dict(PRESET_LAHAN["Contoh Lahan Padi"])

        b1, b2, b3, b4, b5 = st.columns([1, 1, 1, 1.15, 1.5])
        if b1.button("Contoh Lahan Padi", width="stretch"):
            st.session_state.preset_lahan = dict(PRESET_LAHAN["Contoh Lahan Padi"])
        if b2.button("Contoh Lahan Kopi", width="stretch"):
            st.session_state.preset_lahan = dict(PRESET_LAHAN["Contoh Lahan Kopi"])
        if b3.button("Contoh Lahan Apel", width="stretch"):
            st.session_state.preset_lahan = dict(PRESET_LAHAN["Contoh Lahan Apel"])
        if b4.button("Contoh Lahan Kering", width="stretch"):
            st.session_state.preset_lahan = dict(PRESET_LAHAN["Contoh Lahan Kering (Moth Beans)"])

        model_pilih = b5.selectbox(
            "Model GNB yang Digunakan:",
            options=[r["Model"] for r in bundle["hasil"]],
            index=[r["Model"] for r in bundle["hasil"]].index(best_name),
            format_func=lambda m: f"{m} (Terbaik)" if m == best_name else m,
            label_visibility="collapsed",
        )

        p = st.session_state.preset_lahan

        with st.form("form_gnb"):
            c1, c2, c3 = st.columns(3)
            with c1:
                n_val = st.number_input(NAMA_FITUR["N"], 0.0, 200.0, float(p["N"]), 1.0)
                p_val = st.number_input(NAMA_FITUR["P"], 0.0, 200.0, float(p["P"]), 1.0)
                k_val = st.number_input(NAMA_FITUR["K"], 0.0, 250.0, float(p["K"]), 1.0)
            with c2:
                ph_val = st.number_input(NAMA_FITUR["ph"], 0.0, 14.0, float(p["ph"]), 0.1)
                temp_val = st.number_input(NAMA_FITUR["temperature"], 0.0, 55.0, float(p["temperature"]), 0.5)
            with c3:
                hum_val = st.number_input(NAMA_FITUR["humidity"], 0.0, 100.0, float(p["humidity"]), 0.5)
                rain_val = st.number_input(NAMA_FITUR["rainfall"], 0.0, 400.0, float(p["rainfall"]), 1.0)

            submit = st.form_submit_button("Jalankan Klasifikasi Gaussian Naive Bayes", width="stretch", type="primary")

        if submit:
            input_dict = {
                "N": n_val,
                "P": p_val,
                "K": k_val,
                "temperature": temp_val,
                "humidity": hum_val,
                "ph": ph_val,
                "rainfall": rain_val,
            }
            df_in = pd.DataFrame([input_dict])

            model = bundle["models"][model_pilih]
            pred_kode = str(model.predict(df_in[FITUR_NUMERIK])[0])
            probs = model.predict_proba(df_in[FITUR_NUMERIK])[0]
            kelas_arr = model.classes_

            df_prob = (
                pd.DataFrame({
                    "Kode": kelas_arr,
                    "Nama Tanaman": [TERJEMAHAN_TANAMAN.get(k, str(k).title()) for k in kelas_arr],
                    "Probabilitas": probs * 100,
                })
                .sort_values("Probabilitas", ascending=False)
                .reset_index(drop=True)
            )
            top1 = df_prob.iloc[0]
            prob_top1 = float(top1["Probabilitas"])
            nama_indo = TERJEMAHAN_TANAMAN.get(pred_kode, pred_kode.title())
            info_m = next(r for r in bundle["hasil"] if r["Model"] == model_pilih)

            st.markdown(
                f'<div class="panel" style="border-left:5px solid {BRAND}">'
                f'<div class="eyebrow">HASIL KLASIFIKASI {model_pilih.upper()}</div>'
                f'<div style="display:flex;align-items:center;gap:12px;margin:6px 0 10px;flex-wrap:wrap">'
                f'<span style="font-size:24px;font-weight:800;color:{BRAND}">REKOMENDASI UTAMA: {nama_indo.upper()}</span>'
                f'{kelas_badge(f"Label: {pred_kode}")}'
                f'{kelas_badge(f"Keyakinan: {prob_top1:.2f}%", aksen=True)}</div>'
                f'<div style="font-size:13px;color:{MUTED}">'
                f'Probabilitas Posterior Tertinggi: <b>{top1["Probabilitas"]:.2f}%</b> · '
                f'Kandidat Kedua: <b>{df_prob.iloc[1]["Nama Tanaman"]} ({df_prob.iloc[1]["Probabilitas"]:.2f}%)</b><br>'
                f'Konfigurasi Model: {info_m["Teknik Scaling"]} · var_smoothing = {info_m["var_smoothing"]} · '
                f'Rasio Split {info_m["Rasio Split"]} · Akurasi Uji: <b>{info_m["Accuracy"]*100:.2f}%</b></div></div>',
                unsafe_allow_html=True,
            )

            col_top, col_cmp = st.columns([1.05, 1.15])
            with col_top:
                bars = []
                for _, r_p in df_prob.head(5).iterrows():
                    pct = float(r_p["Probabilitas"])
                    bars.append(
                        f'<div class="bar-row">'
                        f'<div class="bar-label"><span>{r_p["Nama Tanaman"]} <span style="color:{MUTED};font-weight:400">({r_p["Kode"]})</span></span>'
                        f'<span><b>{pct:.2f}%</b></span></div>'
                        f'<div class="bar-track"><div class="bar-fill" style="width:{max(pct, 1.2):.1f}%"></div></div>'
                        f'</div>'
                    )
                st.markdown(
                    '<div class="panel"><div class="panel-title">5 Kandidat Komoditas Teratas</div>'
                    '<div class="panel-subtitle">Urutan probabilitas posterior Gaussian Naive Bayes tertinggi.</div>'
                    + "".join(bars)
                    + "</div>",
                    unsafe_allow_html=True,
                )

            with col_cmp:
                profil = prep["profil_kelas"].get(pred_kode, {})
                if profil:
                    st.markdown(
                        f'<div class="panel"><div class="panel-title">Perbandingan Input Lahan vs Rata-Rata Ideal {nama_indo}</div>'
                        f'<div class="panel-subtitle">Selisih parameter lahan yang dimasukkan terhadap nilai rata-rata historis kelas {pred_kode}.</div></div>',
                        unsafe_allow_html=True,
                    )
                    df_cmp = pd.DataFrame([
                        {
                            "Parameter": NAMA_FITUR[f],
                            "Input Lahan": round(float(input_dict[f]), 2),
                            "Rata-Rata Kelas": profil[f],
                            "Selisih": round(float(input_dict[f]) - float(profil[f]), 2),
                        }
                        for f in FITUR_NUMERIK
                    ])
                    st.dataframe(df_cmp, width="stretch", hide_index=True)

    # ── TAB 2: PREDIKSI BATCH ────────────────────────────────────────────────
    with tab_batch:
        st.info(
            "Unggah file `.csv` atau `.xlsx` yang memuat 7 kolom fitur: "
            "`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`."
        )
        uploaded = st.file_uploader("Pilih file data lahan uji", type=["csv", "xlsx"])
        if uploaded is not None:
            df_b = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
            df_b.columns = df_b.columns.astype(str).str.strip()
            hilang = [c for c in FITUR_NUMERIK if c not in df_b.columns]
            if hilang:
                st.error(f"Kolom wajib tidak ditemukan pada file: {', '.join(hilang)}")
            else:
                df_p = df_b.copy()
                for col in FITUR_NUMERIK:
                    df_p[col] = pd.to_numeric(df_p[col], errors="coerce").fillna(prep["median_fitur"][col])

                mdl = bundle["models"][best_name]
                preds = mdl.predict(df_p[FITUR_NUMERIK])
                probs = mdl.predict_proba(df_p[FITUR_NUMERIK]).max(axis=1)

                df_out = df_b.copy()
                df_out["Prediksi_Kode"] = preds
                df_out["Rekomendasi_Tanaman"] = [TERJEMAHAN_TANAMAN.get(str(k), str(k).title()) for k in preds]
                df_out["Probabilitas (%)"] = np.round(probs * 100, 2)

                st.success(f"Berhasil mengklasifikasikan {len(df_out)} baris data lahan menggunakan {best_name} (Model Terbaik).")
                st.dataframe(df_out.head(50), width="stretch")
                st.download_button(
                    "Unduh Hasil Klasifikasi (.csv)",
                    df_out.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_rekomendasi_tanaman_gnb.csv",
                    mime="text/csv",
                )

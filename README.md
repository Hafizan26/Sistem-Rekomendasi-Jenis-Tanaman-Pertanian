# Sistem Klasifikasi Rekomendasi Tanaman Pertanian Menggunakan Gaussian Naive Bayes

Aplikasi web interaktif berbasis **Streamlit** untuk mengklasifikasikan kesesuaian jenis tanaman pertanian berdasarkan parameter kesuburan kimia tanah (`N`, `P`, `K`, `ph`) dan faktor agroklimat (`temperature`, `humidity`, `rainfall`) menggunakan metode **Gaussian Naive Bayes (`GaussianNB`)**.

---

## 1. Identifikasi Masalah
* **Permasalahan yang Diselesaikan:** Pemilihan komoditas tanaman pertanian sering kali masih mengandalkan intuisi atau kebiasaan musiman tanpa mempertimbangkan interaksi antara kandungan hara makro tanah (*Nitrogen, Fosfor, Kalium*), derajat keasaman tanah (*pH*), dan faktor cuaca (*suhu, kelembapan relatif, curah hujan*). Ketidakcocokan lahan dapat menurunkan produktivitas panen serta menyebabkan pemborosan pupuk.
* **Mengapa Penting:** Evaluasi kesesuaian lahan berbasis pembelajaran mesin (*machine learning*) mendukung pertanian presisi (*precision agriculture*), meminimalkan risiko gagal panen, dan mengoptimalkan efisiensi pemupukan spesifik lokasi.
* **Pengguna yang Membutuhkan:** Petani, kelompok tani, Penyuluh Pertanian Lapangan (PPL), dinas pertanian daerah, serta akademisi/peneliti bidang *smart agriculture*.
* **Tujuan Aplikasi:** Membangun model klasifikasi **Gaussian Naive Bayes** yang tervalidasi melalui eksperimen multi-konfigurasi dan menyajikannya dalam aplikasi web interaktif untuk merekomendasikan komoditas terbaik dari **22 jenis tanaman pertanian**.

---

## 2. Sumber Dataset & Variabel Target
* **Nama Dataset:** *Crop Recommendation Dataset*
* **Penulis & Tahun:** Atharva Ingle (2020)
* **Platform / Sumber Resmi:** Kaggle — https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
* **Jumlah Data:** **2.200 baris** observasi dan **8 kolom** (7 fitur numerik kontinu + 1 target kategorikal).
* **Variabel Target (`label`):** **22 kelas tanaman pertanian** dengan distribusi seimbang (**100 sampel per kelas**):  
  `apple`, `banana`, `blackgram`, `chickpea`, `coconut`, `coffee`, `cotton`, `grapes`, `jute`, `kidneybeans`, `lentil`, `maize`, `mango`, `mothbeans`, `mungbean`, `muskmelon`, `orange`, `papaya`, `pigeonpeas`, `pomegranate`, `rice`, dan `watermelon`.

---

## 3. Penjelasan & Referensi Ilmiah Setiap Fitur Input

| Fitur | Satuan | Penjelasan Variabel | Alasan Penggunaan & Referensi Pendukung |
| :--- | :---: | :--- | :--- |
| **`N` (Nitrogen)** | kg/ha | Rasio kandungan unsur hara makro Nitrogen di dalam tanah | Komponen utama klorofil dan asam amino yang memacu pertumbuhan vegetatif daun/batang; kebutuhannya bervariasi tajam antarkomoditas (**Weil & Brady, 2017**; **Pudumalar et al., 2017**). |
| **`P` (Fosfor / Phosphorus)** | kg/ha | Rasio kandungan unsur hara makro Fosfor di dalam tanah | Berperan dalam transfer energi seluler (ATP), perkembangan sistem perakaran, pembungaan, dan pematangan biji/buah (**Weil & Brady, 2017**; **Chana et al., 2023**). |
| **`K` (Kalium / Potassium)** | kg/ha | Rasio kandungan unsur hara makro Kalium di dalam tanah | Mengatur pembukaan stomata, efisiensi air, translokasi gula pada tanaman buah (apel & anggur membutuhkan K tinggi), dan ketahanan penyakit (**Weil & Brady, 2017**; **Pudumalar et al., 2017**). |
| **`temperature` (Suhu Udara)** | °C | Suhu udara rata-rata lingkungan lahan | Mengendalikan laju reaksi biokimia fotosintesis, respirasi, perkecambahan, dan ambang termal perkembangan fenologi tanaman (**Allen et al. / FAO-56, 1998**; **FAO, 1976**). |
| **`humidity` (Kelembapan Relatif)** | % | Persentase kelembapan udara relatif di sekitar lahan | Memengaruhi defisit tekanan uap (*VPD*), laju evapotranspirasi, stres kekeringan, dan kesesuaian iklim mikro tanaman (**Allen et al. / FAO-56, 1998**; **Chana et al., 2023**). |
| **`ph` (Keasaman Tanah)** | Skala 0–14 | Derajat keasaman atau kebasaan larutan tanah | *Master variable* kimia tanah yang menentukan kelarutan hara makro-mikro, aktivitas mikroba tanah, serta potensi toksisitas aluminium (**Weil & Brady, 2017**; **FAO, 1976**). |
| **`rainfall` (Curah Hujan)** | mm | Tinggi curah hujan pada wilayah lahan pertanian | Menentukan pasokan air alami lahan, potensi pencucian (*leaching*) hara, dan pembeda tanaman lahan basah vs tanaman tahan kering (**Allen et al. / FAO-56, 1998**; **FAO, 1976**). |

---

## 4. Tahapan Data Preprocessing
1. **Data Cleaning (Missing Value & Duplikat):** Pemeriksaan menyeluruh menunjukkan `0` *missing values* dan `0` data duplikat pada 2.200 observasi.
2. **Analisis & Penanganan Outlier (Metode IQR):** Deteksi batas $[Q_1 - 1.5 \times \text{IQR},\; Q_3 + 1.5 \times \text{IQR}]$ menunjukkan nilai tinggi alami pada `P`, `K`, dan `rainfall`. Data tersebut dipertahankan karena merepresentasikan karakteristik biologis komoditas spesifik (misalnya *apple* & *grapes* membutuhkan Kalium ~200 kg/ha, *rice* membutuhkan curah hujan >200 mm).
3. **Encoding Data Kategorikal:** Ketujuh fitur input sudah numerik kontinu, sedangkan 22 kategori pada variabel target `label` diverifikasi pemetaannya menggunakan `LabelEncoder`.
4. **Normalisasi & Standardisasi:** Membandingkan data tanpa scaling, `MinMaxScaler` ($[0, 1]$), dan `StandardScaler` ($\mu=0, \sigma=1$) di dalam `sklearn.pipeline.Pipeline` agar bebas *data leakage*.
5. **Pembagian Data Training & Testing:** Menggunakan *Stratified Train-Test Split* (`80% training : 20% testing`, yaitu 1.760 data latih dan 440 data uji) serta validasi silang *5-Fold Stratified Cross-Validation*.

---

## 5. Skenario Eksperimen & Hasil Evaluasi Gaussian Naive Bayes

Ketiga skenario diuji secara konsisten pada rasio split **80:20** dan **`var_smoothing = 1e-2`** sama rata untuk mengukur pengaruh murni teknik *feature scaling* terhadap kinerja Gaussian Naive Bayes:

| Eksperimen | Rasio Split | Teknik Scaling | `var_smoothing` | 5-Fold CV Accuracy | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1** | 80:20 | Tanpa Scaling | `1e-2` | 98,41% | 98,86% | 98,97% | 98,86% | 98,86% |
| **Model 2** | 80:20 | `MinMaxScaler` | `1e-2` | 99,09% | 99,09% | 99,17% | 99,09% | 99,09% |
| **Model 3 (Terbaik)** | **80:20** | **`StandardScaler`** | **`1e-2`** | **99,15%** | **99,32%** | **99,37%** | **99,32%** | **99,32%** |

**Kesimpulan Model Terbaik:**  
**Model 3 (`Pipeline StandardScaler + GaussianNB`, `var_smoothing = 1e-2`)** dipilih sebagai model terbaik karena menyetarakan varians seluruh fitur ($\sigma^2 = 1$) sehingga faktor *variance smoothing* tidak terdistorsi oleh fitur berskala ribuan (`rainfall`), serta mencapai akurasi uji tertinggi **99,32%** (437 dari 440 data uji terklasifikasi tepat) dan *5-Fold CV Accuracy* **99,15%**.

---

## 6. Struktur Proyek

```text
project3_crop_gnb/
├── .streamlit/
│   └── config.toml                     # Konfigurasi tema warna dashboard (#1B4965 / #F2F8FB)
├── algorithms/
│   ├── gnb.py                          # Pelatihan & evaluasi 3 skenario Gaussian Naive Bayes
│   └── preprocessing.py                # Data cleaning, analisis outlier IQR, encoding, & profil kelas
├── assets/
│   ├── beranda.py                      # Halaman Beranda (KPI, bar statistik fitur, grup target, referensi)
│   ├── eksplorasi.py                   # Halaman Eksplorasi Data & Preprocessing (Plotly interaktif)
│   ├── eksperimen.py                   # Halaman Eksperimen & Evaluasi 3 Model GNB
│   ├── klasifikasi.py                  # Halaman Demo Klasifikasi (Input Lahan & Batch CSV/Excel)
│   └── insight.py                      # Halaman Insight & Kesimpulan
├── app.py                              # Entry point utama aplikasi Streamlit
├── components.py                       # Komponen UI bersama (banner, metric_card, badge, style_fig)
├── config.py                           # Konstanta palet warna, fitur, preset, & referensi ilmiah
├── data_loader.py                      # Pemuatan & validasi dataset
├── sidebar.py                          # Navigasi sidebar utama 5 halaman
├── styles.py                           # CSS kustom dashboard (Inter font, kartu, panel, topbar, footer)
├── data/
│   └── Crop_recommendation.csv         # Dataset utama (2.200 baris, 22 kelas tanaman)
├── models/
│   ├── model_gnb_terbaik.joblib        # Pipeline model GaussianNB terbaik hasil pelatihan notebook
│   └── metadata_model.json             # Metadata metrik evaluasi, statistik fitur, & eksperimen
├── notebooks/
│   └── eksperimen_gnb.ipynb            # Notebook eksperimen & evaluasi GNB lengkap (berurutan Run All)
├── outputs/                            # Grafik statis & CSV perbandingan eksperimen dari notebook
├── pyproject.toml                      # Konfigurasi proyek & dependensi Python (uv)
└── README.md                           # Dokumentasi proyek
```

---

## 7. Cara Menjalankan Aplikasi

1. **(Opsional) Jalankan ulang eksperimen pada Jupyter Notebook:**  
   Buka `notebooks/eksperimen_gnb.ipynb` lalu pilih **Run All** dari atas ke bawah untuk menghasilkan ulang berkas model di `models/` dan grafik evaluasi di `outputs/`.

2. **Jalankan aplikasi Streamlit:**
   ```powershell
   uv run streamlit run app.py
   ```
   atau menggunakan *virtual environment* langsung:
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```

---

## 8. Daftar Pustaka
1. Allen, R. G., Pereira, L. S., Raes, D., & Smith, M. (1998). *Crop evapotranspiration: Guidelines for computing crop water requirements* (FAO Irrigation and Drainage Paper No. 56). Rome: FAO.
2. Chana, A. M., Batchakui, B., & Nges, B. B. (2023). Real-Time Crop Prediction Based on Soil Fertility and Weather Forecast Using IoT and a Machine Learning Algorithm. *Agricultural Sciences*, 14(5), 645–664.
3. FAO. (1976). *A Framework for Land Evaluation* (FAO Soils Bulletin No. 32). Rome: Food and Agriculture Organization of the United Nations.
4. Ingle, A. (2020). *Crop Recommendation Dataset*. Kaggle. https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
5. Pudumalar, S., Ramanujam, E., Rajashree, R. H., Kavya, C., Kiruthika, T., & Nisha, J. (2017). Crop recommendation system for precision agriculture. *IEEE Eighth International Conference on Advanced Computing (ICoAC)*, 32–36.
6. Weil, R. R., & Brady, N. C. (2017). *The Nature and Properties of Soils* (15th ed.). Pearson.

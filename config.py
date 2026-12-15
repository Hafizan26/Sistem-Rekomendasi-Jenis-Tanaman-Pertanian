"""Konstanta global: palet warna, daftar fitur, referensi ilmiah, dan skenario eksperimen GNB."""
from pathlib import Path

# ── Palet Warna (Ocean Teal Dashboard — Konsisten dengan UI Referensi) ──────
BRAND = "#1B4965"
BRAND_2 = "#2D6A8E"
BRAND_3 = "#4A8BB2"
MIST = "#F2F8FB"
MIST_2 = "#E6F2F7"
LINE = "#D4E4ED"
TEXT = "#162129"
MUTED = "#5D6E78"
ORANGE = "#D47750"
TEAL = "#2A9D8F"

# ── Jalur File Proyek ────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Crop_recommendation.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

# ── Daftar Fitur & Target ────────────────────────────────────────────────────
FITUR_NUMERIK = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
]
KOLOM_TARGET = "label"

NAMA_FITUR = {
    "N": "Nitrogen — N (kg/ha)",
    "P": "Fosfor — P (kg/ha)",
    "K": "Kalium — K (kg/ha)",
    "temperature": "Suhu Udara (°C)",
    "humidity": "Kelembapan Relatif (%)",
    "ph": "Keasaman Tanah (pH)",
    "rainfall": "Curah Hujan (mm)",
}

TERJEMAHAN_TANAMAN = {
    "rice": "Padi",
    "maize": "Jagung",
    "chickpea": "Kacang Arab (Chickpea)",
    "kidneybeans": "Kacang Merah (Kidney Beans)",
    "pigeonpeas": "Kacang Gude (Pigeon Peas)",
    "mothbeans": "Kacang Moth (Moth Beans)",
    "mungbean": "Kacang Hijau (Mung Bean)",
    "blackgram": "Kacang Hitam / Urad",
    "lentil": "Lentil",
    "pomegranate": "Delima",
    "banana": "Pisang",
    "mango": "Mangga",
    "grapes": "Anggur",
    "watermelon": "Semangka",
    "muskmelon": "Melon (Muskmelon)",
    "apple": "Apel",
    "orange": "Jeruk",
    "papaya": "Pepaya",
    "coconut": "Kelapa",
    "cotton": "Kapas",
    "jute": "Rami / Jute",
    "coffee": "Kopi",
}

KELOMPOK_KOMODITAS = [
    (
        "Pangan & Serealia (2 Kelas)",
        BRAND,
        ["rice", "maize"],
        "Padi dan Jagung — komoditas pangan utama dengan kebutuhan Nitrogen sedang-tinggi.",
    ),
    (
        "Kacang-kacangan / Legum (7 Kelas)",
        BRAND_2,
        ["chickpea", "kidneybeans", "pigeonpeas", "mothbeans", "mungbean", "blackgram", "lentil"],
        "Kelompok legum pengikat Nitrogen alami, umumnya adaptif pada curah hujan rendah hingga sedang.",
    ),
    (
        "Buah-buahan Hortikultura (9 Kelas)",
        TEAL,
        ["pomegranate", "banana", "mango", "grapes", "watermelon", "muskmelon", "apple", "orange", "papaya"],
        "Komoditas buah tropis dan subtropis; apel dan anggur membutuhkan Fosfor serta Kalium sangat tinggi.",
    ),
    (
        "Perkebunan & Serat Industri (4 Kelas)",
        ORANGE,
        ["coconut", "cotton", "jute", "coffee"],
        "Kopi, Kelapa, Kapas, dan Rami — komoditas bernilai ekonomi tinggi dengan profil iklim spesifik.",
    ),
]

# ── Skenario 3 Eksperimen Konfigurasi GNB ────────────────────────────────────
SKENARIO_GNB = [
    {
        "nama": "Model 1",
        "deskripsi": "Tanpa Scaling · Split 80:20 · vs=1e-2",
        "test_size": 0.20,
        "rasio_split": "80% : 20%",
        "scaling": "Tanpa Scaling",
        "var_smoothing": 1e-2,
        "tuning_cv": False,
    },
    {
        "nama": "Model 2",
        "deskripsi": "MinMaxScaler · Split 80:20 · vs=1e-2",
        "test_size": 0.20,
        "rasio_split": "80% : 20%",
        "scaling": "MinMaxScaler",
        "var_smoothing": 1e-2,
        "tuning_cv": False,
    },
    {
        "nama": "Model 3",
        "deskripsi": "StandardScaler · Split 80:20 · vs=1e-2",
        "test_size": 0.20,
        "rasio_split": "80% : 20%",
        "scaling": "StandardScaler",
        "var_smoothing": 1e-2,
        "tuning_cv": False,
    },
]

# ── Preset Contoh Lahan untuk Demo Cepat ─────────────────────────────────────
PRESET_LAHAN = {
    "Contoh Lahan Padi": {
        "N": 80.0, "P": 48.0, "K": 40.0,
        "temperature": 23.7, "humidity": 82.3, "ph": 6.4, "rainfall": 236.2,
    },
    "Contoh Lahan Kopi": {
        "N": 101.0, "P": 29.0, "K": 30.0,
        "temperature": 25.5, "humidity": 58.9, "ph": 6.8, "rainfall": 158.1,
    },
    "Contoh Lahan Apel": {
        "N": 21.0, "P": 134.0, "K": 200.0,
        "temperature": 22.6, "humidity": 92.3, "ph": 5.9, "rainfall": 112.7,
    },
    "Contoh Lahan Kering (Moth Beans)": {
        "N": 21.0, "P": 48.0, "K": 20.0,
        "temperature": 28.2, "humidity": 53.3, "ph": 6.9, "rainfall": 51.2,
    },
}

# ── Referensi Ilmiah Setiap Fitur ────────────────────────────────────────────
REFERENSI_FITUR = [
    {
        "Fitur": "Nitrogen (N)",
        "Satuan": "kg/ha",
        "Penjelasan": "Rasio kandungan unsur hara makro Nitrogen tersedia di dalam tanah.",
        "Alasan Pemilihan": (
            "Penyusun utama klorofil dan asam amino untuk pertumbuhan vegetatif daun/batang; "
            "kebutuhan N berbeda tajam antara komoditas perkebunan (kopi, kapas) dengan legum."
        ),
        "Referensi Pendukung": "Weil & Brady (2017); Pudumalar et al. (2017), IEEE ICoAC.",
    },
    {
        "Fitur": "Fosfor (P)",
        "Satuan": "kg/ha",
        "Penjelasan": "Rasio kandungan unsur hara makro Fosfor tersedia di dalam tanah.",
        "Alasan Pemilihan": (
            "Berperan krusial dalam transfer energi seluler (ATP), pembentukan perakaran awal, "
            "pembungaan, serta pematangan biji dan buah."
        ),
        "Referensi Pendukung": "Weil & Brady (2017); Chana et al. (2023), Agricultural Sciences.",
    },
    {
        "Fitur": "Kalium (K)",
        "Satuan": "kg/ha",
        "Penjelasan": "Rasio kandungan unsur hara makro Kalium tersedia di dalam tanah.",
        "Alasan Pemilihan": (
            "Mengatur pembukaan stomata, efisiensi regulasi air, translokasi gula pada tanaman buah "
            "(apel & anggur membutuhkan K tinggi), serta ketahanan penyakit."
        ),
        "Referensi Pendukung": "Weil & Brady (2017); Pudumalar et al. (2017), IEEE ICoAC.",
    },
    {
        "Fitur": "Suhu Udara (temperature)",
        "Satuan": "°C",
        "Penjelasan": "Suhu udara rata-rata lingkungan lahan pertanian.",
        "Alasan Pemilihan": (
            "Menentukan laju reaksi biokimia fotosintesis, respirasi, perkecambahan benih, "
            "serta batas ambang termal perkembangan fenologi tiap spesies tanaman."
        ),
        "Referensi Pendukung": "Allen et al. / FAO-56 (1998); FAO Soils Bulletin 32 (1976).",
    },
    {
        "Fitur": "Kelembapan Relatif (humidity)",
        "Satuan": "%",
        "Penjelasan": "Persentase kelembapan uap air relatif di udara sekitar lahan.",
        "Alasan Pemilihan": (
            "Mengendalikan defisit tekanan uap (VPD), laju evapotranspirasi tanaman, stres kekeringan, "
            "serta kesesuaian iklim mikro komoditas lembap vs kering."
        ),
        "Referensi Pendukung": "Allen et al. / FAO-56 (1998); Chana et al. (2023), Agricultural Sciences.",
    },
    {
        "Fitur": "Keasaman Tanah (ph)",
        "Satuan": "Skala 0–14",
        "Penjelasan": "Derajat keasaman atau kebasaan larutan tanah.",
        "Alasan Pemilihan": (
            "Master variable kimia tanah yang mengontrol kelarutan unsur hara makro-mikro, "
            "aktivitas mikroorganisme tanah, dan potensi toksisitas aluminium."
        ),
        "Referensi Pendukung": "Weil & Brady (2017); FAO Soils Bulletin 32 (1976).",
    },
    {
        "Fitur": "Curah Hujan (rainfall)",
        "Satuan": "mm",
        "Penjelasan": "Tinggi curah hujan pada wilayah lahan pertanian.",
        "Alasan Pemilihan": (
            "Menentukan pasokan air alami lahan, potensi pencucian (leaching) hara, dan pembeda tegas "
            "antara tanaman hidrofilik (padi, kelapa) dengan tanaman toleran kering (lentil, mothbeans)."
        ),
        "Referensi Pendukung": "Allen et al. / FAO-56 (1998); FAO Soils Bulletin 32 (1976).",
    },
    {
        "Fitur": "Target Tanaman (label)",
        "Satuan": "22 Kelas",
        "Penjelasan": "Label komoditas tanaman pertanian yang paling direkomendasikan untuk lahan.",
        "Alasan Pemilihan": (
            "Output klasifikasi multikelas seimbang (masing-masing 100 observasi per komoditas) "
            "untuk mendukung sistem keputusan pemilihan tanaman."
        ),
        "Referensi Pendukung": "Ingle (2020), Kaggle Crop Recommendation Dataset; Pudumalar et al. (2017).",
    },
]

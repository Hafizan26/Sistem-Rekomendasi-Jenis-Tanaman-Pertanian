"""Pelatihan dan evaluasi 3 skenario konfigurasi Gaussian Naive Bayes (GNB)."""
import warnings
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from config import FITUR_NUMERIK, KOLOM_TARGET, SKENARIO_GNB, TERJEMAHAN_TANAMAN
from algorithms.preprocessing import bersihkan_dataset

warnings.filterwarnings("ignore")


def _buat_pipeline(scaling: str, var_smoothing: float | None = 1e-9):
    gnb = GaussianNB() if var_smoothing is None else GaussianNB(var_smoothing=var_smoothing)
    if scaling == "MinMaxScaler":
        return Pipeline([("scaler", MinMaxScaler()), ("gnb", gnb)])
    if scaling == "StandardScaler":
        return Pipeline([("scaler", StandardScaler()), ("gnb", gnb)])
    return gnb


@st.cache_resource(show_spinner="Melatih dan mengevaluasi 3 skenario model Gaussian Naive Bayes...")
def latih_semua_model(df_raw: pd.DataFrame) -> dict:
    """Menjalankan preprocessing dan mengevaluasi 3 skenario eksperimen Gaussian Naive Bayes."""
    df_clean, prep_info = bersihkan_dataset(df_raw)

    X = df_clean[FITUR_NUMERIK]
    y = df_clean[KOLOM_TARGET]
    daftar_kelas = prep_info["daftar_kelas"]
    cv_5fold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {}
    hasil = []
    kurva_tuning = []

    for sk in SKENARIO_GNB:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=sk["test_size"], random_state=42, stratify=y
        )

        if sk["tuning_cv"]:
            pipe_base = _buat_pipeline(sk["scaling"], None)
            grid_vals = np.logspace(-12, -1, 12)
            grid = GridSearchCV(
                estimator=pipe_base,
                param_grid={"gnb__var_smoothing": grid_vals},
                cv=cv_5fold,
                scoring="accuracy",
                n_jobs=-1,
            )
            grid.fit(X_train, y_train)
            estimator = grid.best_estimator_
            used_vs = float(grid.best_params_["gnb__var_smoothing"])
            cv_acc = float(grid.best_score_)
            kurva_tuning = [
                {
                    "log10_vs": f"{v:.0e}",
                    "var_smoothing": float(v),
                    "CV Accuracy": round(float(s), 4),
                }
                for v, s in zip(grid_vals, grid.cv_results_["mean_test_score"])
            ]
        else:
            used_vs = float(sk["var_smoothing"])
            estimator = _buat_pipeline(sk["scaling"], used_vs)
            cv_acc = float(cross_val_score(estimator, X_train, y_train, cv=cv_5fold, scoring="accuracy").mean())
            estimator.fit(X_train, y_train)

        y_pred = estimator.predict(X_test)
        rep = classification_report(y_test, y_pred, labels=daftar_kelas, output_dict=True, zero_division=0)
        f1_per_kelas = [
            {
                "Kelas": k,
                "Tanaman": TERJEMAHAN_TANAMAN.get(k, k.title()),
                "Precision": round(float(rep[k]["precision"]), 4),
                "Recall": round(float(rep[k]["recall"]), 4),
                "F1-Score": round(float(rep[k]["f1-score"]), 4),
            }
            for k in daftar_kelas
        ]

        df_salah = X_test.copy()
        df_salah["Aktual"] = y_test.values
        df_salah["Prediksi"] = y_pred
        df_salah = df_salah[df_salah["Aktual"] != df_salah["Prediksi"]].reset_index(drop=True)

        models[sk["nama"]] = estimator
        hasil.append({
            "Model": sk["nama"],
            "Deskripsi": sk["deskripsi"],
            "Rasio Split": sk["rasio_split"],
            "Data Train": int(len(X_train)),
            "Data Test": int(len(X_test)),
            "Teknik Scaling": sk["scaling"],
            "var_smoothing": f"{used_vs:.0e}",
            "CV Accuracy": round(cv_acc, 4),
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Precision": round(float(precision_score(y_test, y_pred, average="macro")), 4),
            "Recall": round(float(recall_score(y_test, y_pred, average="macro")), 4),
            "F1-Score": round(float(f1_score(y_test, y_pred, average="macro")), 4),
            "Benar Uji": int((y_test.values == y_pred).sum()),
            "Total Uji": int(len(y_test)),
            "Confusion Matrix": confusion_matrix(y_test, y_pred, labels=daftar_kelas).tolist(),
            "Performa Kelas": f1_per_kelas,
            "Data Salah": df_salah,
        })

    terbaik = max(hasil, key=lambda r: (r["Accuracy"], r["CV Accuracy"], r["F1-Score"]))

    return {
        "df_clean": df_clean,
        "prep_info": prep_info,
        "models": models,
        "hasil": hasil,
        "model_terbaik": terbaik["Model"],
        "kurva_tuning": kurva_tuning,
        "n_fitur": len(FITUR_NUMERIK),
        "n_train": int(terbaik["Data Train"]),
        "n_test": int(terbaik["Data Test"]),
    }

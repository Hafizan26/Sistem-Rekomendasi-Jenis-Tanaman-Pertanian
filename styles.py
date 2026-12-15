"""CSS kustom dashboard — Klasifikasi Rekomendasi Tanaman Gaussian Naive Bayes."""
import streamlit as st
from config import BRAND, MIST, MIST_2, LINE, TEXT, MUTED, ORANGE


def inject_styles():
    st.markdown(
        f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
    .stApp {{ background: {MIST}; color: {TEXT}; }}
    [data-testid="stHeader"] {{ background: rgba(242,248,251,0.94); }}
    [data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid {LINE}; }}
    [data-testid="stSidebar"] > div:first-child {{ padding-top: 1.1rem; }}
    .block-container {{ max-width: 1600px; padding: 3.2rem 2rem 2rem !important; }}
    h1, h2, h3 {{ color: {BRAND}; letter-spacing: -0.45px; }}
    h1 {{ font-weight: 800; }}
    p, label, .stMarkdown {{ color: {TEXT}; }}
    .topbar {{
        background: #FFFFFF; border: 1px solid {LINE}; border-radius: 12px;
        padding: 13px 18px; margin: 0 0 20px 0; color: {TEXT};
        font-weight: 600; font-size: 14px;
    }}
    .eyebrow {{ text-transform: uppercase; letter-spacing: 1.1px; color: {MUTED};
        font-size: 11px; font-weight: 700; margin-bottom: 7px; }}
    .page-banner {{
        background: linear-gradient(105deg, #E8F3F8 0%, #DCEBF2 100%);
        border: 1px solid {LINE}; border-radius: 14px; padding: 22px 24px;
        margin-bottom: 20px;
    }}
    .page-banner h1 {{ font-size: 28px; margin: 0; line-height: 1.2; }}
    .page-banner p {{ color: {MUTED}; margin: 8px 0 0 0; font-size: 13px; }}
    .panel {{
        background: #FFFFFF; border: 1px solid {LINE}; border-radius: 14px;
        padding: 20px 21px; box-shadow: 0 1px 2px rgba(27,73,101,.04);
        height: 100%; margin-bottom: 12px;
    }}
    .panel-title {{ color: {BRAND}; font-size: 16px; font-weight: 700; margin: 0 0 4px 0; }}
    .panel-subtitle {{ color: {MUTED}; font-size: 12px; margin-bottom: 14px; }}
    .metric-card {{
        background: #FFFFFF; border: 1px solid {LINE}; border-radius: 14px;
        padding: 20px 21px 18px; min-height: 126px;
        box-shadow: 0 1px 2px rgba(27,73,101,.04);
    }}
    .metric-label {{ font-size: 11px; font-weight: 700; color: {MUTED};
        letter-spacing: .7px; text-transform: uppercase; }}
    .metric-value {{ color: {BRAND}; font-size: 28px; font-weight: 800;
        line-height: 1.2; margin: 9px 0 5px; }}
    .metric-note {{ color: {MUTED}; font-size: 12px; }}
    .pill {{ display: inline-block; background: {MIST_2}; color: {BRAND};
        border: 1px solid {LINE}; border-radius: 99px; padding: 5px 11px;
        font-size: 11px; font-weight: 700; }}
    .pill-utama {{ background: #E3EFF5; color: {BRAND}; border-color: #A7C6D8; }}
    .pill-aksen {{ background: #FFF0E8; color: {ORANGE}; border-color: #F4C9B4; }}
    .bar-row {{ margin: 12px 0 14px; }}
    .bar-label {{ display:flex; justify-content:space-between; gap:10px;
        font-size:12px; font-weight:600; margin-bottom:6px; }}
    .bar-track {{ width:100%; height:9px; border-radius:99px; background:#E6F0F5; overflow:hidden; }}
    .bar-fill {{ height:100%; border-radius:99px; background:{BRAND}; }}
    .insight-card {{ border:1px solid {LINE}; background:{MIST_2}; border-radius:12px;
        padding:16px; min-height:155px; }}
    .insight-number {{ color:{BRAND}; font-size:12px; font-weight:800; margin-bottom:8px; }}
    .insight-heading {{ color:{BRAND}; font-size:14px; font-weight:700; margin-bottom:6px; }}
    .insight-copy {{ color:{MUTED}; font-size:12px; line-height:1.55; }}
    .footer {{
        border-top:1px solid {LINE}; margin-top:28px; padding:16px 4px 4px;
        color:{MUTED}; font-size:11px; text-align:center;
    }}
    div[data-testid="stPlotlyChart"] {{ background:#FFFFFF; border:1px solid {LINE};
        border-radius:12px; padding:8px; }}
    div[data-testid="stDataFrame"] {{ border:1px solid {LINE}; border-radius:10px; overflow:hidden; }}
    div[data-testid="stButton"] button[kind="primary"],
    div[data-testid="stFormSubmitButton"] button[kind="primary"] {{
        background:{BRAND}; border-color:{BRAND}; color:#FFFFFF; border-radius:9px; font-weight:600; }}
    hr {{ border-color:{LINE}; }}
    </style>
    """,
        unsafe_allow_html=True,
    )

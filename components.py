"""Komponen UI bersama — banner, kartu metrik, badge, dan gaya grafik Plotly."""
import streamlit as st
from config import BRAND, ORANGE, LINE, TEXT


def banner(kicker: str, title: str, subtitle: str, action=None):
    if action:
        left, right = st.columns([4, 1.25])
    else:
        left = st.container()
        right = None
    with left:
        st.markdown(
            f'<div class="page-banner"><div class="eyebrow">{kicker}</div>'
            f'<h1>{title}</h1><p>{subtitle}</p></div>',
            unsafe_allow_html=True,
        )
    if action and right is not None:
        with right:
            st.download_button(
                action[0], action[1], file_name=action[2], mime=action[3],
                width="stretch",
            )


def metric_card(label: str, value: str, note: str, accent: bool = False):
    color = ORANGE if accent else BRAND
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value" style="color:{color}">{value}</div>'
        f'<div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def kelas_badge(label: str, aksen: bool = False) -> str:
    cls = "aksen" if aksen else "utama"
    return f'<span class="pill pill-{cls}">{label}</span>'


def style_fig(fig, height: int = 360, showlegend: bool = False):
    fig.update_layout(
        height=height,
        margin=dict(l=14, r=18, t=46, b=20),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Inter, sans-serif", size=11, color=TEXT),
        showlegend=showlegend,
        title=dict(font=dict(size=15, color=BRAND), x=0.02, xanchor="left"),
        xaxis=dict(showgrid=False, zeroline=False, linecolor=LINE),
        yaxis=dict(showgrid=True, gridcolor="#E8F1F6", zeroline=False, linecolor=LINE),
    )
    return fig

"""Interface Streamlit/Plotly estilo IntelBase (Obsidian & Zinc) para ETA, detecção de C2/Exfiltração e análise .pcap."""

from __future__ import annotations

import html
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly_detector import detect_anomalies
from src.feature_extractor import extract_features_dataframe
from src.traffic_generator import (
    generate_synthetic_flows,
    load_or_generate_sample_flows,
    parse_pcap_file,
)

SAMPLE_CSV_PATH = PROJECT_ROOT / "data" / "sample_flows.csv"

COLORS = {
    "bg": "#09090B",
    "sidebar": "#0C0C0E",
    "card": "#111114",
    "pill": "#18181B",
    "grid": "#1F1F23",
    "border": "#27272A",
    "border_hover": "#3F3F46",
    "text": "#FAFAFA",
    "secondary": "#A1A1AA",
    "muted": "#71717A",
    "safe": "#34D399",
    "safe_solid": "#10B981",
    "warn": "#FBBF24",
    "warn_solid": "#F59E0B",
    "crit": "#F87171",
    "crit_solid": "#EF4444",
    "accent": "#3B82F6",
    "accent_light": "#60A5FA",
}

VECTOR_COLORS = {
    "Tráfego Normal": COLORS["safe_solid"],
    "C2 Beaconing Periódico": COLORS["warn_solid"],
    "Exfiltração Silenciosa": COLORS["crit_solid"],
    "Stealth Port / Burst Scan": "#A78BFA",
    "Anomalia Volumétrica": COLORS["accent_light"],
}


def inject_intelbase_theme() -> None:
    """Aplica o Design System unificado Obsidian & Zinc estilo IntelBase."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

html, body, [data-testid="stAppViewContainer"], .stApp {
    background-color: #09090B !important;
    color: #FAFAFA !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

#MainMenu { visibility: hidden !important; display: none !important; }
footer { visibility: hidden !important; display: none !important; }
[data-testid="stDecoration"] { display: none !important; }
[data-testid="stStatusWidget"] { visibility: hidden; }

[data-testid="stHeader"] {
    background-color: rgba(9, 9, 11, 0.85) !important;
    backdrop-filter: blur(8px);
    border-bottom: 1px solid #1F1F23;
    height: 2.5rem;
}

[data-testid="stSidebar"] {
    background-color: #0C0C0E !important;
    border-right: 1px solid #27272A !important;
}

[data-testid="stSidebar"] * {
    color: #FAFAFA;
}

[data-testid="stSidebar"] .stCaption p,
[data-testid="stSidebar"] label p {
    color: #A1A1AA !important;
}

.block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 2.4rem !important;
    max-width: 1440px !important;
}

.mono {
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums;
}

/* 1. Top Target / Entity Header Bar */
.ib-entity-bar {
    background: #111114;
    border: 1px solid #27272A;
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 14px;
    transition: border-color 0.15s ease;
}
.ib-entity-bar:hover {
    border-color: #3F3F46;
}
.ib-entity-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    padding-bottom: 11px;
    border-bottom: 1px solid #1F1F23;
}
.ib-brand-kicker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.10em;
    color: #71717A;
    display: block;
    margin-bottom: 2px;
}
.ib-entity-title {
    font-size: 1.28rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #FAFAFA;
    margin: 0;
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
}
.ib-entity-meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 22px;
    padding-top: 10px;
    align-items: center;
}
.ib-meta-item {
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 0.76rem;
}
.ib-meta-label {
    color: #71717A;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-size: 0.68rem;
    font-weight: 600;
}
.ib-meta-val {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    color: #FAFAFA;
    font-size: 0.77rem;
}

/* Semantic Badges */
.ib-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 9999px;
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.71rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    white-space: nowrap;
}
.ib-badge-safe {
    background: rgba(16, 185, 129, 0.10);
    border: 1px solid rgba(16, 185, 129, 0.28);
    color: #34D399;
}
.ib-badge-warn {
    background: rgba(245, 158, 11, 0.10);
    border: 1px solid rgba(245, 158, 11, 0.28);
    color: #FBBF24;
}
.ib-badge-crit {
    background: rgba(239, 68, 68, 0.10);
    border: 1px solid rgba(239, 68, 68, 0.28);
    color: #F87171;
}
.ib-badge-info {
    background: rgba(59, 130, 246, 0.10);
    border: 1px solid rgba(59, 130, 246, 0.28);
    color: #60A5FA;
}
.ib-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: currentColor;
    display: inline-block;
}

/* KPI Strip Cards */
.ib-kpi {
    background: #111114;
    border: 1px solid #27272A;
    border-radius: 8px;
    padding: 13px 15px;
    height: 100%;
    transition: border-color 0.15s ease;
}
.ib-kpi:hover {
    border-color: #3F3F46;
}
.ib-kpi-label {
    font-size: 0.69rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #A1A1AA;
    font-weight: 600;
    margin-bottom: 6px;
}
.ib-kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.55rem;
    font-weight: 600;
    color: #FAFAFA;
    line-height: 1.15;
    margin-bottom: 4px;
}
.ib-kpi-sub {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.72rem;
    color: #71717A;
}

/* 2. Assessment & Why This Score Cards */
.ib-assess-card {
    background: #111114;
    border: 1px solid #27272A;
    border-radius: 8px;
    padding: 16px 18px;
    height: 100%;
    transition: border-color 0.15s ease;
}
.ib-assess-card:hover {
    border-color: #3F3F46;
}
.ib-assess-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 10px;
    margin-bottom: 8px;
}
.ib-assess-title {
    font-size: 0.73rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #A1A1AA;
    font-weight: 600;
}
.ib-assess-score-row {
    display: flex;
    align-items: baseline;
    gap: 8px;
    margin-bottom: 10px;
}
.ib-assess-score {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.75rem;
    font-weight: 700;
    color: #FAFAFA;
    line-height: 1.05;
}
.ib-assess-denom {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: #71717A;
}
.ib-bar-track {
    width: 100%;
    height: 3px;
    background: #1F1F23;
    border-radius: 2px;
    overflow: hidden;
    margin-bottom: 12px;
}
.ib-bar-fill {
    height: 100%;
    border-radius: 2px;
}
.ib-why-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.67rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #71717A;
    margin-bottom: 8px;
    padding-top: 8px;
    border-top: 1px solid #1F1F23;
}
.ib-factor-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
}
.ib-factor-row {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.78rem;
    color: #A1A1AA;
    line-height: 1.35;
}
.ib-delta {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.71rem;
    font-weight: 600;
    padding: 1px 6px;
    border-radius: 4px;
    min-width: 44px;
    text-align: center;
    flex-shrink: 0;
}
.ib-delta-pos {
    background: rgba(16, 185, 129, 0.10);
    border: 1px solid rgba(16, 185, 129, 0.28);
    color: #34D399;
}
.ib-delta-neg {
    background: rgba(239, 68, 68, 0.10);
    border: 1px solid rgba(239, 68, 68, 0.28);
    color: #F87171;
}
.ib-delta-warn {
    background: rgba(245, 158, 11, 0.10);
    border: 1px solid rgba(245, 158, 11, 0.28);
    color: #FBBF24;
}
.ib-delta-info {
    background: rgba(59, 130, 246, 0.10);
    border: 1px solid rgba(59, 130, 246, 0.28);
    color: #60A5FA;
}

/* 3. Timeline / Audit Log & Panels */
.ib-panel {
    background: #111114;
    border: 1px solid #27272A;
    border-radius: 8px;
    padding: 15px 18px;
    margin-bottom: 14px;
    transition: border-color 0.15s ease;
}
.ib-panel:hover {
    border-color: #3F3F46;
}
.ib-section-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #A1A1AA;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.ib-log-list {
    display: flex;
    flex-direction: column;
}
.ib-log-row {
    display: grid;
    grid-template-columns: 128px 132px 1fr;
    gap: 12px;
    align-items: baseline;
    padding: 9px 4px;
    border-bottom: 1px solid #1F1F23;
    font-size: 0.81rem;
}
.ib-log-row:last-child {
    border-bottom: none;
    padding-bottom: 2px;
}
.ib-log-ts {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.73rem;
    color: #71717A;
    white-space: nowrap;
}
.ib-log-title {
    color: #FAFAFA;
    font-weight: 500;
    margin-right: 6px;
}
.ib-log-detail {
    color: #A1A1AA;
    font-size: 0.79rem;
}

/* 4. Entity / Protocol / Vector Pills */
.ib-pill-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    align-items: center;
}
.ib-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 9999px;
    background: #18181B;
    border: 1px solid #27272A;
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.73rem;
    color: #FAFAFA;
    transition: border-color 0.15s ease;
}
.ib-pill:hover {
    border-color: #3F3F46;
}
.ib-pill-count {
    color: #71717A;
    font-size: 0.69rem;
}

div[data-testid="stPlotlyChart"] {
    background: #111114;
    border: 1px solid #27272A;
    border-radius: 8px;
    padding: 8px 10px 4px 10px;
    transition: border-color 0.15s ease;
}
div[data-testid="stPlotlyChart"]:hover {
    border-color: #3F3F46;
}

.stButton > button[kind="primary"] {
    background-color: #3B82F6 !important;
    color: #FAFAFA !important;
    font-weight: 600 !important;
    border: 1px solid #3B82F6 !important;
    border-radius: 6px !important;
    font-size: 0.82rem !important;
    transition: all 0.15s ease !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #2563EB !important;
    border-color: #60A5FA !important;
}
.stButton > button[kind="secondary"], .stDownloadButton > button {
    background-color: #111114 !important;
    color: #FAFAFA !important;
    border: 1px solid #27272A !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
    font-size: 0.81rem !important;
    transition: border-color 0.15s ease !important;
}
.stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {
    border-color: #3F3F46 !important;
    background-color: #18181B !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    border-bottom: 1px solid #27272A;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    padding: 8px 14px;
    color: #71717A;
    font-weight: 500;
    font-size: 0.84rem;
}
.stTabs [aria-selected="true"] {
    color: #FAFAFA !important;
    border-bottom: 2px solid #3B82F6 !important;
}

.katex, .katex * {
    color: #FAFAFA !important;
}

@media (max-width: 768px) {
    .ib-log-row {
        grid-template-columns: 1fr;
        gap: 4px;
    }
}
</style>
""",
        unsafe_allow_html=True,
    )


def _badge_html(label: str, tone: str = "info", dot: bool = True) -> str:
    cls = f"ib-badge ib-badge-{tone}"
    dot_el = '<span class="ib-dot"></span>' if dot else ""
    return f'<span class="{cls}">{dot_el}{html.escape(label)}</span>'


def render_kpi_card(label: str, value: str, subtitle: str) -> None:
    """Renderiza card KPI minimalista Obsidian."""
    st.markdown(
        f'<div class="ib-kpi">'
        f'<div class="ib-kpi-label">{html.escape(label)}</div>'
        f'<div class="ib-kpi-value">{html.escape(value)}</div>'
        f'<div class="ib-kpi-sub">{html.escape(subtitle)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_assessment_card(
    title: str,
    score: int,
    badge_text: str,
    tone: str,
    factors: List[Tuple[str, str, str]],
) -> None:
    """Renderiza card estilo IntelBase 'Assessment & Why This Score'."""
    bar_color = (
        COLORS["safe_solid"]
        if tone == "safe"
        else COLORS["warn_solid"]
        if tone == "warn"
        else COLORS["crit_solid"]
        if tone == "crit"
        else COLORS["accent"]
    )
    clamped = max(0, min(100, int(score)))
    rows_html = "".join(
        f'<div class="ib-factor-row">'
        f'<span class="ib-delta ib-delta-{d_tone}">{html.escape(delta)}</span>'
        f"<span>{desc_html}</span>"
        f"</div>"
        for delta, d_tone, desc_html in factors
    )
    st.markdown(
        f'<div class="ib-assess-card">'
        f'<div class="ib-assess-head">'
        f'<span class="ib-assess-title">{html.escape(title)}</span>'
        f"{_badge_html(badge_text, tone=tone)}"
        f"</div>"
        f'<div class="ib-assess-score-row">'
        f'<span class="ib-assess-score">{clamped}</span>'
        f'<span class="ib-assess-denom">/ 100</span>'
        f"</div>"
        f'<div class="ib-bar-track"><div class="ib-bar-fill" style="width:{clamped}%;background:{bar_color};"></div></div>'
        f'<div class="ib-why-header">Why this score · Breakdown</div>'
        f'<div class="ib-factor-list">{rows_html}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_audit_timeline(title: str, subtitle: str, events: List[Tuple[str, str, str, str, str]]) -> None:
    """Renderiza linhas estruturadas de log de inteligência."""
    rows = "".join(
        f'<div class="ib-log-row">'
        f'<span class="ib-log-ts">{html.escape(ts)}</span>'
        f'<span>{_badge_html(cat, tone=tone, dot=False)}</span>'
        f'<div><span class="ib-log-title">{html.escape(ev_title)}</span>'
        f'<span class="ib-log-detail">{detail_html}</span></div>'
        f"</div>"
        for ts, cat, tone, ev_title, detail_html in events
    )
    st.markdown(
        f'<div class="ib-panel">'
        f'<div class="ib-section-title"><span>{html.escape(title)}</span>'
        f'<span style="color:#71717A;font-size:0.68rem;">{html.escape(subtitle)}</span></div>'
        f'<div class="ib-log-list">{rows}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def apply_plotly_obsidian_theme(fig: go.Figure, height: int = 350) -> go.Figure:
    """Estilo Plotly 100% transparente, grade #1F1F23 e tooltips #18181B."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=COLORS["secondary"], size=11.5),
        margin=dict(l=18, r=20, t=44, b=24),
        title_font=dict(family="Inter, sans-serif", size=13, color=COLORS["text"]),
        hoverlabel=dict(
            bgcolor="#18181B",
            bordercolor="#27272A",
            font=dict(family="JetBrains Mono, monospace", size=11.5, color="#FAFAFA"),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color=COLORS["secondary"]),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor="#27272A",
        tickfont=dict(family="JetBrains Mono, monospace", color=COLORS["secondary"], size=10.5),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=COLORS["grid"],
        zeroline=False,
        linecolor="#27272A",
        tickfont=dict(family="JetBrains Mono, monospace", color=COLORS["secondary"], size=10.5),
    )
    return fig


def build_behavioral_scatter(df: pd.DataFrame) -> go.Figure:
    """Scatter Plot 2D: Assimetria Upload/Download vs. CV IAT colorido pelo Score de Anomalia."""
    plot_df = df.copy()
    plot_df["ratio_clipped"] = np.maximum(plot_df["upload_download_ratio"], 0.02)

    fig = px.scatter(
        plot_df,
        x="iat_cv",
        y="ratio_clipped",
        color="anomaly_score",
        color_continuous_scale=[[0.0, COLORS["safe_solid"]], [0.55, COLORS["warn_solid"]], [1.0, COLORS["crit_solid"]]],
        range_color=[0, 100],
        symbol="threat_vector",
        hover_name="flow_id",
        hover_data={
            "src_ip": True,
            "dst_ip": True,
            "dst_port": True,
            "threat_vector": True,
            "anomaly_score": ":.1f",
            "upload_download_ratio": ":.2f",
            "iat_cv": ":.3f",
            "burstiness_index": ":.2f",
            "ratio_clipped": False,
        },
        title="Mapa Comportamental ETA: Assimetria Upload/Download × Coeficiente de Variação IAT",
        labels={
            "iat_cv": "CV IAT (σ / μ) — Valores Baixos Indicam Periodicidade C2",
            "ratio_clipped": "Razão Upload / Download (Log)",
            "anomaly_score": "Score",
            "threat_vector": "Vetor",
        },
    )
    fig.update_traces(marker=dict(size=9, line=dict(width=0.8, color=COLORS["bg"])))
    fig.update_yaxes(type="log")
    fig.add_vline(
        x=0.22,
        line_dash="dot",
        line_color=COLORS["warn_solid"],
        opacity=0.45,
        annotation_text="C2 Beacon Zone",
        annotation_font=dict(family="JetBrains Mono, monospace", size=10, color=COLORS["warn"]),
    )
    fig.add_hline(
        y=3.0,
        line_dash="dot",
        line_color=COLORS["crit_solid"],
        opacity=0.45,
        annotation_text="Exfiltration Zone",
        annotation_font=dict(family="JetBrains Mono, monospace", size=10, color=COLORS["crit"]),
    )
    fig = apply_plotly_obsidian_theme(fig, height=400)
    fig.update_layout(
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0.0),
        margin=dict(l=18, r=20, t=44, b=70),
    )
    return fig


def build_score_distribution_chart(df: pd.DataFrame) -> go.Figure:
    """Histograma da distribuição de Scores de Anomalia separado por Normal vs. Anomalia."""
    plot_df = df.copy()
    plot_df["Classificação"] = np.where(plot_df["is_anomaly"], "Anomalia Detectada", "Tráfego Normal")

    fig = px.histogram(
        plot_df,
        x="anomaly_score",
        color="Classificação",
        nbins=24,
        barmode="overlay",
        opacity=0.82,
        color_discrete_map={
            "Tráfego Normal": COLORS["safe_solid"],
            "Anomalia Detectada": COLORS["crit_solid"],
        },
        title="Distribuição dos Scores de Anomalia (0–100)",
        labels={"anomaly_score": "Score de Anomalia (0–100)", "count": "Fluxos"},
    )
    return apply_plotly_obsidian_theme(fig, height=340)


def build_roc_or_vectors_chart(df: pd.DataFrame, metrics: Dict[str, Any]) -> go.Figure:
    """Curva ROC quando há rótulos de simulação, ou breakdown de vetores para .pcap real."""
    if metrics.get("has_ground_truth"):
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Baseline (AUC = 0.500)",
                line=dict(color="#3F3F46", dash="dot", width=1.3),
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=metrics["roc_fpr"],
                y=metrics["roc_tpr"],
                mode="lines",
                name=f"Detector ETA (AUC = {metrics['roc_auc']:.3f})",
                line=dict(color=COLORS["accent_light"], width=2.4),
                fill="tozeroy",
                fillcolor="rgba(59, 130, 246, 0.10)",
                hovertemplate="FPR: %{x:.1%}<br>TPR (Recall): %{y:.1%}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[metrics["fpr"]],
                y=[metrics["recall"]],
                mode="markers",
                name="Operação Atual",
                marker=dict(size=11, color=COLORS["warn"], line=dict(width=2, color=COLORS["bg"])),
                hovertemplate="FPR: %{x:.1%}<br>Recall: %{y:.1%}<extra></extra>",
            )
        )
        fig.update_layout(title=f"Curva ROC Não-Supervisionada · AUC = {metrics['roc_auc']:.3f}")
        fig = apply_plotly_obsidian_theme(fig, height=340)
        fig.update_xaxes(title_text="False Positive Rate (FPR)", range=[-0.03, 1.03])
        fig.update_yaxes(title_text="True Positive Rate (Recall)", range=[-0.03, 1.05])
        return fig

    counts = df["threat_vector"].value_counts().reset_index()
    counts.columns = ["Vetor", "Fluxos"]
    fig = px.bar(
        counts,
        x="Vetor",
        y="Fluxos",
        color="Vetor",
        color_discrete_map=VECTOR_COLORS,
        title="Distribuição de Vetores Comportamentais (.pcap)",
        text="Fluxos",
    )
    fig.update_traces(textposition="outside", textfont=dict(family="JetBrains Mono, monospace", size=11))
    fig.update_layout(showlegend=False)
    return apply_plotly_obsidian_theme(fig, height=340)


def build_packet_series_charts(row: pd.Series) -> tuple[go.Figure, go.Figure]:
    """Constrói gráficos de série temporal do tamanho de pacotes e IAT de um fluxo individual."""
    pkt_sizes = json.loads(str(row["pkt_sizes_json"]))
    iat_series = json.loads(str(row["iat_series_json"]))

    fig_size = go.Figure(
        go.Bar(
            x=list(range(1, len(pkt_sizes) + 1)),
            y=pkt_sizes,
            marker_color=COLORS["accent"],
            marker_line_width=0,
            hovertemplate="Pacote #%{x}<br>Payload Wire: <b>%{y} B</b><extra></extra>",
        )
    )
    fig_size.update_layout(title=f"Série Temporal · Quadros IP ({row['flow_id']})")
    fig_size = apply_plotly_obsidian_theme(fig_size, height=285)
    fig_size.update_xaxes(title_text="Índice do Pacote")
    fig_size.update_yaxes(title_text="Tamanho (Bytes)")

    fig_iat = go.Figure(
        go.Scatter(
            x=list(range(1, len(iat_series) + 1)),
            y=iat_series,
            mode="lines+markers",
            line=dict(color=COLORS["warn"], width=2),
            marker=dict(size=5, color=COLORS["warn"]),
            hovertemplate="Transição #%{x}<br>IAT: <b>%{y:.1f} ms</b><extra></extra>",
        )
    )
    fig_iat.update_layout(title=f"Série Temporal · Inter-Arrival Time ({row['flow_id']})")
    fig_iat = apply_plotly_obsidian_theme(fig_iat, height=285)
    fig_iat.update_xaxes(title_text="Intervalo entre Pacotes")
    fig_iat.update_yaxes(title_text="IAT (ms)")

    return fig_size, fig_iat


def main() -> None:
    """Ponto de entrada da aplicação Streamlit Dark Traffic Hunter."""
    st.set_page_config(
        page_title="Dark Traffic Hunter | Encrypted Traffic Counterintelligence",
        page_icon="🕵️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_intelbase_theme()

    if "analysis_result" not in st.session_state:
        st.session_state["analysis_result"] = None
    if "source_label" not in st.session_state:
        st.session_state["source_label"] = "sample_flows.csv"
    if "last_run_utc" not in st.session_state:
        st.session_state["last_run_utc"] = None

    with st.sidebar:
        st.markdown(
            '<div style="padding-bottom:6px;">'
            '<span class="ib-brand-kicker">INTELBASE // MODULE 03</span>'
            '<div style="font-size:1.15rem;font-weight:700;color:#FAFAFA;letter-spacing:-0.02em;">Dark Traffic Hunter</div>'
            '<div class="mono" style="font-size:0.72rem;color:#71717A;">Encrypted Traffic Analysis (ETA)</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.divider()

        st.markdown("##### Motor Não-Supervisionado")
        model_choice = st.selectbox(
            "Algoritmo de Isolamento",
            options=["Isolation Forest", "Local Outlier Factor"],
            index=0,
        )
        n_flows = st.slider("Volume de Fluxos Sintéticos", min_value=100, max_value=500, value=240, step=20)
        contamination_pct = st.slider(
            "Contaminação Prior (%)",
            min_value=5,
            max_value=40,
            value=25,
            step=1,
            help="Fração estimada de fluxos hostis calibrada na fronteira de decisão.",
        )

        st.divider()
        st.markdown("##### Ingestão Forense (`.pcap`)")
        uploaded_pcap = st.file_uploader(
            "Captura de rede (Scapy L3/L4)",
            type=["pcap", "pcapng"],
            help="Extrai apenas metadados temporais e volumétricos sem decifrar TLS/VPN.",
        )

        run_capture = st.button("Executar Inspeção Comportamental", type="primary", width="stretch")

    if run_capture:
        with st.spinner("Extraindo entropia comportamental e isolando fluxos anômalos..."):
            if uploaded_pcap is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pcap") as tmp:
                    tmp.write(uploaded_pcap.read())
                    tmp_path = tmp.name
                try:
                    raw_flows = parse_pcap_file(tmp_path)
                    source_tag = f"pcap://{uploaded_pcap.name}"
                finally:
                    Path(tmp_path).unlink(missing_ok=True)
            else:
                raw_flows = generate_synthetic_flows(n_flows=n_flows, seed=42)
                source_tag = f"sim://encrypted-corpus-{n_flows}"

            if not raw_flows:
                st.sidebar.error("Nenhum fluxo IP/TCP/UDP válido com ≥ 3 pacotes encontrado.")
            else:
                feat_df = extract_features_dataframe(raw_flows)
                res = detect_anomalies(
                    feat_df,
                    model_name=model_choice,  # type: ignore[arg-type]
                    contamination=contamination_pct / 100.0,
                )
                st.session_state["analysis_result"] = res
                st.session_state["source_label"] = source_tag
                st.session_state["last_run_utc"] = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")

    if st.session_state["analysis_result"] is None:
        initial_flows = load_or_generate_sample_flows(SAMPLE_CSV_PATH, n_flows=240, seed=42)
        feat_df = extract_features_dataframe(initial_flows)
        st.session_state["analysis_result"] = detect_anomalies(
            feat_df,
            model_name="Isolation Forest",
            contamination=0.25,
        )
        st.session_state["source_label"] = "corpus://sample_flows.csv"
        st.session_state["last_run_utc"] = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")

    res = st.session_state["analysis_result"]
    df: pd.DataFrame = res["df"]
    metrics: Dict[str, Any] = res["metrics"]

    n_total = max(1, int(res["total_flows"]))
    n_anom = int(res["anomalies_detected"])
    anom_pct = (n_anom / n_total) * 100.0
    n_c2 = int((df["threat_vector"] == "C2 Beaconing Periódico").sum())
    n_exf = int((df["threat_vector"] == "Exfiltração Silenciosa").sum())
    n_scan = int((df["threat_vector"] == "Stealth Port / Burst Scan").sum())

    if n_exf > 0 or n_c2 > 0:
        hdr_tone, hdr_status = "crit", f"{n_anom} HOSTILE FLOWS ISOLATED"
    elif n_anom > 0:
        hdr_tone, hdr_status = "warn", "VOLUMETRIC OUTLIERS"
    else:
        hdr_tone, hdr_status = "safe", "CLEAN ENCRYPTED BASELINE"

    # ------------------------------------------------------------------
    # 1. TOP TARGET / ENTITY HEADER BAR
    # ------------------------------------------------------------------
    src_lbl = st.session_state["source_label"]
    ts_lbl = st.session_state["last_run_utc"] or ""
    st.markdown(
        f'<div class="ib-entity-bar">'
        f'<div class="ib-entity-top">'
        f"<div>"
        f'<span class="ib-brand-kicker">DARK TRAFFIC HUNTER v1.0 // ENCRYPTED TRAFFIC COUNTERINTELLIGENCE</span>'
        f'<h1 class="ib-entity-title"><span class="mono">{html.escape(src_lbl)}</span>'
        f'{_badge_html(hdr_status, tone=hdr_tone)}</h1>'
        f"</div>"
        f'<div>{_badge_html(str(res["model_name"]).upper(), tone="info", dot=False)}</div>'
        f"</div>"
        f'<div class="ib-entity-meta-row">'
        f'<div class="ib-meta-item"><span class="ib-meta-label">Target</span><span class="ib-meta-val">{html.escape(src_lbl)}</span></div>'
        f'<div class="ib-meta-item"><span class="ib-meta-label">Engine</span><span class="ib-meta-val">{html.escape(str(res["model_name"]))} (RobustScaler + log1p)</span></div>'
        f'<div class="ib-meta-item"><span class="ib-meta-label">Sample Size</span><span class="ib-meta-val">{n_total} encrypted flows</span></div>'
        f'<div class="ib-meta-item"><span class="ib-meta-label">Contamination</span><span class="ib-meta-val">{int(res["contamination"]*100)}% prior</span></div>'
        f'<div class="ib-meta-item"><span class="ib-meta-label">Timestamp</span><span class="ib-meta-val">{html.escape(ts_lbl)}</span></div>'
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # 4. PÍLULAS DE PROTOCOLOS, PORTAS & VETORES DETECTADOS
    # ------------------------------------------------------------------
    pills: List[str] = []
    for vec, cnt in df["threat_vector"].value_counts().items():
        v_col = (
            COLORS["safe"]
            if vec == "Tráfego Normal"
            else COLORS["crit"]
            if vec == "Exfiltração Silenciosa"
            else COLORS["warn"]
        )
        pills.append(
            f'<span class="ib-pill"><span style="color:{v_col};">●</span>{html.escape(str(vec))}'
            f'<span class="ib-pill-count">×{int(cnt)}</span></span>'
        )
    for proto, cnt in df["protocol"].value_counts().items():
        pills.append(
            f'<span class="ib-pill">PROTO:{html.escape(str(proto))}'
            f'<span class="ib-pill-count">×{int(cnt)}</span></span>'
        )
    for port, cnt in df["dst_port"].value_counts().head(3).items():
        pills.append(
            f'<span class="ib-pill">PORT:{int(port)}'
            f'<span class="ib-pill-count">×{int(cnt)}</span></span>'
        )
    st.markdown(
        f'<div style="margin-bottom:14px;"><div class="ib-pill-wrap">{"".join(pills)}</div></div>',
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # 2. CARDS DE "ASSESSMENT & WHY THIS SCORE"
    # ------------------------------------------------------------------
    anom_df = df[df["is_anomaly"]]
    top_flow = df.sort_values("anomaly_score", ascending=False).iloc[0]

    # Card 1: Índice de Exposição C2 & Exfiltração
    c2_pts = min(40, int(round((n_c2 / n_total) * 260)))
    exf_pts = min(42, int(round((n_exf / n_total) * 320)))
    scn_pts = min(18, int(round((n_scan / n_total) * 180)))
    eta_threat_score = max(0, min(100, c2_pts + exf_pts + scn_pts))
    t_tone = "crit" if eta_threat_score >= 60 else "warn" if eta_threat_score >= 25 else "safe"
    t_badge = "ALTA ATIVIDADE HOSTIL" if t_tone == "crit" else "ANOMALIA MODERADA" if t_tone == "warn" else "TRÁFEGO ORGÂNICO"
    min_iat_ent = float(anom_df["iat_shannon_entropy"].min()) if not anom_df.empty else float(df["iat_shannon_entropy"].min())
    max_up_ratio = float(df["upload_download_ratio"].max())
    t_factors = [
        (
            f"+{c2_pts}",
            "warn" if c2_pts > 0 else "pos",
            f'<span class="mono">{n_c2}</span> beacons C2 periódicos (<span class="mono">H_IAT ≥ {min_iat_ent:.2f}b</span>, baixa variância)',
        ),
        (
            f"+{exf_pts}",
            "neg" if exf_pts > 0 else "pos",
            f'<span class="mono">{n_exf}</span> canais de exfiltração (<span class="mono">Up/Down máx {max_up_ratio:.1f}×</span>)',
        ),
        (
            f"+{scn_pts}",
            "warn" if scn_pts > 0 else "info",
            f'<span class="mono">{n_scan}</span> fluxos de varredura furtiva (<span class="mono">SYN/FIN</span> sem payload)',
        ),
        (
            f"{n_total - n_anom} ok",
            "pos",
            f'Sessões TLS/HTTPS classificadas como navegação orgânica',
        ),
    ]

    # Card 2: Confiança Estatística do Detector
    if metrics.get("has_ground_truth"):
        auc_v = float(metrics["roc_auc"])
        f1_v = float(metrics["f1_score"])
        fpr_v = float(metrics["fpr"])
        auc_pts = int(round(auc_v * 55))
        f1_pts = int(round(f1_v * 45))
        fpr_pen = int(round(fpr_v * 35))
        conf_score = max(0, min(100, auc_pts + f1_pts - fpr_pen))
        c_factors = [
            (
                f"+{auc_pts}",
                "pos",
                f'Separação não-supervisionada <span class="mono">ROC-AUC = {auc_v:.3f}</span>',
            ),
            (
                f"+{f1_pts}",
                "pos",
                f'Harmônica <span class="mono">F1 = {f1_v:.3f}</span> (Recall <span class="mono">{metrics["recall"]*100:.1f}%</span>)',
            ),
            (
                f"-{fpr_pen}",
                "pos" if fpr_v <= 0.06 else "warn",
                f'Taxa de falsos alarmes <span class="mono">FPR = {fpr_v*100:.1f}%</span> (<span class="mono">{metrics["fp"]}</span> fluxos)',
            ),
            (
                "Robust",
                "info",
                f'Normalização <span class="mono">IQR RobustScaler + log1p</span> ativa',
            ),
        ]
    else:
        sep_gap = float(anom_df["anomaly_score"].mean() - df[~df["is_anomaly"]]["anomaly_score"].mean()) if not anom_df.empty else 0.0
        conf_score = max(0, min(100, int(round(min(100.0, 35.0 + sep_gap)))))
        c_factors = [
            (
                f"+{int(round(sep_gap))}",
                "pos",
                f'Margem de score Anomalia vs. Baseline (<span class="mono">Δ = {sep_gap:.1f} pts</span>)',
            ),
            (
                f"{n_anom}/{n_total}",
                "info",
                f'Outliers isolados em modo PCAP real sem rótulos',
            ),
            (
                "9 feats",
                "info",
                f'Vetor comportamental L3/L4 (IAT, entropia, burstiness, flags)',
            ),
        ]
    c_tone = "safe" if conf_score >= 80 else "warn" if conf_score >= 55 else "crit"
    c_badge = "ALTA PRECISÃO" if c_tone == "safe" else "MODERADA" if c_tone == "warn" else "BAIXA SEPARAÇÃO"

    # Card 3: Alvo Forense Prioritário (Top Anomaly Flow)
    top_score = int(round(float(top_flow["anomaly_score"])))
    tf_tone = "crit" if top_score >= 75 else "warn" if top_score >= 45 else "safe"
    tf_factors = [
        (
            f"CV {top_flow['iat_cv']:.3f}",
            "neg" if top_flow["iat_cv"] < 0.20 else "info",
            f'Cadência IAT média <span class="mono">{top_flow["iat_mean_ms"]:.1f} ms</span> (<span class="mono">B = {top_flow["burstiness_index"]:+.2f}</span>)',
        ),
        (
            f"{top_flow['upload_download_ratio']:.1f}×",
            "neg" if top_flow["upload_download_ratio"] > 3.0 else "info",
            f'Razão volumétrica Upload/Download em <span class="mono">{html.escape(str(top_flow["protocol"]))}/{int(top_flow["dst_port"])}</span>',
        ),
        (
            f"H {top_flow['iat_shannon_entropy']:.2f}b",
            "warn" if top_flow["iat_shannon_entropy"] < 1.2 else "info",
            f'Entropia IAT vs. Entropia de pacotes (<span class="mono">{top_flow["pkt_size_entropy"]:.2f}b</span>)',
        ),
        (
            f"{top_flow['flow_id']}",
            "neg" if top_flow["is_anomaly"] else "pos",
            f'<span class="mono">{html.escape(str(top_flow["src_ip"]))} → {html.escape(str(top_flow["dst_ip"]))}</span>',
        ),
    ]

    ac1, ac2, ac3 = st.columns(3)
    with ac1:
        render_assessment_card("Exposição Comportamental ETA", eta_threat_score, t_badge, t_tone, t_factors)
    with ac2:
        render_assessment_card("Confiança Estatística do Motor", conf_score, c_badge, c_tone, c_factors)
    with ac3:
        render_assessment_card(
            f"Fluxo Crítico // {top_flow['flow_id']}",
            top_score,
            str(top_flow["threat_vector"]).upper()[:22],
            tf_tone,
            tf_factors,
        )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    tab_radar, tab_forensics, tab_method = st.tabs(
        [
            "Threat Hunting & Espaço Comportamental",
            "Inspeção Forense de Fluxos",
            "Audit Log & Formulação ETA",
        ]
    )

    # ==================================================================
    # ABA 1 — RADAR DE ANOMALIAS & THREAT HUNTING
    # ==================================================================
    with tab_radar:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                "Fluxos Cifrados",
                f"{res['total_flows']}",
                f"Prior contaminação: {int(res['contamination'] * 100)}%",
            )
        with k2:
            render_kpi_card(
                "Anomalias Isoladas",
                f"{n_anom} ({anom_pct:.1f}%)",
                f"Score médio global: {res['mean_anomaly_score']:.1f}",
            )
        with k3:
            if metrics.get("has_ground_truth"):
                render_kpi_card(
                    "ROC-AUC / F1",
                    f"{metrics['roc_auc']:.3f} / {metrics['f1_score']:.3f}",
                    f"Recall: {metrics['recall']*100:.1f}%",
                )
            else:
                render_kpi_card(
                    "Beacons C2 / Exfil",
                    f"{n_c2} / {n_exf}",
                    "Modo PCAP não-supervisionado",
                )
        with k4:
            if metrics.get("has_ground_truth"):
                render_kpi_card(
                    "Falsos Positivos (FPR)",
                    f"{metrics['fpr']*100:.1f}%",
                    f"FP: {metrics['fp']} · Precisão: {metrics['precision']:.2f}",
                )
            else:
                render_kpi_card(
                    "Pico de Anomalia",
                    f"{top_flow['anomaly_score']:.1f}/100",
                    f"Alvo: {top_flow['flow_id']}",
                )

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        st.plotly_chart(build_behavioral_scatter(df), width="stretch")

        c_dist, c_roc = st.columns(2)
        with c_dist:
            st.plotly_chart(build_score_distribution_chart(df), width="stretch")
        with c_roc:
            st.plotly_chart(build_roc_or_vectors_chart(df, metrics), width="stretch")

        # 3. TIMELINE / AUDIT LOG DE EVENTOS ETA
        eta_events: List[Tuple[str, str, str, str, str]] = []
        c2_rows = df[df["threat_vector"] == "C2 Beaconing Periódico"].sort_values("anomaly_score", ascending=False)
        if not c2_rows.empty:
            r0 = c2_rows.iloc[0]
            eta_events.append(
                (
                    f"FLOW · {r0['flow_id']}",
                    "C2 BEACONING",
                    "warn",
                    f"Assinatura periódica detectada ({r0['src_ip']} → {r0['dst_ip']}:{int(r0['dst_port'])}):",
                    f'<span class="mono">CV_IAT = {r0["iat_cv"]:.3f}</span> · '
                    f'<span class="mono">Burstiness = {r0["burstiness_index"]:+.2f}</span> · '
                    f'Score <span class="mono">{r0["anomaly_score"]:.1f}/100</span>.',
                )
            )
        ex_rows = df[df["threat_vector"] == "Exfiltração Silenciosa"].sort_values("anomaly_score", ascending=False)
        if not ex_rows.empty:
            e0 = ex_rows.iloc[0]
            eta_events.append(
                (
                    f"FLOW · {e0['flow_id']}",
                    "EXFILTRATION",
                    "crit",
                    f"Assimetria severa de upload em canal cifrado ({e0['src_ip']} → {e0['dst_ip']}):",
                    f'razão <span class="mono">Up/Down = {e0["upload_download_ratio"]:.2f}×</span> · '
                    f'Entropia Pkt <span class="mono">{e0["pkt_size_entropy"]:.2f}b</span> · '
                    f'Score <span class="mono">{e0["anomaly_score"]:.1f}/100</span>.',
                )
            )
        sc_rows = df[df["threat_vector"] == "Stealth Port / Burst Scan"].sort_values("anomaly_score", ascending=False)
        if not sc_rows.empty:
            s0 = sc_rows.iloc[0]
            eta_events.append(
                (
                    f"FLOW · {s0['flow_id']}",
                    "STEALTH SCAN",
                    "info",
                    f"Reconhecimento furtivo L4 identificado ({s0['src_ip']} → {s0['dst_ip']}):",
                    f'quadros curtos (<span class="mono">μ = {s0["pkt_size_mean"]:.0f} B</span>) com '
                    f'<span class="mono">SYN/FIN = {s0["syn_fin_ratio"]:.2f}</span>.',
                )
            )
        eta_events.append(
            (
                "ENGINE · ETA",
                "ZERO DECRYPT",
                "safe",
                "Inspeção concluída sem quebra de sigilo TLS/VPN:",
                f'<span class="mono">{n_total}</span> sessões processadas exclusivamente via metadados de camada 3/4.',
            )
        )
        render_audit_timeline("Encrypted Traffic Intelligence Feed", f"{len(eta_events)} EVENTOS", eta_events)

    # ==================================================================
    # ABA 2 — INSPEÇÃO FORENSE DE FLUXOS
    # ==================================================================
    with tab_forensics:
        f1, f2, f3 = st.columns([1.4, 1.0, 1.4])
        all_vectors = sorted(df["threat_vector"].unique().tolist())
        with f1:
            selected_vectors = st.multiselect("Vetor Comportamental", options=all_vectors, default=all_vectors)
        with f2:
            only_anomalies = st.toggle("Somente anomalias", value=True)
        with f3:
            search_ip = st.text_input("Buscar IP ou Flow ID", placeholder="Ex.: 185.220, FLW-0012...")

        view_df = df[df["threat_vector"].isin(selected_vectors)].copy()
        if only_anomalies:
            view_df = view_df[view_df["is_anomaly"]]
        if search_ip.strip():
            q = search_ip.strip()
            view_df = view_df[
                view_df["flow_id"].str.contains(q, case=False, na=False)
                | view_df["src_ip"].str.contains(q, case=False, na=False)
                | view_df["dst_ip"].str.contains(q, case=False, na=False)
            ]

        view_df = view_df.sort_values(by="anomaly_score", ascending=False)

        display_cols = [
            "flow_id",
            "src_ip",
            "dst_ip",
            "dst_port",
            "protocol",
            "anomaly_score",
            "threat_vector",
            "upload_download_ratio",
            "iat_cv",
            "iat_shannon_entropy",
            "pkt_size_entropy",
            "burstiness_index",
        ]

        st.dataframe(
            view_df[display_cols],
            width="stretch",
            hide_index=True,
            column_config={
                "flow_id": st.column_config.TextColumn("Flow ID", width="small"),
                "src_ip": st.column_config.TextColumn("IP Origem", width="medium"),
                "dst_ip": st.column_config.TextColumn("IP Destino", width="medium"),
                "dst_port": st.column_config.NumberColumn("Porta", format="%d"),
                "protocol": st.column_config.TextColumn("Proto", width="small"),
                "anomaly_score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
                "threat_vector": st.column_config.TextColumn("Diagnóstico ETA", width="medium"),
                "upload_download_ratio": st.column_config.NumberColumn("Up/Down", format="%.2f×"),
                "iat_cv": st.column_config.NumberColumn("CV IAT", format="%.3f"),
                "iat_shannon_entropy": st.column_config.NumberColumn("H(IAT)", format="%.2f"),
                "pkt_size_entropy": st.column_config.NumberColumn("H(Pkt)", format="%.2f"),
                "burstiness_index": st.column_config.NumberColumn("Burstiness", format="%+.2f"),
            },
        )

        csv_bytes = view_df[display_cols].to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="Exportar Fluxos Filtrados (CSV)",
            data=csv_bytes,
            file_name="dark_traffic_hunter_forensics.csv",
            mime="text/csv",
        )

        if not view_df.empty:
            st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
            selected_flow_id = st.selectbox(
                "Dossiê Temporal de Fluxo Individual",
                options=view_df["flow_id"].tolist(),
            )
            row = view_df[view_df["flow_id"] == selected_flow_id].iloc[0]
            r_tone = (
                "safe"
                if row["threat_vector"] == "Tráfego Normal"
                else "crit"
                if row["threat_vector"] == "Exfiltração Silenciosa"
                else "warn"
            )
            render_audit_timeline(
                f"Flow Telemetry Dossier // {row['flow_id']}",
                f"{row['src_ip']} -> {row['dst_ip']}:{int(row['dst_port'])} ({row['protocol']})",
                [
                    (
                        "VERDICT · ETA",
                        str(row["threat_vector"]).upper()[:20],
                        r_tone,
                        f"Anomaly Score {row['anomaly_score']:.1f}/100:",
                        f'Upload/Download <span class="mono">{row["upload_download_ratio"]:.2f}×</span> · '
                        f'IAT médio <span class="mono">{row["iat_mean_ms"]:.1f} ms</span>.',
                    ),
                    (
                        "CADENCE · IAT",
                        f"CV {row['iat_cv']:.3f}",
                        "warn" if row["iat_cv"] < 0.20 else "info",
                        "Assinatura de Periodicidade & Rajada:",
                        f'Burstiness <span class="mono">{row["burstiness_index"]:+.2f}</span> · '
                        f'Entropia IAT <span class="mono">{row["iat_shannon_entropy"]:.2f} bits</span> · '
                        f'Entropia Quadros <span class="mono">{row["pkt_size_entropy"]:.2f} bits</span>.',
                    ),
                ],
            )

            fig_size, fig_iat = build_packet_series_charts(row)
            ts1, ts2 = st.columns(2)
            with ts1:
                st.plotly_chart(fig_size, width="stretch")
            with ts2:
                st.plotly_chart(fig_iat, width="stretch")

    # ==================================================================
    # ABA 3 — METODOLOGIA ESTATÍSTICA
    # ==================================================================
    with tab_method:
        render_audit_timeline(
            "Fundamentos Matemáticos de Encrypted Traffic Analysis (ETA)",
            "PASSIVE SIDE-CHANNEL TELEMETRY",
            [
                (
                    "FEATURE 01 · H(X)",
                    "SHANNON ENTROPY",
                    "info",
                    "Entropia Discretizada de IAT & Tamanho de Quadros:",
                    "Mesmo sob TLS 1.3 / WireGuard, implantes C2 com timer fixo exibem entropia temporal comprimida frente à dispersão orgânica humana.",
                ),
                (
                    "FEATURE 02 · CV/B",
                    "CADENCE METRICS",
                    "warn",
                    "Coeficiente de Variação (σ/μ) & Índice de Burstiness:",
                    'Para beacons robóticos periódicos, <span class="mono">CV_IAT → 0</span> e <span class="mono">B → -1</span>; sessões interativas humanas apresentam <span class="mono">CV_IAT &gt; 0.7</span>.',
                ),
                (
                    "MODEL 03 · IF/LOF",
                    "UNSUPERVISED ML",
                    "safe",
                    "Isolation Forest & Local Outlier Factor:",
                    'Particionamento recursivo aleatório e densidade local sobre matriz escalonada com <span class="mono">RobustScaler + log1p</span> para isolar exfiltrações zero-day sem assinatura.',
                ),
            ],
        )
        m1, m2 = st.columns(2)
        with m1:
            st.latex(r"H(X) = -\sum_{i=1}^{k} p(x_i)\,\log_2 p(x_i)")
        with m2:
            st.latex(r"CV_{\text{IAT}} = \frac{\sigma_{\text{IAT}}}{\mu_{\text{IAT}}} \qquad B = \frac{\sigma - \mu}{\sigma + \mu}")


if __name__ == "__main__":
    main()

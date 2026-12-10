"""Dark Traffic Hunter — Dashboard Executivo Ultra-Minimalista de Contrainteligência de Rede.

Detecta C2 Beaconing, Exfiltração Silenciosa de Dados e Stealth Scans em tráfego
criptografado (TLS/HTTPS/VPN) analisando exclusivamente metadados comportamentais,
com Isolation Forest, Local Outlier Factor (LOF) e inspeção forense de séries temporais.
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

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
    "bg": "#0B0E14",
    "card": "#111620",
    "border": "#1E2634",
    "text": "#E6EDF3",
    "muted": "#8B949E",
    "green": "#10B981",
    "amber": "#F59E0B",
    "red": "#EF4444",
    "blue": "#60A5FA",
}

VECTOR_COLORS = {
    "Tráfego Normal": COLORS["green"],
    "C2 Beaconing Periódico": COLORS["amber"],
    "Exfiltração Silenciosa": COLORS["red"],
    "Stealth Port / Burst Scan": "#A78BFA",
    "Anomalia Volumétrica": COLORS["blue"],
}


def inject_minimal_theme() -> None:
    """Design system ultra-minimalista (#0B0E14 / #111620 / 1px solid #1E2634)."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, [data-testid="stAppViewContainer"] {
            background-color: #0B0E14;
            color: #E6EDF3;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        [data-testid="stHeader"] {
            background-color: #0B0E14;
            border-bottom: 1px solid #1E2634;
        }

        [data-testid="stSidebar"] {
            background-color: #0E121A;
            border-right: 1px solid #1E2634;
        }

        [data-testid="stSidebar"] * {
            color: #E6EDF3;
        }

        .block-container {
            padding-top: 1.7rem;
            padding-bottom: 2.2rem;
            max-width: 1420px;
        }

        .mono {
            font-family: 'JetBrains Mono', monospace;
        }

        .dt-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            flex-wrap: wrap;
            gap: 12px;
            padding-bottom: 14px;
            margin-bottom: 18px;
            border-bottom: 1px solid #1E2634;
        }

        .dt-title {
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #F3F6FA;
            margin: 0;
        }

        .dt-version {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            color: #8B949E;
            border: 1px solid #1E2634;
            background: #111620;
            padding: 2px 7px;
            border-radius: 4px;
            margin-left: 8px;
            vertical-align: middle;
        }

        .dt-sub {
            color: #8B949E;
            font-size: 0.88rem;
            margin: 4px 0 0 0;
        }

        .dt-pill {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 5px 11px;
            border-radius: 6px;
            background: #111620;
            border: 1px solid #1E2634;
            color: #C9D1D9;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
        }

        .dt-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #10B981;
            display: inline-block;
        }

        .dt-kpi {
            background: #111620;
            border: 1px solid #1E2634;
            border-top: 2px solid var(--accent, #60A5FA);
            border-radius: 8px;
            padding: 13px 16px;
            height: 100%;
        }

        .dt-kpi-label {
            font-size: 0.71rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #8B949E;
            font-weight: 600;
            margin-bottom: 5px;
        }

        .dt-kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.7rem;
            font-weight: 600;
            color: #F3F6FA;
            line-height: 1.15;
            margin-bottom: 4px;
        }

        .dt-kpi-sub {
            font-size: 0.76rem;
            color: #8B949E;
        }

        .dt-panel {
            background: #111620;
            border: 1px solid #1E2634;
            border-radius: 8px;
            padding: 16px 18px;
            margin-bottom: 12px;
        }

        .dt-panel-title {
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #8B949E;
            margin-bottom: 8px;
        }

        .dt-badge {
            display: inline-block;
            padding: 2px 9px;
            border-radius: 4px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            font-weight: 600;
        }

        .stButton > button[kind="primary"] {
            background-color: #10B981;
            color: #06130E;
            font-weight: 600;
            border: 1px solid #10B981;
            border-radius: 6px;
        }

        .stButton > button[kind="primary"]:hover {
            background-color: #059669;
            border-color: #059669;
            color: #FFFFFF;
        }

        .stButton > button[kind="secondary"], .stDownloadButton > button {
            background-color: #111620;
            color: #E6EDF3;
            border: 1px solid #1E2634;
            border-radius: 6px;
            font-weight: 500;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 4px;
            border-bottom: 1px solid #1E2634;
        }

        .stTabs [data-baseweb="tab"] {
            background: transparent;
            padding: 8px 14px;
            color: #8B949E;
            font-weight: 500;
            font-size: 0.88rem;
        }

        .stTabs [aria-selected="true"] {
            color: #F3F6FA !important;
            border-bottom: 2px solid #10B981 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str, accent: str) -> None:
    """Renderiza card KPI minimalista."""
    st.markdown(
        f"""
        <div class="dt-kpi" style="--accent: {accent};">
            <div class="dt-kpi-label">{label}</div>
            <div class="dt-kpi-value">{value}</div>
            <div class="dt-kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig: go.Figure, height: int = 350) -> go.Figure:
    """Estilo Plotly minimalista: sem grade no eixo X, linhas sutis #1E2634 no eixo Y."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor=COLORS["card"],
        plot_bgcolor=COLORS["bg"],
        font=dict(family="Inter, sans-serif", color=COLORS["text"], size=12),
        margin=dict(l=18, r=20, t=46, b=24),
        title_font=dict(size=13.5, color="#F3F6FA"),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color=COLORS["muted"]),
        ),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, tickfont=dict(color=COLORS["muted"]))
    fig.update_yaxes(showgrid=True, gridcolor=COLORS["border"], zeroline=False, tickfont=dict(color=COLORS["muted"]))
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
        color_continuous_scale=[[0.0, COLORS["green"]], [0.55, COLORS["amber"]], [1.0, COLORS["red"]]],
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
        title="Mapa Comportamental 2D: Assimetria Upload/Download × Coeficiente de Variação IAT",
        labels={
            "iat_cv": "Coeficiente de Variação IAT (σ / μ) — Menor = Mais Periódico (C2)",
            "ratio_clipped": "Razão Upload / Download (Escala Log)",
            "anomaly_score": "Score (0–100)",
            "threat_vector": "Vetor",
        },
    )
    fig.update_traces(marker=dict(size=9, line=dict(width=0.8, color=COLORS["bg"])))
    fig.update_yaxes(type="log")
    fig.add_vline(x=0.22, line_dash="dot", line_color=COLORS["amber"], opacity=0.45, annotation_text="Zona C2 Beaconing")
    fig.add_hline(y=3.0, line_dash="dot", line_color=COLORS["red"], opacity=0.45, annotation_text="Zona Exfiltração")
    fig = apply_plotly_theme(fig, height=400)
    fig.update_layout(
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0.0),
        margin=dict(l=18, r=20, t=46, b=68),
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
        opacity=0.80,
        color_discrete_map={
            "Tráfego Normal": COLORS["green"],
            "Anomalia Detectada": COLORS["red"],
        },
        title="Distribuição dos Scores de Anomalia (0–100)",
        labels={"anomaly_score": "Score de Anomalia (0–100)", "count": "Fluxos"},
    )
    return apply_plotly_theme(fig, height=340)


def build_roc_or_vectors_chart(df: pd.DataFrame, metrics: Dict[str, Any]) -> go.Figure:
    """Curva ROC quando há rótulos de simulação, ou breakdown de vetores para .pcap real."""
    if metrics.get("has_ground_truth"):
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Aleatório (AUC = 0.50)",
                line=dict(color="#475569", dash="dot", width=1.4),
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=metrics["roc_fpr"],
                y=metrics["roc_tpr"],
                mode="lines",
                name=f"Detector (AUC = {metrics['roc_auc']:.3f})",
                line=dict(color=COLORS["green"], width=2.4),
                fill="tozeroy",
                fillcolor="rgba(16, 185, 129, 0.10)",
                hovertemplate="FPR: %{x:.1%}<br>TPR (Recall): %{y:.1%}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[metrics["fpr"]],
                y=[metrics["recall"]],
                mode="markers",
                name="Operação Atual",
                marker=dict(size=11, color=COLORS["amber"], line=dict(width=2, color=COLORS["bg"])),
                hovertemplate="FPR: %{x:.1%}<br>Recall: %{y:.1%}<extra></extra>",
            )
        )
        fig.update_layout(title=f"Curva ROC (Não-Supervisionado) · AUC = {metrics['roc_auc']:.3f}")
        fig = apply_plotly_theme(fig, height=340)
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
        title="Distribuição de Vetores Detectados (.pcap Real)",
        text="Fluxos",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False)
    return apply_plotly_theme(fig, height=340)


def build_packet_series_charts(row: pd.Series) -> tuple[go.Figure, go.Figure]:
    """Constrói gráficos de série temporal do tamanho de pacotes e IAT de um fluxo individual."""
    pkt_sizes = json.loads(str(row["pkt_sizes_json"]))
    iat_series = json.loads(str(row["iat_series_json"]))

    fig_size = go.Figure(
        go.Bar(
            x=list(range(1, len(pkt_sizes) + 1)),
            y=pkt_sizes,
            marker_color=COLORS["blue"],
            hovertemplate="Pacote #%{x}<br>Tamanho: <b>%{y} bytes</b><extra></extra>",
        )
    )
    fig_size.update_layout(title=f"Série Temporal — Tamanho dos Pacotes ({row['flow_id']})")
    fig_size = apply_plotly_theme(fig_size, height=290)
    fig_size.update_xaxes(title_text="Sequência do Pacote")
    fig_size.update_yaxes(title_text="Bytes")

    fig_iat = go.Figure(
        go.Scatter(
            x=list(range(1, len(iat_series) + 1)),
            y=iat_series,
            mode="lines+markers",
            line=dict(color=COLORS["amber"], width=2),
            marker=dict(size=5),
            hovertemplate="Intervalo #%{x}<br>IAT: <b>%{y:.1f} ms</b><extra></extra>",
        )
    )
    fig_iat.update_layout(title=f"Série Temporal — Inter-Arrival Time / IAT ({row['flow_id']})")
    fig_iat = apply_plotly_theme(fig_iat, height=290)
    fig_iat.update_xaxes(title_text="Transição entre Pacotes")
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
    inject_minimal_theme()

    if "analysis_result" not in st.session_state:
        st.session_state["analysis_result"] = None
    if "source_label" not in st.session_state:
        st.session_state["source_label"] = "SAMPLE_FLOWS.CSV"
    if "last_run_utc" not in st.session_state:
        st.session_state["last_run_utc"] = None

    # ------------------------------------------------------------------
    # SIDEBAR MINIMALISTA
    # ------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### 🕵️ Dark Traffic Hunter")
        st.caption("Contrainteligência de Rede em Tráfego Criptografado")
        st.divider()

        model_choice = st.selectbox(
            "Modelo Não-Supervisionado",
            options=["Isolation Forest", "Local Outlier Factor"],
            index=0,
        )
        n_flows = st.slider("Total de Fluxos Simulados", min_value=100, max_value=500, value=240, step=20)
        contamination_pct = st.slider(
            "Contaminação Esperada (%)",
            min_value=5,
            max_value=40,
            value=25,
            step=1,
            help="Proporção esperada de fluxos anômalos calibrada no modelo.",
        )

        st.divider()
        uploaded_pcap = st.file_uploader(
            "Upload opcional de `.pcap` real (Scapy)",
            type=["pcap", "pcapng"],
            help="Analisa exclusivamente cabeçalhos e metadados temporais sem decifrar TLS.",
        )

        run_capture = st.button("🚀 Capturar & Analisar Tráfego", type="primary", width="stretch")

        st.divider()
        st.caption(
            "🟢 **Tráfego Normal** (`#10B981`)\n\n"
            "🟠 **C2 Beaconing Periódico** (`#F59E0B`)\n\n"
            "🔴 **Exfiltração Silenciosa** (`#EF4444`)"
        )

    # Execução sob demanda ou inicialização automática com data/sample_flows.csv
    if run_capture:
        with st.spinner("Extraindo entropia comportamental e executando detecção de anomalias..."):
            if uploaded_pcap is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pcap") as tmp:
                    tmp.write(uploaded_pcap.read())
                    tmp_path = tmp.name
                try:
                    raw_flows = parse_pcap_file(tmp_path)
                    source_tag = f"PCAP · {uploaded_pcap.name}"
                finally:
                    Path(tmp_path).unlink(missing_ok=True)
            else:
                raw_flows = generate_synthetic_flows(n_flows=n_flows, seed=42)
                source_tag = f"SIMULAÇÃO · {n_flows} FLUXOS"

            if not raw_flows:
                st.sidebar.error("Nenhum fluxo IP/TCP/UDP válido com ≥ 3 pacotes foi encontrado no arquivo.")
            else:
                feat_df = extract_features_dataframe(raw_flows)
                res = detect_anomalies(
                    feat_df,
                    model_name=model_choice,  # type: ignore[arg-type]
                    contamination=contamination_pct / 100.0,
                )
                st.session_state["analysis_result"] = res
                st.session_state["source_label"] = source_tag
                st.session_state["last_run_utc"] = datetime.now(timezone.utc).strftime("%H:%M UTC")

    if st.session_state["analysis_result"] is None:
        initial_flows = load_or_generate_sample_flows(SAMPLE_CSV_PATH, n_flows=240, seed=42)
        feat_df = extract_features_dataframe(initial_flows)
        st.session_state["analysis_result"] = detect_anomalies(
            feat_df,
            model_name="Isolation Forest",
            contamination=0.25,
        )
        st.session_state["source_label"] = "SAMPLE_FLOWS.CSV"
        st.session_state["last_run_utc"] = datetime.now(timezone.utc).strftime("%H:%M UTC")

    res = st.session_state["analysis_result"]
    df: pd.DataFrame = res["df"]
    metrics: Dict[str, Any] = res["metrics"]

    # ------------------------------------------------------------------
    # HEADER EXECUTIVO
    # ------------------------------------------------------------------
    st.markdown(
        f"""
        <div class="dt-header">
            <div>
                <h1 class="dt-title">Dark Traffic Hunter <span class="dt-version">v1.0</span></h1>
                <p class="dt-sub">Detecção estatística de C2 Beaconing e Exfiltração em tráfego criptografado (TLS/HTTPS/VPN) via metadados</p>
            </div>
            <div class="dt-pill">
                <span class="dt-dot"></span>
                {res['model_name']} · {st.session_state['source_label']} · {st.session_state['last_run_utc']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # ABAS PRINCIPAIS
    # ------------------------------------------------------------------
    tab_radar, tab_forensics, tab_method = st.tabs(
        [
            "📡 Radar de Anomalias & Threat Hunting",
            "🔬 Inspeção Forense de Fluxos",
            "📘 Metodologia Estatística & Guia de Estudo",
        ]
    )

    # ==================================================================
    # ABA 1 — RADAR DE ANOMALIAS & THREAT HUNTING
    # ==================================================================
    with tab_radar:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                label="Fluxos Analisados",
                value=f"{res['total_flows']}",
                subtitle=f"Contaminação alvo: {int(res['contamination'] * 100)}%",
                accent=COLORS["blue"],
            )
        with k2:
            anom_pct = (res["anomalies_detected"] / res["total_flows"] * 100.0) if res["total_flows"] else 0.0
            render_kpi_card(
                label="Ameaças Detectadas",
                value=f"{res['anomalies_detected']}",
                subtitle=f"{anom_pct:.1f}% dos fluxos · Score médio: {res['mean_anomaly_score']:.1f}",
                accent=COLORS["red"],
            )
        with k3:
            if metrics.get("has_ground_truth"):
                render_kpi_card(
                    label="F1-Score / ROC-AUC",
                    value=f"{metrics['f1_score']:.3f}",
                    subtitle=f"ROC-AUC: {metrics['roc_auc']:.3f} · Recall: {metrics['recall']:.2f}",
                    accent=COLORS["green"],
                )
            else:
                render_kpi_card(
                    label="Score Médio de Anomalia",
                    value=f"{res['mean_anomaly_score']:.1f}",
                    subtitle="Modo PCAP sem rótulos (não-supervisionado)",
                    accent=COLORS["amber"],
                )
        with k4:
            if metrics.get("has_ground_truth"):
                fpr_pct = metrics["fpr"] * 100.0
                fpr_accent = COLORS["green"] if fpr_pct <= 5.0 else COLORS["amber"] if fpr_pct <= 12.0 else COLORS["red"]
                render_kpi_card(
                    label="Taxa de Falsos Positivos",
                    value=f"{fpr_pct:.1f}%",
                    subtitle=f"FP: {metrics['fp']} · Precision: {metrics['precision']:.2f}",
                    accent=fpr_accent,
                )
            else:
                n_c2 = int((df["threat_vector"] == "C2 Beaconing Periódico").sum())
                n_exf = int((df["threat_vector"] == "Exfiltração Silenciosa").sum())
                render_kpi_card(
                    label="C2 / Exfiltração",
                    value=f"{n_c2} / {n_exf}",
                    subtitle="Vetores críticos isolados",
                    accent=COLORS["amber"],
                )

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        # Scatter Plot 2D Comportamental
        st.plotly_chart(build_behavioral_scatter(df), width="stretch")

        # Linha 2: Distribuição de Scores + Curva ROC
        c_dist, c_roc = st.columns(2)
        with c_dist:
            st.plotly_chart(build_score_distribution_chart(df), width="stretch")
        with c_roc:
            st.plotly_chart(build_roc_or_vectors_chart(df, metrics), width="stretch")

    # ==================================================================
    # ABA 2 — INSPEÇÃO FORENSE DE FLUXOS
    # ==================================================================
    with tab_forensics:
        f1, f2, f3 = st.columns([1.4, 1.0, 1.4])
        all_vectors = sorted(df["threat_vector"].unique().tolist())
        with f1:
            selected_vectors = st.multiselect("Filtrar por Vetor Comportamental", options=all_vectors, default=all_vectors)
        with f2:
            only_anomalies = st.toggle("Apenas anomalias", value=True)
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
                "threat_vector": st.column_config.TextColumn("Diagnóstico Comportamental", width="medium"),
                "upload_download_ratio": st.column_config.NumberColumn("Up/Down", format="%.2f"),
                "iat_cv": st.column_config.NumberColumn("CV IAT", format="%.3f"),
                "iat_shannon_entropy": st.column_config.NumberColumn("Entropia IAT", format="%.2f"),
                "pkt_size_entropy": st.column_config.NumberColumn("Entropia Pkt", format="%.2f"),
                "burstiness_index": st.column_config.NumberColumn("Burstiness", format="%.2f"),
            },
        )

        csv_bytes = view_df[display_cols].to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ Exportar Fluxos Suspeitos (CSV)",
            data=csv_bytes,
            file_name="dark_traffic_hunter_forensics.csv",
            mime="text/csv",
        )

        if not view_df.empty:
            st.markdown("---")
            st.markdown("##### Inspeção Temporal de Fluxo Individual")
            selected_flow_id = st.selectbox(
                "Selecione um fluxo para visualizar pacotes e intervalos (IAT)",
                options=view_df["flow_id"].tolist(),
            )
            row = view_df[view_df["flow_id"] == selected_flow_id].iloc[0]
            badge_col = VECTOR_COLORS.get(str(row["threat_vector"]), COLORS["blue"])

            st.markdown(
                f"""
                <div class="dt-panel">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                        <div class="mono" style="font-size:1.0rem; font-weight:600; color:#F3F6FA;">
                            {row['flow_id']} · {row['src_ip']} → {row['dst_ip']}:{int(row['dst_port'])} ({row['protocol']})
                        </div>
                        <span class="dt-badge" style="background:{badge_col}1F; color:{badge_col}; border:1px solid {badge_col}66;">
                            {row['threat_vector']} · Score {row['anomaly_score']:.1f}/100
                        </span>
                    </div>
                    <p style="margin-top:8px; color:#C9D1D9; font-size:0.86rem;">
                        <b>Upload/Download:</b> <span class="mono">{row['upload_download_ratio']:.2f}x</span> ·
                        <b>IAT Médio:</b> <span class="mono">{row['iat_mean_ms']:.1f} ms</span> ·
                        <b>CV IAT:</b> <span class="mono">{row['iat_cv']:.3f}</span> ·
                        <b>Burstiness:</b> <span class="mono">{row['burstiness_index']:+.2f}</span> ·
                        <b>Entropia IAT / Pkt:</b> <span class="mono">{row['iat_shannon_entropy']:.2f} / {row['pkt_size_entropy']:.2f} bits</span>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            fig_size, fig_iat = build_packet_series_charts(row)
            ts1, ts2 = st.columns(2)
            with ts1:
                st.plotly_chart(fig_size, width="stretch")
            with ts2:
                st.plotly_chart(fig_iat, width="stretch")

    # ==================================================================
    # ABA 3 — METODOLOGIA ESTATÍSTICA & GUIA DE ESTUDO
    # ==================================================================
    with tab_method:
        m1, m2 = st.columns(2)
        with m1:
            st.markdown(
                """
                <div class="dt-panel">
                    <div class="dt-panel-title">1. Entropia de Shannon (IAT &amp; Tamanho de Pacotes)</div>
                    <p style="color:#C9D1D9; font-size:0.87rem; line-height:1.6;">
                        Mesmo com o payload 100% cifrado em TLS 1.3 ou VPN, os intervalos entre pacotes (IAT)
                        e seus tamanhos permanecem visíveis. A entropia discretizada mede o grau de aleatoriedade:
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.latex(r"H(X) = -\sum_{i=1}^{k} p(x_i)\,\log_2 p(x_i)")
            st.caption("C2 Beaconing apresenta entropia temporal muito baixa; navegação humana tem alta dispersão.")

            st.markdown(
                """
                <div class="dt-panel" style="margin-top:12px;">
                    <div class="dt-panel-title">2. Coeficiente de Variação (CV) &amp; Índice de Burstiness</div>
                    <p style="color:#C9D1D9; font-size:0.87rem; line-height:1.6;">
                        Detectam a assinatura robótica de beacons periódicos frente a rajadas humanas irregulares:
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.latex(r"CV_{\text{IAT}} = \frac{\sigma_{\text{IAT}}}{\mu_{\text{IAT}}} \qquad\qquad B = \frac{\sigma - \mu}{\sigma + \mu} \in [-1, 1]")
            st.caption("Para C2 periódico: CV ≈ 0 e B → -1. Para navegação humana em rajadas: CV > 0.7 e B > 0.")

        with m2:
            st.markdown(
                """
                <div class="dt-panel">
                    <div class="dt-panel-title">3. Isolation Forest &amp; Local Outlier Factor (LOF)</div>
                    <p style="color:#C9D1D9; font-size:0.87rem; line-height:1.6;">
                        Modelos <b>não-supervisionados</b> são essenciais em contrainteligência porque ataques
                        inéditos (<i>zero-day</i>) não possuem assinatura prévia:
                    </p>
                    <ul style="color:#C9D1D9; font-size:0.86rem; line-height:1.65; padding-left:18px; margin-bottom:0;">
                        <li><b>Isolation Forest:</b> particiona aleatoriamente o espaço de features com árvores; fluxos anômalos (exfiltração ou C2) ficam isolados em <b>caminhos muito mais curtos</b>.</li>
                        <li><b>Local Outlier Factor (LOF):</b> compara a densidade local de vizinhos de cada fluxo, destacando pontos raros em regiões de baixa densidade.</li>
                        <li><b>RobustScaler + log1p:</b> impede que assimetrias extremas de upload distorçam a escala das demais variáveis estatísticas.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                """
                <div class="dt-panel" style="margin-top:12px;">
                    <div class="dt-panel-title">4. Por que funciona sem quebrar TLS/VPN?</div>
                    <p style="color:#C9D1D9; font-size:0.87rem; line-height:1.6; margin:0;">
                        A criptografia protege o <b>conteúdo</b>, mas não oculta o <b>comportamento físico do canal</b>
                        (volume enviado vs. recebido, cadência temporal e tamanho dos quadros). Essa técnica —
                        chamada <i>Encrypted Traffic Analysis (ETA)</i> — é o padrão usado em SOCs modernos,
                        defesa cibernética e inteligência de sinais.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()

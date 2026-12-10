"""Extração de features estatísticas comportamentais por fluxo de rede criptografado.

Transforma séries brutas de metadados de pacotes em vetores numéricos para detecção
de C2 Beaconing, Exfiltração Silenciosa e Stealth Scan sem quebrar criptografia TLS/VPN.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy


def shannon_entropy_binned(values: np.ndarray, bin_edges: Sequence[float] | int = 12) -> float:
    """Calcula a Entropia de Shannon (em bits) de uma série contínua discretizada em bins."""
    if len(values) == 0:
        return 0.0
    counts, _ = np.histogram(values, bins=bin_edges)
    non_zero = counts[counts > 0].astype(float)
    if len(non_zero) <= 1:
        return 0.0
    probs = non_zero / non_zero.sum()
    return float(scipy_entropy(probs, base=2))


def compute_burstiness_index(mean_val: float, std_val: float) -> float:
    """Calcula o índice de rajada de Goh-Barabási: B = (sigma - mu) / (sigma + mu).

    Interpretação:
      - B próximo de -1: tráfego perfeitamente periódico (forte indício de C2 Beaconing);
      - B próximo de  0: chegadas aleatórias (processo de Poisson);
      - B positivo (>0): tráfego em rajadas irregulares (navegação humana normal).
    """
    denom = std_val + mean_val
    if denom <= 1e-9:
        return 0.0
    return float(np.clip((std_val - mean_val) / denom, -1.0, 1.0))


def extract_flow_features(flow: Dict[str, Any]) -> Dict[str, Any]:
    """Extrai o vetor estatístico completo de um único fluxo de pacotes."""
    packets: List[Dict[str, Any]] = list(flow.get("packets") or [])
    if not packets:
        raise ValueError(f"Fluxo {flow.get('flow_id')} não possui pacotes para extração.")

    timestamps = np.array([float(p["timestamp_ms"]) for p in packets], dtype=float)
    sizes = np.array([float(p["size"]) for p in packets], dtype=float)
    directions = [str(p.get("direction", "OUT")).upper() for p in packets]
    flags_list = [str(p.get("flags", "")).upper() for p in packets]

    bytes_sent = float(sum(sz for sz, d in zip(sizes, directions) if d == "OUT"))
    bytes_recv = float(sum(sz for sz, d in zip(sizes, directions) if d == "IN"))
    upload_download_ratio = (bytes_sent + 1.0) / (bytes_recv + 1.0)

    # Inter-Arrival Time (IAT) em milissegundos
    if len(timestamps) >= 2:
        iats = np.maximum(0.0, np.diff(timestamps))
    else:
        iats = np.array([0.0], dtype=float)

    iat_mean_ms = float(np.mean(iats))
    iat_std_ms = float(np.std(iats, ddof=0))
    iat_cv = (iat_std_ms / iat_mean_ms) if iat_mean_ms > 1e-6 else 0.0

    # Bins fixos de escala log-aproximada para capturar periodicidade vs. dispersão natural
    iat_bins = [0.0, 5.0, 15.0, 40.0, 100.0, 250.0, 600.0, 1000.0, 1400.0, 1800.0, 2400.0, 3500.0, 10000.0]
    iat_shannon_entropy = shannon_entropy_binned(iats, bin_edges=iat_bins)

    # Estatísticas de tamanho de pacote
    pkt_size_mean = float(np.mean(sizes))
    pkt_size_std = float(np.std(sizes, ddof=0))
    size_bins = [0.0, 70.0, 140.0, 260.0, 450.0, 700.0, 1000.0, 1280.0, 1420.0, 1600.0]
    pkt_size_entropy = shannon_entropy_binned(sizes, bin_edges=size_bins)

    burstiness_index = compute_burstiness_index(iat_mean_ms, iat_std_ms)

    # Sinais de varredura silenciosa (SYN/FIN/RST e ausência de payload)
    syn_fin_count = sum(1 for flg in flags_list if ("SYN" in flg or "FIN" in flg or "RST" in flg))
    syn_fin_ratio = syn_fin_count / len(packets)
    zero_payload_ratio = float(np.mean(sizes <= 68.0))
    mtu_outbound_ratio = float(
        np.mean([sz >= 1350.0 for sz, d in zip(sizes, directions) if d == "OUT"])
        if any(d == "OUT" for d in directions)
        else 0.0
    )

    return {
        "flow_id": str(flow["flow_id"]),
        "src_ip": str(flow["src_ip"]),
        "dst_ip": str(flow["dst_ip"]),
        "dst_port": int(flow["dst_port"]),
        "protocol": str(flow["protocol"]),
        "label": str(flow.get("label", "unknown")),
        "packet_count": int(len(packets)),
        "bytes_sent": round(bytes_sent, 1),
        "bytes_recv": round(bytes_recv, 1),
        "upload_download_ratio": round(upload_download_ratio, 4),
        "iat_mean_ms": round(iat_mean_ms, 2),
        "iat_std_ms": round(iat_std_ms, 2),
        "iat_cv": round(iat_cv, 4),
        "iat_shannon_entropy": round(iat_shannon_entropy, 4),
        "pkt_size_mean": round(pkt_size_mean, 2),
        "pkt_size_std": round(pkt_size_std, 2),
        "pkt_size_entropy": round(pkt_size_entropy, 4),
        "burstiness_index": round(burstiness_index, 4),
        "syn_fin_ratio": round(syn_fin_ratio, 4),
        "zero_payload_ratio": round(zero_payload_ratio, 4),
        "mtu_outbound_ratio": round(mtu_outbound_ratio, 4),
        "pkt_sizes_json": json.dumps([int(s) for s in sizes], separators=(",", ":")),
        "iat_series_json": json.dumps([round(float(x), 2) for x in iats], separators=(",", ":")),
    }


def extract_features_dataframe(flows: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    """Converte uma sequência de fluxos brutos em um DataFrame pronto para modelagem."""
    if not flows:
        return pd.DataFrame()
    records = [extract_flow_features(f) for f in flows]
    return pd.DataFrame(records)

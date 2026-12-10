"""Gerador realista de telemetria de tráfego criptografado e parser de arquivos .pcap (Scapy).

Simula metadados comportamentais de pacotes TLS/HTTPS/VPN sem inspecionar conteúdo
criptografado, cobrindo 4 perfis realistas:
  - `normal_browsing` (75%): rajadas humanas irregulares, download >> upload, IAT log-normal;
  - `c2_beaconing` (10%): comunicação periódica de C2 com baixo jitter e pacotes pequenos;
  - `data_exfiltration` (10%): upload sustentado massivo próximo ao MTU (1400–1500B);
  - `stealth_scan` (5%): fluxos curtos com alta taxa de SYN/FIN e payload praticamente nulo.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

INTERNAL_SUBNETS: Tuple[str, ...] = ("10.14.2.", "10.14.5.", "172.16.8.", "192.168.10.")
BENIGN_EXTERNAL_IPS: Tuple[str, ...] = (
    "142.250.219.14",
    "104.18.29.245",
    "151.101.65.69",
    "23.215.0.136",
    "52.94.236.248",
    "13.107.42.14",
    "185.199.108.153",
)
SUSPICIOUS_C2_IPS: Tuple[str, ...] = (
    "185.220.101.44",
    "91.199.212.52",
    "45.142.212.19",
    "194.26.135.88",
)
EXFIL_DEST_IPS: Tuple[str, ...] = (
    "198.51.100.77",
    "203.0.113.42",
    "45.155.205.33",
)


def _random_internal_ip(rng: np.random.Generator) -> str:
    prefix = INTERNAL_SUBNETS[int(rng.integers(0, len(INTERNAL_SUBNETS)))]
    host = int(rng.integers(10, 240))
    return f"{prefix}{host}"


def _build_normal_browsing_flow(flow_idx: int, rng: np.random.Generator) -> Dict[str, Any]:
    """Navegação HTTPS normal: download muito maior que upload e IAT log-normal irregular."""
    n_packets = int(rng.integers(28, 70))
    # Distribuição log-normal de intervalos (gera variação natural e rajadas)
    iats = np.clip(rng.lognormal(mean=4.1, sigma=1.05, size=n_packets - 1), 2.0, 2500.0)
    timestamps = np.concatenate([[0.0], np.cumsum(iats)])

    # ~22% upload (requests/ACKs), ~78% download (respostas TLS de tamanho variado)
    directions = rng.choice(["OUT", "IN"], size=n_packets, p=[0.24, 0.76])
    sizes: List[int] = []
    flags: List[str] = []
    for idx, direction in enumerate(directions):
        if idx == 0:
            sizes.append(int(rng.integers(60, 74)))
            flags.append("SYN")
        elif idx == 1:
            sizes.append(int(rng.integers(60, 74)))
            flags.append("SYN-ACK")
        elif direction == "OUT":
            # Mix de ACKs pequenos e requisições HTTPS médias
            if rng.random() < 0.68:
                sizes.append(int(rng.integers(54, 110)))
                flags.append("ACK")
            else:
                sizes.append(int(rng.integers(180, 620)))
                flags.append("PSH-ACK")
        else:
            # Download variado (cabeçalhos TLS, fragmentos médios e blocos próximos ao MTU)
            bucket = rng.random()
            if bucket < 0.25:
                sizes.append(int(rng.integers(120, 480)))
            elif bucket < 0.60:
                sizes.append(int(rng.integers(500, 1180)))
            else:
                sizes.append(int(rng.integers(1220, 1480)))
            flags.append("PSH-ACK")

    return {
        "flow_id": f"FLW-{flow_idx:04d}",
        "src_ip": _random_internal_ip(rng),
        "dst_ip": BENIGN_EXTERNAL_IPS[int(rng.integers(0, len(BENIGN_EXTERNAL_IPS)))],
        "dst_port": int(rng.choice([443, 443, 443, 8443])),
        "protocol": str(rng.choice(["TLS/TCP", "TLS/TCP", "QUIC/UDP"])),
        "label": "normal_browsing",
        "packets": [
            {
                "timestamp_ms": round(float(ts), 2),
                "size": int(sz),
                "direction": str(dr),
                "flags": flg,
            }
            for ts, sz, dr, flg in zip(timestamps, sizes, directions, flags)
        ],
    }


def _build_c2_beaconing_flow(flow_idx: int, rng: np.random.Generator) -> Dict[str, Any]:
    """C2 Beaconing periódico: intervalos regulares (baixo jitter/CV) e pacotes pequenos."""
    n_packets = int(rng.integers(24, 48))
    base_interval = float(rng.choice([800.0, 1200.0, 1500.0, 2000.0, 3000.0]))
    jitter_std = base_interval * float(rng.uniform(0.015, 0.045))
    iats = np.clip(rng.normal(loc=base_interval, scale=jitter_std, size=n_packets - 1), 100.0, 5000.0)
    timestamps = np.concatenate([[0.0], np.cumsum(iats)])

    # Alternância regular de heartbeat (OUT) e resposta curta de comando (IN)
    directions = ["OUT" if i % 2 == 0 else "IN" for i in range(n_packets)]
    base_out = int(rng.integers(110, 190))
    base_in = int(rng.integers(95, 165))
    sizes = [
        int(np.clip(rng.normal(base_out if d == "OUT" else base_in, 8.0), 64, 320))
        for d in directions
    ]
    flags = ["PSH-ACK"] * n_packets

    return {
        "flow_id": f"FLW-{flow_idx:04d}",
        "src_ip": _random_internal_ip(rng),
        "dst_ip": SUSPICIOUS_C2_IPS[int(rng.integers(0, len(SUSPICIOUS_C2_IPS)))],
        "dst_port": int(rng.choice([443, 8443, 4443])),
        "protocol": "TLS/TCP",
        "label": "c2_beaconing",
        "packets": [
            {
                "timestamp_ms": round(float(ts), 2),
                "size": int(sz),
                "direction": dr,
                "flags": flg,
            }
            for ts, sz, dr, flg in zip(timestamps, sizes, directions, flags)
        ],
    }


def _build_data_exfiltration_flow(flow_idx: int, rng: np.random.Generator) -> Dict[str, Any]:
    """Exfiltração silenciosa: upload sustentado próximo ao MTU (1400–1500B), alta razão OUT/IN."""
    n_packets = int(rng.integers(40, 85))
    iats = np.clip(rng.gamma(shape=3.0, scale=6.5, size=n_packets - 1), 2.0, 180.0)
    timestamps = np.concatenate([[0.0], np.cumsum(iats)])

    # ~84% pacotes grandes de saída (MTU) e ~16% ACKs pequenos de entrada
    directions = rng.choice(["OUT", "IN"], size=n_packets, p=[0.85, 0.15])
    sizes: List[int] = []
    flags: List[str] = []
    for direction in directions:
        if direction == "OUT":
            sizes.append(int(rng.integers(1380, 1500)))
            flags.append("PSH-ACK")
        else:
            sizes.append(int(rng.integers(52, 74)))
            flags.append("ACK")

    return {
        "flow_id": f"FLW-{flow_idx:04d}",
        "src_ip": _random_internal_ip(rng),
        "dst_ip": EXFIL_DEST_IPS[int(rng.integers(0, len(EXFIL_DEST_IPS)))],
        "dst_port": int(rng.choice([443, 22, 51820])),
        "protocol": str(rng.choice(["TLS/TCP", "SSH/TCP", "VPN/UDP"])),
        "label": "data_exfiltration",
        "packets": [
            {
                "timestamp_ms": round(float(ts), 2),
                "size": int(sz),
                "direction": str(dr),
                "flags": flg,
            }
            for ts, sz, dr, flg in zip(timestamps, sizes, directions, flags)
        ],
    }


def _build_stealth_scan_flow(flow_idx: int, rng: np.random.Generator) -> Dict[str, Any]:
    """Stealth Port/Burst Scan: fluxos curtos com alta taxa SYN/FIN e zero payload útil."""
    n_packets = int(rng.integers(8, 18))
    iats = np.clip(rng.exponential(scale=18.0, size=n_packets - 1), 1.0, 220.0)
    timestamps = np.concatenate([[0.0], np.cumsum(iats)])

    directions = ["OUT" if i % 3 != 2 else "IN" for i in range(n_packets)]
    sizes = [int(rng.integers(54, 66)) for _ in range(n_packets)]
    flags = [
        str(rng.choice(["SYN", "FIN", "SYN-FIN"])) if d == "OUT" else "RST-ACK"
        for d in directions
    ]

    return {
        "flow_id": f"FLW-{flow_idx:04d}",
        "src_ip": _random_internal_ip(rng),
        "dst_ip": f"10.14.{int(rng.integers(1, 20))}.{int(rng.integers(1, 250))}",
        "dst_port": int(rng.choice([22, 80, 443, 445, 3389, 8080, 8443])),
        "protocol": "TCP",
        "label": "stealth_scan",
        "packets": [
            {
                "timestamp_ms": round(float(ts), 2),
                "size": int(sz),
                "direction": dr,
                "flags": flg,
            }
            for ts, sz, dr, flg in zip(timestamps, sizes, directions, flags)
        ],
    }


def generate_synthetic_flows(n_flows: int = 240, seed: int = 42) -> List[Dict[str, Any]]:
    """Gera conjunto balanceado de fluxos criptografados (75% normal, 10% C2, 10% exfil, 5% scan)."""
    total = max(20, int(n_flows))
    rng = np.random.default_rng(seed)

    n_c2 = max(1, round(total * 0.10))
    n_exfil = max(1, round(total * 0.10))
    n_scan = max(1, round(total * 0.05))
    n_normal = max(1, total - n_c2 - n_exfil - n_scan)

    plan = (
        ["normal_browsing"] * n_normal
        + ["c2_beaconing"] * n_c2
        + ["data_exfiltration"] * n_exfil
        + ["stealth_scan"] * n_scan
    )
    rng.shuffle(plan)

    builders = {
        "normal_browsing": _build_normal_browsing_flow,
        "c2_beaconing": _build_c2_beaconing_flow,
        "data_exfiltration": _build_data_exfiltration_flow,
        "stealth_scan": _build_stealth_scan_flow,
    }

    return [builders[profile](idx + 1, rng) for idx, profile in enumerate(plan)]


def save_flows_csv(flows: List[Dict[str, Any]], csv_path: str | Path) -> Path:
    """Persiste os fluxos (com séries compactas de pacotes) em CSV."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in flows:
        pkts = f["packets"]
        rows.append(
            {
                "flow_id": f["flow_id"],
                "src_ip": f["src_ip"],
                "dst_ip": f["dst_ip"],
                "dst_port": f["dst_port"],
                "protocol": f["protocol"],
                "label": f["label"],
                "packet_count": len(pkts),
                "packets_json": json.dumps(pkts, separators=(",", ":")),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def load_flows_csv(csv_path: str | Path) -> List[Dict[str, Any]]:
    """Carrega fluxos salvos em CSV reconstruindo a lista de pacotes por fluxo."""
    df = pd.read_csv(csv_path)
    flows: List[Dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        flows.append(
            {
                "flow_id": str(row["flow_id"]),
                "src_ip": str(row["src_ip"]),
                "dst_ip": str(row["dst_ip"]),
                "dst_port": int(row["dst_port"]),
                "protocol": str(row["protocol"]),
                "label": str(row.get("label", "unknown")),
                "packets": json.loads(str(row["packets_json"])),
            }
        )
    return flows


def load_or_generate_sample_flows(
    csv_path: str | Path,
    n_flows: int = 240,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Carrega `data/sample_flows.csv` se existir ou gera e salva automaticamente."""
    path = Path(csv_path)
    if path.exists():
        return load_flows_csv(path)
    flows = generate_synthetic_flows(n_flows=n_flows, seed=seed)
    save_flows_csv(flows, path)
    return flows


def parse_pcap_file(pcap_path: str | Path) -> List[Dict[str, Any]]:
    """Extrai metadados comportamentais de fluxos IP/TCP/UDP a partir de um arquivo `.pcap` real via Scapy.

    Analisa apenas cabeçalhos e estatísticas temporais/volumétricas sem decifrar payloads.
    """
    from scapy.all import IP, TCP, UDP, rdpcap  # type: ignore[import-untyped]

    packets = rdpcap(str(pcap_path))
    grouped: Dict[Tuple[str, str, int, str], List[Dict[str, Any]]] = {}
    origin_map: Dict[Tuple[str, str, int, str], Tuple[str, str, int, str]] = {}

    for pkt in packets:
        if not pkt.haslayer(IP):
            continue
        ip_layer = pkt[IP]
        src_ip = str(ip_layer.src)
        dst_ip = str(ip_layer.dst)
        size = int(len(pkt))
        ts_ms = float(pkt.time) * 1000.0

        if pkt.haslayer(TCP):
            tcp = pkt[TCP]
            proto = "TLS/TCP" if int(tcp.dport) in (443, 8443) or int(tcp.sport) in (443, 8443) else "TCP"
            sport, dport = int(tcp.sport), int(tcp.dport)
            raw_flags = str(tcp.flags)
            flag_parts = []
            if "S" in raw_flags:
                flag_parts.append("SYN")
            if "F" in raw_flags:
                flag_parts.append("FIN")
            if "R" in raw_flags:
                flag_parts.append("RST")
            if "P" in raw_flags:
                flag_parts.append("PSH")
            if "A" in raw_flags:
                flag_parts.append("ACK")
            flags_str = "-".join(flag_parts) or "NONE"
        elif pkt.haslayer(UDP):
            udp = pkt[UDP]
            proto = "QUIC/UDP" if int(udp.dport) == 443 or int(udp.sport) == 443 else "UDP"
            sport, dport = int(udp.sport), int(udp.dport)
            flags_str = "UDP"
        else:
            continue

        # Agrupa bidirecionalmente escolhendo a menor porta como serviço de destino
        if dport <= sport:
            key = (src_ip, dst_ip, dport, proto)
            direction = "OUT"
        else:
            key = (dst_ip, src_ip, sport, proto)
            direction = "IN"

        if key not in grouped:
            grouped[key] = []
            origin_map[key] = key

        grouped[key].append(
            {
                "timestamp_ms": ts_ms,
                "size": size,
                "direction": direction,
                "flags": flags_str,
            }
        )

    flows: List[Dict[str, Any]] = []
    for idx, (key, pkt_list) in enumerate(grouped.items(), start=1):
        if len(pkt_list) < 3:
            continue
        pkt_list.sort(key=lambda item: item["timestamp_ms"])
        base_ts = pkt_list[0]["timestamp_ms"]
        normalized_pkts = [
            {
                "timestamp_ms": round(p["timestamp_ms"] - base_ts, 2),
                "size": p["size"],
                "direction": p["direction"],
                "flags": p["flags"],
            }
            for p in pkt_list
        ]
        src_ip, dst_ip, dst_port, proto = origin_map[key]
        flows.append(
            {
                "flow_id": f"PCAP-{idx:04d}",
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                "dst_port": dst_port,
                "protocol": proto,
                "label": "unknown",
                "packets": normalized_pkts,
            }
        )

    return flows

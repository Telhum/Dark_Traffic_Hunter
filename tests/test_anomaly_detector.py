"""Testes unitários para extração comportamental e detecção não-supervisionada de anomalias."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly_detector import (
    classify_threat_vector,
    detect_anomalies,
    normalize_anomaly_scores,
)
from src.feature_extractor import (
    compute_burstiness_index,
    extract_features_dataframe,
    extract_flow_features,
)
from src.traffic_generator import (
    generate_synthetic_flows,
    load_or_generate_sample_flows,
)


def test_feature_extraction_distinguishes_c2_beaconing_and_exfiltration() -> None:
    """Valida CV IAT baixo e burstiness negativo em C2 Beaconing vs. alta assimetria em exfiltração."""
    flows = generate_synthetic_flows(n_flows=120, seed=7)
    df = extract_features_dataframe(flows)

    normal = df[df["label"] == "normal_browsing"]
    c2 = df[df["label"] == "c2_beaconing"]
    exfil = df[df["label"] == "data_exfiltration"]
    scan = df[df["label"] == "stealth_scan"]

    # C2 Beaconing: baixíssimo CV de IAT e burstiness fortemente negativo
    assert float(c2["iat_cv"].mean()) < 0.12
    assert float(c2["iat_cv"].mean()) < float(normal["iat_cv"].mean())
    assert float(c2["burstiness_index"].mean()) < -0.70

    # Exfiltração Silenciosa: upload muito maior que download
    assert float(exfil["upload_download_ratio"].mean()) > 5.0
    assert float(exfil["upload_download_ratio"].mean()) > float(normal["upload_download_ratio"].mean()) * 5.0

    # Stealth Scan: alta proporção SYN/FIN e pacotes minúsculos
    assert float(scan["syn_fin_ratio"].mean()) > 0.65
    assert float(scan["pkt_size_mean"].mean()) < 70.0


def test_burstiness_index_bounds_and_periodic_behavior() -> None:
    """Índice de Burstiness deve ficar em [-1, 1] e tender a -1 para tráfego perfeitamente periódico."""
    assert compute_burstiness_index(mean_val=1000.0, std_val=0.0) == pytest.approx(-1.0)
    assert compute_burstiness_index(mean_val=100.0, std_val=100.0) == pytest.approx(0.0)
    assert compute_burstiness_index(mean_val=50.0, std_val=200.0) > 0.5


def test_anomaly_score_normalization_is_bounded_0_to_100() -> None:
    """Normalização do score de anomalia deve preservar monotonicidade dentro de [0, 100]."""
    raw = np.array([-2.5, -0.5, 0.0, 1.2, 3.8, 12.0])
    scores = normalize_anomaly_scores(raw)

    assert len(scores) == len(raw)
    assert float(scores.min()) >= 0.0
    assert float(scores.max()) <= 100.0
    assert scores[0] <= scores[2] <= scores[-1]


@pytest.mark.parametrize("model_name", ["Isolation Forest", "Local Outlier Factor"])
def test_unsupervised_models_detect_c2_and_exfiltration_with_high_auc(model_name: str) -> None:
    """Isolation Forest e LOF devem separar ameaças criptografadas com ROC-AUC >= 0.90."""
    flows = generate_synthetic_flows(n_flows=240, seed=42)
    feat_df = extract_features_dataframe(flows)

    result = detect_anomalies(feat_df, model_name=model_name, contamination=0.25)  # type: ignore[arg-type]
    df = result["df"]
    metrics = result["metrics"]

    assert result["total_flows"] == 240
    assert result["anomalies_detected"] > 0
    assert metrics["has_ground_truth"] is True
    assert metrics["roc_auc"] >= 0.90
    assert metrics["f1_score"] >= 0.80
    assert float(df["anomaly_score"].min()) >= 0.0
    assert float(df["anomaly_score"].max()) <= 100.0

    # Verifica se os vetores comportamentais corretos foram diagnosticados
    c2_flagged = df[(df["label"] == "c2_beaconing") & (df["is_anomaly"])]
    exfil_flagged = df[(df["label"] == "data_exfiltration") & (df["is_anomaly"])]
    assert len(c2_flagged) > 0
    assert len(exfil_flagged) > 0
    assert (c2_flagged["threat_vector"] == "C2 Beaconing Periódico").mean() >= 0.80
    assert (exfil_flagged["threat_vector"] == "Exfiltração Silenciosa").mean() >= 0.80


def test_classify_threat_vector_rules() -> None:
    """Valida classificação direta dos vetores comportamentais."""
    assert classify_threat_vector({"is_anomaly": False}) == "Tráfego Normal"
    assert (
        classify_threat_vector(
            {"is_anomaly": True, "upload_download_ratio": 14.5, "iat_cv": 0.6, "burstiness_index": -0.2}
        )
        == "Exfiltração Silenciosa"
    )
    assert (
        classify_threat_vector(
            {"is_anomaly": True, "upload_download_ratio": 1.1, "iat_cv": 0.03, "burstiness_index": -0.94}
        )
        == "C2 Beaconing Periódico"
    )
    assert (
        classify_threat_vector(
            {
                "is_anomaly": True,
                "upload_download_ratio": 1.5,
                "iat_cv": 0.8,
                "burstiness_index": 0.1,
                "syn_fin_ratio": 0.9,
                "zero_payload_ratio": 1.0,
            }
        )
        == "Stealth Port / Burst Scan"
    )


def test_sample_flows_csv_roundtrip(tmp_path: Path) -> None:
    """Valida geração automática e recarga fiel do dataset CSV de fluxos."""
    csv_file = tmp_path / "sample_flows.csv"
    flows_created = load_or_generate_sample_flows(csv_file, n_flows=40, seed=11)
    assert csv_file.exists()
    assert len(flows_created) == 40

    flows_reloaded = load_or_generate_sample_flows(csv_file, n_flows=40, seed=11)
    assert len(flows_reloaded) == 40
    f0 = extract_flow_features(flows_reloaded[0])
    assert "iat_cv" in f0 and "upload_download_ratio" in f0

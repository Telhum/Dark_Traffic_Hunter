"""Detecção não-supervisionada de anomalias em tráfego criptografado (Isolation Forest & LOF).

Aplica pré-processamento robusto (`log1p` + `RobustScaler`) sobre features estatísticas
de fluxo, normaliza a saída em um Score de Anomalia (0–100), classifica automaticamente o
vetor comportamental provável (C2 Beaconing, Exfiltração Silenciosa, Stealth Scan) e
calcula métricas completas de avaliação (Precision, Recall, F1, FPR, Matriz de Confusão e ROC-AUC).
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import auc, roc_curve
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

ModelName = Literal["Isolation Forest", "Local Outlier Factor"]

MODEL_FEATURE_COLUMNS: Tuple[str, ...] = (
    "upload_download_ratio",
    "iat_mean_ms",
    "iat_std_ms",
    "iat_cv",
    "iat_shannon_entropy",
    "pkt_size_mean",
    "pkt_size_std",
    "pkt_size_entropy",
    "burstiness_index",
    "syn_fin_ratio",
    "zero_payload_ratio",
    "mtu_outbound_ratio",
)

LOG_TRANSFORM_COLUMNS: Tuple[str, ...] = (
    "upload_download_ratio",
    "iat_mean_ms",
    "iat_std_ms",
)


def _prepare_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Aplica transformação log em features assimétricas e escala com RobustScaler."""
    mat = df[list(MODEL_FEATURE_COLUMNS)].astype(float).copy()
    for col in LOG_TRANSFORM_COLUMNS:
        mat[col] = np.log1p(np.maximum(0.0, mat[col].to_numpy(dtype=float)))
    scaler = RobustScaler()
    return scaler.fit_transform(mat.to_numpy(dtype=float))


def normalize_anomaly_scores(raw_outlier_strength: np.ndarray) -> np.ndarray:
    """Normaliza pontuações brutas de anomalia (maior = mais anômalo) para a escala [0, 100]."""
    arr = np.asarray(raw_outlier_strength, dtype=float)
    if len(arr) == 0:
        return np.array([], dtype=float)

    # Usa percentis 2% e 99% para evitar que um único outlier extremo esmague o restante da escala
    low = float(np.percentile(arr, 2))
    high = float(np.percentile(arr, 99))
    span = high - low
    if span <= 1e-9:
        return np.full(len(arr), 50.0, dtype=float)

    scaled = ((arr - low) / span) * 100.0
    return np.round(np.clip(scaled, 0.0, 100.0), 2)


def classify_threat_vector(row: Dict[str, Any]) -> str:
    """Classifica o provável vetor de ataque a partir da assinatura estatística do fluxo."""
    if not bool(row.get("is_anomaly")):
        return "Tráfego Normal"

    up_down = float(row.get("upload_download_ratio") or 0.0)
    iat_cv = float(row.get("iat_cv") or 1.0)
    burstiness = float(row.get("burstiness_index") or 0.0)
    syn_fin = float(row.get("syn_fin_ratio") or 0.0)
    zero_payload = float(row.get("zero_payload_ratio") or 0.0)
    mtu_out = float(row.get("mtu_outbound_ratio") or 0.0)

    if up_down >= 3.0 or (mtu_out >= 0.70 and up_down >= 1.8):
        return "Exfiltração Silenciosa"
    if iat_cv <= 0.25 and burstiness <= -0.55:
        return "C2 Beaconing Periódico"
    if syn_fin >= 0.50 and zero_payload >= 0.70:
        return "Stealth Port / Burst Scan"
    return "Anomalia Volumétrica"


def evaluate_detector_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """Calcula Precision, Recall, F1, FPR, Matriz de Confusão e ROC-AUC contra rótulos do simulador."""
    if df.empty or "label" not in df.columns:
        return {"has_ground_truth": False}

    labeled = df[df["label"].notna() & (df["label"] != "unknown")].copy()
    if labeled.empty:
        return {"has_ground_truth": False}

    y_true = (labeled["label"] != "normal_browsing").astype(int).to_numpy()
    if len(np.unique(y_true)) < 2:
        return {"has_ground_truth": False}

    y_pred = labeled["is_anomaly"].astype(int).to_numpy()
    scores = labeled["anomaly_score"].to_numpy(dtype=float)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    accuracy = (tp + tn) / len(y_true)

    roc_fpr_arr, roc_tpr_arr, roc_thresh_arr = roc_curve(y_true, scores)
    roc_auc = float(auc(roc_fpr_arr, roc_tpr_arr))

    return {
        "has_ground_truth": True,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1_score), 4),
        "fpr": round(float(fpr), 4),
        "accuracy": round(float(accuracy), 4),
        "roc_auc": round(roc_auc, 4),
        "roc_fpr": [round(float(x), 4) for x in roc_fpr_arr],
        "roc_tpr": [round(float(y), 4) for y in roc_tpr_arr],
        "roc_thresholds": [
            round(float(t), 2) if np.isfinite(t) else 100.0 for t in roc_thresh_arr
        ],
    }


def detect_anomalies(
    features_df: pd.DataFrame,
    model_name: ModelName = "Isolation Forest",
    contamination: float = 0.25,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Executa detecção não-supervisionada de anomalias e retorna DataFrame enriquecido + métricas.

    Args:
        features_df: DataFrame gerado por `extract_features_dataframe()`.
        model_name: `"Isolation Forest"` ou `"Local Outlier Factor"`.
        contamination: Proporção esperada de anomalias na rede (`0.02` a `0.45`).
        random_state: Semente para reprodutibilidade no Isolation Forest.
    """
    if features_df.empty:
        return {
            "df": features_df.copy(),
            "metrics": {"has_ground_truth": False},
            "model_name": model_name,
            "contamination": contamination,
            "total_flows": 0,
            "anomalies_detected": 0,
            "mean_anomaly_score": 0.0,
        }

    result_df = features_df.copy().reset_index(drop=True)
    safe_contamination = float(np.clip(contamination, 0.02, 0.45))
    X = _prepare_feature_matrix(result_df)

    if model_name == "Local Outlier Factor":
        # Calibra n_neighbors acima da massa de contaminação esperada para que clusters
        # densos de C2/Exfiltração precisem cruzar o vazio até a nuvem de tráfego normal.
        adaptive_k = int(len(result_df) * min(0.50, safe_contamination + 0.18))
        n_neighbors = max(15, min(adaptive_k, len(result_df) - 1))
        lof = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            contamination=safe_contamination,
        )
        preds = lof.fit_predict(X)
        # Quanto mais negativo o negative_outlier_factor_, mais anômalo é o ponto
        raw_strength = -lof.negative_outlier_factor_
    else:
        iso = IsolationForest(
            n_estimators=220,
            contamination=safe_contamination,
            random_state=random_state,
        )
        preds = iso.fit_predict(X)
        # decision_function < 0 indica anomalia; invertemos o sinal para maior = mais anômalo
        raw_strength = -iso.decision_function(X)

    scores = normalize_anomaly_scores(raw_strength)
    result_df["anomaly_score"] = scores
    result_df["is_anomaly"] = preds == -1
    result_df["threat_vector"] = [
        classify_threat_vector(rec) for rec in result_df.to_dict(orient="records")
    ]

    metrics = evaluate_detector_metrics(result_df)

    return {
        "df": result_df,
        "metrics": metrics,
        "model_name": model_name,
        "contamination": safe_contamination,
        "total_flows": int(len(result_df)),
        "anomalies_detected": int(result_df["is_anomaly"].sum()),
        "mean_anomaly_score": round(float(np.mean(scores)), 2),
    }

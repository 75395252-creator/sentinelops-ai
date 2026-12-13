import numpy as np
from fastapi.testclient import TestClient
from src.data.seed_data import generate_traffic_batch
from src.data.database import FEATURE_COLUMNS
from src.models.anomaly_detector import UnsupervisedAnomalyDetector
from src.api.main import app

client = TestClient(app)


def test_data_schema_and_ranges():
    df = generate_traffic_batch(n_samples=100, regime="normal")
    assert list(df[FEATURE_COLUMNS].columns) == FEATURE_COLUMNS
    assert not df[FEATURE_COLUMNS].isnull().any().any()


def test_unsupervised_model_quality():
    normal = generate_traffic_batch(200, regime="normal")[FEATURE_COLUMNS].values
    ddos = generate_traffic_batch(40, regime="ddos")[FEATURE_COLUMNS].values
    X = np.vstack([normal, ddos])

    detector = UnsupervisedAnomalyDetector(n_estimators=100, contamination=0.15)
    detector.fit(X)
    metrics = detector.evaluate(X)
    assert metrics["silhouette_score"] > 0.25


def test_api_health_and_prediction():
    res_health = client.get("/health")
    assert res_health.status_code == 200

    sample_payload = {
        "requests_per_min": 45.0,
        "avg_latency_ms": 110.0,
        "payload_size_bytes": 1900.0,
        "error_4xx_5xx_ratio": 0.01,
        "unique_endpoints_count": 3,
        "user_agent_entropy": 3.9,
        "traffic_regime": "normal",
    }
    res_pred = client.post("/predict", json=sample_payload)
    assert res_pred.status_code == 200
    body = res_pred.json()
    assert "rl_action" in body and "anomaly_score" in body

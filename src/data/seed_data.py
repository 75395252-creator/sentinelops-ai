import os
import numpy as np
import pandas as pd
from sqlalchemy import text
from src.data.database import init_db, engine, FEATURE_COLUMNS

REFERENCE_PARQUET_PATH = "data/reference_traffic.parquet"


def generate_traffic_batch(n_samples: int = 100, regime: str = "normal", seed: int | None = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    if regime == "ddos":
        data = {
            "requests_per_min": np.clip(rng.normal(420.0, 55.0, n_samples), 250.0, 700.0),
            "avg_latency_ms": np.clip(rng.normal(850.0, 130.0, n_samples), 450.0, 1500.0),
            "payload_size_bytes": np.clip(rng.normal(120.0, 30.0, n_samples), 40.0, 300.0),
            "error_4xx_5xx_ratio": np.clip(rng.uniform(0.45, 0.96, n_samples), 0.35, 0.99),
            "unique_endpoints_count": rng.integers(1, 3, size=n_samples),
            "user_agent_entropy": np.clip(rng.normal(1.2, 0.25, n_samples), 0.2, 2.0),
        }
    elif regime == "black_friday":
        data = {
            "requests_per_min": np.clip(rng.normal(185.0, 25.0, n_samples), 120.0, 280.0),
            "avg_latency_ms": np.clip(rng.normal(210.0, 40.0, n_samples), 90.0, 360.0),
            "payload_size_bytes": np.clip(rng.normal(4800.0, 750.0, n_samples), 2500.0, 8000.0),
            "error_4xx_5xx_ratio": np.clip(rng.beta(1.5, 22.0, n_samples), 0.0, 0.18),
            "unique_endpoints_count": rng.integers(8, 22, size=n_samples),
            "user_agent_entropy": np.clip(rng.normal(3.9, 0.30, n_samples), 2.8, 5.0),
        }
    else:
        data = {
            "requests_per_min": np.clip(rng.normal(45.0, 10.0, n_samples), 10.0, 95.0),
            "avg_latency_ms": np.clip(rng.normal(120.0, 25.0, n_samples), 20.0, 240.0),
            "payload_size_bytes": np.clip(rng.normal(1200.0, 300.0, n_samples), 200.0, 2400.0),
            "error_4xx_5xx_ratio": np.clip(rng.beta(1.2, 25.0, n_samples), 0.0, 0.15),
            "unique_endpoints_count": rng.integers(3, 15, size=n_samples),
            "user_agent_entropy": np.clip(rng.normal(3.8, 0.35, n_samples), 2.5, 5.0),
        }

    df = pd.DataFrame(data)[FEATURE_COLUMNS]
    df["traffic_regime"] = regime
    return df


def seed_initial_dataset():
    os.makedirs("data", exist_ok=True)
    init_db()

    df_normal = generate_traffic_batch(n_samples=940, regime="normal", seed=42)
    df_ddos = generate_traffic_batch(n_samples=60, regime="ddos", seed=99)

    df_combined = pd.concat([df_normal, df_ddos], ignore_index=True)
    df_combined = df_combined.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Guardar línea base estadística para Evidently AI (Data Drift)
    df_normal[FEATURE_COLUMNS].to_parquet(REFERENCE_PARQUET_PATH, index=False)

    # Preparar columnas de auditoría e insertar en el Feature Store
    df_db = df_combined.copy()
    df_db["anomaly_score"] = 0.0
    df_db["is_anomaly"] = (df_db["traffic_regime"] == "ddos").astype(int)
    df_db["rl_action"] = "0"
    df_db["reward"] = 0.0

    with engine.begin() as conn:
        conn.execute(text("DELETE FROM traffic_logs"))

    df_db.to_sql("traffic_logs", engine, if_exists="append", index=False)
    print(f"Seeded {len(df_db)} baseline records and saved reference parquet at {REFERENCE_PARQUET_PATH}.")


if __name__ == "__main__":
    seed_initial_dataset()

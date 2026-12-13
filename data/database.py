import os
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()

raw_db_url = os.getenv("DATABASE_URL", "").strip()

if not raw_db_url or "PEGA_AQUI" in raw_db_url or "YOUR-PASSWORD" in raw_db_url:
    os.makedirs("data", exist_ok=True)
    DATABASE_URL = "sqlite:///data/local_feature_store.db"
else:
    DATABASE_URL = raw_db_url.replace("postgres://", "postgresql://", 1)

engine = create_engine(DATABASE_URL, pool_pre_ping=True)

FEATURE_COLUMNS = [
    "requests_per_min",
    "avg_latency_ms",
    "payload_size_bytes",
    "error_4xx_5xx_ratio",
    "unique_endpoints_count",
    "user_agent_entropy",
]


def init_db():
    query = """
    CREATE TABLE IF NOT EXISTS traffic_logs (
        id SERIAL PRIMARY KEY,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        requests_per_min FLOAT NOT NULL,
        avg_latency_ms FLOAT NOT NULL,
        payload_size_bytes FLOAT NOT NULL,
        error_4xx_5xx_ratio FLOAT NOT NULL,
        unique_endpoints_count INT NOT NULL,
        user_agent_entropy FLOAT NOT NULL,
        anomaly_score FLOAT,
        is_anomaly INT,
        rl_action TEXT,
        reward FLOAT,
        traffic_regime TEXT DEFAULT 'normal'
    );
    """
    if "sqlite" in DATABASE_URL:
        query = query.replace("SERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")
    with engine.begin() as conn:
        conn.execute(text(query))


def insert_traffic_record(record: dict):
    df = pd.DataFrame([record])
    df.to_sql("traffic_logs", engine, if_exists="append", index=False)


def fetch_recent_traffic(limit: int = 200) -> pd.DataFrame:
    query = f"SELECT * FROM traffic_logs ORDER BY id DESC LIMIT {limit}"
    return pd.read_sql(query, engine)


def fetch_training_data(limit: int = 2000) -> pd.DataFrame:
    query = f"SELECT {', '.join(FEATURE_COLUMNS)} FROM traffic_logs ORDER BY id DESC LIMIT {limit}"
    return pd.read_sql(query, engine)
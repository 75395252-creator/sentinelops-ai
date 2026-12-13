import os
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()

FEATURE_COLUMNS = [
    "requests_per_min",
    "avg_latency_ms",
    "payload_size_bytes",
    "error_4xx_5xx_ratio",
    "unique_endpoints_count",
    "user_agent_entropy",
]

os.makedirs("data", exist_ok=True)

raw_db_url = os.getenv("DATABASE_URL", "").strip()
if raw_db_url.startswith("postgres://"):
    raw_db_url = raw_db_url.replace("postgres://", "postgresql://", 1)

if not raw_db_url or "tu_password" in raw_db_url or "usuario" in raw_db_url:
    DATABASE_URL = "sqlite:///data/local_feature_store.db"
else:
    DATABASE_URL = raw_db_url

engine = create_engine(DATABASE_URL, pool_pre_ping=True)


def init_db():
    pk_def = "INTEGER PRIMARY KEY AUTOINCREMENT" if DATABASE_URL.startswith("sqlite") else "SERIAL PRIMARY KEY"
    ddl = f"""
    CREATE TABLE IF NOT EXISTS traffic_logs (
        id {pk_def},
        requests_per_min FLOAT NOT NULL,
        avg_latency_ms FLOAT NOT NULL,
        payload_size_bytes FLOAT NOT NULL,
        error_4xx_5xx_ratio FLOAT NOT NULL,
        unique_endpoints_count INTEGER NOT NULL,
        user_agent_entropy FLOAT NOT NULL,
        traffic_regime VARCHAR(50) DEFAULT 'normal',
        anomaly_score FLOAT DEFAULT 0.0,
        is_anomaly INTEGER DEFAULT 0,
        rl_action VARCHAR(50) DEFAULT '0',
        reward FLOAT DEFAULT 0.0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """
    with engine.begin() as conn:
        conn.execute(text(ddl))


def insert_traffic_record(record: dict):
    init_db()
    df_row = pd.DataFrame([record])
    df_row.to_sql("traffic_logs", engine, if_exists="append", index=False)


def fetch_recent_traffic(limit: int = 100) -> pd.DataFrame:
    init_db()
    query = f"SELECT * FROM traffic_logs ORDER BY id DESC LIMIT {int(limit)}"
    return pd.read_sql(query, engine)


def fetch_training_data(limit: int = 2500) -> pd.DataFrame:
    init_db()
    query = f"SELECT * FROM traffic_logs ORDER BY id DESC LIMIT {int(limit)}"
    return pd.read_sql(query, engine)

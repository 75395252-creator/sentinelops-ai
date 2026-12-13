import os
import json
import joblib
import numpy as np
from huggingface_hub import hf_hub_download
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

from src.data.database import init_db, insert_traffic_record, fetch_recent_traffic, FEATURE_COLUMNS
from src.pipelines.drift_monitor import check_drift_and_trigger
from src.pipelines.train import LOCAL_BUNDLE_PATH, run_training_pipeline

load_dotenv()

app = FastAPI(title="SentinelOps AI Inference & Self-Healing API", version="1.0.0")


class TrafficEvent(BaseModel):
    requests_per_min: float
    avg_latency_ms: float
    payload_size_bytes: float
    error_4xx_5xx_ratio: float
    unique_endpoints_count: int
    user_agent_entropy: float
    traffic_regime: str = "normal"


class ModelManager:
    def __init__(self):
        self.bundle = None
        self.active_version = "v0-local"
        self.load_latest_model()

    def load_latest_model(self):
        hf_token = os.getenv("HF_TOKEN", "").strip()
        hf_repo = os.getenv("HF_MODEL_REPO", "").strip()

        if hf_token and hf_repo and "pega_aqui" not in hf_token:
            try:
                bundle_path = hf_hub_download(
                    repo_id=hf_repo,
                    filename="production_bundle.joblib",
                    repo_type="model",
                    token=hf_token,
                    force_download=True,
                )
                meta_path = hf_hub_download(
                    repo_id=hf_repo,
                    filename="metadata.json",
                    repo_type="model",
                    token=hf_token,
                    force_download=True,
                )
                with open(meta_path, "r", encoding="utf-8") as file:
                    meta = json.load(file)
                self.bundle = joblib.load(bundle_path)
                self.active_version = f"{meta.get('version', 'v1')} (HF Hub)"
                return
            except Exception as e:
                print(f"Fallback to local bundle due to HF Hub note: {e}")

        if not os.path.exists(LOCAL_BUNDLE_PATH):
            run_training_pipeline()
        self.bundle = joblib.load(LOCAL_BUNDLE_PATH)
        self.active_version = "v0-local"


init_db()
model_manager = ModelManager()


@app.get("/health")
def health():
    return {"status": "healthy", "active_model_version": model_manager.active_version}


@app.post("/predict")
def predict_traffic(event: TrafficEvent):
    features = np.array([[getattr(event, col) for col in FEATURE_COLUMNS]])
    detector = model_manager.bundle["detector"]
    rl_agent = model_manager.bundle["rl_agent"]

    pred = detector.predict(features)
    is_anom = int(pred["is_anomaly"][0])
    score = float(pred["anomaly_score"][0])

    scaled_x = detector.scaler.transform(features)[0]
    context = np.append(scaled_x, score)
    action_idx, action_label = rl_agent.select_action(context)
    reward = rl_agent.compute_reward(action_idx, is_anom, event.traffic_regime)
    rl_agent.update(action_idx, context, reward)

    record = event.model_dump()
    record.update({
        "anomaly_score": round(score, 4),
        "is_anomaly": is_anom,
        "rl_action": action_label,
        "reward": reward,
    })
    insert_traffic_record(record)

    return {
        "model_version": model_manager.active_version,
        "is_anomaly": is_anom,
        "anomaly_score": round(score, 4),
        "pc1": round(float(pred["pc1"][0]), 4),
        "pc2": round(float(pred["pc2"][0]), 4),
        "rl_action": action_label,
        "reward": reward,
        "cumulative_reward": round(rl_agent.cumulative_reward, 2),
    }


@app.post("/drift-check")
def run_drift_check():
    return check_drift_and_trigger()


@app.post("/reload-model")
def reload_model():
    model_manager.load_latest_model()
    return {"status": "reloaded", "active_model_version": model_manager.active_version}


@app.get("/recent-logs")
def get_recent_logs(limit: int = 100):
    df = fetch_recent_traffic(limit=limit).fillna(0)
    return df.to_dict(orient="records")
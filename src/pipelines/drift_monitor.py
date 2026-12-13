import os
import requests
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from src.data.database import fetch_recent_traffic, FEATURE_COLUMNS


def check_drift_and_trigger(window_size: int = 80, drift_threshold: float = 0.35) -> dict:
    ref_path = "data/reference_traffic.parquet"
    if not os.path.exists(ref_path):
        return {"drift_detected": False, "drift_share": 0.0, "reason": "No reference dataset"}

    ref_df = pd.read_parquet(ref_path)[FEATURE_COLUMNS]
    curr_df = fetch_recent_traffic(limit=window_size)[FEATURE_COLUMNS]

    if len(curr_df) < 30:
        return {"drift_detected": False, "drift_share": 0.0, "reason": "Insufficient live samples"}

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_df, current_data=curr_df)
    result = report.as_dict()["metrics"][0]["result"]

    drift_detected = bool(result["dataset_drift"])
    drift_share = float(result["share_of_drifted_columns"])

    triggered_ci = False
    if drift_detected and drift_share >= drift_threshold:
        triggered_ci = trigger_github_retrain(drift_share)

    return {
        "drift_detected": drift_detected,
        "drift_share": round(drift_share, 3),
        "drifted_columns": result["number_of_drifted_columns"],
        "github_workflow_triggered": triggered_ci,
    }


def trigger_github_retrain(drift_share: float) -> bool:
    repo = os.getenv("GH_REPO")
    token = os.getenv("GH_PAT")
    if not repo or not token or token.startswith("PEGA_AQUI"):
        return False

    url = f"https://api.github.com/repos/{repo}/dispatches"
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
    }
    payload = {
        "event_type": "data-drift-detected",
        "client_payload": {"drift_share": drift_share},
    }
    resp = requests.post(url, json=payload, headers=headers, timeout=10)
    return resp.status_code == 204

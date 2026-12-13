import os
import json
import joblib
import optuna
import numpy as np
from datetime import datetime, timezone
from huggingface_hub import HfApi, hf_hub_download
from dotenv import load_dotenv

from src.data.database import fetch_training_data, FEATURE_COLUMNS
from src.models.anomaly_detector import UnsupervisedAnomalyDetector
from src.models.rl_mitigator import LinUCBMitigator

load_dotenv()

LOCAL_BUNDLE_PATH = "data/production_bundle.joblib"
LOCAL_META_PATH = "data/metadata.json"
LOCAL_CARD_PATH = "data/MODEL_CARD.md"


def build_model_card(version_tag: str, timestamp: str, n_samples: int, metadata: dict, best_params: dict) -> str:
    params_pretty = json.dumps(best_params, indent=2)
    lines = [
        "---",
        "tags:",
        "- anomaly-detection",
        "- isolation-forest",
        "- reinforcement-learning",
        "- contextual-bandit",
        "- mlops",
        "library_name: scikit-learn",
        "---",
        "",
        f"# SentinelOps AI — Production Model Registry (`{version_tag}`)",
        "",
        "Automated Unsupervised Anomaly Detector (**Isolation Forest + PCA**) paired with a **LinUCB Contextual Bandit** agent for autonomous API self-healing.",
        "",
        f"## Latest Production Metrics ({version_tag})",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| **Active Version** | `{version_tag}` |",
        f"| **Trained At** | `{timestamp}` |",
        f"| **Training Samples** | `{n_samples}` |",
        f"| **Silhouette Score (Unsupervised)** | `{metadata['silhouette_score']}` |",
        f"| **Davies-Bouldin Index** | `{metadata['davies_bouldin']}` |",
        f"| **RL Cumulative Reward** | `{metadata['rl_cumulative_reward']}` |",
        "",
        "## Optuna Optimized Hyperparameters",
        "~~~json",
        params_pretty,
        "~~~",
    ]
    return "\n".join(lines)


def run_training_pipeline():
    hf_token = os.getenv("HF_TOKEN", "").strip()
    hf_repo = os.getenv("HF_MODEL_REPO", "").strip()

    df = fetch_training_data(limit=2500)
    X = df[FEATURE_COLUMNS].dropna().values
    if len(X) < 100:
        raise ValueError("Not enough training samples in Feature Store. Run seed_data first.")

    # 1. Optimización de hiperparámetros con Optuna
    def objective(trial):
        n_estimators = trial.suggest_int("n_estimators", 80, 250)
        contamination = trial.suggest_float("contamination", 0.03, 0.12)
        max_samples = trial.suggest_float("max_samples", 0.5, 1.0)

        model = UnsupervisedAnomalyDetector(
            n_estimators=n_estimators,
            contamination=contamination,
            max_samples=max_samples,
        )
        model.fit(X)
        metrics = model.evaluate(X)
        return metrics["silhouette_score"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=12)

    best_params = study.best_params
    best_detector = UnsupervisedAnomalyDetector(**best_params).fit(X)
    eval_metrics = best_detector.evaluate(X)

    # 2. Entrenamiento del agente Contextual Bandit (LinUCB)
    preds = best_detector.predict(X)
    rl_agent = LinUCBMitigator(n_features=len(FEATURE_COLUMNS) + 1, alpha=0.4)
    for i in range(len(X)):
        ctx = np.append(best_detector.scaler.transform(X[i : i + 1])[0], preds["anomaly_score"][i])
        act_idx, _ = rl_agent.select_action(ctx)
        pseudo_regime = "ddos" if preds["is_anomaly"][i] == 1 else "normal"
        rew = rl_agent.compute_reward(act_idx, preds["is_anomaly"][i], pseudo_regime)
        rl_agent.update(act_idx, ctx, rew)

    # 3. Guardar artefacto compuesto localmente
    os.makedirs("data", exist_ok=True)
    bundle = {"detector": best_detector, "rl_agent": rl_agent, "params": best_params}
    joblib.dump(bundle, LOCAL_BUNDLE_PATH)

    # 4. Registro y validación Champion vs. Challenger en Hugging Face Hub
    if hf_token and hf_repo and "pega_aqui" not in hf_token:
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=hf_repo, repo_type="model", exist_ok=True)

        champion_score = -1.0
        prev_version_num = 0
        try:
            prev_meta_file = hf_hub_download(
                repo_id=hf_repo,
                filename="metadata.json",
                repo_type="model",
                token=hf_token,
                force_download=True,
            )
            with open(prev_meta_file, "r", encoding="utf-8") as f:
                prev_meta = json.load(f)
            champion_score = float(prev_meta.get("silhouette_score", -1.0))
            prev_version_num = int(prev_meta.get("version_num", 0))
        except Exception:
            champion_score = -1.0
            prev_version_num = 0

        new_score = eval_metrics["silhouette_score"]
        if new_score >= max(0.25, champion_score - 0.05):
            new_version_num = prev_version_num + 1
            version_tag = f"v{new_version_num}"
            timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

            metadata = {
                "version": version_tag,
                "version_num": new_version_num,
                "trained_at": timestamp,
                "training_samples": len(X),
                "silhouette_score": round(new_score, 4),
                "davies_bouldin": round(eval_metrics["davies_bouldin"], 4),
                "rl_cumulative_reward": round(rl_agent.cumulative_reward, 2),
                "hyperparameters": best_params,
            }
            with open(LOCAL_META_PATH, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)

            model_card = build_model_card(version_tag, timestamp, len(X), metadata, best_params)
            with open(LOCAL_CARD_PATH, "w", encoding="utf-8") as f:
                f.write(model_card)

            commit_msg = f"Promote {version_tag} to production (Silhouette: {new_score:.4f})"
            api.upload_file(
                path_or_fileobj=LOCAL_BUNDLE_PATH,
                path_in_repo="production_bundle.joblib",
                repo_id=hf_repo,
                repo_type="model",
                commit_message=commit_msg,
            )
            api.upload_file(
                path_or_fileobj=LOCAL_META_PATH,
                path_in_repo="metadata.json",
                repo_id=hf_repo,
                repo_type="model",
                commit_message=commit_msg,
            )
            api.upload_file(
                path_or_fileobj=LOCAL_CARD_PATH,
                path_in_repo="README.md",
                repo_id=hf_repo,
                repo_type="model",
                commit_message=commit_msg,
            )
            api.create_tag(repo_id=hf_repo, tag=version_tag, repo_type="model", exist_ok=True)
            print(f"Challenger promoted to Hugging Face Hub! Version: {version_tag} (Silhouette: {new_score:.4f})")
        else:
            print(f"Challenger rejected. Score {new_score:.4f} < Champion {champion_score:.4f}")
    else:
        print(f"Local training complete. Silhouette Score: {eval_metrics['silhouette_score']:.4f}")


if __name__ == "__main__":
    run_training_pipeline()
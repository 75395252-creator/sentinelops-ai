---
tags:
- anomaly-detection
- isolation-forest
- reinforcement-learning
- contextual-bandit
- mlops
library_name: scikit-learn
---

# SentinelOps AI — Production Model Registry (`v1`)

Automated Unsupervised Anomaly Detector (**Isolation Forest + PCA**) paired with a **LinUCB Contextual Bandit** agent for autonomous API self-healing.

## Latest Production Metrics (v1)
| Metric | Value |
| :--- | :--- |
| **Active Version** | `v1` |
| **Trained At** | `2026-12-13 03:59:40 UTC` |
| **Training Samples** | `1000` |
| **Silhouette Score (Unsupervised)** | `0.8696` |
| **Davies-Bouldin Index** | `0.2651` |
| **RL Cumulative Reward** | `961.0` |

## Optuna Optimized Hyperparameters
~~~json
{
  "n_estimators": 183,
  "contamination": 0.049673964743703086,
  "max_samples": 0.5156216914478484
}
~~~
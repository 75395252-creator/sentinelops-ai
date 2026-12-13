import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score


class UnsupervisedAnomalyDetector:
    def __init__(self, n_estimators: int = 150, contamination: float = 0.06, max_samples: float = 0.8, random_state: int = 42):
        self.scaler = StandardScaler()
        self.iso_forest = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            max_samples=max_samples,
            random_state=random_state,
            n_jobs=-1,
        )
        self.pca = PCA(n_components=2, random_state=random_state)

    def fit(self, X: np.ndarray):
        X_scaled = self.scaler.fit_transform(X)
        self.iso_forest.fit(X_scaled)
        self.pca.fit(X_scaled)
        return self

    def predict(self, X: np.ndarray) -> dict:
        X_scaled = self.scaler.transform(X)
        raw_preds = self.iso_forest.predict(X_scaled)
        is_anomaly = np.where(raw_preds == -1, 1, 0)
        anomaly_scores = -self.iso_forest.decision_function(X_scaled)
        coords_2d = self.pca.transform(X_scaled)

        return {
            "is_anomaly": is_anomaly,
            "anomaly_score": anomaly_scores,
            "pc1": coords_2d[:, 0],
            "pc2": coords_2d[:, 1],
        }

    def evaluate(self, X: np.ndarray) -> dict:
        X_scaled = self.scaler.transform(X)
        preds = self.iso_forest.predict(X_scaled)
        if len(np.unique(preds)) < 2:
            return {"silhouette_score": -1.0, "davies_bouldin": 10.0}
        sil = float(silhouette_score(X_scaled, preds))
        db = float(davies_bouldin_score(X_scaled, preds))
        return {"silhouette_score": sil, "davies_bouldin": db}

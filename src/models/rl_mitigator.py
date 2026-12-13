import numpy as np


class LinUCBMitigator:
    ACTIONS = ["Allow", "Rate-Limit 50%", "CAPTCHA Challenge", "Block IP"]

    def __init__(self, n_features: int = 7, alpha: float = 0.5):
        self.n_actions = len(self.ACTIONS)
        self.n_features = n_features
        self.alpha = alpha
        self.A = [np.identity(n_features) for _ in range(self.n_actions)]
        self.b = [np.zeros((n_features, 1)) for _ in range(self.n_actions)]
        self.cumulative_reward = 0.0

    def select_action(self, context: np.ndarray) -> tuple[int, str]:
        x = context.reshape(-1, 1)
        ucb_values = []
        for a in range(self.n_actions):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            p = float((theta.T @ x) + self.alpha * np.sqrt(x.T @ A_inv @ x))
            ucb_values.append(p)
        chosen_idx = int(np.argmax(ucb_values))
        return chosen_idx, self.ACTIONS[chosen_idx]

    def update(self, action_idx: int, context: np.ndarray, reward: float):
        x = context.reshape(-1, 1)
        self.A[action_idx] += x @ x.T
        self.b[action_idx] += reward * x
        self.cumulative_reward += reward

    @staticmethod
    def compute_reward(action_idx: int, is_anomaly: int, regime: str) -> float:
        if regime in ("normal", "black_friday"):
            return 1.0 if action_idx == 0 else (-0.5 if action_idx == 1 else -2.0)
        return 1.5 if action_idx in (2, 3) else -2.0

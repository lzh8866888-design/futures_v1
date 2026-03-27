from __future__ import annotations

import pickle
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from futures_v1.config import AIConfig

try:
    from sklearn.ensemble import RandomForestRegressor
except ImportError:
    RandomForestRegressor = None


REGIME_COLUMNS = [
    "regime_volatility",
    "regime_trend_strength",
    "regime_vwap_bias",
    "regime_bbp_mean",
    "regime_range_ratio",
]


class AIParameterOptimizer:
    def __init__(self, config: AIConfig) -> None:
        self.config = config
        self.history_path = Path(config.history_path)
        self.model_path = Path(config.model_path)
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)

    def load_history(self) -> pd.DataFrame:
        if self.history_path.exists():
            return pd.read_csv(self.history_path)
        return pd.DataFrame()

    def append_record(self, record: dict[str, Any]) -> None:
        history = self.load_history()
        history = pd.concat([history, pd.DataFrame([record])], ignore_index=True)
        history.to_csv(self.history_path, index=False, encoding="utf-8-sig")

    def fit(self) -> bool:
        if not self.config.enabled or RandomForestRegressor is None:
            return False

        history = self.load_history()
        if len(history) < self.config.min_samples:
            return False

        param_columns = [column for column in history.columns if column.startswith("param_")]
        feature_columns = REGIME_COLUMNS + param_columns
        if "oos_score" not in history.columns:
            return False

        dataset = history.dropna(subset=feature_columns + ["oos_score"])
        if len(dataset) < self.config.min_samples:
            return False

        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            random_state=42,
            min_samples_leaf=2,
        )
        model.fit(dataset[feature_columns], dataset["oos_score"])
        with self.model_path.open("wb") as file_obj:
            pickle.dump({"model": model, "feature_columns": feature_columns}, file_obj)
        return True

    def recommend(self, candidates: list[dict[str, Any]], regime_features: dict[str, float]) -> list[dict[str, Any]]:
        if len(candidates) <= 1:
            return candidates

        if self.model_path.exists() and RandomForestRegressor is not None:
            ranked = self._rank_with_model(candidates, regime_features)
        else:
            ranked = self._rank_with_history(candidates, regime_features)

        if not ranked:
            return candidates

        if random.random() < self.config.exploration_ratio:
            sample_size = min(max(3, self.config.top_k_candidates), len(ranked))
            explore_pool = ranked[:sample_size]
            random.shuffle(explore_pool)
            return explore_pool + ranked[sample_size:]
        return ranked

    def _rank_with_model(self, candidates: list[dict[str, Any]], regime_features: dict[str, float]) -> list[dict[str, Any]]:
        with self.model_path.open("rb") as file_obj:
            payload = pickle.load(file_obj)

        model = payload["model"]
        feature_columns = payload["feature_columns"]
        rows = []
        for candidate in candidates:
            row = dict(regime_features)
            row.update({f"param_{key}": value for key, value in candidate.items()})
            rows.append(row)

        candidate_frame = pd.DataFrame(rows)
        for column in feature_columns:
            if column not in candidate_frame.columns:
                candidate_frame[column] = 0.0
        predictions = model.predict(candidate_frame[feature_columns])
        ranked = sorted(zip(candidates, predictions), key=lambda item: item[1], reverse=True)
        return [candidate for candidate, _ in ranked]

    def _rank_with_history(self, candidates: list[dict[str, Any]], regime_features: dict[str, float]) -> list[dict[str, Any]]:
        history = self.load_history()
        if history.empty or "oos_score" not in history.columns:
            return candidates

        scored_candidates = []
        for candidate in candidates:
            candidate_history = history.copy()
            for key, value in candidate.items():
                column = f"param_{key}"
                if column not in candidate_history.columns:
                    candidate_history = candidate_history.iloc[0:0]
                    break
                candidate_history = candidate_history[candidate_history[column] == value]

            if candidate_history.empty:
                scored_candidates.append((candidate, -1e9))
                continue

            distances = np.zeros(len(candidate_history), dtype=float)
            for column in REGIME_COLUMNS:
                if column in candidate_history.columns:
                    distances += np.square(candidate_history[column].to_numpy(dtype=float) - regime_features.get(column, 0.0))
            weights = 1.0 / (1.0 + np.sqrt(distances))
            score = float(np.average(candidate_history["oos_score"], weights=weights))
            scored_candidates.append((candidate, score))

        scored_candidates.sort(key=lambda item: item[1], reverse=True)
        return [candidate for candidate, _ in scored_candidates]

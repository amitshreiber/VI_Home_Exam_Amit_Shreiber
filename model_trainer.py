import pandas as pd
import numpy as np
from typing import Optional, Dict
from catboost import CatBoostClassifier, Pool
from loguru import logger


class ModelTrainer:
    # =========================================================
    # 1) CONSTRUCTION
    # =========================================================
    def __init__(self, params: Optional[Dict] = None):
        self.params = params
        self.model = None
        self.feature_names = None
        self._use_evaluation_data: bool = False

    # =========================================================
    # 2) TRAINING (PUBLIC API)
    # =========================================================
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> "ModelTrainer":

        logger.info("Training CatBoost model")
        logger.info(f"Training set: {len(X_train):,} samples")

        if X_val is not None and y_val is not None:
            logger.info(f"Validation set: {len(X_val):,} samples")
            self._use_evaluation_data = True

        self.feature_names = X_train.columns.tolist()

        # Create pools
        train_pool = Pool(X_train, y_train)
        eval_pool = Pool(X_val, y_val) if X_val is not None else None

        # Train model
        self.model = self._initialize_catboost()
        self.model.fit(
            train_pool,
            eval_set=eval_pool,
            verbose=self.params.get("verbose", 100) if self.params else 100,
        )

        if self._use_evaluation_data:
            best_iter = self.model.get_best_iteration()
            logger.info(
                f"using the eval data, "
                f"the optimal number of iteration is:{best_iter}"
            )

        logger.info("Training complete.")
        return self

    # =========================================================
    # 3) INFERENCE (PUBLIC API)
    # =========================================================
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)

    # =========================================================
    # 4) PERSISTENCE (PUBLIC API)
    # =========================================================
    def save_model(self, path: str) -> None:
        """Save trained model to disk."""
        if self.model is None:
            raise ValueError("No model to save. Train first.")
        self.model.save_model(path)
        logger.info(f"Model saved to {path}")

    def load_model(self, path: str) -> "ModelTrainer":
        """Load trained model from disk."""
        self.model = CatBoostClassifier()
        self.model.load_model(path)
        logger.info(f"Model loaded from {path}")
        return self

    # =========================================================
    # 5) INTERNAL HELPERS (PRIVATE)
    # =========================================================
    def _initialize_catboost(self) -> CatBoostClassifier:
        default = dict(
            loss_function="Logloss",
            od_type="Iter",
            random_seed=42,
            auto_class_weights="Balanced",
            iterations=38,
        )

        if self._use_evaluation_data:
            default["eval_metric"] = "AUC"
            default["iterations"] = 5000

        merged = {**default, **self.params} if self.params else {**default}
        return CatBoostClassifier(**merged)

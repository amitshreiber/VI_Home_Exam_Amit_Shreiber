from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd
from loguru import logger


# =========================================================
# 0) SPLIT RESULT
# =========================================================
@dataclass(frozen=True)
class SplitResult:
    train_mask: np.ndarray
    test_mask: np.ndarray
    split_info: Dict
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    eval_mask: Optional[np.ndarray] = None
    X_eval: Optional[pd.DataFrame] = None
    y_eval: Optional[pd.Series] = None


# =========================================================
# DATASETS SPLITTER
# =========================================================
class DatasetsSplitter:
    """
    Time-aware splitter that partitions members into train/test cohorts
    based on a temporal key (signup_date). The split logic is that
    'older' members train the model, and 'newer' members test it.
    """

    # -----------------------------------------------------
    # 1) CONSTRUCTION
    # -----------------------------------------------------
    def __init__(
        self,
        *,
        time_col: str = "signup_date",
        label_col: str = "churn",
        id_col: str = "member_id",
    ) -> None:
        self._time_col = time_col
        self._label_col = label_col
        self._id_col = id_col
        self.using_eval_data: bool = False

    # -----------------------------------------------------
    # 2) PUBLIC API —  SPLIT + BUILD DATASETS
    # -----------------------------------------------------
    def split_data_to_datasets_by_time(
        self,
        dataset: pd.DataFrame,
        *,
        train_percentile: float,
        features_to_keep: List[str],
        label_col: str,
        eval_percentile: Optional[float] = None,
        validate: bool = True,
        log_results: bool = True,
    ) -> SplitResult:
        """
        1) produce boolean masks (train/test[/eval]),
        2) (optional) validate,
        3) slice into X_train/X_test/y_train/y_test (and optional eval).
        """
        if eval_percentile is not None and eval_percentile > 0.0:
            # 3-way split: train / eval / test
            train_mask, eval_mask, test_mask, split_info = self._split_with_eval(
                dataset,
                train_percentile=train_percentile,
                eval_percentile=eval_percentile,
            )
            self.using_eval_data = True
        else:
            # 2-way split: train / test
            train_mask, test_mask, split_info = self._split_to_train_test_datasets(
                dataset, train_percentile=train_percentile
            )
            eval_mask = None
            self.using_eval_data = False

        if validate:
            self._validate_split(
                dataset=dataset,
                train_mask=train_mask,
                test_mask=test_mask,
                eval_mask=eval_mask,
            )

        if log_results:
            self._log_split_info(dataset, split_info, train_mask, test_mask, eval_mask)

        X_train, X_test, y_train, y_test, X_eval, y_eval = self._build_datasets(
            dataset=dataset,
            train_mask=train_mask,
            test_mask=test_mask,
            eval_mask=eval_mask,
            features_to_keep=features_to_keep,
            label_col=label_col,
        )

        return SplitResult(
            train_mask=train_mask,
            test_mask=test_mask,
            eval_mask=eval_mask,
            split_info=split_info,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            X_eval=X_eval,
            y_eval=y_eval,
        )

    # -----------------------------------------------------
    # 3) INTERNAL — BUILD BOOLEAN MASKS + METADATA
    # -----------------------------------------------------
    def _split_to_train_test_datasets(
        self,
        dataset: pd.DataFrame,
        *,
        train_percentile: float = 0.7,
    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Split by temporal percentile on self._time_col.
        Example: train_percentile=0.7 → oldest 70% train, newest 30% test.
        """
        if self._time_col not in dataset.columns:
            raise ValueError(f"'{self._time_col}' not found in DataFrame.")

        time_series = dataset[self._time_col]
        cutoff = time_series.quantile(train_percentile)
        train_mask = (time_series <= cutoff).to_numpy()
        test_mask = (time_series > cutoff).to_numpy()

        split_info = {
            "time_col": self._time_col,
            "train_percentile": float(train_percentile),
            "cutoff_ts": pd.Timestamp(cutoff) if pd.notna(cutoff) else None,
            "n_total": int(len(dataset)),
            "n_train": int(train_mask.sum()),
            "n_test": int(test_mask.sum()),
        }
        return train_mask, test_mask, split_info

    def _split_with_eval(
        self,
        dataset: pd.DataFrame,
        *,
        train_percentile: float,
        eval_percentile: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
        """
        3-way split by temporal percentiles: train / eval / test.
        Example: train=0.7, eval=0.15 → train 70%, eval 15%, test 15%.
        """
        if self._time_col not in dataset.columns:
            raise ValueError(f"'{self._time_col}' not found in DataFrame.")

        time_series = dataset[self._time_col]
        train_cutoff = time_series.quantile(train_percentile)
        eval_cutoff = time_series.quantile(train_percentile + eval_percentile)

        train_mask = (time_series <= train_cutoff).to_numpy()
        eval_mask = ((time_series > train_cutoff) & (time_series <= eval_cutoff)).to_numpy()
        test_mask = (time_series > eval_cutoff).to_numpy()

        split_info = {
            "time_col": self._time_col,
            "train_percentile": float(train_percentile),
            "eval_percentile": float(eval_percentile),
            "train_cutoff_ts": (pd.Timestamp(train_cutoff) if pd.notna(train_cutoff) else None),
            "eval_cutoff_ts": (pd.Timestamp(eval_cutoff) if pd.notna(eval_cutoff) else None),
            "n_total": int(len(dataset)),
            "n_train": int(train_mask.sum()),
            "n_eval": int(eval_mask.sum()),
            "n_test": int(test_mask.sum()),
        }
        return train_mask, eval_mask, test_mask, split_info

    # -----------------------------------------------------
    # 4) INTERNAL — VALIDATION OF THE SPLIT
    # -----------------------------------------------------
    def _validate_split(
        self,
        dataset: pd.DataFrame,
        train_mask: np.ndarray,
        test_mask: np.ndarray,
        eval_mask: Optional[np.ndarray] = None,
    ) -> None:
        """
        Sanity checks
        """
        # Overlapping
        if np.any(train_mask & test_mask):
            raise ValueError("Train/Test overlap detected in indices.")
        if not np.any(train_mask):
            raise ValueError("Empty train split.")
        if not np.any(test_mask):
            raise ValueError("Empty test split.")

        # Check eval if present
        if eval_mask is not None:
            if not np.any(eval_mask):
                raise ValueError("Empty eval split.")
            if np.any(train_mask & eval_mask):
                raise ValueError("Train/Eval overlap detected.")
            if np.any(eval_mask & test_mask):
                raise ValueError("Eval/Test overlap detected.")

        # Temporal ordering
        t_train_max = dataset.loc[train_mask, self._time_col].max()
        if eval_mask is not None:
            t_eval_min = dataset.loc[eval_mask, self._time_col].min()
            t_eval_max = dataset.loc[eval_mask, self._time_col].max()
            if t_train_max > t_eval_min:
                raise ValueError(
                    f"Temporal overlap: max train date {t_train_max} > min eval date {t_eval_min}"
                )
            t_test_min = dataset.loc[test_mask, self._time_col].min()
            if t_eval_max > t_test_min:
                raise ValueError(
                    f"Temporal overlap: max eval date {t_eval_max} > min test date {t_test_min}"
                )
        else:
            t_test_min = dataset.loc[test_mask, self._time_col].min()
            if t_train_max > t_test_min:
                raise ValueError(
                    f"Temporal overlap: max train date {t_train_max} > min test date {t_test_min}"
                )

        if self._label_col not in dataset.columns:
            raise ValueError(
                f"Label column '{self._label_col}' not present for rate check."
            )

        logger.info("Datasets are valid")

    # -----------------------------------------------------
    # 5) INTERNAL — CREATE DATASETS USING MASKS
    # -----------------------------------------------------
    @staticmethod
    def _build_datasets(
        dataset: pd.DataFrame,
        train_mask: np.ndarray,
        test_mask: np.ndarray,
        eval_mask: Optional[np.ndarray],
        features_to_keep: List[str],
        label_col: str = "churn",
    ) -> Tuple[
        pd.DataFrame,
        pd.DataFrame,
        pd.Series,
        pd.Series,
        Optional[pd.DataFrame],
        Optional[pd.Series],
    ]:
        """
        Slice full table into X_train/X_test/y_train/y_test (+ optional eval).
        """
        X_train = dataset.loc[train_mask, features_to_keep]
        y_train = dataset.loc[train_mask, label_col]
        X_test = dataset.loc[test_mask, features_to_keep]
        y_test = dataset.loc[test_mask, label_col]

        if eval_mask is not None:
            X_eval = dataset.loc[eval_mask, features_to_keep]
            y_eval = dataset.loc[eval_mask, label_col]
        else:
            X_eval = None
            y_eval = None

        logger.info("Built Datasets")
        return X_train, X_test, y_train, y_test, X_eval, y_eval

    # -----------------------------------------------------
    # 6) INTERNAL — LOGGING
    # -----------------------------------------------------
    def _log_split_info(
        self,
        dataset: pd.DataFrame,
        split_info: dict,
        train_mask: np.ndarray,
        test_mask: np.ndarray,
        eval_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Log split information including eval set if present."""
        dataset_length = split_info["n_total"]
        train_length = split_info["n_train"]
        test_length = split_info["n_test"]

        if eval_mask is not None:
            eval_length = split_info["n_eval"]
            train_prop = round(train_length / dataset_length, 2)
            eval_prop = round(eval_length / dataset_length, 2)
            test_prop = round(test_length / dataset_length, 2)

            logger.info(
                f"3-way split - train: {split_info['train_percentile']}, "
                f"eval: {split_info['eval_percentile']}"
            )
            logger.info(
                f"Train cutoff: {split_info['train_cutoff_ts']}, "
                f"Eval cutoff: {split_info['eval_cutoff_ts']}"
            )
            logger.info(
                f"Dataset size: {dataset_length} → "
                f"train: {train_length}, eval: {eval_length}, test: {test_length}"
            )
            logger.info(
                f"Actual proportions - train: {train_prop},"
                f" eval: {eval_prop}, test: {test_prop}"
            )

            # Date ranges
            t_train_min = dataset.loc[train_mask, self._time_col].min()
            t_train_max = dataset.loc[train_mask, self._time_col].max()
            t_eval_min = dataset.loc[eval_mask, self._time_col].min()
            t_eval_max = dataset.loc[eval_mask, self._time_col].max()
            t_test_min = dataset.loc[test_mask, self._time_col].min()
            t_test_max = dataset.loc[test_mask, self._time_col].max()

            logger.info(f"Train dates: {t_train_min} - {t_train_max}")
            logger.info(f"Eval dates:  {t_eval_min} - {t_eval_max}")
            logger.info(f"Test dates:  {t_test_min} - {t_test_max}")
        else:
            # 2-way split logging
            train_prop = round(train_length / dataset_length, 2)
            test_prop = round(test_length / dataset_length, 2)

            logger.info(
                f"2-way split - train percentile: {split_info['train_percentile']}, "
                f"cutoff: {split_info['cutoff_ts']}"
            )
            logger.info(
                f"Dataset size: {dataset_length} → train: {train_length}, test: {test_length}"
            )
            logger.info(f"Actual proportions - train: {train_prop}, test: {test_prop}")

            t_train_min = dataset.loc[train_mask, self._time_col].min()
            t_train_max = dataset.loc[train_mask, self._time_col].max()
            t_test_min = dataset.loc[test_mask, self._time_col].min()
            t_test_max = dataset.loc[test_mask, self._time_col].max()

            logger.info(f"Train dates: {t_train_min} - {t_train_max}")
            logger.info(f"Test  dates: {t_test_min} - {t_test_max}")

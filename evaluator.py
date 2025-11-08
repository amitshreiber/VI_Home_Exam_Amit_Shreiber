
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,

)



class Evaluator:

    # =========================================================
    # 1) BASELINE & CORE METRICS
    # =========================================================
    @staticmethod
    def compute_baseline(y_train: np.ndarray, y_test: np.ndarray) -> float:
        """
        Compute baseline AUC (predict training prevalence).


        Args:
            y_train: Training labels
            y_test: Test labels

        Returns:
            Baseline AUC score
        """
        train_churn_proportion = y_train.mean()
        baseline_pred = np.full(len(y_test), train_churn_proportion)

        # Handle edge case where all same class
        if len(np.unique(y_test)) < 2:
            return 0.5

        baseline_auc = roc_auc_score(y_test, baseline_pred)

        # Elegant output
        print(f"\n{'='*60}")
        print(f"BASELINE MODEL (Constant Predictor)")
        print(f"{'='*60}")
        print(f"Strategy: Predict training prevalence for all members")
        print(f"Training prevalence: {train_churn_proportion:.2%}")
        print(f"Baseline AUC: {baseline_auc:.4f}")
        print(f"{'='*60}\n")

        return baseline_auc

    @staticmethod
    def calculate_metrics(
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        split_info: dict,
        dataset_name: str,
    ) -> Dict:
        """
        Calculate comprehensive evaluation metrics.

        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            split_info: Information about train/test split
            dataset_name: Name of dataset being evaluated

        Returns:
            Dictionary of metrics
        """
        metrics = {
            "roc_auc": roc_auc_score(y_true, y_pred_proba),
            "pr_auc": average_precision_score(y_true, y_pred_proba),
            "n_samples": len(y_true),
            "n_positives": int(y_true.sum()),
            "prevalence": y_true.mean(),
        }

        # Add split context if provided
        if split_info:
            metrics["train_prevalence"] = split_info.get("train_churn_rate")
            metrics["test_prevalence"] = split_info.get("test_churn_rate")
            metrics["prevalence_shift"] = split_info.get("prevalence_shift")

        print(f"\n{'='*60}")
        print(f"MODEL PERFORMANCE: {dataset_name.upper()}")
        print(f"{'='*60}")
        print(f"Dataset size:        {metrics['n_samples']:,} samples")
        print(f"Positive class:      {metrics['n_positives']:,} churners ({metrics['prevalence']:.2%})")
        print(f"-"*60)
        print(f"ROC-AUC:             {metrics['roc_auc']:.4f}")
        print(f"PR-AUC:              {metrics['pr_auc']:.4f}")
        print(f"{'='*60}\n")

        return metrics

    @staticmethod
    def compare_to_baseline(
        model_auc: float,
        baseline_auc: float,
        model_pr_auc: float,
    ) -> Dict:
        """
        Compare model to baseline with proper context.

        Args:
            model_auc: Model ROC-AUC
            baseline_auc: Baseline ROC-AUC
            model_pr_auc: Model PR-AUC

        Returns:
            Comparison metrics
        """
        comparison = {
            "model_auc": model_auc,
            "baseline_auc": baseline_auc,
            "absolute_improvement": model_auc - baseline_auc,
            "relative_improvement_pct": ((model_auc - baseline_auc) / baseline_auc)
            * 100,
            "model_pr_auc": model_pr_auc,
        }

        print("\nComparison to Baseline:")
        print(f"  Model AUC:     {model_auc:.4f}")
        print(f"  Baseline AUC:  {baseline_auc:.4f}")
        print(
            f"  Improvement:   {comparison['absolute_improvement']:+.4f} "
            f"({comparison['relative_improvement_pct']:+.1f}%)"
        )

        return comparison

    # =========================================================
    # 2) TOP-K / LIFT STYLE ANALYSIS
    # =========================================================
    @staticmethod
    def compute_lift_table(
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        k_values: Optional[List[float]] = None,
        print_output = True
    ) -> pd.DataFrame:
        """
        Summarize model performance at different top-K cutoffs.

        """
        if k_values is None:
            k_values =  [i/100 for i in range(1, 101)]

        y_true = np.asarray(y_true)
        y_pred_proba = np.asarray(y_pred_proba)

        n_samples = len(y_true)
        total_positives = y_true.sum()
        prevalence = total_positives / n_samples if n_samples > 0 else 0.0

        # Sort by predicted probability (descending)
        order = np.argsort(-y_pred_proba)
        y_true_sorted = y_true[order]

        rows: List[Dict] = []

        for k in k_values:
            # k = fraction of customers to contact (e.g. 0.1 = top 10%)

            # number of customers in this top-k slice (cumulative)
            n_at_k = int(np.floor(k * n_samples))
            n_at_k = max(1, min(n_at_k, n_samples))

            # true positives among the top-k customers (cumulative churners)
            tp_at_k = int(y_true_sorted[:n_at_k].sum())

            # Response Rate at k:
            #   proportion of churners *within* the contacted group
            #   = (# label=1 in top-k) / (size of top-k)
            precision_at_k = tp_at_k / n_at_k if n_at_k > 0 else 0.0

            # Recall at k (a.k.a. cumulative % of responders/churners reached):
            #   = (# label=1 in top-k) / (total # label=1 in whole dataset)
            recall_at_k = tp_at_k / total_positives if total_positives > 0 else 0.0

            # Lift at k:
            #   how many times better this segment is than random:
            #   = response rate at k / overall prevalence
            lift_at_k = precision_at_k / prevalence if prevalence > 0 else 0.0
            rows.append(
                {
                    "k": k,
                    "n_at_k": n_at_k,
                    "tp_at_k": tp_at_k,
                    "precision_at_k": precision_at_k,
                    "recall_at_k": recall_at_k,
                    "lift_at_k": lift_at_k,
                    # alias for plotting cumulative gains
                    "cumulative_gains": recall_at_k,
                }
            )

        lift_table = pd.DataFrame(rows)

        # Elegant output - show key percentiles only
        key_k_values = [0.01, 0.05, 0.10, 0.20, 0.50, 1.0]
        display_table = lift_table[lift_table['k'].isin(key_k_values)].copy()

        if print_output:

            print(f"\n{'='*60}")
            print(f"LIFT ANALYSIS - Top-K Performance")
            print(f"{'='*60}")
            print(f"Total samples: {n_samples:,} | Total churners: {total_positives:,} ({prevalence:.2%})")
            print(f"-"*60)
            print(f"{'K%':>5} | {'N':>7} | {'Churners':>9} | {'Precision':>9} | {'Recall':>7} | {'Lift':>6}")
            print(f"-"*60)

            for _, row in display_table.iterrows():
                print(
                    f"{row['k']*100:>5.0f}% | "
                    f"{row['n_at_k']:>7,} | "
                    f"{row['tp_at_k']:>9,} | "
                    f"{row['precision_at_k']:>9.2%} | "
                    f"{row['recall_at_k']:>7.1%} | "
                    f"{row['lift_at_k']:>6.2f}x"
                )

            print(f"{'='*60}\n")

        return lift_table

    @staticmethod
    def plot_cumulative_gains(
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        k_values: Optional[List[float]] = None,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Axes:
        """
        Plot cumulative gains chart.

        X-axis: % of customers contacted (k)
        Y-axis: % of churners captured (cumulative_gains = recall@k)
        """
        # Build numeric table first
        lift_table = Evaluator.compute_lift_table(
            y_true=y_true,
            y_pred_proba=y_pred_proba,
            k_values=k_values,
            print_output = False
        )

        if ax is None:
            _, ax = plt.subplots()

        x = lift_table["k"].values
        y = lift_table["cumulative_gains"].values

        # Model curve
        ax.plot(x, y, marker="o", label="Model")

        # Random baseline (diagonal)
        ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", label="Random")

        ax.set_xlabel("% of customers contacted")
        ax.set_ylabel("% of churners captured")
        ax.set_title("Cumulative Gains Chart")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.show()

        return ax
"""
Outreach Exporter: Export top N members for churn outreach
"""

import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger
from typing import Optional


def export_top_n_outreach(
    member_ids: np.ndarray,
    churn_probabilities: np.ndarray,
    n: int,
    output_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Export top N highest-risk members for outreach.

    Args:
        member_ids: Array of member IDs
        churn_probabilities: Array of predicted churn
        n: Number of top members to include
        output_path: Optional path to save CSV

    Returns:
        DataFrame with member_id, churn_score, rank
    """
    if len(member_ids) != len(churn_probabilities):
        raise ValueError("member_ids and churn_probabilities must have same length")

    if n > len(member_ids):
        logger.warning(
            f"Requested n={n} exceeds dataset size ({len(member_ids)}). "
            f"Using all {len(member_ids)} members."
        )
        n = len(member_ids)

    # Create dataframe
    df = pd.DataFrame({"member_id": member_ids, "churn_score": churn_probabilities})

    # Sort by churn probability (descending) and take top N
    df_sorted = df.sort_values("churn_score", ascending=False).reset_index(drop=True)
    df_top_n = df_sorted.head(n).copy()

    # Add rank (1 = highest risk)
    df_top_n["rank"] = range(1, len(df_top_n) + 1)

    # Reorder columns for readability
    df_top_n = df_top_n[["rank", "member_id", "churn_score"]]

    # Save to CSV
    if output_path is None:
        output_path = Path("outputs") / "top_n_outreach.csv"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_top_n.to_csv(output_path, index=False)

    # Log summary
    logger.info(f"\n{'=' * 60}")
    logger.info(f"TOP {n} OUTREACH RECOMMENDATIONS")
    logger.info(f"{'=' * 60}")
    logger.info(f"Total members scored: {len(member_ids):,}")
    logger.info(f"Top N for outreach: {n:,} ({n / len(member_ids) * 100:.1f}%)")
    logger.info(
        f"Churn score range: {df_top_n['churn_score'].min():.3f} - {df_top_n['churn_score'].max():.3f}"
    )
    logger.info(f"Average score (top {n}): {df_top_n['churn_score'].mean():.3f}")
    logger.info(f"\nSaved to: {output_path}")
    logger.info(f"{'=' * 60}\n")

    return df_top_n

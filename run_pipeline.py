import numpy as np
import pandas as pd
from loguru import logger
import warnings

from datasets_splitter import DatasetsSplitter
from evaluator import Evaluator
from model_trainer import ModelTrainer
from outreach_exporter import export_top_n_outreach

warnings.filterwarnings('ignore')

from config import (
    TRAIN_PERCENTILE,
    FEATURES_TO_EXCLUDE_BEFORE_TRAINING,
    PREDICTION_HORIZON_DAYS,
    EVAL_PERCENTILE,
    TOP_N_OUTREACH
)
from data_loader import DataLoader
from data_processor import DataProcessor
from feature_engineer import FeatureEngineer


def main():
    """Run complete churn prediction pipeline."""

    # Step 1: Load data
    logger.info("STEP 1: LOADING DATA")

    loader = DataLoader(data_dir="data")
    data = loader.load_all()
    loader.validate_data(data)

    # Step 2: Process data to member level
    logger.info("STEP 2: PROCESSING DATA")

    T_now = loader.get_time_now(data)
    observation_end_date = T_now - pd.Timedelta(days=PREDICTION_HORIZON_DAYS)

    processor = DataProcessor(observation_end_date=observation_end_date)
    member_data = processor.process(data)

    # Step 3: Feature engineering
    logger.info("STEP 3: FEATURE ENGINEERING")

    engineer = FeatureEngineer(observation_end_date=observation_end_date)
    feature_data = engineer.create_features(member_data)

    # Step 4: Temporal train/eval/test split
    logger.info("STEP 4: TEMPORAL TRAIN/EVAL/TEST SPLIT")

    all_features = set(feature_data.columns)
    features_to_remove = set(FEATURES_TO_EXCLUDE_BEFORE_TRAINING)
    features_to_keep = list(all_features - features_to_remove)

    splitter = DatasetsSplitter()
    split_result = splitter.split_data_to_datasets_by_time(
        feature_data,
        train_percentile=TRAIN_PERCENTILE,
        eval_percentile=EVAL_PERCENTILE,
        features_to_keep=features_to_keep,
        label_col="churn",
        validate=True
    )

    X_train = split_result.X_train
    y_train = split_result.y_train
    X_test = split_result.X_test
    y_test = split_result.y_test

    # Eval set (will be None if eval_percentile=None)
    X_eval = split_result.X_eval
    y_eval = split_result.y_eval

    logger.info("\nFinal dataset shapes:")
    logger.info(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
    if X_eval is not None:
        logger.info(f"  X_eval:  {X_eval.shape}, y_eval: {y_eval.shape}")
    logger.info(f"  X_test:  {X_test.shape}, y_test: {y_test.shape}")

    # Step 5: Train model
    logger.info("STEP 5: TRAINING MODEL")

    trainer = ModelTrainer()

    # Use eval set for early stopping if available, else use test
    if splitter.using_eval_data:
        trainer.train(X_train, y_train, X_eval, y_eval)
    else:
        trainer.train(X_train, y_train, None, None)

    # Step 6: Evaluate model
    logger.info("STEP 6: MODEL EVALUATION")

    # Get predictions
    y_test_pred = trainer.predict_proba(X_test)

    # Compute baseline
    baseline_auc = Evaluator.compute_baseline(y_train.values, y_test.values)

    # Evaluate on test set
    test_metrics = Evaluator.calculate_metrics(
        y_test.values,
        y_test_pred,
        split_result.split_info,
        dataset_name="Test Set"
    )

    # Lift analysis
    lift_table = Evaluator.compute_lift_table(y_test.values, y_test_pred)

    # Cumulative gains chart
    Evaluator.plot_cumulative_gains(y_test.values, y_test_pred)

    # Step 7: Export top N members for outreach
    logger.info("STEP 7: EXPORTING TOP N MEMBERS FOR OUTREACH")

    # Get member IDs from test set
    test_member_ids = feature_data.loc[split_result.test_mask, 'member_id'].values

    # Export top N
    outreach_df = export_top_n_outreach(
        member_ids=test_member_ids,
        churn_probabilities=y_test_pred,
        n=TOP_N_OUTREACH,
        output_path="outputs/top_n_outreach.csv"
    )

    # Final summary
    print(f"\n{'#' * 60}")
    print(f"{'PIPELINE COMPLETE':^60}")
    print(f"{'#' * 60}")
    print(f"\nKey Results:")
    print(f"  • Baseline AUC:     {baseline_auc:.4f}")
    print(f"  • Model ROC-AUC:    {test_metrics['roc_auc']:.4f}")
    print(f"  • Improvement:      {test_metrics['roc_auc'] - baseline_auc:+.4f}")
    print(f"  • Top N outreach:   {TOP_N_OUTREACH:,} members")
    print(f"\nOutputs:")
    print(f"{'#' * 60}\n")

    logger.info("PIPELINE COMPLETE")

    return {
        'baseline_auc': baseline_auc,
        'test_metrics': test_metrics,
        'lift_table': lift_table,
        'outreach_df': outreach_df,
        'model': trainer
    }


if __name__ == "__main__":
    results = main()
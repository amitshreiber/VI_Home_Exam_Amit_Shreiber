"""
DataProcessor: Join and aggregate behavioral data to member level
"""

import pandas as pd
from typing import Dict, Optional
from config import PRIORITY_ICD_CODES, CONTENT_THEMES
from loguru import logger


class DataProcessor:
    """Process and aggregate data to member level."""

    # =========================================================
    # 0) INITIALIZATION
    # =========================================================
    def __init__(self, observation_end_date: pd.Timestamp):
        self._observation_end = observation_end_date

    # =========================================================
    # 1) PUBLIC ENTRYPOINT
    # =========================================================
    def process(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Create dataset aggregated by member_id with all aggregated features.

        Args:
            data: Dictionary with keys: churn_labels, web_visits, app_usage, claims

        Returns:
            DataFrame with one row per member_id
        """
        logger.info("Processing data to member level")

        # Member base: labels + signup + outreach
        base = data["churn_labels"][
            ["member_id", "signup_date", "churn", "outreach"]
        ].copy()

        # Aggregate each source to member level
        web_features = self._aggregate_web_visits(data["web_visits"])
        app_features = self._aggregate_app_usage(data["app_usage"])
        claims_features = self._aggregate_claims(data["claims"])

        # Merge horizontally
        result = base
        result = result.merge(web_features, on="member_id", how="left")
        result = result.merge(app_features, on="member_id", how="left")
        result = result.merge(claims_features, on="member_id", how="left")

        result = self._handle_missing_values(result)

        logger.info(f"Created dataset aggregated by member_id: {result.shape}")
        logger.info(f"  - Features: {result.shape[1] - 1}")  # excluding member_id
        return result

    # =========================================================
    # 2) AGGREGATIONS (WEB / APP / CLAIMS)
    # =========================================================
    def _aggregate_web_visits(self, web: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate web visit data per member.
        Features:
          - Visit counts (total, uniques)
          - Early vs late activity counts
          - Engagement span (days)
          - Usage intensity (morning/midday/evening/weekend, active days)
          - Theme affinity counts
        """

        filtered_web = self.filter_data_after_observation_end(
            web, "web data", "timestamp"
        )

        web_basic = self._basic_aggregations(
            filtered_web,
            time_column="timestamp",
            member_column="member_id",
            count_columns={"url": "nunique", "title": "nunique"},
            rename={
                "timestamp_min": "first_web_visit",
                "timestamp_max": "last_web_visit",
                "timestamp_count": "web_visit_count",
                "url_nunique": "unique_urls",
                "title_nunique": "unique_titles",
            },
        )
        web_trend = self._early_late_counts(
            filtered_web,
            time_column="timestamp",
            member_column="member_id",
            early_name="web_early_period_visits",
            late_name="web_late_period_visits",
        )
        web_span = self._add_engagement_span(
            first_last_dataset=web_basic[
                ["member_id", "first_web_visit", "last_web_visit"]
            ],
            first_event_column="first_web_visit",
            last_event_column="last_web_visit",
            span_name="web_engagement_span_days",
        )
        web_usage = self._usage_intensity(
            dataset=filtered_web,
            member_column="member_id",
            time_column="timestamp",
            morning_column="web_morning_visits",
            midday_column="web_midday_visits",
            evening_column="web_evening_visits",
            weekend_column="web_weekend_visits",
            active_days_column="web_active_days",
        )
        web_themes = self._web_theme_counts(filtered_web)

        web_agg = (
            web_basic.merge(web_trend, on="member_id", how="left")
            .merge(web_span, on="member_id", how="left")
            .merge(web_usage, on="member_id", how="left")
            .merge(web_themes, on="member_id", how="left")
        )
        return web_agg

    def _aggregate_app_usage(self, app: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate app usage data per member.
        Features:
          - Session counts, first/last session
          - Early vs late activity counts
          - Engagement span (days)
          - Usage intensity (morning/midday/evening/weekend, active days)
        """
        filtered_app = self.filter_data_after_observation_end(
            app, "app data", "timestamp"
        )

        app_basic = self._basic_aggregations(
            filtered_app,
            time_column="timestamp",
            member_column="member_id",
            count_columns=None,
            rename={
                "timestamp_min": "first_app_session",
                "timestamp_max": "last_app_session",
                "timestamp_count": "app_session_count",
            },
        )
        app_trend = self._early_late_counts(
            filtered_app,
            time_column="timestamp",
            member_column="member_id",
            early_name="app_early_period_sessions",
            late_name="app_late_period_sessions",
        )
        app_span = self._add_engagement_span(
            first_last_dataset=app_basic[
                ["member_id", "first_app_session", "last_app_session"]
            ],
            first_event_column="first_app_session",
            last_event_column="last_app_session",
            span_name="app_engagement_span_days",
        )
        app_usage = self._usage_intensity(
            dataset=filtered_app,
            member_column="member_id",
            time_column="timestamp",
            morning_column="app_morning_sessions",
            midday_column="app_midday_sessions",
            evening_column="app_evening_sessions",
            weekend_column="app_weekend_sessions",
            active_days_column="app_active_days",
        )

        app_agg = (
            app_basic.merge(app_trend, on="member_id", how="left")
            .merge(app_span, on="member_id", how="left")
            .merge(app_usage, on="member_id", how="left")
        )
        return app_agg

    def _aggregate_claims(self, claims: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate claims data per member.
        Features:
          - Diagnosis first/last dates, total and unique diagnoses
          - Priority condition flags (E11.9, I10, Z71.3) and count
        """
        filtered_claims = self.filter_data_after_observation_end(
            claims, "claims data", "diagnosis_date"
        )

        claims_basic = self._basic_aggregations(
            filtered_claims,
            time_column="diagnosis_date",
            member_column="member_id",
            count_columns={"icd_code": "count"},
            rename={
                "diagnosis_date_min": "first_diagnosis",
                "diagnosis_date_max": "last_diagnosis",
                "diagnosis_date_count": "total_diagnoses",
                "icd_code_count": "diagnosis_events",
            },
        )
        icd_nunique = (
            filtered_claims.groupby("member_id")["icd_code"]
            .nunique()
            .rename("unique_diagnoses")
        )
        merged_claims = claims_basic.merge(icd_nunique, on="member_id", how="left")

        for icd_code, name in PRIORITY_ICD_CODES.items():
            ids = filtered_claims.loc[
                filtered_claims["icd_code"] == icd_code, "member_id"
            ].unique()
            merged_claims[f"has_{name}"] = (
                merged_claims["member_id"].isin(ids).astype(int)
            )
        priority_columns = [f"has_{name}" for name in PRIORITY_ICD_CODES.values()]
        merged_claims["priority_conditions_count"] = merged_claims[
            priority_columns
        ].sum(axis=1)

        return merged_claims

    # =========================================================
    # 3) GLOBAL NA POLICY (APPLIED AFTER MERGE)
    # =========================================================
    def _handle_missing_values(self, dataset: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values
        Strategy:
          - Count features: fill with 0
          - Boolean features: fill with 0
          - Spans (days): fill with 0
        """
        theme_columns = [
            column
            for column in dataset.columns
            if any(theme in column for theme in CONTENT_THEMES.keys())
        ]
        if theme_columns:
            dataset[theme_columns] = dataset[theme_columns].fillna(0)

        count_columns = [
            # web
            "web_visit_count",
            "unique_urls",
            "unique_titles",
            "web_early_period_visits",
            "web_late_period_visits",
            "web_morning_visits",
            "web_midday_visits",
            "web_evening_visits",
            "web_weekend_visits",
            "web_active_days",
            # app
            "app_session_count",
            "app_early_period_sessions",
            "app_late_period_sessions",
            "app_morning_sessions",
            "app_midday_sessions",
            "app_evening_sessions",
            "app_weekend_sessions",
            "app_active_days",
            # claims
            "total_diagnoses",
            "unique_diagnoses",
            "priority_conditions_count",
        ]
        for column in count_columns:
            if column in dataset.columns:
                dataset[column] = dataset[column].fillna(0).astype(int)

        span_columns = ["web_engagement_span_days", "app_engagement_span_days"]
        for column in span_columns:
            if column in dataset.columns:
                dataset[column] = dataset[column].fillna(0).astype(int)

        bool_columns = [col for col in dataset.columns if col.startswith("has_")]
        if bool_columns:
            dataset[bool_columns] = dataset[bool_columns].fillna(0).astype(int)

        return dataset

    # =========================================================
    # 4) GENERIC HELPERS (AGG/COUNTS/SPAN/USAGE)
    # =========================================================
    def _basic_aggregations(
        self,
        dataset: pd.DataFrame,
        *,
        time_column: str,
        member_column: str,
        count_columns: Optional[Dict[str, str]],
        rename: Optional[Dict[str, str]],
    ) -> pd.DataFrame:
        """
        Generic by-member basic aggregations:
          - {time_column}: min / max / count
          - count_columns: additional group-bys (e.g., url nunique)
          - rename: optional mapping for cleaner feature names
        """
        group = dataset.groupby(member_column)

        time_stats = group[time_column].agg(["min", "max", "count"]).reset_index()
        time_stats = time_stats.rename(
            columns={
                "min": f"{time_column}_min",
                "max": f"{time_column}_max",
                "count": f"{time_column}_count",
            }
        )
        result = time_stats

        if count_columns:
            for column, how in count_columns.items():
                extra = group[column].agg(how).rename(f"{column}_{how}")
                result = result.merge(extra, on=member_column, how="left")

        if rename:
            result = result.rename(columns=rename)

        return result

    def _early_late_counts(
        self,
        dataset: pd.DataFrame,
        *,
        time_column: str,
        member_column: str,
        early_name: str,
        late_name: str,
    ) -> pd.DataFrame:
        """Count events in early vs late halves of the window."""
        midpoint = (
            dataset[time_column].min()
            + (dataset[time_column].max() - dataset[time_column].min()) / 2
        )
        early = (
            dataset[dataset[time_column] <= midpoint]
            .groupby(member_column)
            .size()
            .rename(early_name)
        )
        late = (
            dataset[dataset[time_column] > midpoint]
            .groupby(member_column)
            .size()
            .rename(late_name)
        )
        merged_data = (
            early.to_frame().merge(late, on=member_column, how="outer").reset_index()
        )
        return merged_data

    def _add_engagement_span(
        self,
        *,
        first_last_dataset: pd.DataFrame,
        first_event_column: str,
        last_event_column: str,
        span_name: str,
    ) -> pd.DataFrame:
        """
        Engagement span only (days between last and first event).
        Recency is computed in FeatureEngineer relative to a single global observation_end.
        """
        gaps = first_last_dataset.copy()
        gaps[span_name] = (gaps[last_event_column] - gaps[first_event_column]).dt.days
        return gaps[["member_id", span_name]]

    def _usage_intensity(
        self,
        dataset: pd.DataFrame,
        *,
        member_column: str,
        time_column: str,
        morning_column: str,
        midday_column: str,
        evening_column: str,
        weekend_column: str,
        active_days_column: str,
    ) -> pd.DataFrame:
        """
        Generic helper to compute usage intensity features:
          - morning (06:00–11:59), midday (12:00–17:59), evening (18:00–23:59)
          - weekend (Sat/Sun), active_days (distinct dates with at least one event)
        """
        dataset = dataset.copy()
        dataset["hour"] = dataset[time_column].dt.hour
        dataset["is_weekend"] = (
            dataset[time_column].dt.dayofweek.isin([5, 6]).astype(int)
        )

        morning = (
            dataset[dataset["hour"].between(6, 11)]
            .groupby(member_column)
            .size()
            .rename(morning_column)
        )
        midday = (
            dataset[dataset["hour"].between(12, 17)]
            .groupby(member_column)
            .size()
            .rename(midday_column)
        )
        evening = (
            dataset[dataset["hour"].between(18, 23)]
            .groupby(member_column)
            .size()
            .rename(evening_column)
        )
        weekend = (
            dataset[dataset["is_weekend"] == 1]
            .groupby(member_column)
            .size()
            .rename(weekend_column)
        )
        active_days = (
            dataset.groupby(member_column)[time_column]
            .apply(lambda x: x.dt.date.nunique())
            .rename(active_days_column)
        )

        merged_data = (
            morning.to_frame()
            .merge(midday, on=member_column, how="outer")
            .merge(evening, on=member_column, how="outer")
            .merge(weekend, on=member_column, how="outer")
            .merge(active_days, on=member_column, how="outer")
            .reset_index()
        )
        return merged_data

    def filter_data_after_observation_end(
        self, dataset: pd.DataFrame, dataset_name: str, timestamp_column: str
    ) -> pd.DataFrame:
        rows_before_filtering = len(dataset)
        filtered_dataset = dataset.loc[
            dataset[timestamp_column] <= self._observation_end
        ]

        logger.info(
            f"Before filtering data after observation end date = {self._observation_end},"
            f" {dataset_name}  has {rows_before_filtering} rows, "
            f"after filtering, it has {len(filtered_dataset)} rows"
        )

        return filtered_dataset

    # =========================================================
    # 5) WEB HELPERS
    # =========================================================
    def _web_theme_counts(self, web: pd.DataFrame) -> pd.DataFrame:
        """Per-theme visit counts from title/description keyword matches"""
        merged_data = pd.DataFrame({"member_id": web["member_id"].unique()})

        for theme, keywords in CONTENT_THEMES.items():
            pattern = "|".join(keywords)  # regex OR across keywords
            hits = (
                web[
                    web["title"].str.contains(pattern, case=False, na=False)
                    | web["description"].str.contains(pattern, case=False, na=False)
                ]
                .groupby("member_id")
                .size()
                .rename(f"{theme}_visits")
            )
            merged_data = merged_data.merge(hits, on="member_id", how="left")

        return merged_data

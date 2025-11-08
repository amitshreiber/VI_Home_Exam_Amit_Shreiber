import numpy as np
import pandas as pd
from loguru import logger


class FeatureEngineer:
    # =========================================================
    # 0) INITIALIZATION
    # =========================================================
    def __init__(self, observation_end_date: pd.Timestamp):
        self._observation_end_date = observation_end_date

    # =========================================================
    # 1) PUBLIC API
    # =========================================================
    def create_features(self, aggregated_data: pd.DataFrame) -> pd.DataFrame:
        """
        Applies all feature engineering transformations sequentially
        """
        transformation_steps = [
            self._ensure_dates_variables,
            self._add_recency_features,
            self._add_cross_channel_recency,
            self._add_signup_delta_features,
            self._add_per_period_rates,
            self._add_time_shares,
            self._add_trend_features,
            self._add_cross_channel_composites,
            self._add_lifecycle_stages,
            self._add_content_diversity,
            self._add_composite_risk_flags,
        ]

        initial_columns_amount = len(aggregated_data.columns)

        # Apply all transformations in sequence
        transformed_data = aggregated_data.copy()
        for step in transformation_steps:
            transformed_data = step(transformed_data)

        features_added = len(transformed_data.columns) - initial_columns_amount
        logger.info(f"Features added: {features_added}")

        return transformed_data

    # =========================================================
    # 2) HIGH-LEVEL PIPELINE STEPS (CALLED BY create_features)
    # =========================================================
    def _add_recency_features(self, data: pd.DataFrame) -> pd.DataFrame:
        recency_specs = [
            ("signup_date", "days_since_signup"),
            ("last_web_visit", "days_since_last_web_visit"),
            ("first_web_visit", "days_since_first_web_visit"),
            ("last_app_session", "days_since_last_app_session"),
            ("first_app_session", "days_since_first_app_session"),
            ("last_diagnosis", "days_since_last_diagnosis"),
            ("first_diagnosis", "days_since_first_diagnosis"),
        ]
        for date_column, new_column in recency_specs:

            if date_column in data.columns:
                data[new_column] = (
                        self._observation_end_date - data[date_column]
                ).dt.days
            else:
                logger.warning(f"Column {date_column} not found in data.")

        return data

    def _add_cross_channel_recency(self, data: pd.DataFrame) -> pd.DataFrame:
        cols = [c for c in ["last_web_visit", "last_app_session"] if c in data.columns]

        if len(cols) == 0:
            return data

        if len(cols) < 2:
            logger.warning(
                "Missing one of the activity columns for cross-channel recency."
            )
        most_recent = data[cols].max(axis=1)  # row-wise max = most recent timestamp
        data["days_since_any_activity"] = (
                self._observation_end_date - most_recent
        ).dt.days
        return data

    def _add_signup_delta_features(self, data: pd.DataFrame) -> pd.DataFrame:
        if "signup_date" not in data.columns:
            raise ValueError("signup_date column not found in data.")

        if "first_web_visit" in data.columns:
            data["days_from_signup_to_first_web"] = (
                data["first_web_visit"] - data["signup_date"]
            ).dt.days
        else:
            logger.warning("first_web_visit column not found in data.")

        if "first_app_session" in data.columns:
            data["days_from_signup_to_first_app"] = (
                data["first_app_session"] - data["signup_date"]
            ).dt.days
        else:
            logger.warning("first_app_session column not found in data.")

        return data

    def _add_per_period_rates(self, data: pd.DataFrame) -> pd.DataFrame:
        steps = [
            self._ensure_safe_denominators,
            self._add_per_day_rates,
            self._add_per_week_rates,
        ]

        transformed_data = data
        for step in steps:
            transformed_data = step(transformed_data)

        return transformed_data

    def _add_time_shares(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Adds share features (count / total) for web & app time partitions.
        """
        data = data.copy()

        # Web: uses web_visit_count as denominator
        web_parts = {
            "morning": "web_morning_visits",
            "midday": "web_midday_visits",
            "evening": "web_evening_visits",
            "weekend": "web_weekend_visits",
        }
        updated_data_web_features = self._add_channel_time_shares(
            data,
            total_col="web_visit_count",
            parts=web_parts,
            prefix="web",
        )

        # App: uses app_session_count as denominator
        app_parts = {
            "morning": "app_morning_sessions",
            "midday":  "app_midday_sessions",
            "evening": "app_evening_sessions",
            "weekend": "app_weekend_sessions",
        }
        updated_data_web_app_features = self._add_channel_time_shares(
            updated_data_web_features,
            total_col="app_session_count",
            parts=app_parts,
            prefix="app",
        )

        return updated_data_web_app_features

    def _add_trend_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Adds change / pct_change / declining flags for web & app
        """
        trend_data = data.copy()

        # Web early/late trend
        trend_data = self._add_channel_trend_features(
            trend_data,
            early_column="web_early_period_visits",
            late_column="web_late_period_visits",
            prefix="web",
        )

        # App early/late trend
        trend_data = self._add_channel_trend_features(
            trend_data,
            early_column="app_early_period_sessions",
            late_column="app_late_period_sessions",
            prefix="app",
        )

        return trend_data

    def _add_cross_channel_composites(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds engagement presence flags, multimodal flag, ratios, and dormancy flags.
        Assumes days_since_any_activity exists from _add_cross_channel_recency.
        """
        out = df.copy()

        # Presence flags
        out["has_web_activity"] = (out.get("web_visit_count", 0) > 0).astype(int)
        out["has_app_activity"] = (out.get("app_session_count", 0) > 0).astype(int)
        out["has_any_activity"] = (
            (out["has_web_activity"] + out["has_app_activity"]) > 0
        ).astype(int)
        out["is_multimodal_user"] = (
            (out["has_web_activity"] & out["has_app_activity"]) == 1
        ).astype(int)

        # Ratios & dormancy
        if {"web_visit_count", "app_session_count"} <= set(out.columns):
            out["web_to_app_ratio"] = self._safe_div(
                out["web_visit_count"], out["app_session_count"]
            )
        if "days_since_any_activity" in out.columns:
            out["dormant_30d"] = (out["days_since_any_activity"] >= 30).astype(int)

        return out

    # =========================================================
    # 3) CHANNEL-SPECIFIC HELPERS
    # =========================================================
    def _add_channel_time_shares(
        self,
        df: pd.DataFrame,
        *,
        total_col: str,
        parts: dict,
        prefix: str,
    ) -> pd.DataFrame:
        """
        Generic helper: for a given channel, add time-of-day/weekend shares.

        Example:
          total_col = "web_visit_count"
          parts = {"morning": "web_morning_visits", ...}
          prefix = "web"

        Produces columns like:
          web_morning_share = web_morning_visits / web_visit_count
          web_midday_share  = web_midday_visits  / web_visit_count
          ...
        """
        out = df.copy()

        if total_col not in out.columns:
            logger.warning(f"Column {total_col} not found in data.")
            return out

        for part_name, count_col in parts.items():
            if count_col in out.columns:
                out[f"{prefix}_{part_name}_share"] = self._safe_div(
                    out[count_col].fillna(0),
                    out[total_col],
                )
            else:
                logger.warning(f"Column {count_col} not found in data.")

        return out

    def _add_channel_trend_features(
        self,
        data: pd.DataFrame,
        *,
        early_column: str,
        late_column: str,
        prefix: str,
    ) -> pd.DataFrame:
        """
        Generic helper to add trend features for a single channel.

        For given early/late columns and a prefix, produces:
          - {prefix}_activity_change
          - {prefix}_activity_pct_change
          - {prefix}_engagement_declining
        """
        trend_data = data.copy()

        required_columns = {early_column, late_column}
        if not required_columns.issubset(trend_data.columns):
            logger.warning(f"{early_column}, {late_column} not in data.")
            return trend_data

        change_column_name = f"{prefix}_activity_change"
        pct_change_column_name = f"{prefix}_activity_pct_change"
        declining_flag_column_name = f"{prefix}_engagement_declining"

        # Absolute change: late - early
        trend_data[change_column_name] = (
            trend_data[late_column] - trend_data[early_column]
        )

        # Percentage change: change / early (with safe division and zero handling)
        activity_baseline = trend_data[early_column].replace(0, pd.NA)
        trend_data[pct_change_column_name] = self._safe_div(
            trend_data[change_column_name], activity_baseline
        ).fillna(0)

        # Declining flag: 1 if activity decreased
        trend_data[declining_flag_column_name] = (
            trend_data[change_column_name] < 0
        ).astype(int)

        return trend_data

    # =========================================================
    # 4) RATE / NORMALIZATION UTILITIES
    # =========================================================
    def _add_per_day_rates(self, data: pd.DataFrame) -> pd.DataFrame:
        if {"web_visit_count", "web_active_days"} <= set(data.columns):
            data["web_visits_per_active_day"] = self._safe_div(
                data["web_visit_count"], data["web_active_days"]
            )
        else:
            logger.warning("web_visit_count or web_active_days not found")

        if {"app_session_count", "app_active_days"} <= set(data.columns):
            data["app_sessions_per_active_day"] = self._safe_div(
                data["app_session_count"], data["app_active_days"]
            )
        else:
            logger.warning("app_session_count or app_active_days not found")

        return data

    def _add_per_week_rates(self, data: pd.DataFrame) -> pd.DataFrame:
        if {"web_visit_count", "web_engagement_span_days"} <= set(data.columns):
            data["web_visits_per_week"] = self._per_week(
                data["web_visit_count"], data["web_engagement_span_days"]
            )
        else:
            logger.warning("web_visit_count or web_engagement_span_days not found")

        if {"app_session_count", "app_engagement_span_days"} <= set(data.columns):
            data["app_sessions_per_week"] = self._per_week(
                data["app_session_count"], data["app_engagement_span_days"]
            )
        else:
            logger.warning("app_session_count or app_engagement_span_days not found")
        return data

    @staticmethod
    def _safe_div(a: pd.Series, b: pd.Series, default: float = 0.0) -> pd.Series:
        num, den = FeatureEngineer._ensure_numeric_values(a, b)
        out = num / den
        out = out.replace([np.inf, -np.inf], np.nan)

        return out.fillna(default)

    @staticmethod
    def _per_week(visit_count: pd.Series, span_days: pd.Series) -> pd.Series:
        """
        Safe per-week rate: counts / (span_days / 7).
        - converts inputs to numeric
        - Treats span_days <= 0 as missing
        - Cleans infinities
        - Returns nullable float dtype (Float64) so pd.NA is allowed
        """
        visit_count, span_days = FeatureEngineer._ensure_numeric_values(
            visit_count, span_days
        )
        weeks = span_days / 7.0

        weeks = weeks.where(weeks > 0)
        out = FeatureEngineer._safe_div(visit_count, weeks)
        return out.astype("Float64")

    # =========================================================
    # 5) DATETIME & NUMERIC SAFETY UTILITIES
    # =========================================================
    def _ensure_dates_variables(self, data: pd.DataFrame) -> pd.DataFrame:
        for column in [
            "signup_date",
            "first_web_visit",
            "last_web_visit",
            "first_app_session",
            "last_app_session",
            "first_diagnosis",
            "last_diagnosis",
        ]:
            if column in data.columns:
                if not pd.api.types.is_datetime64_any_dtype(data[column]):
                    logger.warning(f"Column {column} is not a datetime64 dtype")
                    data[column] = pd.to_datetime(data[column], errors="coerce")
            else:
                logger.warning(f"Column {column} is not present in the data.")
        return data

    def _ensure_safe_denominators(self, data: pd.DataFrame) -> pd.DataFrame:
        for column in [
            "web_visit_count",
            "app_session_count",
            "web_active_days",
            "app_active_days",
        ]:
            data[column] = data.get(column, 0).fillna(0)
        return data

    @classmethod
    def _ensure_numeric_values(cls, a: pd.Series, b: pd.Series):
        a = pd.to_numeric(a, errors="coerce")
        b = pd.to_numeric(b, errors="coerce")
        return a, b

    # =========================================================
    # 6) ADDITIONAL FEATURES
    # =========================================================
    def _add_lifecycle_stages(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Add tenure-based lifecycle stage indicators.
        """
        out = data.copy()
        average_days_per_month = round(365.25 / 12, 2)

        if "days_since_signup" in out.columns:
            out["is_very_new"] = (out["days_since_signup"] < 30).astype(int)
            out["is_new"] = (out["days_since_signup"] < 90).astype(int)
            out["is_established"] = (out["days_since_signup"] >= 180).astype(int)
            out["tenure_months"] = out["days_since_signup"] / average_days_per_month
        else:
            logger.warning("days_since_signup not found for lifecycle stages")

        return out

    def _add_content_diversity(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Add content engagement diversity metrics.
        """
        out = data.copy()

        # Web content diversity
        if {"unique_urls", "web_visit_count"} <= set(out.columns):
            out["web_content_diversity"] = self._safe_div(
                out["unique_urls"], out["web_visit_count"]
            )

        # Title diversity
        if {"unique_titles", "web_visit_count"} <= set(out.columns):
            out["web_title_diversity"] = self._safe_div(
                out["unique_titles"], out["web_visit_count"]
            )

        return out

    def _add_composite_risk_flags(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Add composite risk indicators combining multiple signals.
        These high-level flags capture complex churn patterns.
        """
        out = data.copy()

        # Multiple dormancy thresholds (more granular than just 30d)
        if "days_since_any_activity" in out.columns:
            out["is_dormant_7d"] = (out["days_since_any_activity"] > 7).astype(int)
            out["is_dormant_14d"] = (out["days_since_any_activity"] > 14).astype(int)
            out["is_highly_dormant"] = (out["days_since_any_activity"] > 21).astype(int)

        # Recent diagnosis flag (clinical engagement signal)
        if "days_since_last_diagnosis" in out.columns:
            out["has_recent_diagnosis"] = (
                out["days_since_last_diagnosis"] <= 30
            ).astype(int)

        # High-risk combination: new member + dormant
        if {"is_new", "is_dormant_7d"} <= set(out.columns):
            out["new_and_dormant"] = (
                (out["is_new"] == 1) & (out["is_dormant_7d"] == 1)
            ).astype(int)

        # Engagement pattern flags
        if {"web_engagement_declining", "app_engagement_declining"} <= set(out.columns):
            out["all_channels_declining"] = (
                (out["web_engagement_declining"] == 1)
                & (out["app_engagement_declining"] == 1)
            ).astype(int)

        return out

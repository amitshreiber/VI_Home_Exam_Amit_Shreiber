
from pathlib import Path
from typing import Dict
import pandas as pd
from loguru import logger


class DataLoader:

    def __init__(self, data_dir: str = "data"):
        """
        Initialize DataLoader.
        
        Args:
            data_dir: Directory containing CSV files
        """
        self.data_dir = Path(data_dir)
        
    def load_all(self) -> Dict[str, pd.DataFrame]:
        """
        Load all datasets with appropriate parsing.
        
        Returns:
            Dictionary with keys: churn_labels, web_visits, app_usage, claims
        """
        print("Loading datasets...")
        
        data = {
            'churn_labels': pd.read_csv(
                self.data_dir / 'churn_labels.csv',
                parse_dates=['signup_date']
            ),
            'web_visits': pd.read_csv(
                self.data_dir / 'web_visits.csv',
                parse_dates=['timestamp']
            ),
            'app_usage': pd.read_csv(
                self.data_dir / 'app_usage.csv',
                parse_dates=['timestamp']
            ),
            'claims': pd.read_csv(
                self.data_dir / 'claims.csv',
                parse_dates=['diagnosis_date']
            )
        }
        
        print(f"Loaded {len(data['churn_labels'])} members")
        print(f"  - Web visits: {len(data['web_visits']):,} records")
        print(f"  - App sessions: {len(data['app_usage']):,} records")
        print(f"  - Claims: {len(data['claims']):,} records")
        
        return data
    
    def validate_data(self, data: Dict[str, pd.DataFrame]) -> None:
        """
        Perform basic validation checks.
        
        Args:
            data: Dictionary of loaded dataframes
        """
        logger.info("Validating data")
        
        # Check for missing member_ids
        for name, df in data.items():
            if 'member_id' not in df.columns:
                raise ValueError(f"{name} missing member_id column")
        
        # Check date ranges
        web_range = (data['web_visits']['timestamp'].min(), 
                     data['web_visits']['timestamp'].max())
        app_range = (data['app_usage']['timestamp'].min(),
                     data['app_usage']['timestamp'].max())
        
        logger.info(f"Web visits range: {web_range[0]} to {web_range[1]}")
        logger.info(f"App usage range: {app_range[0]} to {app_range[1]}")
        logger.info(f"Observation window: {(web_range[1] - web_range[0]).days} days")
        
        # Check churn distribution
        churn_rate = data['churn_labels']['churn'].mean()
        logger.info(f"\nChurn rate: {churn_rate:.2%}")
        
        logger.info("Validation complete.")




    def get_time_now(self, data: Dict[str, pd.DataFrame]) -> pd.Timestamp:
        """Calculate observation end date from actual data."""
        time_now = max(
            data['web_visits']['timestamp'].max(),
            data['app_usage']['timestamp'].max(),
            data['claims']['diagnosis_date'].max()
        )

        logger.info(f"Time Now (T_NOW): {time_now}")

        return time_now
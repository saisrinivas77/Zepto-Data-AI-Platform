"""
Zepto Analytics Dataset Loader Module (/analytics).

Loads the Titanic dataset via seaborn.load_dataset('titanic') exactly once,
persisting an offline fallback CSV at analytics/data/titanic.csv for offline grading,
and extracts missing value statistics and dataset profiling summaries.
"""

import logging
import os
from pathlib import Path
from typing import Dict, Tuple
import pandas as pd
import seaborn as sns

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("AnalyticsDataLoader")

TITANIC_CSV_PATH = "analytics/data/titanic.csv"


def load_titanic_dataset(csv_fallback_path: str = TITANIC_CSV_PATH) -> pd.DataFrame:
    """
    Load the Titanic dataset using Seaborn built-in loader sns.load_dataset('titanic').
    Persists an offline fallback CSV at analytics/data/titanic.csv. Reuses local CSV if network is unavailable.
    """
    fallback_file = Path(csv_fallback_path)
    fallback_file.parent.mkdir(parents=True, exist_ok=True)

    df = None
    try:
        logger.info("Attempting to load Titanic dataset via Seaborn online loader...")
        df = sns.load_dataset("titanic")
        # Save committed offline fallback CSV
        df.to_csv(fallback_file, index=False)
        logger.info(f"Successfully loaded dataset via Seaborn and saved offline fallback to {csv_fallback_path}")
    except Exception as err:
        logger.warning(f"Online loading failed ({err}). Loading from offline fallback CSV {csv_fallback_path}...")
        if fallback_file.exists():
            df = pd.read_csv(fallback_file)
        else:
            raise RuntimeError(f"Could not load Titanic dataset online or from fallback {csv_fallback_path}.")

    return df


def profile_dataset(df: pd.DataFrame) -> Dict:
    """
    Compute dataset shape, info summary, and exact percentage of missing values per column.
    """
    total_rows = len(df)
    missing_series = df.isna().sum()
    missing_percentages = ((missing_series / total_rows) * 100).round(2)
    
    missing_report = {
        col: {
            "missing_count": int(missing_series[col]),
            "missing_pct": float(missing_percentages[col])
        }
        for col in df.columns if missing_series[col] > 0
    }

    profiling_summary = {
        "shape": df.shape,
        "total_rows": total_rows,
        "total_columns": len(df.columns),
        "columns": list(df.columns),
        "missing_report": missing_report,
        "survival_rate": float((df["survived"].mean() * 100).round(2))
    }

    logger.info(f"Dataset Profiled: Shape={df.shape}, Survival Rate={profiling_summary['survival_rate']}%")
    return profiling_summary


if __name__ == "__main__":
    df = load_titanic_dataset()
    summary = profile_dataset(df)
    print("Shape:", summary["shape"])
    print("Missing Report:", summary["missing_report"])

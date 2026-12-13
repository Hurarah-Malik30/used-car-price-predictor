"""Feature engineering for the used car price predictor.

Row-level transformations only: each row is computed from its own values,
so this is safe to run before the train/test split and at prediction time.
"""

import numpy as np
import pandas as pd

SCRAPE_YEAR = 2022  # data was scraped around 2022; ages are relative to it

TARGET = "log_price"
NUMERIC = ["age", "mileage", "km_per_year", "engine"]
FLAGS = ["is_imported", "year_missing", "mileage_missing"]
CATEGORICAL = ["make_model", "make", "body", "transmission",
               "fuel", "color", "city", "registered"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with engineered features added."""
    df = df.copy()

    df["age"] = SCRAPE_YEAR - df["year"]
    df["km_per_year"] = df["mileage"] / df["age"].clip(lower=1)
    df["make_model"] = df["make"] + " " + df["model"]

    df["year_missing"] = df["year"].isna().astype(int)
    df["mileage_missing"] = df["mileage"].isna().astype(int)

    if "price" in df.columns:
        df[TARGET] = np.log(df["price"])

    return df
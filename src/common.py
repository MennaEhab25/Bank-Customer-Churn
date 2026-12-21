"""Shared helpers for the Bank Customer Churn project.

Keep this file short: load the data, add a few simple features,
split the data, and build the preprocessing pipeline.
Every notebook and the app use these same helpers.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "Churn_Modelling.csv"
SEED = 42

ID_COLS = ["RowNumber", "CustomerId", "Surname"]
CAT_COLS = ["Geography", "Gender"]

# All columns a user can enter (no IDs, no targets)
RAW_COLUMNS = [
    "CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
    "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary",
]


def load_data():
    """Read the CSV and drop the ID columns (never model inputs)."""
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=ID_COLS)
    return df


def make_features(df):
    """Add 2 simple features. Each one has one clear meaning.

    NOTE: no feature here is made from a target. In particular we do NOT
    add a 'balance is zero' flag: it is made from Balance itself, so it
    would leak the regression target into the inputs.
    """
    df = df.copy()
    # Products per year with the bank (more products in less time)
    df["products_per_year"] = df["NumOfProducts"] / (df["Tenure"] + 1)
    # 1 = customer is 60 or older
    df["is_senior"] = (df["Age"] >= 60).astype(int)
    return df


def feature_lists(df):
    """Return (numeric columns, categorical columns) for a dataframe."""
    cat = [c for c in CAT_COLS if c in df.columns]
    num = [c for c in df.columns if c not in cat]
    return num, cat


def split_data(df, test_size=0.2):
    """Stratified random split. No dates exist, so no time-aware split.

    We stratify by Exited so train and test keep the same 20% churn rate.
    """
    train, test = train_test_split(
        df, test_size=test_size, random_state=SEED, stratify=df["Exited"]
    )
    return train, test


def build_preprocessor(num_cols, cat_cols, scaling="standard", imputer_strategy="median"):
    """Preprocessing: impute + scale numbers, one-hot encode categories.

    Fit this on the TRAIN data only, then reuse it for test and new data.
    """
    if scaling == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy=imputer_strategy)),
        ("scaler", scaler),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, num_cols),
        ("cat", categorical, cat_cols),
    ])

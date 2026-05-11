from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from imblearn.combine import SMOTEENN


def build_preprocessor(
    df: pd.DataFrame,
    *,
    target_column: str,
    categorical_columns: list[str] | tuple[str, ...] = (),
    numeric_columns: list[str] | tuple[str, ...] = (),
):
    """Creates a preprocessing transformer for mixed numeric/categorical data."""

    if not categorical_columns and not numeric_columns:
        # infer from dtypes
        inferred_cats = [c for c in df.columns if c != target_column and df[c].dtype == "object"]
        inferred_nums = [c for c in df.columns if c != target_column and c not in inferred_cats]
        categorical_columns = inferred_cats
        numeric_columns = inferred_nums

    # numeric pipeline
    numeric_pipe = (
        "num",
        __import__("sklearn.pipeline").pipeline.Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        ),
    )[1]

    # categorical pipeline
    categorical_pipe = (
        "cat",
        __import__("sklearn.pipeline").pipeline.Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        ),
    )[1]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, list(numeric_columns)),
            ("categorical", categorical_pipe, list(categorical_columns)),
        ],
        remainder="drop",
    )

    return preprocessor


def apply_smote_enn(X, y, *, random_state: int = 42):
    """Balances classes using SMOTE-ENN."""
    sampler = SMOTEENN(random_state=random_state)
    X_res, y_res = sampler.fit_resample(X, y)
    return X_res, y_res


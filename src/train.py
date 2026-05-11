from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DEFAULT_CONFIG
from src.evaluate import evaluate_binary_classifier
from src.feature_selection import mrmr_select
from src.modeling import tune_and_train_models
from src.preprocessing import apply_smote_enn, build_preprocessor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_csv", type=str, required=True)
    parser.add_argument("--k_features", type=int, default=20)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=DEFAULT_CONFIG.random_state)
    parser.add_argument("--n_iter", type=int, default=20)
    args = parser.parse_args()

    df = pd.read_csv(args.data_csv)

    target = DEFAULT_CONFIG.target_column
    if target not in df.columns:
        raise ValueError(f"target_column='{target}' not found. Available columns: {list(df.columns)}")

    y = df[target].astype(int).values
    X_df = df.drop(columns=[target])

    # split first (to avoid leakage)
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df, y, test_size=args.test_size, stratify=y, random_state=args.random_state
    )

    # preprocess
    preprocessor = build_preprocessor(
        pd.concat([X_train_df, X_test_df], axis=0),
        target_column=target,
        categorical_columns=list(DEFAULT_CONFIG.categorical_columns),
        numeric_columns=list(DEFAULT_CONFIG.numeric_columns),
    )

    X_train = preprocessor.fit_transform(X_train_df)
    X_test = preprocessor.transform(X_test_df)

    # Feature names after preprocessing
    # ColumnTransformer doesn't expose names easily without get_feature_names_out; use that if available
    if hasattr(preprocessor, "get_feature_names_out"):
        feature_names = preprocessor.get_feature_names_out().tolist()
    else:
        feature_names = [f"f{i}" for i in range(X_train.shape[1])]

    # Feature selection (mRMR)
    selected_names = mrmr_select(X_train, y_train, feature_names, k=args.k_features, random_state=args.random_state)
    selected_idx = [feature_names.index(n) for n in selected_names]

    X_train_sel = X_train[:, selected_idx]
    X_test_sel = X_test[:, selected_idx]

    # SMOTE-ENN on training only
    X_train_bal, y_train_bal = apply_smote_enn(X_train_sel, y_train, random_state=args.random_state)

    # further split training into train/valid for tuning
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_bal, y_train_bal, test_size=0.2, stratify=y_train_bal, random_state=args.random_state
    )

    best_name, best_models = tune_and_train_models(
        X_tr, y_tr, X_val, y_val, random_state=args.random_state, n_iter=args.n_iter
    )

    best_estimator = best_models[best_name]["best_estimator"]

    # evaluate on held-out test set
    metrics = evaluate_binary_classifier(best_estimator, X_test_sel, y_test)

    # Save artifacts
    artifacts_dir = Path("artifacts")
    model_dir = artifacts_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump({
        "preprocessor": preprocessor,
        "selected_idx": selected_idx,
        "selected_names": selected_names,
        "model": best_estimator,
        "best_model_name": best_name,
    }, model_dir / "best_model.joblib")

    print(f"Best model: {best_name} | Test metrics: {metrics}")


if __name__ == "__main__":
    main()


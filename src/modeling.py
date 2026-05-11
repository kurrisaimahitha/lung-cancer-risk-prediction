from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sklearn.base import BaseEstimator
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: BaseEstimator
    param_distributions: dict[str, Any]


def get_model_specs():
    specs: list[ModelSpec] = []

    specs.append(
        ModelSpec(
            name="knn",
            estimator=KNeighborsClassifier(),
            param_distributions={
                "clf__n_neighbors": [3, 5, 7, 9, 11, 15],
                "clf__weights": ["uniform", "distance"],
                "clf__metric": ["euclidean", "manhattan"],
            },
        )
    )

    # Note: probability=True needed for ROC-AUC
    specs.append(
        ModelSpec(
            name="svm",
            estimator=SVC(probability=True),
            param_distributions={
                "clf__C": [0.1, 1, 10, 100],
                "clf__kernel": ["rbf", "linear"],
                "clf__gamma": ["scale", "auto"],
            },
        )
    )

    specs.append(
        ModelSpec(
            name="rf",
            estimator=RandomForestClassifier(class_weight=None, n_jobs=-1),
            param_distributions={
                "clf__n_estimators": [200, 400, 600],
                "clf__max_depth": [None, 5, 10, 20],
                "clf__min_samples_split": [2, 5, 10],
                "clf__min_samples_leaf": [1, 2, 4],
            },
        )
    )

    specs.append(
        ModelSpec(
            name="xgb",
            estimator=XGBClassifier(
                eval_metric="logloss",
                use_label_encoder=False,
                n_jobs=-1,
            ),
            param_distributions={
                "clf__n_estimators": [200, 400, 600],
                "clf__max_depth": [3, 4, 5, 6],
                "clf__learning_rate": [0.01, 0.05, 0.1],
                "clf__subsample": [0.7, 0.9, 1.0],
                "clf__colsample_bytree": [0.7, 0.9, 1.0],
            },
        )
    )

    specs.append(
        ModelSpec(
            name="lgbm",
            estimator=LGBMClassifier(n_jobs=-1),
            param_distributions={
                "clf__n_estimators": [200, 400, 600],
                "clf__max_depth": [-1, 5, 10, 20],
                "clf__learning_rate": [0.01, 0.05, 0.1],
                "clf__num_leaves": [15, 31, 63],
                "clf__subsample": [0.7, 0.9, 1.0],
                "clf__colsample_bytree": [0.7, 0.9, 1.0],
            },
        )
    )

    return specs


def tune_and_train_models(X_train, y_train, X_valid, y_valid, *, random_state: int = 42, n_iter: int = 20):
    """Tunes hyperparameters for multiple models and returns the best by AUC."""

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    best_models = {}

    for spec in get_model_specs():
        # pipeline: keep interface consistent
        pipe = Pipeline(
            steps=[
                ("var", VarianceThreshold(threshold=0.0)),
                ("clf", spec.estimator),
            ]
        )

        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=spec.param_distributions,
            n_iter=n_iter,
            scoring="roc_auc",
            cv=cv,
            verbose=0,
            random_state=random_state,
            n_jobs=-1,
        )

        search.fit(X_train, y_train)
        best_est = search.best_estimator_

        # evaluate
        if hasattr(best_est, "predict_proba"):
            proba = best_est.predict_proba(X_valid)[:, 1]
        else:
            # fallback
            scores = best_est.decision_function(X_valid)
            proba = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)

        auc = roc_auc_score(y_valid, proba)
        best_models[spec.name] = {
            "best_estimator": best_est,
            "best_params": search.best_params_,
            "valid_auc": float(auc),
        }

    # pick overall best
    overall_best = max(best_models.items(), key=lambda kv: kv[1]["valid_auc"])
    return overall_best[0], best_models


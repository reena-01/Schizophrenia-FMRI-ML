"""
Train and compare machine-learning models for schizophrenia classification.

Input:
    data/features/ml_dataset.csv

Target:
    schizophrenia = 1
    healthy controls = 0

Method:
    Nested stratified cross-validation.

Feature selection and scaling are performed inside each training fold
through scikit-learn Pipelines to prevent data leakage.

Models:
    1. Logistic Regression
    2. Support Vector Machine
    3. Random Forest
    4. XGBoost

Evaluation metrics:
    - Balanced Accuracy
    - F1 Score
    - ROC-AUC
    - Sensitivity
    - Specificity
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


DATA_FILE = Path(
    "data/features/ml_dataset.csv"
)

RESULTS_DIR = Path(
    "results/tables"
)

RANDOM_STATE = 42

N_OUTER_SPLITS = 5
N_INNER_SPLITS = 4


def load_dataset():
    """Load features and diagnosis labels."""

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Missing dataset: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    feature_columns = [
        column
        for column in df.columns
        if column.startswith("ROI_")
    ]

    if len(feature_columns) != 3403:
        raise ValueError(
            f"Expected 3403 features, "
            f"found {len(feature_columns)}."
        )

    X = df[feature_columns].to_numpy(
        dtype=float
    )

    y = df["diagnosis_label"].to_numpy(
        dtype=int
    )

    return X, y


def sensitivity_specificity(y_true, y_pred):
    """Calculate sensitivity and specificity."""

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    return sensitivity, specificity


def create_models():
    """Create model pipelines and parameter grids."""

    models = {}

    models["Logistic Regression"] = (
        Pipeline(
            [
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "selector",
                    SelectKBest(
                        score_func=f_classif
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=5000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        {
            "selector__k": [
                25,
                50,
                100,
            ],
            "classifier__C": [
                0.01,
                0.1,
                1.0,
                10.0,
            ],
        },
    )

    models["SVM"] = (
        Pipeline(
            [
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "selector",
                    SelectKBest(
                        score_func=f_classif
                    ),
                ),
                (
                    "classifier",
                    SVC(
                        probability=True,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        {
            "selector__k": [
                25,
                50,
                100,
            ],
            "classifier__C": [
                0.01,
                0.1,
                1.0,
                10.0,
            ],
            "classifier__gamma": [
                "scale",
                "auto",
            ],
        },
    )

    models["Random Forest"] = (
        Pipeline(
            [
                (
                    "selector",
                    SelectKBest(
                        score_func=f_classif
                    ),
                ),
                (
                    "classifier",
                    RandomForestClassifier(
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        {
            "selector__k": [
                25,
                50,
                100,
            ],
            "classifier__n_estimators": [
                200,
                500,
            ],
            "classifier__max_depth": [
                None,
                5,
                10,
            ],
        },
    )

    models["XGBoost"] = (
        Pipeline(
            [
                (
                    "selector",
                    SelectKBest(
                        score_func=f_classif
                    ),
                ),
                (
                    "classifier",
                    XGBClassifier(
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        {
            "selector__k": [
                25,
                50,
                100,
            ],
            "classifier__n_estimators": [
                100,
                200,
            ],
            "classifier__max_depth": [
                2,
                3,
                5,
            ],
            "classifier__learning_rate": [
                0.03,
                0.1,
            ],
        },
    )

    return models


def evaluate_model(
    model_name,
    pipeline,
    parameter_grid,
    X,
    y,
):
    """Evaluate one model using nested cross-validation."""

    outer_cv = StratifiedKFold(
        n_splits=N_OUTER_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    inner_cv = StratifiedKFold(
        n_splits=N_INNER_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    fold_results = []

    for fold, (train_idx, test_idx) in enumerate(
        outer_cv.split(X, y),
        start=1,
    ):
        print(
            f"\n{model_name} - "
            f"Outer fold {fold}/{N_OUTER_SPLITS}"
        )

        X_train = X[train_idx]
        X_test = X[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]

        search = GridSearchCV(
            estimator=clone(pipeline),
            param_grid=parameter_grid,
            scoring="balanced_accuracy",
            cv=inner_cv,
            n_jobs=-1,
            refit=True,
        )

        search.fit(
            X_train,
            y_train,
        )

        best_model = search.best_estimator_

        y_pred = best_model.predict(
            X_test
        )

        y_probability = (
            best_model.predict_proba(X_test)[:, 1]
        )

        balanced_accuracy = (
            balanced_accuracy_score(
                y_test,
                y_pred,
            )
        )

        f1 = f1_score(
            y_test,
            y_pred,
        )

        roc_auc = roc_auc_score(
            y_test,
            y_probability,
        )

        sensitivity, specificity = (
            sensitivity_specificity(
                y_test,
                y_pred,
            )
        )

        fold_results.append(
            {
                "model": model_name,
                "fold": fold,
                "balanced_accuracy": balanced_accuracy,
                "f1": f1,
                "roc_auc": roc_auc,
                "sensitivity": sensitivity,
                "specificity": specificity,
                "best_parameters": str(
                    search.best_params_
                ),
            }
        )

        print(
            f"Balanced Accuracy: "
            f"{balanced_accuracy:.4f}"
        )
        print(
            f"F1: {f1:.4f}"
        )
        print(
            f"ROC-AUC: {roc_auc:.4f}"
        )
        print(
            f"Sensitivity: {sensitivity:.4f}"
        )
        print(
            f"Specificity: {specificity:.4f}"
        )

    return fold_results


def main():
    print("=" * 70)
    print(
        "Schizophrenia fMRI Machine-Learning Analysis"
    )
    print("=" * 70)

    X, y = load_dataset()

    print(
        f"Dataset shape: {X.shape}"
    )
    print(
        f"Schizophrenia: {(y == 1).sum()}"
    )
    print(
        f"Healthy controls: {(y == 0).sum()}"
    )

    models = create_models()

    all_results = []

    for model_name, (
        pipeline,
        parameter_grid,
    ) in models.items():

        results = evaluate_model(
            model_name,
            pipeline,
            parameter_grid,
            X,
            y,
        )

        all_results.extend(results)

    results_df = pd.DataFrame(
        all_results
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fold_output = (
        RESULTS_DIR
        / "nested_cv_results.csv"
    )

    results_df.to_csv(
        fold_output,
        index=False,
    )

    summary = (
        results_df
        .groupby("model")
        [
            [
                "balanced_accuracy",
                "f1",
                "roc_auc",
                "sensitivity",
                "specificity",
            ]
        ]
        .agg(["mean", "std"])
        .round(4)
    )

    summary_output = (
        RESULTS_DIR
        / "model_comparison.csv"
    )

    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(
        summary_output,
        index=False
    )

    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    print(summary)

    print(
        f"\nFold results saved to: "
        f"{fold_output}"
    )

    print(
        f"Model comparison saved to: "
        f"{summary_output}"
    )


if __name__ == "__main__":
    main()



"""
Covariate-adjusted nested cross-validation.

Primary features:
    - Fisher r-to-z functional connectivity

Covariates:
    - age
    - sex
    - smoking_status

Models:
    - Logistic Regression
    - SVM
    - Random Forest
    - XGBoost

Feature selection and preprocessing are performed inside
nested cross-validation to prevent data leakage.

Input:
    data/features/fisher_z_dataset.csv

Outputs:
    results/tables/covariate_nested_cv_results.csv
    results/tables/covariate_model_comparison.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)
from sklearn.svm import SVC

from xgboost import XGBClassifier


INPUT_FILE = Path(
    "data/features/fisher_z_dataset.csv"
)

RESULTS_DIR = Path(
    "results/tables"
)

N_OUTER_SPLITS = 5
N_INNER_SPLITS = 4
RANDOM_STATE = 42


def calculate_metrics(y_true, y_pred, y_score):
    """Calculate classification metrics."""

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        y_pred,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    roc_auc = roc_auc_score(
        y_true,
        y_score,
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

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

    return {
        "balanced_accuracy": balanced_accuracy,
        "f1": f1,
        "roc_auc": roc_auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
    }


def get_score(model, X):
    """Return a continuous score for ROC-AUC."""

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]

    return model.decision_function(X)


def build_preprocessor(
    feature_columns,
    covariate_columns,
):
    """
    Build preprocessing pipeline.

    Connectivity:
        imputation -> feature selection -> scaling

    Covariates:
        age -> imputation -> scaling
        sex/smoking -> imputation -> one-hot encoding
    """

    connectivity_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
            (
                "feature_selection",
                SelectKBest(
                    score_func=f_classif
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    age_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            (
                "connectivity",
                connectivity_pipeline,
                feature_columns,
            ),
            (
                "age",
                age_pipeline,
                ["age"],
            ),
            (
                "categorical",
                categorical_pipeline,
                [
                    "sex",
                    "smoking_status",
                ],
            ),
        ],
        remainder="drop",
    )

    return preprocessor


def build_models(
    feature_columns,
    covariate_columns,
):
    """Create model pipelines and hyperparameter grids."""

    models = {}

    # ---------------------------------------------------------
    # Logistic Regression
    # ---------------------------------------------------------

    logistic_preprocessor = build_preprocessor(
        feature_columns,
        covariate_columns,
    )

    models["Logistic Regression"] = (
        Pipeline(
            [
                (
                    "preprocessor",
                    logistic_preprocessor,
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
            "preprocessor__connectivity__feature_selection__k": [
                25,
                50,
                100,
            ],
            "classifier__C": [
                0.01,
                0.1,
                1,
                10,
            ],
        },
    )

    # ---------------------------------------------------------
    # SVM
    # ---------------------------------------------------------

    svm_preprocessor = build_preprocessor(
        feature_columns,
        covariate_columns,
    )

    calibrated_svm = CalibratedClassifierCV(
        estimator=SVC(
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        method="sigmoid",
        cv=3,
        ensemble=False,
    )

    models["SVM"] = (
        Pipeline(
            [
                (
                    "preprocessor",
                    svm_preprocessor,
                ),
                (
                    "classifier",
                    calibrated_svm,
                ),
            ]
        ),
        {
            "preprocessor__connectivity__feature_selection__k": [
                25,
                50,
                100,
            ],
            "classifier__estimator__C": [
                0.1,
                1,
                10,
            ],
            "classifier__estimator__kernel": [
                "linear",
                "rbf",
            ],
        },
    )

    # ---------------------------------------------------------
    # Random Forest
    # ---------------------------------------------------------

    rf_preprocessor = build_preprocessor(
        feature_columns,
        covariate_columns,
    )

    models["Random Forest"] = (
        Pipeline(
            [
                (
                    "preprocessor",
                    rf_preprocessor,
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
            "preprocessor__connectivity__feature_selection__k": [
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
            "classifier__min_samples_leaf": [
                1,
                2,
            ],
        },
    )

    # ---------------------------------------------------------
    # XGBoost
    # ---------------------------------------------------------

    xgb_preprocessor = build_preprocessor(
        feature_columns,
        covariate_columns,
    )

    models["XGBoost"] = (
        Pipeline(
            [
                (
                    "preprocessor",
                    xgb_preprocessor,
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
            "preprocessor__connectivity__feature_selection__k": [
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
            ],
            "classifier__learning_rate": [
                0.03,
                0.1,
            ],
            "classifier__subsample": [
                0.8,
                1.0,
            ],
        },
    )

    return models


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing input file: {INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE
    )

    metadata_columns = [
        "participant_id",
        "sex",
        "age",
        "diagnosis",
        "diagnosis_label",
        "smoking_status",
    ]

    required_columns = (
        metadata_columns
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: "
            f"{missing_columns}"
        )

    feature_columns = [
        column
        for column in df.columns
        if column.startswith("ROI_")
    ]

    if len(feature_columns) != 3403:
        raise ValueError(
            f"Expected 3403 connectivity "
            f"features, found "
            f"{len(feature_columns)}."
        )

    X = df[
        feature_columns
        + [
            "age",
            "sex",
            "smoking_status",
        ]
    ]

    y = df[
        "diagnosis_label"
    ]

    print("=" * 70)
    print(
        "Covariate-Adjusted Fisher-z "
        "Nested Cross-Validation"
    )
    print("=" * 70)

    print(
        f"Subjects: {len(df)}"
    )

    print(
        f"Connectivity features: "
        f"{len(feature_columns)}"
    )

    print(
        "Covariates: age, sex, smoking_status"
    )

    print(
        "Labels:",
        y.value_counts()
        .sort_index()
        .to_dict(),
    )

    print("\nCovariate distributions:")

    print(
        "\nSmoking status:"
    )

    print(
        pd.crosstab(
            df["diagnosis"],
            df["smoking_status"],
        )
    )

    print(
        "\nSex:"
    )

    print(
        pd.crosstab(
            df["diagnosis"],
            df["sex"],
        )
    )

    print(
        "\nAge:"
    )

    print(
        df.groupby(
            "diagnosis"
        )["age"]
        .agg(
            [
                "count",
                "mean",
                "std",
                "min",
                "max",
            ]
        )
        .round(2)
    )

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

    models = build_models(
        feature_columns,
        [
            "age",
            "sex",
            "smoking_status",
        ],
    )

    all_results = []

    for model_name, (
        pipeline,
        param_grid,
    ) in models.items():

        print("\n" + "=" * 70)
        print(model_name)
        print("=" * 70)

        for fold, (
            train_idx,
            test_idx,
        ) in enumerate(
            outer_cv.split(X, y),
            start=1,
        ):

            X_train = X.iloc[
                train_idx
            ]

            X_test = X.iloc[
                test_idx
            ]

            y_train = y.iloc[
                train_idx
            ]

            y_test = y.iloc[
                test_idx
            ]

            search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                scoring="balanced_accuracy",
                cv=inner_cv,
                n_jobs=-1,
                refit=True,
            )

            search.fit(
                X_train,
                y_train,
            )

            best_model = (
                search.best_estimator_
            )

            y_pred = (
                best_model.predict(
                    X_test
                )
            )

            y_score = get_score(
                best_model,
                X_test,
            )

            metrics = calculate_metrics(
                y_test,
                y_pred,
                y_score,
            )

            row = {
                "model": model_name,
                "outer_fold": fold,
                "best_params": str(
                    search.best_params_
                ),
                **metrics,
            }

            all_results.append(row)

            print(
                f"Fold {fold}: "
                f"Balanced Accuracy="
                f"{metrics['balanced_accuracy']:.4f}, "
                f"F1="
                f"{metrics['f1']:.4f}, "
                f"ROC-AUC="
                f"{metrics['roc_auc']:.4f}"
            )

    results = pd.DataFrame(
        all_results
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    detailed_file = (
        RESULTS_DIR
        / "covariate_nested_cv_results.csv"
    )

    results.to_csv(
        detailed_file,
        index=False,
    )

    summary = (
        results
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
        .agg(
            [
                "mean",
                "std",
            ]
        )
        .round(4)
    )

    summary_file = (
        RESULTS_DIR
        / "covariate_model_comparison.csv"
    )

    summary.columns = [f'{metric}_{stat}' for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(summary_file, index=False)

    print("\n" + "=" * 70)
    print(
        "Covariate-Adjusted Model Comparison"
    )
    print("=" * 70)

    print(summary)

    print(
        f"\nDetailed results saved to: "
        f"{detailed_file}"
    )

    print(
        f"Summary saved to: "
        f"{summary_file}"
    )


if __name__ == "__main__":
    main()





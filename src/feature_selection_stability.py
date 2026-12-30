"""
Feature-selection stability analysis for schizophrenia fMRI connectivity.

This analysis records how consistently connectivity features are selected
across training folds using Fisher-z transformed connectivity data.

Important:
- Feature selection is performed only on training data within each fold.
- The held-out fold is never used for feature selection.
- This is an exploratory stability analysis, not a biomarker claim.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold


INPUT_FILE = Path("data/features/fisher_z_dataset.csv")
OUTPUT_DIR = Path("results/tables")

N_SPLITS = 5
RANDOM_STATE = 42
K_FEATURES = 100


def main():
    print("=" * 70)
    print("Feature-Selection Stability Analysis")
    print("=" * 70)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing input dataset: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    metadata_columns = {
        "participant_id",
        "sex",
        "age",
        "diagnosis",
        "diagnosis_label",
        "smoking_status",
    }

    feature_columns = [
        column
        for column in df.columns
        if column.startswith("ROI_")
        and column not in metadata_columns
    ]

    X = df[feature_columns]
    y = df["diagnosis_label"]

    print(f"Subjects: {len(df)}")
    print(f"Connectivity features: {len(feature_columns)}")
    print(f"Features selected per fold: {K_FEATURES}")
    print(f"CV folds: {N_SPLITS}")

    if K_FEATURES >= len(feature_columns):
        raise ValueError(
            "K_FEATURES must be smaller than the total number "
            "of connectivity features."
        )

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    selection_counts = pd.Series(
        0,
        index=feature_columns,
        dtype=int,
    )

    fold_records = []

    for fold_number, (train_idx, test_idx) in enumerate(
        cv.split(X, y),
        start=1,
    ):
        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]

        selector = SelectKBest(
            score_func=f_classif,
            k=K_FEATURES,
        )

        selector.fit(X_train, y_train)

        selected_features = list(
            X_train.columns[selector.get_support()]
        )

        selection_counts.loc[selected_features] += 1

        fold_records.append(
            {
                "fold": fold_number,
                "training_subjects": len(train_idx),
                "test_subjects": len(test_idx),
                "selected_features": len(selected_features),
            }
        )

        print(
            f"Fold {fold_number}: "
            f"selected {len(selected_features)} features"
        )

    stability = pd.DataFrame(
        {
            "feature": selection_counts.index,
            "selection_count": selection_counts.values,
        }
    )

    stability["selection_percentage"] = (
        stability["selection_count"]
        / N_SPLITS
        * 100
    )

    stability = stability.sort_values(
        ["selection_count", "feature"],
        ascending=[False, True],
    ).reset_index(drop=True)

    fold_summary = pd.DataFrame(fold_records)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    stability_file = (
        OUTPUT_DIR
        / "feature_selection_stability.csv"
    )

    fold_file = (
        OUTPUT_DIR
        / "feature_selection_stability_folds.csv"
    )

    stability.to_csv(
        stability_file,
        index=False,
    )

    fold_summary.to_csv(
        fold_file,
        index=False,
    )

    print()
    print("=" * 70)
    print("Most stable features")
    print("=" * 70)

    print(
        stability.head(20).to_string(index=False)
    )

    print()
    print(
        f"Saved: {stability_file}"
    )

    print(
        f"Saved: {fold_file}"
    )

    print()
    print("Stability thresholds:")
    print(
        "5/5 folds:",
        int((stability["selection_count"] == 5).sum()),
    )
    print(
        "4/5 or more:",
        int((stability["selection_count"] >= 4).sum()),
    )
    print(
        "3/5 or more:",
        int((stability["selection_count"] >= 3).sum()),
    )


if __name__ == "__main__":
    main()

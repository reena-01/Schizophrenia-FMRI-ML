"""
Feature engineering for functional connectivity.

Transforms Pearson correlation coefficients into Fisher
r-to-z values before machine-learning analysis.

Input:
    data/features/*_connectivity.csv

Output:
    data/features/fisher_z_dataset.csv

The original Pearson connectivity files and baseline
ML results are preserved.
"""

from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_DIR = Path("data/features")

INPUT_DATASET = (
    FEATURE_DIR / "ml_dataset.csv"
)

OUTPUT_DATASET = (
    FEATURE_DIR / "fisher_z_dataset.csv"
)

EXPECTED_SUBJECTS = 81
EXPECTED_FEATURES = 3403


def fisher_z_transform(values):
    """
    Apply Fisher r-to-z transformation.

    z = arctanh(r)

    Values are clipped slightly away from -1 and +1
    to avoid infinite values.
    """

    clipped = np.clip(
        values,
        -0.999999,
        0.999999,
    )

    return np.arctanh(clipped)


def main():
    if not INPUT_DATASET.exists():
        raise FileNotFoundError(
            f"Missing dataset: {INPUT_DATASET}"
        )

    df = pd.read_csv(
        INPUT_DATASET
    )

    metadata_columns = [
        "participant_id",
        "sex",
        "age",
        "diagnosis",
        "diagnosis_label",
        "smoking_status",
    ]

    feature_columns = [
        column
        for column in df.columns
        if column.startswith("ROI_")
    ]

    if len(df) != EXPECTED_SUBJECTS:
        raise ValueError(
            f"Expected {EXPECTED_SUBJECTS} subjects, "
            f"found {len(df)}."
        )

    if len(feature_columns) != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_FEATURES} connectivity features, "
            f"found {len(feature_columns)}."
        )

    print("=" * 70)
    print("Fisher r-to-z Feature Engineering")
    print("=" * 70)

    print(
        f"Subjects: {len(df)}"
    )

    print(
        f"Connectivity features: "
        f"{len(feature_columns)}"
    )

    # Copy the original dataset so metadata remains unchanged.
    output = df.copy()

    values = output[
        feature_columns
    ].to_numpy(
        dtype=float
    )

    print(
        f"Original range: "
        f"{values.min():.6f} to {values.max():.6f}"
    )

    transformed = fisher_z_transform(
        values
    )

    print(
        f"Fisher z range: "
        f"{transformed.min():.6f} to {transformed.max():.6f}"
    )

    if not np.isfinite(
        transformed
    ).all():
        raise ValueError(
            "Non-finite values detected "
            "after Fisher transformation."
        )

    output[
        feature_columns
    ] = transformed

    if output.isna().sum().sum() != 0:
        raise ValueError(
            "Missing values detected."
        )

    OUTPUT_DATASET.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.to_csv(
        OUTPUT_DATASET,
        index=False,
    )

    print("\nFisher z-transformed dataset created.")
    print(
        f"Output shape: {output.shape}"
    )
    print(
        f"Saved to: {OUTPUT_DATASET}"
    )


if __name__ == "__main__":
    main()
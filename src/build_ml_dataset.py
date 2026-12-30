"""
Build the subject-level machine-learning dataset.

Combines:
- Functional connectivity features
- Diagnosis labels
- Subject metadata

Primary target:
    schizophrenia = 1
    healthy controls = 0

Important:
Feature selection is NOT performed here.
It will be performed inside the model-validation pipeline
to prevent data leakage.
"""

from pathlib import Path

import pandas as pd


FEATURE_DIR = Path("data/features")
SUBJECT_TABLE = Path("data/subject_table.csv")
OUTPUT_FILE = FEATURE_DIR / "ml_dataset.csv"

EXPECTED_SUBJECTS = 81
EXPECTED_FEATURES = 3403


def main():
    if not SUBJECT_TABLE.exists():
        raise FileNotFoundError(
            f"Missing subject table: {SUBJECT_TABLE}"
        )

    subject_df = pd.read_csv(SUBJECT_TABLE)

    required_columns = [
        "participant_id",
        "sex",
        "age",
        "diagnosis",
        "diagnosis_label",
        "smoking_status",
    ]

    missing = [
        column
        for column in required_columns
        if column not in subject_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing subject-table columns: {missing}"
        )

    feature_files = sorted(
        FEATURE_DIR.glob("*_connectivity.csv")
    )

    if len(feature_files) != EXPECTED_SUBJECTS:
        raise ValueError(
            f"Expected {EXPECTED_SUBJECTS} connectivity files, "
            f"found {len(feature_files)}."
        )

    feature_rows = []

    for feature_file in feature_files:
        subject_id = feature_file.name.replace(
            "_connectivity.csv",
            "",
        )

        df = pd.read_csv(feature_file)

        if df.shape != (1, EXPECTED_FEATURES):
            raise ValueError(
                f"{subject_id}: expected "
                f"(1, {EXPECTED_FEATURES}), "
                f"found {df.shape}."
            )

        row = df.iloc[0].to_dict()
        row["participant_id"] = subject_id

        feature_rows.append(row)

    feature_df = pd.DataFrame(feature_rows)

    # Check that every subject has metadata.
    feature_subjects = set(
        feature_df["participant_id"]
    )

    metadata_subjects = set(
        subject_df["participant_id"]
    )

    if feature_subjects != metadata_subjects:
        missing_features = (
            metadata_subjects - feature_subjects
        )
        missing_metadata = (
            feature_subjects - metadata_subjects
        )

        raise ValueError(
            "Subject mismatch.\n"
            f"Missing connectivity features: "
            f"{sorted(missing_features)}\n"
            f"Missing metadata: "
            f"{sorted(missing_metadata)}"
        )

    # Merge metadata with connectivity features.
    dataset = subject_df.merge(
        feature_df,
        on="participant_id",
        how="inner",
        validate="one_to_one",
    )

    if len(dataset) != EXPECTED_SUBJECTS:
        raise ValueError(
            f"Expected {EXPECTED_SUBJECTS} subjects "
            f"after merging, found {len(dataset)}."
        )

    # Keep metadata first, followed by connectivity features.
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
        for column in dataset.columns
        if column not in metadata_columns
    ]

    if len(feature_columns) != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_FEATURES} connectivity features, "
            f"found {len(feature_columns)}."
        )

    dataset = dataset[
        metadata_columns + feature_columns
    ]

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("Machine-learning dataset created successfully.")
    print(f"Subjects: {len(dataset)}")
    print(f"Connectivity features: {len(feature_columns)}")
    print(
        f"Total columns: {len(dataset.columns)}"
    )

    print("\nDiagnosis distribution:")
    print(
        dataset["diagnosis"]
        .value_counts()
    )

    print("\nDiagnosis labels:")
    print(
        dataset["diagnosis_label"]
        .value_counts()
        .sort_index()
    )

    print("\nSmoking status:")
    print(
        dataset["smoking_status"]
        .value_counts()
    )

    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
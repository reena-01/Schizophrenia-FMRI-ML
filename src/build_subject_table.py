"""
Build a clean subject-level metadata table from OpenNeuro ds001461.

Primary classification target:
    schizophrenia = 1
    healthy controls = 0
"""

from pathlib import Path
import pandas as pd


INPUT_FILE = Path("data/raw/ds001461/participants.tsv")
OUTPUT_FILE = Path("data/subject_table.csv")


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing file: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE, sep="\t")

    required_columns = [
        "participant_id",
        "sex",
        "age",
        "diagnosis",
        "smoking_status",
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["diagnosis_label"] = df["diagnosis"].map(
        {
            "schizophrenia": 1,
            "healthy controls": 0,
        }
    )

    if df["diagnosis_label"].isna().any():
        unknown = df.loc[
            df["diagnosis_label"].isna(), "diagnosis"
        ].unique()

        raise ValueError(f"Unknown diagnosis values: {unknown}")

    df["age"] = pd.to_numeric(df["age"], errors="raise")

    df = df[
        [
            "participant_id",
            "sex",
            "age",
            "diagnosis",
            "diagnosis_label",
            "smoking_status",
        ]
    ]

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("Subject table created successfully.")
    print(f"Subjects: {len(df)}")
    print("\nDiagnosis counts:")
    print(df["diagnosis"].value_counts())
    print("\nDiagnosis labels:")
    print(df["diagnosis_label"].value_counts().sort_index())
    print("\nSmoking status:")
    print(df["smoking_status"].value_counts())
    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

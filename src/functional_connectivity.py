"""
Calculate functional connectivity features from ROI time series.

For each subject:
1. Load the 83-ROI time series.
2. Calculate the Pearson correlation matrix.
3. Extract the upper triangle without the diagonal.
4. Use the actual Schaefer atlas parcel IDs in feature names.
5. Save 3,403 unique connectivity features.

83 ROIs produce:

    83 * 82 / 2 = 3,403

unique pairwise connectivity features.
"""

from pathlib import Path

import numpy as np
import pandas as pd


INPUT_DIR = Path("data/processed")
OUTPUT_DIR = Path("data/features")

N_ROIS = 83


def calculate_connectivity(time_series):
    """Calculate Pearson correlation matrix."""

    if time_series.shape[1] != N_ROIS:
        raise ValueError(
            f"Expected {N_ROIS} ROIs, "
            f"found {time_series.shape[1]}."
        )

    return np.corrcoef(
        time_series,
        rowvar=False,
    )


def extract_upper_triangle(correlation_matrix):
    """Extract unique ROI-to-ROI connections."""

    upper_indices = np.triu_indices(
        N_ROIS,
        k=1,
    )

    return correlation_matrix[upper_indices]


def create_feature_names(roi_ids):
    """Create feature names using actual atlas parcel IDs."""

    names = []

    for i in range(len(roi_ids)):
        for j in range(i + 1, len(roi_ids)):
            names.append(
                f"ROI_{roi_ids[i]:03d}_ROI_{roi_ids[j]:03d}"
            )

    return names


def process_subject(input_file):
    """Generate connectivity features for one subject."""

    subject_id = input_file.name.replace(
        "_roi_timeseries.tsv",
        "",
    )

    df = pd.read_csv(
        input_file,
        sep="\t",
    )

    if df.shape != (240, N_ROIS):
        raise ValueError(
            f"{subject_id}: expected "
            f"(240, {N_ROIS}), "
            f"found {df.shape}."
        )

    # Recover the actual Schaefer parcel IDs
    # from the ROI column names.
    roi_ids = [
        int(column.replace("ROI_", ""))
        for column in df.columns
    ]

    if len(roi_ids) != N_ROIS:
        raise ValueError(
            f"{subject_id}: incorrect number of ROI IDs."
        )

    if len(set(roi_ids)) != N_ROIS:
        raise ValueError(
            f"{subject_id}: duplicate ROI IDs detected."
        )

    time_series = df.to_numpy(dtype=float)

    correlation_matrix = calculate_connectivity(
        time_series
    )

    if not np.allclose(
        correlation_matrix,
        correlation_matrix.T,
    ):
        raise ValueError(
            f"{subject_id}: connectivity matrix "
            f"is not symmetric."
        )

    if not np.allclose(
        np.diag(correlation_matrix),
        1.0,
    ):
        raise ValueError(
            f"{subject_id}: diagonal values "
            f"are not equal to 1."
        )

    features = extract_upper_triangle(
        correlation_matrix
    )

    expected_features = (
        N_ROIS * (N_ROIS - 1) // 2
    )

    if len(features) != expected_features:
        raise ValueError(
            f"{subject_id}: expected "
            f"{expected_features} features, "
            f"found {len(features)}."
        )

    feature_names = create_feature_names(
        roi_ids
    )

    output = pd.DataFrame(
        [features],
        columns=feature_names,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        OUTPUT_DIR
        / f"{subject_id}_connectivity.csv"
    )

    output.to_csv(
        output_file,
        index=False,
    )

    print(
        f"{subject_id}: "
        f"{len(features)} connectivity features"
    )


def main():
    input_files = sorted(
        INPUT_DIR.glob(
            "*_roi_timeseries.tsv"
        )
    )

    print(
        f"ROI time-series files found: "
        f"{len(input_files)}"
    )

    if len(input_files) != 81:
        raise ValueError(
            f"Expected 81 files, "
            f"found {len(input_files)}."
        )

    for input_file in input_files:
        process_subject(input_file)

    print("\n" + "=" * 70)
    print(
        "Functional connectivity calculation "
        "completed successfully."
    )
    print(
        f"Subjects processed: {len(input_files)}"
    )
    print(
        f"ROIs: {N_ROIS}"
    )
    print(
        f"Connectivity features per subject: "
        f"{N_ROIS * (N_ROIS - 1) // 2}"
    )
    print(
        f"Output directory: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
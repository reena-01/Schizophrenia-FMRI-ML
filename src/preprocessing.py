"""
Preprocess resting-state fMRI and extract a common set of ROI time series.

Pipeline:
1. Load resting-state BOLD image from data/input_images
2. Apply temporal filtering
3. Detrend and standardize the data
4. Resample the Schaefer atlas to each subject's functional grid
5. Keep only the atlas parcels represented in every subject
6. Extract the same ROI set for every subject
7. Save ROI time series

Important:
The dataset does not contain T1-weighted anatomical images.
Therefore, this pipeline does not perform subject-specific nonlinear
MNI normalization. The ROI set is restricted to parcels consistently
represented across all subjects.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib

from nilearn import datasets
from nilearn.image import resample_to_img
from nilearn.maskers import NiftiLabelsMasker


INPUT_DIR = Path("data/raw/ds001461")
OUTPUT_DIR = Path("data/processed")

TR = 2.0
N_ROIS = 100


def get_atlas():
    """Load the Schaefer 100-parcel, 7-network atlas."""

    return datasets.fetch_atlas_schaefer_2018(
        n_rois=N_ROIS,
        yeo_networks=7,
        resolution_mm=2,
    )


def find_common_parcels(input_files, atlas):
    """
    Find atlas parcel IDs that are present in every subject.

    Background label 0 is excluded.
    """

    common_parcels = set(range(1, N_ROIS + 1))

    for input_file in input_files:
        img = nib.load(input_file)

        resampled_atlas = resample_to_img(
            atlas.maps,
            img,
            interpolation="nearest",
        )

        labels = np.unique(
            resampled_atlas.get_fdata()
        ).astype(int)

        labels = set(labels) - {0}

        common_parcels.intersection_update(labels)

    return sorted(common_parcels)


def preprocess_subject(
    input_file: Path,
    atlas,
    common_parcels,
):
    """Preprocess one subject and extract common ROI time series."""

    subject_id = input_file.parent.parent.name

    print("=" * 70)
    print(f"Processing: {subject_id}")
    print(f"Input: {input_file}")

    img = nib.load(input_file)

    # Resample atlas to this subject's functional grid.
    resampled_atlas = resample_to_img(
        atlas.maps,
        img,
        interpolation="nearest",
    )

    atlas_data = resampled_atlas.get_fdata().astype(int)

    # Remove parcels that are not part of the common set.
    common_mask = np.isin(
        atlas_data,
        common_parcels,
    )

    common_atlas_data = np.where(
        common_mask,
        atlas_data,
        0,
    )

    common_atlas = nib.Nifti1Image(
        common_atlas_data.astype(np.int16),
        resampled_atlas.affine,
        resampled_atlas.header,
    )

    masker = NiftiLabelsMasker(
        labels_img=common_atlas,
        standardize="zscore_sample",
        detrend=True,
        low_pass=0.10,
        high_pass=0.01,
        t_r=TR,
        resampling_target="data",
        verbose=0,
    )

    time_series = masker.fit_transform(img)

    expected_rois = len(common_parcels)

    if time_series.shape[1] != expected_rois:
        raise ValueError(
            f"{subject_id}: expected {expected_rois} ROIs, "
            f"but extracted {time_series.shape[1]}."
        )

    print(
        f"ROI time-series shape: {time_series.shape}"
    )

    output_file = (
        OUTPUT_DIR
        / f"{subject_id}_roi_timeseries.tsv"
    )

    columns = [
        f"ROI_{parcel_id:03d}"
        for parcel_id in common_parcels
    ]

    pd.DataFrame(
        time_series,
        columns=columns,
    ).to_csv(
        output_file,
        sep="\t",
        index=False,
    )

    print(f"Saved: {output_file}")


def main():
    print("Loading Schaefer atlas...")

    atlas = get_atlas()

    input_files = sorted(
        INPUT_DIR.glob("sub-*/func/*_task-rest_bold.nii.gz")
    )

    print(
        f"Input fMRI files found: {len(input_files)}"
    )

    if len(input_files) != 81:
        raise ValueError(
            f"Expected 81 input fMRI files, "
            f"found {len(input_files)}."
        )

    print("\nFinding common atlas parcels...")

    common_parcels = find_common_parcels(
        input_files,
        atlas,
    )

    print(
        f"Common parcels across all subjects: "
        f"{len(common_parcels)}"
    )

    print(
        f"Common parcel IDs: {common_parcels}"
    )

    if len(common_parcels) != 83:
        raise ValueError(
            f"Expected 83 common parcels based on "
            f"dataset validation, found "
            f"{len(common_parcels)}."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for input_file in input_files:
        preprocess_subject(
            input_file=input_file,
            atlas=atlas,
            common_parcels=common_parcels,
        )

    print("\n" + "=" * 70)
    print("All subjects processed successfully.")
    print(
        f"Common ROI count: {len(common_parcels)}"
    )
    print(
        f"Output directory: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()

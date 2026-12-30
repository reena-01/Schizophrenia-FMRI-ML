"""
Validate the resting-state fMRI dataset.

Checks:
- Number of BOLD files
- Image dimensions
- Repetition time (TR)
- Missing or inconsistent scans
"""

from pathlib import Path

import nibabel as nib


DATA_DIR = Path("data/raw/ds001461")
EXPECTED_SUBJECTS = 81
EXPECTED_SHAPE = (64, 64, 33, 240)
EXPECTED_TR = 2.0


def main():
    files = sorted(
        DATA_DIR.glob("sub-*/func/*_task-rest_bold.nii.gz")
    )

    print(f"BOLD files found: {len(files)}")

    if len(files) != EXPECTED_SUBJECTS:
        raise ValueError(
            f"Expected {EXPECTED_SUBJECTS} BOLD files, "
            f"found {len(files)}."
        )

    shape_errors = []
    tr_errors = []

    for file in files:
        img = nib.load(file)

        if img.shape != EXPECTED_SHAPE:
            shape_errors.append(
                (file.parent.parent.name, img.shape)
            )

        tr = float(img.header.get_zooms()[3])

        if tr != EXPECTED_TR:
            tr_errors.append(
                (file.parent.parent.name, tr)
            )

    if shape_errors:
        print("\nShape errors:")
        for subject, shape in shape_errors:
            print(subject, shape)
        raise ValueError("Inconsistent image dimensions detected.")

    if tr_errors:
        print("\nTR errors:")
        for subject, tr in tr_errors:
            print(subject, tr)
        raise ValueError("Inconsistent TR detected.")

    print("Image dimensions: 64 x 64 x 33 x 240")
    print("TR: 2.0 seconds")
    print("Dataset validation passed successfully.")


if __name__ == "__main__":
    main()

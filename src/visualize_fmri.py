"""
Create visualizations for all resting-state fMRI subjects.
"""

from pathlib import Path

import nibabel as nib
from nilearn import plotting


DATA_DIR = Path("data/raw/ds001461")
OUTPUT_DIR = Path("results/figures")


def main():
    files = sorted(
        DATA_DIR.glob("sub-*/func/*_task-rest_bold.nii.gz")
    )

    if not files:
        raise FileNotFoundError(
            "No resting-state fMRI files found."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(files)} fMRI files.")

    for index, input_file in enumerate(files, start=1):

        subject = input_file.parent.parent.name

        output_file = (
            OUTPUT_DIR
            / f"{subject}_resting_state_fmri.png"
        )

        img = nib.load(input_file)

        # Select the middle time point.
        middle_volume = img.slicer[
            :, :, :, img.shape[3] // 2
        ]

        display = plotting.plot_epi(
            middle_volume,
            display_mode="ortho",
            cut_coords=(0, 0, 0),
            title=f"{subject} Resting-State fMRI",
            colorbar=True,
            draw_cross=True,
        )

        display.savefig(output_file, dpi=150)
        display.close()

        print(
            f"[{index}/{len(files)}] "
            f"{subject} -> {output_file}"
        )

    print("\nAll fMRI visualizations created successfully.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
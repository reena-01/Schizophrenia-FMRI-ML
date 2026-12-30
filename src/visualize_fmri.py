"""
Visualize a representative resting-state fMRI volume.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
from nilearn import plotting


INPUT_FILE = Path(
    "data/raw/ds001461/sub-101/func/"
    "sub-101_task-rest_bold.nii.gz"
)

OUTPUT_DIR = Path("results/figures")
OUTPUT_FILE = OUTPUT_DIR / "sub-101_resting_state_fmri.png"


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing fMRI file: {INPUT_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    img = nib.load(INPUT_FILE)

    # Select the middle time point.
    middle_volume = img.slicer[:, :, :, img.shape[3] // 2]

    display = plotting.plot_epi(
        middle_volume,
        display_mode="ortho",
        cut_coords=(0, 0, 0),
        title="Sub-101 Resting-State fMRI",
        colorbar=True,
        draw_cross=True,
    )

    display.savefig(OUTPUT_FILE, dpi=200)
    display.close()

    print("fMRI visualization created successfully.")
    print(f"Input:  {INPUT_FILE}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

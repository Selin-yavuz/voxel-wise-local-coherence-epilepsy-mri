"""Export one native score volume and its candidate mask by rank."""

import argparse
from pathlib import Path
import numpy as np
import nibabel as nib
import pandas as pd
from vic.native_score import score_map
from vic.mrc_compute import find_case_pairs
from vic.paths import VICPaths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--rank", type=int, default=1)
    args = parser.parse_args()
    paths = VICPaths.from_env()
    top = pd.read_csv(paths.outputs_dir / "tables/cv_single_top10.csv")
    if not 1 <= args.rank <= len(top):
        parser.error("Rank out of range")
    m = top.iloc[args.rank - 1]
    pairs = find_case_pairs(
        paths.ordered_dir, paths.stripped_dir, ["patients", "controls"], [m.sequence]
    )
    matches = [
        p
        for p in pairs
        if p.original_path.name in {args.case + ".nii", args.case + ".nii.gz"}
    ]
    if len(matches) != 1:
        parser.error("Expected one scan for the selected case and sequence.")
    p = matches[0]
    source, scores, _ = score_map(p.stripped_path, p.original_path, m)
    mask = np.isfinite(scores) & (scores >= m.thr_star_mean)
    dest = paths.outputs_dir / "native_maps"
    dest.mkdir(exist_ok=True, parents=True)
    for name, values in [("score", scores), ("mask", mask.astype(np.uint8))]:
        header = source.header.copy()
        header.set_data_dtype(values.dtype)
        nib.save(
            nib.Nifti1Image(values, source.affine, header),
            dest / f"{args.case}_rank{args.rank}_{name}.nii.gz",
        )
    print(f"{mask.sum()} detections. Maps in {dest}")


if __name__ == "__main__":
    main()

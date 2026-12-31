"""Compare a fresh run against a local reference folder without rerunning MRI analysis."""

import argparse
from pathlib import Path
from vic.paths import VICPaths
import pandas as pd


def read_table(path, keys):
    frame = pd.read_excel(path) if path.suffix == ".xlsx" else pd.read_csv(path)
    if keys:
        frame = frame.sort_values(keys).reset_index(drop=True)
    return frame


def compare(reference, current):
    checks = [
        ("case_labels_cv.xlsx", ["case_id"]),
        ("cv_single_fold_level.csv", ["model_id", "spec_min", "fold"]),
        ("cv_single_significant.csv", ["model_id", "spec_min"]),
        ("cv_single_top10.csv", []),
    ]
    for name, keys in checks:
        a, b = [read_table(p / "tables" / name, keys) for p in (reference, current)]
        pd.testing.assert_frame_equal(a, b, rtol=1e-10, atol=1e-12)
        print(f"Matched {name} ({len(a)} rows)")
    keys = [
        "cohort",
        "case_id",
        "sequence",
        "shape",
        "primary_rate",
        "secondary_rate",
        "step",
        "power",
    ]

    def scores(folder):
        table = pd.read_hdf(folder / "h5/mrc_results.h5", key="mrc/all")
        return table.sort_values(keys).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        scores(reference), scores(current), rtol=1e-10, atol=1e-12
    )
    print("Matched subject scores")
    candidate_dir = reference / "review_pngs/tables"
    if not candidate_dir.exists():
        print(
            "Reference has no candidate tables. Comparison stopped after scores and CV."
        )
        return
    top = pd.read_csv(current / "tables/cv_single_top10.csv")
    for rank in range(1, len(top) + 1):
        name = f"rank_{rank:02}_all_voxels.csv"
        coords = ["case_id", "orig_i", "orig_j", "orig_k"]
        fields = keys + coords[1:] + ["threshold", "rate_value"]
        a, b = [
            read_table(p / name, coords)[fields]
            for p in (candidate_dir, current / "review_pngs/tables")
        ]
        pd.testing.assert_frame_equal(a, b, rtol=1e-10, atol=1e-12)
        print(f"Matched set {rank} ({len(a)} voxels)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Previous output directory")
    parser.add_argument("--current", type=Path, default=VICPaths.from_env().outputs_dir)
    args = parser.parse_args()
    if args.reference.resolve() == args.current.resolve():
        parser.error("Choose two different output folders.")
    compare(args.reference, args.current)

"""Create manuscript Tables 1–3. Each can also be generated separately."""

import argparse
from pathlib import Path
import pandas as pd
from vic.paths import VICPaths
from vic.manuscript import acquisition, demographics, configurations


def main():
    paths = VICPaths.from_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", nargs="+", type=int, choices=[1, 2, 3])
    parser.add_argument(
        "--metadata", type=Path, default=paths.outputs_dir / "tables/mri_info.xlsx"
    )
    parser.add_argument(
        "--demographics", type=Path, default=paths.data_dir / "demographics.csv"
    )
    args = parser.parse_args()
    dest = paths.outputs_dir / "tables"
    dest.mkdir(parents=True, exist_ok=True)
    inputs = {1: args.metadata, 2: args.demographics, 3: dest / "cv_single_top10.csv"}
    for n in args.tables or inputs:
        path = inputs[n]
        if not path.is_file() and not args.tables:
            print(f"Skipped Table {n}. Missing {path}")
            continue
        frame = pd.read_excel(path) if path.suffix == ".xlsx" else pd.read_csv(path)
        if n == 3:
            table = configurations(frame)
        else:
            scans = pd.read_hdf(
                paths.h5_dir / "mrc_results.h5",
                key="mrc/all",
                columns=["case_id", "cohort", "sequence"],
            ).drop_duplicates()
            table = (acquisition if n == 1 else demographics)(frame, scans)
        output = dest / f"Table_{n}.csv"
        table.to_csv(output, index=False, float_format="%.3f", encoding="utf-8-sig")
        print(output)


if __name__ == "__main__":
    main()

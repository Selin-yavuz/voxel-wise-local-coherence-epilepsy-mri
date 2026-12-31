"""Run the existing candidate-extraction and PNG scripts from this project.

No scoring, threshold-selection, coordinate-mapping or plotting logic lives here.
Paths supplied on the command line are relative to this project's directory.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys


PROJECT = Path(__file__).resolve().parent


def project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT / path).resolve()


def main() -> int:
    root = project_path(os.environ.get("VIC_OUTPUTS_DIR", "outputs"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=str(root / "tables/cv_single_top10.csv"))
    parser.add_argument("--data-dir", default=os.environ.get("VIC_DATA_DIR", "data"))
    parser.add_argument("--output-dir", default=str(root / "review_pngs"))
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument(
        "--ranks",
        nargs="+",
        type=int,
        help="One-based ranks to process; default: every row in the model table",
    )
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument(
        "--tables-only", action="store_true", help="Extract coordinates without PNGs"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate paths and inputs without generating files",
    )
    args = parser.parse_args()

    models_path = project_path(args.models)
    data_dir = project_path(args.data_dir)
    output_dir = project_path(args.output_dir)
    config_path = project_path(args.config)
    extract = PROJECT / "scripts/run_step8_extract_suspicious_voxels.py"
    plot = PROJECT / "scripts_visualization/plot_step8_suspicious_voxels.py"

    for path in (
        models_path,
        config_path,
        extract,
        plot,
        PROJECT / "src/vic/feature_extraction.py",
    ):
        if not path.is_file():
            parser.error(f"Required file missing: {path}")
    for folder in (data_dir / "ordered_data", data_dir / "stripped_data"):
        if not folder.is_dir():
            parser.error(
                f"MRI folder missing: {folder}. Place the MRI data under data/ "
                "or provide --data-dir once for this run."
            )
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    missing = [
        name
        for name in ("numpy", "pandas", "nibabel", "matplotlib", "yaml")
        if importlib.util.find_spec(name) is None
    ]
    if missing:
        parser.error(
            "Use the analysis Python environment; missing modules: "
            + ", ".join(missing)
        )

    import yaml

    config = yaml.safe_load(config_path.read_text())
    cohorts = config.get("cohorts", [])
    if not cohorts or not all(
        isinstance(c, str) and c in ("patients", "controls") for c in cohorts
    ):
        parser.error("The cohort configuration must list patients and/or controls")

    required = {
        "sequence",
        "shape",
        "primary_rate",
        "secondary_rate",
        "step",
        "power",
        "thr_star_mean",
    }
    with models_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or []):
            parser.error("The model table lacks required model/threshold columns")
        models = list(reader)
    if not models:
        parser.error("The model table is empty")
    ranks = (
        list(dict.fromkeys(args.ranks))
        if args.ranks is not None
        else list(range(1, len(models) + 1))
    )
    if any(rank < 1 or rank > len(models) for rank in ranks):
        parser.error(f"Ranks must be between 1 and {len(models)}")
    selected = [(rank, models[rank - 1]) for rank in ranks]
    keys = set()
    ranges = {
        "primary_rate": (1, 3),
        "secondary_rate": (1, 8),
        "step": (1, 5),
        "power": (1, 2),
    }
    for rank, model in selected:
        if model["sequence"] not in config.get("sequences", []):
            parser.error(f"Rank {rank}: sequence is not in the project configuration")
        if model["shape"] not in ("circle", "square"):
            parser.error(f"Rank {rank}: unsupported ROI shape")
        try:
            for name, (low, high) in ranges.items():
                value = int(model[name])
                if not low <= value <= high:
                    raise ValueError(f"{name} out of range")
            if not math.isfinite(float(model["thr_star_mean"])):
                raise ValueError("non-finite threshold")
        except ValueError as exc:
            parser.error(f"Rank {rank}: invalid model parameters ({exc})")
        key = tuple(model[name] for name in ("sequence", "shape", *ranges))
        if key in keys:
            parser.error("The selected model table contains duplicate configurations")
        keys.add(key)

    for sequence in sorted({m["sequence"] for _, m in selected}):
        pairs = 0
        for cohort in cohorts:
            originals = {
                p.name
                for p in (data_dir / "ordered_data" / cohort / sequence).glob("*.nii*")
            }
            stripped = {
                p.name
                for p in (data_dir / "stripped_data" / cohort / sequence).glob("*.nii*")
            }
            if originals != stripped:
                parser.error(
                    f"Original/stripped image names do not match for {cohort}/{sequence}"
                )
            pairs += len(originals)
        if not pairs:
            parser.error(f"No matching MRI pairs found for {sequence}")
        print(f"MRI pairs: {sequence} = {pairs}", flush=True)
    print(f"Selected model ranks: {', '.join(map(str, ranks))}", flush=True)
    print(f"Review output: {output_dir}", flush=True)
    if args.check:
        print("Check passed. No files generated.")
        return 0

    env = os.environ.copy()
    # Explicit project paths prevent an old installed VIC module or inherited
    # data/output environment from silently selecting the previous calculation.
    env.update(
        PYTHONPATH=str(PROJECT / "src"),
        VIC_DATA_DIR=str(data_dir),
        VIC_OUTPUTS_DIR=str(root),
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(root / ".matplotlib"),
        XDG_CACHE_HOME=str(root / ".cache"),
    )
    (root / ".cache").mkdir(parents=True, exist_ok=True)
    options = (
        ("--sequence", "sequence"),
        ("--shape", "shape"),
        ("--primary-rate", "primary_rate"),
        ("--secondary-rate", "secondary_rate"),
        ("--steps", "step"),
        ("--power", "power"),
    )
    for rank, model in selected:
        print(f"\nRank {rank}: extracting candidates", flush=True)
        prefix = output_dir / "tables" / f"rank_{rank:02d}"
        command = [
            sys.executable,
            str(extract),
            "--config",
            str(config_path),
            "--significant-csv",
            str(models_path),
            "--out-prefix",
            str(prefix),
        ]
        for option, column in options:
            command.extend((option, model[column]))
        subprocess.run(command, cwd=PROJECT, env=env, check=True)
        with Path(f"{prefix}_all_voxels.csv").open(newline="") as stream:
            detected = next(csv.DictReader(stream), None)
        if args.tables_only or detected is None:
            continue
        subprocess.run(
            [
                sys.executable,
                str(plot),
                "--input",
                f"{prefix}_all_voxels.csv",
                "--output-dir",
                str(output_dir / "figures" / f"Parameter_Set_{rank:02d}"),
                "--dpi",
                str(args.dpi),
            ],
            cwd=PROJECT,
            env=env,
            check=True,
        )
    print(f"\nCompleted {len(selected)} configuration(s). Output: {output_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print(
            f"Stopped because an existing pipeline script failed (exit {exc.returncode}).",
            file=sys.stderr,
        )
        raise SystemExit(exc.returncode)
    except KeyboardInterrupt:
        print("\nStopped. Completed output files are retained.", file=sys.stderr)
        raise SystemExit(130)

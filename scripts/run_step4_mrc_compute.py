from __future__ import annotations

import argparse

from vic.paths import VICPaths
from vic.config import load_config
from vic.mrc_compute import find_case_pairs, run_grid


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run VIC/MRC feature extraction (per-case CSV output)."
    )

    ap.add_argument(
        "--config", type=str, default="config/default.yaml", help="Path to config YAML"
    )

    ap.add_argument(
        "--out",
        type=str,
        default="outputs/mrc_results",
        help="Output folder for per-case CSVs",
    )

    ap.add_argument(
        "--roi-shape",
        type=str,
        default=None,
        help="ROI shape: square or circle (default: use config roi_shapes)",
    )

    ap.add_argument("--primary-rate", choices=["all", "1", "2", "3"], default="all")
    ap.add_argument(
        "--secondary-rate",
        choices=["all"] + [str(i) for i in range(1, 9)],
        default="all",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute even if CSV exists and seems complete",
    )

    args = ap.parse_args()

    paths = VICPaths.from_env()
    cfg = load_config(paths.root / args.config)

    pairs = find_case_pairs(
        ordered_dir=paths.ordered_dir,
        stripped_dir=paths.stripped_dir,
        cohorts=cfg.cohorts,
        sequences=cfg.sequences,
    )

    if not pairs:
        ap.error("No matching scans. Check data/ordered_data and data/stripped_data.")
    shapes = [args.roi_shape] if args.roi_shape else cfg.roi_shapes
    for i, pair in enumerate(pairs, 1):
        status = run_grid(
            pair,
            paths.ordered_dir,
            paths.resolve_output_path(args.out),
            cfg,
            shapes,
            args.overwrite,
            args.primary_rate,
            args.secondary_rate,
        )
        print(f"{i}/{len(pairs)} {pair.original_path.name} {status}", flush=True)


if __name__ == "__main__":
    main()

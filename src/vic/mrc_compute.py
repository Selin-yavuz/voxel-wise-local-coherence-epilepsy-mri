from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from vic.feature_extraction import (
    Feature_Extraction,
    take_csv_file_path,
)


@dataclass(frozen=True)
class CasePair:
    original_path: Path
    stripped_path: Path


def find_case_pairs(
    ordered_dir: Path,
    stripped_dir: Path,
    cohorts: Iterable[str],
    sequences: Iterable[str],
) -> list[CasePair]:
    """
    Matches:
      ordered_dir/{cohort}/{sequence}/{ID}.nii.gz
      stripped_dir/{cohort}/{sequence}/{ID}.nii.gz
    Returns pairs that exist in both locations.
    """
    pairs: list[CasePair] = []

    for cohort in cohorts:
        for seq in sequences:
            orig_seq_dir = ordered_dir / cohort / seq
            strip_seq_dir = stripped_dir / cohort / seq
            if {p.name for p in orig_seq_dir.glob("*.nii*")} != {
                p.name for p in strip_seq_dir.glob("*.nii*")
            }:
                raise ValueError(
                    f"Missing original or stripped partner in {cohort}/{seq}"
                )

            stripped_map = {p.name: p for p in strip_seq_dir.glob("*.nii*")}

            for orig in sorted(orig_seq_dir.glob("*.nii*")):
                strip = stripped_map.get(orig.name)
                if strip is None:
                    continue
                pairs.append(CasePair(original_path=orig, stripped_path=strip))

    return pairs


def run_grid(
    pair,
    original_root,
    output_folder,
    cfg,
    shapes,
    overwrite=False,
    primary="all",
    secondary="all",
):
    """Replace one scan atomically. Never append to an older scoring run."""
    import hashlib
    import json
    from itertools import product
    import numpy as np
    import nibabel as nib

    path = take_csv_file_path(output_folder, pair.original_path, original_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = path.with_suffix(".json")

    def digest(file):
        return hashlib.sha256(file.read_bytes()).hexdigest()

    signature = dict(
        scoring=digest(Path(__file__).with_name("feature_extraction.py")),
        original=digest(pair.original_path),
        stripped=digest(pair.stripped_path),
        config=vars(cfg),
        shapes=shapes,
        primary=primary,
        secondary=secondary,
    )
    if path.exists() and not overwrite:
        if metadata.exists() and json.loads(metadata.read_text()) == dict(
            signature, csv=digest(path)
        ):
            return "cached"
        raise ValueError(
            f"{path} has different or unknown inputs. Use a new run directory or --overwrite."
        )

    original, stripped = (nib.load(f) for f in (pair.original_path, pair.stripped_path))
    if (
        len(original.shape) != 3
        or original.shape != stripped.shape
        or not np.allclose(original.affine, stripped.affine, atol=1e-4)
    ):
        raise ValueError(f"Expected matching 3D images for {path.name}")
    frames = []
    for shape in shapes:
        fe = Feature_Extraction(
            stripped=str(pair.stripped_path),
            original=str(pair.original_path),
            ROI_shape=shape,
            min_step=cfg.min_step,
            max_step=cfg.max_step,
            min_power=cfg.min_power,
            max_power=cfg.max_power,
            all_steps=True,
            all_powers=True,
        )
        fe.calculate_features(calculate_MRC=True, maxima_only=True)
        frames.append(fe.MRC_results)
        del fe
    data = pd.concat(frames, ignore_index=True)
    primary_ids = range(1, 4) if primary == "all" else [int(primary)]
    secondary_ids = range(1, 9) if secondary == "all" else [int(secondary)]
    data = data[
        data.primary_rate.isin(primary_ids) & data.secondary_rate.isin(secondary_ids)
    ]
    expected = set(
        product(
            shapes,
            primary_ids,
            secondary_ids,
            range(cfg.min_step, cfg.max_step + 1),
            range(cfg.min_power, cfg.max_power + 1),
        )
    )
    actual = set(data.drop(columns="MRC_value").itertuples(index=False, name=None))
    if (
        actual != expected
        or len(data) != len(expected)
        or not np.isfinite(data.MRC_value).all()
    ):
        raise ValueError(
            f"Incomplete or undefined grid for {path.name}. Check image and ROI sizes."
        )
    tmp = path.with_suffix(".tmp")
    data.to_csv(tmp, index=False)
    tmp.replace(path)
    metadata.write_text(json.dumps(dict(signature, csv=digest(path)), indent=2))
    return "computed"

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass
class VICConfig:
    cohorts: list[str]
    sequences: list[str]

    # VIC/MRC parameters
    min_step: int
    max_step: int
    min_power: int
    max_power: int
    roi_shapes: list[str]

    # CV parameters
    n_splits: int
    seed: int


def load_config(path: str | Path) -> VICConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    config = VICConfig(
        cohorts=list(raw["cohorts"]),
        sequences=list(raw["sequences"]),
        min_step=int(raw["mrc"]["min_step"]),
        max_step=int(raw["mrc"]["max_step"]),
        min_power=int(raw["mrc"]["min_power"]),
        max_power=int(raw["mrc"]["max_power"]),
        roi_shapes=list(raw["mrc"]["roi_shapes"]),
        n_splits=int(raw["cv"]["n_splits"]),
        seed=int(raw["cv"]["seed"]),
    )
    if (
        config.min_power < 1
        or config.max_power > 2
        or config.min_power > config.max_power
        or not 1 <= config.min_step <= config.max_step <= 5
    ):
        raise ValueError("Expected steps 1–5 and powers 1–2 in increasing order.")
    for values in (config.sequences, config.cohorts, config.roi_shapes):
        if not values or len(set(values)) != len(values):
            raise ValueError(
                "Sequence, cohort and ROI lists must be nonempty and contain unique entries."
            )
    if not set(config.roi_shapes) <= {"circle", "square"} or not set(
        config.cohorts
    ) <= {"patients", "controls"}:
        raise ValueError("Unrecognized cohort or neighborhood.")
    if config.n_splits < 2:
        raise ValueError("Choose at least two folds.")
    return config

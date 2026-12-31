"""Small deterministic regressions for the numerical and selection rules."""

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from vic.analysis.cv_stat import run_cv_on_scores, summarize_cv_results
from vic.feature_extraction import Feature_Extraction, population_sd, rescale
from vic.mrc_compute import CasePair, run_grid
from vic.config import load_config
from vic.native_score import score_map


@pytest.mark.parametrize("size", [5, 8, 9, 12, 13, 24, 25, 81, 121])
def test_constant_samples_but_no_epsilon_cutoff(size):
    a = np.full((size, 2), 0.1)
    a[0, 1] = np.nextafter(0.1, 1)
    assert population_sd(a)[0] == 0
    assert population_sd(a)[1] > 0


@pytest.mark.parametrize("shape,n", [("square", 1), ("circle", 2)])
def test_flat_neighbors_and_different_center(shape, n):
    fe = object.__new__(Feature_Extraction)
    fe.ROI_shape = shape
    fe.data = np.full((1, 9, 9), 0.1)
    fe.data[0, 4, 4] = 0.5
    fe.std_all, fe.std_ngb = fe.neighborhood_standard_deviations(n)
    fe.std_diff = fe.std_all - fe.std_ngb
    fe.primary_rate = "all"
    fe.power_sq = [1, 2]
    rates = fe.primary_rates_calculation()
    assert np.isnan(rates[[0, 2], :, 0, 4, 4]).all()
    assert np.all(rates[1, :, 0, 4, 4] == 1)
    assert np.isnan(rates[:, :, 0, 2, 2]).all()


def test_zero_deviation_and_no_dynamic_range():
    fe = object.__new__(Feature_Extraction)
    fe.data = np.array([0.25, 0.5, 0.75, np.nan])
    for key in ["1", "2"]:
        np.testing.assert_equal(fe.take_denominators()[key], [0.25, 0.25, 0.25, np.nan])
    fe.data = np.full(5, 0.5)
    assert np.isnan(fe.take_denominators()["1"]).all()
    with pytest.raises(ValueError):
        rescale(fe.data)


def test_packed_subject_grid_matches_every_native_map(tmp_path):
    vol = np.zeros((16, 3, 17))
    vol[1:-1, :, 2:-1] = np.random.default_rng(42).integers(1, 120, (14, 3, 14))
    path = tmp_path / "ordered" / "patients" / "t1_tra" / "P001.nii.gz"
    path.parent.mkdir(parents=True)
    nib.save(nib.Nifti1Image(vol, np.eye(4)), path)
    cfg = load_config("config/default.yaml")
    args = (
        CasePair(path, path),
        tmp_path / "ordered",
        tmp_path / "scores",
        cfg,
        cfg.roi_shapes,
    )
    assert run_grid(*args) == "computed"
    assert run_grid(*args) == "cached"
    csv = next((tmp_path / "scores").rglob("*.csv"))
    scores = pd.read_csv(csv)
    assert len(scores) == 480
    for _, m in scores.iterrows():
        _, native, axis = score_map(path, path, m)
        assert axis == 1
        np.testing.assert_allclose(
            np.nanmax(native), m.MRC_value, rtol=1e-12, atol=1e-12
        )
    csv.write_text("invalid")
    with pytest.raises(ValueError, match="unknown inputs"):
        run_grid(*args)


def test_score_at_cutoff_and_deduplication():
    rows = []
    for power in [2, 1]:
        folds = np.repeat(np.arange(5), 2)
        labels = np.tile([0, 1], 5)
        for row in run_cv_on_scores(
            spec_min_list=[0.9],
            auc_min=0.7,
            folds=folds,
            labels=labels,
            scores=labels.astype(float),
            model_id=f"m{power}",
        ):
            assert row["thr_star"] == 1 and row["tp"] == 1 and row["tn"] == 1
            rows.append(
                dict(
                    row,
                    sequence="t1_tra",
                    shape="circle",
                    primary_rate=3,
                    secondary_rate=3,
                    step=1,
                    power=power,
                )
            )

    def select():
        return summarize_cv_results(
            pd.DataFrame(rows), min_folds_passed=5, spec_target=0, sens_target=0.5
        ).power.tolist()

    assert select() == [1]
    rows[-1]["sens_test"] = 0
    assert select() == [2]
    rows[0]["passed_threshold"] = False
    assert select() == [1]


def test_stale_scoring_version_is_rejected(tmp_path):
    import json
    from vic.h5_store import MRCRecordFile, verify_score_sources

    path = tmp_path / "synthetic.csv"
    path.write_text("test")
    records = [MRCRecordFile("patients", "t1_tra", "example", path)]
    cfg = load_config("config/default.yaml")
    with pytest.raises(ValueError, match="missing provenance"):
        verify_score_sources(records, cfg)
    path.with_suffix(".json").write_text(json.dumps({"scoring": "older"}))
    with pytest.raises(ValueError, match="Repeat step 4"):
        verify_score_sources(records, cfg)

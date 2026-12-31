"""Fast checks using synthetic images and small, known review counts."""

from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import pytest
from openpyxl import load_workbook
from vic.native_score import score_map
from vic.analysis.cv_stat import run_cv_on_scores
from vic.review import read_review, write_review
from vic.manuscript import review_summary, formula


def test_training_threshold_uses_no_held_out_scores():
    kwargs = dict(
        spec_min_list=[0.90],
        auc_min=0.70,
        folds=np.array([0, 0, 1, 1, 1, 1]),
        labels=np.array([0, 1, 0, 0, 1, 1]),
        model_id="example",
    )
    a = run_cv_on_scores(**kwargs, scores=np.array([1.0, 3.0, 1.0, 2.0, 3.0, 5.0]))[0]
    b = run_cv_on_scores(**kwargs, scores=np.array([6.0, 0.0, 1.0, 2.0, 3.0, 5.0]))[0]
    assert a["thr_star"] == b["thr_star"] == 3
    assert a["tp"] == a["tn"] == 1
    assert b["fp"] == b["fn"] == 1


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_known_focus_native_grid(tmp_path, axis):
    data = np.zeros((5, 42, 45), dtype=float)
    x, y = np.indices((36, 37))
    data[:, 3:39, 4:41] = 20 + x + y * 0.25
    data[2, 20, 20] = 200
    # Keep the focal intensity within the percentile normalization range.
    data[:, 3:5, 4:41] = 200
    volume = np.moveaxis(data, 0, axis)
    path = tmp_path / "test.nii.gz"
    nib.save(nib.Nifti1Image(volume, np.eye(4)), path)
    model = pd.Series(
        dict(shape="circle", step=1, primary_rate=3, secondary_rate=1, power=2)
    )
    _, scores, detected_axis = score_map(path, path, model)
    assert detected_axis == axis
    assert scores.shape == volume.shape
    assert np.unravel_index(np.nanargmax(np.moveaxis(scores, axis, 0)), data.shape) == (
        2,
        20,
        20,
    )
    assert np.isnan(np.moveaxis(scores, axis, 0)[0, 3, 4])
    assert "σ_nbh]²" in formula(model)


def test_review_round_trip(tmp_path):
    c = pd.DataFrame(
        [
            ["P001", "patients", 1, 3],
            ["P001", "patients", 2, 0],
            ["C001", "controls", 1, np.nan],
            ["C001", "controls", 2, 1],
        ],
        columns=["case_id", "cohort", "rank", "total"],
    )
    f = tmp_path / "form.xlsx"
    write_review(c, f)
    with pytest.raises(FileExistsError):
        write_review(c, f)
    pending = read_review(c, f)
    assert np.isnan(pending.in_brain[0]) and pending.in_brain[1] == 0
    assert np.isnan(pending.total[2])
    book = load_workbook(f)
    sheet = book.active
    assert sheet["D9"].value == "NA"
    sheet["E8"] = 1
    sheet["G9"] = 0
    book.save(f)
    result = read_review(c, f)
    assert result.in_brain[0] == 2 and result.in_brain[3] == 1
    assert review_summary(result).cases_pending.sum() == 0
    for cell, value in [("E8", 4), ("E8", -1), ("E8", 0.5), ("E8", "=1"), ("D8", 7)]:
        sheet["E8"] = 1
        sheet[cell] = value
        book.save(f)
        with pytest.raises(ValueError):
            read_review(c, f)

"""Compare local results with aggregate checkpoints from the revised study."""

import argparse
import pandas as pd

from vic.paths import VICPaths
from vic.review import candidate_counts


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected}, found {actual}")
    print(f"OK  {label}: {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--review", action="store_true", help="Check review outputs as well"
    )
    args = parser.parse_args()
    root = VICPaths.from_env().outputs_dir
    tables = root / "tables"
    scores = pd.read_hdf(root / "h5/mrc_results.h5", key="mrc/all")
    scans = scores.drop_duplicates(["case_id", "sequence"])
    check("Participants", scores.case_id.nunique(), 71)
    check("Scans", len(scans), 303)
    check("Subject scores", len(scores), 145440)
    folds = pd.read_csv(tables / "cv_single_fold_level.csv")
    passed = folds.loc[folds.passed_auc & folds.passed_threshold]
    stats = passed.groupby("model_id").agg(
        n=("fold", "nunique"), sensitivity=("sens_test", "mean")
    )
    stable = stats.loc[stats.n == 5]
    check("Configurations", folds.model_id.nunique(), 2400)
    check("Fold evaluations", len(folds), 12000)
    check("All training folds passed", len(stable), 146)
    check("Passed mean sensitivity", int(stable.sensitivity.ge(0.5).sum()), 49)
    retained = pd.read_csv(tables / "cv_single_significant.csv")
    check("Retained", len(retained), 44)
    for field, counts in {
        "sequence": {"t1_tra": 39, "t1_sag": 5},
        "shape": {"square": 18, "circle": 26},
        "primary_rate": {1: 6, 2: 21, 3: 17},
        "power": {1: 20, 2: 24},
    }.items():
        check(field, retained[field].value_counts().to_dict(), counts)
    top = pd.read_csv(tables / "cv_single_top10.csv")
    check("Top sets", len(top), 10)
    check("Top sequence", top.sequence.unique().tolist(), ["t1_tra"])
    check("Set 1", top.model_id.iloc[0], "t1_tra|circle|PR3|SR3|STEP1|PW2")
    fields = ["auc_train_mean", "sens_mean", "spec_mean", "thr_star_mean"]
    check(
        "Set 1 means",
        top[fields].iloc[0].round(3).tolist(),
        [0.766, 0.657, 0.893, 10650.087],
    )
    if not args.review:
        return
    reviewed = pd.read_csv(tables / "candidate_counts.csv")
    raw = candidate_counts(root)
    pd.testing.assert_frame_equal(raw, reviewed[raw.columns], rtol=1e-12, atol=1e-12)
    detections = reviewed.loc[reviewed.total > 0]
    check("Pending reviews", int(detections.non_brain.isna().sum()), 0)
    check("Reviewed case/set combinations", len(detections), 228)
    check("Participant count", detections.case_id.nunique(), 32)
    check(
        "Detections by rank",
        detections.groupby("rank").total.sum().tolist(),
        [49, 48, 548, 824, 756, 1903, 92, 87, 121, 80],
    )
    check("All detections", int(detections.total.sum()), 4508)
    check("Retained detections", int(detections.in_brain.sum()), 4485)
    check("Excluded detections", int(detections.non_brain.sum()), 23)
    first = detections.loc[detections["rank"] == 1]
    check(
        "Set 1 by cohort",
        first.groupby("cohort").total.sum().to_dict(),
        {"patients": 45, "controls": 4},
    )
    check(
        "Set 1 participants",
        first.cohort.value_counts().to_dict(),
        {"patients": 22, "controls": 2},
    )
    check("Set 1 retained", int(first.in_brain.sum()), 49)


if __name__ == "__main__":
    main()

"""Manuscript tables from local metadata, cross-validation and review counts."""

import ast
import numpy as np
import pandas as pd
from vic.review import COHORT

SEQUENCES = {
    "t1_tra": "T1w axial",
    "t1_sag": "T1w sagittal",
    "t2_tra": "T2w axial",
    "t2_cor": "T2w coronal",
    "t2_darkfluid_tra": "T2w FLAIR axial",
}


def interval(values, places, trim=True):
    def fmt(x):
        s = f"{x:.{places}f}"
        return s.rstrip("0").rstrip(".") if trim and places else s

    low, high = values.min(), values.max()
    return fmt(low) if low == high else f"{fmt(low)}–{fmt(high)}"


def mean_sd(values):
    mean = f"{values.mean():.2f}"
    return mean if len(values) == 1 else f"{mean} ± {values.std(ddof=1):.2f}"


def by_sequence(scans):
    for seq in dict.fromkeys([*SEQUENCES, *sorted(scans.sequence.unique())]):
        g = scans[scans.sequence == seq]
        if len(g):
            yield SEQUENCES.get(seq, seq), g


def acquisition(metadata, scans):
    keys = ["cohort", "case_id", "sequence"]
    data = scans[keys].merge(metadata, on=keys, how="left", validate="one_to_one")
    fields = ["RepetitionTime", "EchoTime", "FlipAngle", "SliceThickness"]
    if data[["ModelName", "PixelSpacing", *fields]].isna().any().any():
        raise ValueError(
            "Missing scanner or acquisition information for an analyzed scan."
        )
    data[fields] = data[fields].apply(pd.to_numeric)

    def spacing(s):
        x, y = map(float, ast.literal_eval(str(s)))
        if not np.isclose(x, y):
            raise ValueError("Two in-plane spacings require separate columns.")
        return x

    data["pixel"] = data.PixelSpacing.map(spacing)
    rows = []
    for seq, group in by_sequence(data):
        for model, g in group.groupby("ModelName"):
            rows.append(
                [
                    seq,
                    model,
                    int((g.cohort == "patients").sum()),
                    int((g.cohort == "controls").sum()),
                    *[interval(g[f], n) for f, n in zip(fields, [0, 1, 0, 1])],
                    interval(g.pixel, 2, False),
                    mean_sd(g.pixel),
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "MRI sequence",
            "Scanner model",
            "PWE (n)",
            "HC (n)",
            "TR (ms)",
            "TE (ms)",
            "Flip angle (°)",
            "Slice thickness (mm)",
            "Pixel spacing (mm)",
            "Pixel spacing mean ± SD (mm)",
        ],
    )


def demographics(subjects, scans):
    data = scans.merge(
        subjects[["case_id", "age", "sex"]],
        on="case_id",
        how="left",
        validate="many_to_one",
    )
    data["age"] = pd.to_numeric(data.age)
    data["sex"] = data.sex.str.strip().str.upper().replace({"K": "F", "E": "M"})
    if (
        not data.sex.isin(["F", "M"]).all()
        or not np.isfinite(data.age).all()
        or (data.age < 0).any()
    ):
        raise ValueError("Each analyzed case needs age in years and sex F/M or K/E.")
    rows = []
    for seq, group in by_sequence(data):
        for cohort, g in group.groupby("cohort"):
            sex_counts = f"{g.sex.eq('F').sum()} / {g.sex.eq('M').sum()}"
            rows.append(
                [
                    seq,
                    COHORT[cohort],
                    len(g),
                    sex_counts,
                    mean_sd(g.age),
                    f"{g.age.min():g}–{g.age.max():g}",
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "Sequence",
            "Cohort",
            "n",
            "Female/Male, n",
            "Age, mean ± SD (years)",
            "Age range (years)",
        ],
    )


def formula(m):
    ratio = {
        1: "σ_all / σ_nbh",
        2: "(σ_all − σ_nbh) / σ_all",
        3: "(σ_all − σ_nbh) / σ_nbh",
    }
    ao = {
        1: "",
        2: "i₀",
        3: "i_ADmed",
        4: "i_ADmid",
        5: "i₀ · i_ADmed",
        6: "i₀ · i_ADmid",
        7: "i_ADmed · i_ADmid",
        8: "i₀ · i_ADmed · i_ADmid",
    }
    factor = ao[m.secondary_rate]
    power = "²" if m.power == 2 else ""
    return f"f(v) = [{ratio[m.primary_rate]}]{power}" + (
        f" / ({factor})" if factor else ""
    )


def configurations(top):
    rows = []
    for rank, m in enumerate(top.itertuples(), 1):
        rows.append(
            [
                rank,
                SEQUENCES.get(m.sequence, m.sequence),
                m.shape[0].upper(),
                f"CR{m.primary_rate}",
                f"AO{m.secondary_rate}",
                m.step,
                m.power,
                formula(m),
                m.auc_train_mean,
                m.sens_mean,
                m.spec_mean,
                m.thr_star_mean,
            ]
        )
    return pd.DataFrame(
        rows,
        columns=[
            "Parameter set",
            "Sequence",
            "ROI",
            "CR",
            "AO",
            "n",
            "p",
            "Score formula",
            "Mean training AUC",
            "Mean test sensitivity",
            "Mean test specificity",
            "Mean optimized threshold",
        ],
    )


def review_table(data, rank=1):
    g = data[(data["rank"] == rank) & (data.total > 0)].copy()
    g["in_brain_percent"] = 100 * g.in_brain / g.total
    for col in ["total", "non_brain", "in_brain"]:
        g[col] = g[col].astype("Int64")
    return g.sort_values(["cohort", "case_id"], ascending=[False, True])[
        ["case_id", "cohort", "total", "non_brain", "in_brain", "in_brain_percent"]
    ]


def review_summary(data):
    rows = []
    for (rank, cohort), g in data[data.total.notna()].groupby(["rank", "cohort"]):
        complete = g.non_brain.notna().all()
        total = int(g.total.sum())
        kept = int(g.in_brain.sum()) if complete else None
        rows.append(
            [
                rank,
                cohort,
                len(g),
                int(g.total.gt(0).sum()),
                total,
                int(g.non_brain.isna().sum()),
                kept,
                100 * kept / total if complete and total else None,
                int(g.in_brain.gt(0).sum()) if complete else None,
            ]
        )
    return pd.DataFrame(
        rows,
        columns=[
            "rank",
            "cohort",
            "available",
            "cases_detected",
            "detected",
            "cases_pending",
            "in_brain",
            "in_brain_percent",
            "cases_with_in_brain",
        ],
    )

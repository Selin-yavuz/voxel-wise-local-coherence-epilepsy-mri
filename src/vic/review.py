"""Join the ranked configurations to native detections and anatomical review counts."""

from pathlib import Path
from vic.paths import VICPaths
from numbers import Real
import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

COHORT = {"patients": "PWE", "controls": "HC"}
PARAMS = ["sequence", "shape", "primary_rate", "secondary_rate", "step", "power"]
DEFAULT_REVIEW = VICPaths.from_env().outputs_dir / "review_pngs/Top_10_case_review.xlsx"


def candidate_counts(root=None):
    """Keep missing sequences distinct from zero detections, even for mixed rankings."""
    if root is None:
        root = VICPaths.from_env().outputs_dir
    top = pd.read_csv(root / "tables/cv_single_top10.csv")
    if top.empty:
        raise ValueError("No eligible configurations in the top table.")
    labels = pd.read_excel(root / "tables/case_labels_cv.xlsx")[["case_id", "cohort"]]
    scores = pd.read_hdf(root / "h5/mrc_results.h5", key="mrc/all")
    roster = labels.set_index("case_id", verify_integrity=True).cohort
    if set(roster.index) != set(scores.case_id):
        raise ValueError("Fold roster and scores differ.")
    result = []
    for rank, (_, m) in enumerate(top.iterrows(), 1):
        path = root / f"review_pngs/tables/rank_{rank:02}_all_voxels.csv"
        voxels = pd.read_csv(path)
        keys = ["case_id", "orig_i", "orig_j", "orig_k"]
        matches = scores.loc[(scores[PARAMS] == m[PARAMS]).all(axis=1)]
        available = matches.set_index("case_id", verify_integrity=True).MRC_value
        included = scores.loc[scores.sequence == m.sequence, "case_id"].unique()
        if set(available.index) != set(included) or not len(included):
            raise ValueError(f"Set {rank}: incomplete score table")
        if (
            voxels.duplicated(keys).any()
            or voxels[keys].isna().any().any()
            or not (voxels[PARAMS] == m[PARAMS]).all().all()
            or not np.allclose(
                voxels.threshold.astype(float), m.thr_star_mean, rtol=1e-12, atol=0
            )
            or not (voxels.rate_value.astype(float) >= m.thr_star_mean).all()
            or not voxels.cohort.eq(voxels.case_id.map(roster)).all()
        ):
            raise ValueError(f"Set {rank}: inconsistent candidate file {path}")
        maxima = voxels.groupby("case_id").rate_value.max()
        positive = available[available >= m.thr_star_mean]
        if set(maxima.index) != set(positive.index) or not np.allclose(
            maxima.reindex(positive.index).to_numpy(float),
            positive.to_numpy(float),
            rtol=1e-12,
            atol=1e-12,
        ):
            raise ValueError(f"Set {rank}: detections disagree with subject maxima")
        counts = voxels.groupby("case_id").size()
        for case, cohort in roster.items():
            total = int(counts.get(case, 0)) if case in available else None
            result.append(
                (case, cohort, rank, m.sequence, m.model_id, m.thr_star_mean, total)
            )
    return pd.DataFrame(
        result,
        columns=[
            "case_id",
            "cohort",
            "rank",
            "sequence",
            "model_id",
            "threshold",
            "total",
        ],
    )


def layout(counts):
    matrix = counts.pivot(index="case_id", columns="rank", values="total")
    matrix = matrix.loc[matrix.gt(0).any(axis=1)]
    groups = counts.drop_duplicates("case_id").set_index("case_id").cohort
    headers = ["Case ID", "Cohort"]
    for rank in matrix.columns:
        headers.extend([f"Set {rank}\nTotal", f"Set {rank}\nNon-brain"])
    rows = {}
    for case in sorted(matrix.index, key=lambda c: (groups[c] != "patients", c)):
        row = [case, COHORT[groups[case]]]
        for n in matrix.loc[case]:
            row.extend(["NA" if pd.isna(n) else int(n), None])
        rows[case] = row
    return headers, rows


def write_review(counts, path=DEFAULT_REVIEW):
    """Create a new single-sheet review form. Never overwrite manual work."""
    headers, rows = layout(counts)
    book = Workbook()
    sheet = book.active
    sheet.title = "Review"
    sheet.freeze_panes = "D8"
    sheet.sheet_view.showGridLines = False
    sheet.column_dimensions["A"].width = 2
    sheet["B2"] = "Candidate voxel review by parameter set"
    sheet["B2"].font = Font(size=14, bold=True, color="213C52")
    sheet["B3"] = "Review"
    if {"model_id", "threshold"}.issubset(counts.columns):
        book.properties.keywords = review_signature(counts)
    sheet["B5"] = (
        "Enter the number of candidate voxels outside brain tissue. Enter 0 if all are within brain tissue."
    )
    sheet["B6"] = (
        "Only cases with detections are listed. NA indicates an unavailable sequence."
    )
    sheet.row_dimensions[7].height = 34
    for j, title in enumerate(headers, 2):
        col = get_column_letter(j)
        sheet.column_dimensions[col].width = 15
        cell = sheet.cell(7, j, title)
        cell.font = Font(bold=True, size=10)
        cell.alignment = Alignment(
            horizontal="center", vertical="center", wrap_text=True
        )
        cell.fill = PatternFill("solid", fgColor="F2F2F2")
        if j >= 5 and j % 2 == 1 and rows:
            left = get_column_letter(j - 1)
            validation = DataValidation(
                type="whole",
                operator="between",
                formula1="0",
                formula2=f'IF({left}8="NA",0,{left}8)',
                allow_blank=True,
                showErrorMessage=True,
            )
            validation.error = "Use a whole number between zero and the total."
            sheet.add_data_validation(validation)
            validation.add(f"{col}8:{col}{7+len(rows)}")
    for i, row in enumerate(rows.values(), 8):
        for j, value in enumerate(row, 2):
            cell = sheet.cell(i, j, value)
            if j >= 5 and j % 2 == 1:
                cell.fill = PatternFill(
                    "solid",
                    fgColor="FFF2CC" if row[j - 3] not in (0, "NA") else "F1F4F7",
                )
    sheet.auto_filter.ref = f"B7:{get_column_letter(1+len(headers))}{7+len(rows)}"
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as file:
        book.save(file)


def review_signature(counts):
    import hashlib

    model_keys = (
        counts[["rank", "model_id", "threshold"]].drop_duplicates().sort_values("rank")
    )
    return (
        "VIC-"
        + hashlib.sha256(
            model_keys.to_csv(
                index=False, float_format="%.13g", lineterminator="\n"
            ).encode()
        ).hexdigest()
    )


def read_review(counts, path=DEFAULT_REVIEW):
    """Allow reordered cases. Reject altered totals, duplicates and invalid entries."""
    headers, expected = layout(counts)
    book = load_workbook(path, data_only=False)
    signature = book.properties.keywords or ""
    if signature.startswith("VIC-") and signature != review_signature(counts):
        raise ValueError("This review used different models or thresholds.")
    sheet = book["Review"]
    if [sheet.cell(7, j).value for j in range(2, len(headers) + 2)] != headers:
        raise ValueError("Review headers do not match the ranked sets.")
    rejected = {}
    seen = set()
    from openpyxl.utils import range_boundaries

    last = sheet.max_row
    if "Top10CaseReview" in sheet.tables:
        last = range_boundaries(sheet.tables["Top10CaseReview"].ref)[3]
    for row in sheet.iter_rows(
        min_row=8, max_row=last, min_col=2, max_col=len(headers) + 1, values_only=True
    ):
        case = row[0]
        if case is None and not any(x is not None for x in row):
            continue
        if case not in expected or case in seen:
            raise ValueError(f"Unknown or duplicate case {case}")
        seen.add(case)
        if row[1] != expected[case][1] or list(row[2::2]) != expected[case][2::2]:
            raise ValueError(f"Changed cohort or detection totals for {case}")
        for rank, (n, x) in enumerate(zip(row[2::2], row[3::2]), 1):
            if x is None:
                continue
            if (
                n == "NA"
                or isinstance(x, bool)
                or not isinstance(x, Real)
                or not float(x).is_integer()
                or not 0 <= x <= n
            ):
                raise ValueError(f"Invalid non-brain count for {case}, set {rank}")
            rejected[case, rank] = int(x)
    if seen != set(expected):
        raise ValueError("Review is missing one or more cases.")
    result = counts.copy()
    result["non_brain"] = [
        0 if r.total == 0 else rejected.get((r.case_id, r.rank), np.nan)
        for r in counts.itertuples()
    ]
    result["in_brain"] = result.total - result.non_brain
    return result

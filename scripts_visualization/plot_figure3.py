"""Regenerate a 2-by-2 score-map/MRI figure with matched native-pixel detail views.

Uses the same scoring module as the subject analysis.
Only the MRI panels show the candidate and the ROI used to compute its score.
No anatomical or epileptogenic confirmation is inferred by this plot.
"""

from pathlib import Path
import argparse
import re
import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.patches import Circle, Rectangle
import matplotlib.patheffects as pe
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox

# Use the code in this checkout even if an earlier vic package is installed.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vic.mrc_compute import find_case_pairs
from vic.paths import VICPaths
from vic.review import candidate_counts, read_review, DEFAULT_REVIEW, PARAMS
from vic.native_score import score_map
from vic.feature_extraction import take_pixel_numbers_of_kernel

# Edit these values and run this file without arguments, or override them on the CLI.
# Candidate 1 has the highest score within this case and parameter set.
SETTINGS = dict(
    case="P001",
    sequence="t1_tra",
    shape="square",
    cr=2,
    ao=8,
    n=2,
    power=2,
    candidate=1,
)

PATHS = VICPaths(Path(__file__).resolve().parents[1])
ROOT = PATHS.outputs_dir
NATIVE = ["orig_i", "orig_j", "orig_k"]


def resolve_rank(top, sequence, shape, cr, ao, n, power):
    """Match all six settings. Never borrow another configuration's threshold."""
    settings = dict(
        sequence=sequence,
        shape=shape,
        primary_rate=cr,
        secondary_rate=ao,
        step=n,
        power=power,
    )
    matches = np.flatnonzero(top[list(settings)].eq(pd.Series(settings)).all(axis=1))
    if len(matches) != 1:
        raise ValueError(
            f"Expected one matching configuration in cv_single_top10.csv, found {len(matches)}."
        )
    return int(matches[0]) + 1


def ranked_model(top, rank):
    if not 1 <= rank <= len(top):
        raise ValueError("Parameter set out of range.")
    model = top.iloc[rank - 1]
    if not float(model.step).is_integer() or model.step < 1:
        raise ValueError(f"Invalid step for set {rank}.")
    if not np.isfinite(model.thr_star_mean) or model.thr_star_mean <= 0:
        raise ValueError(f"Invalid threshold for set {rank}.")
    return model


def ranked_candidates(top, rank, root):
    """Use one ranking row for scoring, ROI geometry and threshold."""
    model = ranked_model(top, rank)
    rows = pd.read_csv(
        root / f"review_pngs/tables/rank_{rank:02}_all_voxels.csv",
        dtype={"case_id": str},
    )
    if not (rows[PARAMS] == model[PARAMS]).all().all() or not np.allclose(
        rows.threshold, model.thr_star_mean, rtol=1e-12, atol=0
    ):
        raise ValueError(
            f"Set {rank} detections disagree with the ranking. Check the run."
        )
    return model, rows


def direct_detections(model, case, paths):
    """After cross-validation, one scan suffices even without Step 8 tables."""
    pairs = find_case_pairs(
        paths.ordered_dir,
        paths.stripped_dir,
        ["patients", "controls"],
        [model.sequence],
    )
    matches = [
        p for p in pairs if p.original_path.name in {case + ".nii", case + ".nii.gz"}
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one original and stripped MRI pair for {case}, {model.sequence}."
        )
    pair = matches[0]
    result = score_map(pair.stripped_path, pair.original_path, model)
    _, native, axis = result
    valid = np.isfinite(native) & (native >= model.thr_star_mean)
    # Match the slice-first traversal used by Step 8, including for tied values.
    points = np.argwhere(np.moveaxis(valid, axis, 0))
    order = [axis] + [a for a in range(3) if a != axis]
    ijk = points[:, np.argsort(order)]
    rows = pd.DataFrame(ijk, columns=NATIVE)
    rows["rate_value"] = native[tuple(ijk.T)]
    return rows, result


def candidate_by_number(rows, number):
    """Same descending within-case ordering as the candidate image exporter."""
    if not 1 <= number <= len(rows):
        raise ValueError(
            f"Candidate number must be between 1 and {len(rows)} for this case."
        )
    return rows.sort_values("rate_value", ascending=False).iloc[number - 1]


def candidate_from_png(path, top, root=ROOT):
    """Resolve the set from its directory and the native voxel from the detection table."""
    path = path.expanduser()
    if not path.is_file():
        raise ValueError(f"Candidate PNG not found: {path}")
    folder = re.fullmatch(r"Parameter_Set_(\d+)", path.parent.parent.name)
    name = re.fullmatch(
        r"(.+)_z(\d+)_x(\d+)_y(\d+)_rank(\d+)_(?:slice|zoom)\.png", path.name
    )
    if not folder or not name:
        raise ValueError(
            "Use a slice or zoom PNG in its original Parameter_Set folder."
        )
    rank = int(folder[1])
    model, rows = ranked_candidates(top, rank, root)
    expected = (
        f"{model.sequence}_{model['shape']}_PR{int(model.primary_rate)}"
        f"_SR{int(model.secondary_rate)}_PW{int(model.power)}_STEP{int(model.step)}"
    )
    if path.parent.name != expected:
        raise ValueError(
            f"Parameter folder disagrees with set {rank}. Expected {expected}."
        )
    case = name[1]
    z, x, y, position = map(int, name.groups()[1:])
    case_rows = rows.loc[rows.case_id == case]
    proc = ["proc_axis0", "proc_axis1", "proc_axis2"]
    match = case_rows.loc[(case_rows[proc] == [z, x, y]).all(axis=1)]
    if len(match) != 1 or not 1 <= position <= len(case_rows):
        raise ValueError("No unique matching detection for this PNG.")
    # Equal scores can be ordered differently by different pandas versions.
    if (
        case_rows.rate_value.sort_values(ascending=False).iloc[position - 1]
        != match.rate_value.iloc[0]
    ):
        raise ValueError("The PNG candidate rank disagrees with the saved scores.")
    return rank, model, case, case_rows, match[NATIVE].iloc[0].astype(int).tolist()


def roi_offsets(shape, step):
    """Offsets of pixel centers in the full 2-D neighborhood, including (0, 0)."""
    if shape not in ("circle", "square") or step < 1:
        raise ValueError(f"Invalid ROI: {shape}, n={step}")
    offsets = range(-step, step + 1)
    return [
        (x, y)
        for x in offsets
        for y in offsets
        if shape == "square" or x * x + y * y <= step * step
    ]


def detail_width(step, override=None):
    """Pad the full (2n+1)-pixel bounding box by five native pixels on every side."""
    roi_width = 2 * step + 1
    width = roi_width + 10 if override is None else override
    if width <= roi_width or width % 2 == 0:
        raise ValueError(
            f"Detail width must be odd and greater than {roi_width} pixels."
        )
    return width


def draw_roi(ax, i, j, shape, step, detail):
    """The transposed panels use native in-plane indices as horizontal and vertical axes."""
    if detail:
        # A circle can pass through pixel centers. Show all the sampled cells in full.
        for dx, dy in roi_offsets(shape, step):
            cell = Rectangle(
                (i + dx - 0.5, j + dy - 0.5),
                1,
                1,
                fill=False,
                edgecolor="white",
                linewidth=0.4,
                alpha=0.6,
                zorder=7,
            )
            cell.set_path_effects(
                [pe.Stroke(linewidth=0.85, foreground="#232323"), pe.Normal()]
            )
            ax.add_patch(cell)
    lw = 2.0 if detail else 0.7
    style = dict(fill=False, edgecolor="#ff3038", linewidth=lw, zorder=8)
    if shape == "circle":
        outline = Circle((i, j), step, **style)
    elif shape == "square":
        side = 2 * step + 1
        outline = Rectangle((i - side / 2, j - side / 2), side, side, **style)
    else:
        raise ValueError(f"Unknown ROI shape: {shape}")
    outline.set_path_effects(
        [pe.Stroke(linewidth=lw * 1.6, foreground="white"), pe.Normal()]
    )
    ax.add_patch(outline)
    # Keep the marker inside the center pixel even in the smallest circular ROI.
    ax.add_patch(
        Circle(
            (i, j),
            0.16 if detail else 0.34,
            facecolor="#008bff",
            edgecolor="white",
            linewidth=0.7 if detail else 0.14,
            zorder=9,
            gid="candidate-center",
        )
    )
    return outline


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    target = ap.add_mutually_exclusive_group()
    target.add_argument("--case")
    target.add_argument(
        "--candidate-png", type=Path, help="Original slice or zoom PNG path"
    )
    ap.add_argument("--rank", type=int, help="Parameter set for --case (default 1)")
    ap.add_argument("--sequence")
    ap.add_argument("--shape", choices=["circle", "square"])
    ap.add_argument("--cr", "--primary-rate", type=int)
    ap.add_argument("--ao", "--secondary-rate", type=int)
    ap.add_argument("--n", "--step", type=int)
    ap.add_argument("--power", type=int)
    location = ap.add_mutually_exclusive_group()
    location.add_argument(
        "--candidate", type=int, help="Within-case score rank, starting at 1"
    )
    location.add_argument(
        "--voxel",
        type=int,
        nargs=3,
        metavar=("I", "J", "K"),
        help="Confirmed native zero-based coordinate",
    )
    default_review = DEFAULT_REVIEW
    ap.add_argument("--review", type=Path, default=default_review)
    ap.add_argument(
        "--zoom-pixels", type=int, help="Override the automatic width (2n + 11 pixels)"
    )
    args = ap.parse_args()
    fields = ("sequence", "shape", "cr", "ao", "n", "power")
    supplied = [key for key in fields if getattr(args, key) is not None]
    cached_map = None
    try:
        top = pd.read_csv(ROOT / "tables/cv_single_top10.csv")
        if args.candidate_png:
            if supplied or any(
                x is not None for x in (args.rank, args.voxel, args.candidate)
            ):
                ap.error(
                    "--candidate-png already identifies the parameter set and voxel."
                )
            args.rank, m, args.case, case_rows, args.voxel = candidate_from_png(
                args.candidate_png, top
            )
        else:
            if supplied and args.rank is not None:
                ap.error("Choose either --rank or explicit model parameters.")
            if supplied and len(supplied) != len(fields):
                ap.error("Supply all of --sequence --shape --cr --ao --n --power.")
            if args.case is None and (supplied or args.rank is not None):
                ap.error("Supply --case with model parameters or --rank.")
            if supplied:
                args.rank = resolve_rank(
                    top, **{key: getattr(args, key) for key in fields}
                )
            elif args.case is None:
                args.case = SETTINGS["case"]
                args.rank = resolve_rank(top, **{key: SETTINGS[key] for key in fields})
                if args.candidate is None and args.voxel is None:
                    args.candidate = SETTINGS["candidate"]
            elif args.rank is None:
                args.rank = 1
            m = ranked_model(top, args.rank)
            table = ROOT / f"review_pngs/tables/rank_{args.rank:02}_all_voxels.csv"
            if table.exists():
                m, candidates = ranked_candidates(top, args.rank, ROOT)
                case_rows = candidates.loc[candidates.case_id == args.case]
            else:
                print("No saved candidate table. Computing the selected MRI directly.")
                case_rows, cached_map = direct_detections(m, args.case, PATHS)
    except (ValueError, FileNotFoundError) as error:
        ap.error(str(error))
    shape, step = str(m["shape"]), int(m.step)
    offsets = roi_offsets(shape, step)
    n_pixels = len(offsets)
    if n_pixels != take_pixel_numbers_of_kernel(2 * step + 1, shape):
        raise ValueError("ROI pixel count disagrees with the scoring kernel.")
    try:
        width = detail_width(step, args.zoom_pixels)
    except ValueError as error:
        ap.error(str(error))
    print(
        f"Set {args.rank}: {m.model_id}, n={step}, {n_pixels} pixels including center, "
        f"detail {width} x {width}"
    )
    if case_rows.empty:
        ap.error("No candidates for this case and rank.")
    manual = args.voxel is not None and not args.candidate_png
    confirmed = False
    if args.voxel is None:
        try:
            selected = candidate_by_number(
                case_rows, 1 if args.candidate is None else args.candidate
            )
        except ValueError as error:
            ap.error(str(error))
    else:
        matches = case_rows[(case_rows[NATIVE] == args.voxel).all(axis=1)]
        if len(matches) != 1:
            ap.error("Choose one detected native coordinate for this case and set.")
        selected = matches.iloc[0]
    if args.review != default_review and not args.review.is_file():
        ap.error(f"Review file not found: {args.review}")
    if (
        args.review.is_file()
        and cached_map is None
        and (args.voxel is not None or args.candidate is not None)
    ):
        review = read_review(candidate_counts(ROOT), args.review)
        kept = review.loc[
            (review.case_id == args.case) & (review["rank"] == args.rank), "in_brain"
        ].item()
        # A partial case-level count alone cannot identify the retained voxels.
        confirmed = kept > 0 if manual else kept == len(case_rows)
    if manual and not confirmed:
        ap.error(
            "Manual confirmation needs the candidate tables and a completed case review."
        )
    if not confirmed:
        print("Saving an example without individual anatomical confirmation.")
    if cached_map is None:
        cached_map = score_map(selected.stripped_path, selected.original_path, m)
    source, native, axis = cached_map
    brain = source.get_fdata()
    i, j, k = (int(selected[x]) for x in NATIVE)
    print(f"{args.case}: native voxel ({i}, {j}, {k}), threshold {m.thr_star_mean:.3f}")
    value = float(native[i, j, k])
    threshold = float(m.thr_star_mean)
    np.testing.assert_allclose(value, selected.rate_value, rtol=1e-12, atol=1e-12)
    if args.voxel is None and args.candidate in (None, 1):
        np.testing.assert_allclose(value, np.nanmax(native), rtol=1e-12, atol=1e-12)
    observed = set(map(tuple, np.argwhere(np.isfinite(native) & (native >= threshold))))
    expected = set(
        map(tuple, case_rows[["orig_i", "orig_j", "orig_k"]].astype(int).to_numpy())
    )
    if observed != expected or not value >= threshold:
        raise ValueError(
            "Native candidate coordinates disagree with the saved detections."
        )
    point = [i, j, k]
    z = point.pop(axis)
    i, j = point
    image = np.moveaxis(brain, axis, 0)[z]
    map_slice = np.moveaxis(native, axis, 0)[z]
    mask = image > 0
    ii, jj = np.where(mask)
    # Matched square overview bounds; titles lie outside the data panels.
    midx = float((ii.min() + ii.max()) / 2)
    midy = float((jj.min() + jj.max()) / 2)
    span = max(
        ii.max() - ii.min() + 25,
        jj.max() - jj.min() + 25,
        2 * max(abs(i - midx), abs(j - midy)) + width + 2,
    )
    xlim = (midx - span / 2, midx + span / 2)
    ylim = (midy - span / 2, midy + span / 2)
    half = width / 2
    zoom_xlim = (i - half, i + half)
    zoom_ylim = (j - half, j + half)

    # Share color and grayscale normalization across overview and detail panels.
    if threshold <= 0:
        ap.error("Positive display threshold required.")
    norm = PowerNorm(gamma=0.25, vmin=0, vmax=threshold, clip=False)
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("black")
    cmap.set_over(cmap(1.0))
    lo, hi = np.percentile(image[mask], [1, 99])
    fig = plt.figure(figsize=(14, 14), facecolor="white")
    left = fig.add_axes([0.015, 0.55, 0.405, 0.405])
    right = fig.add_axes([0.58, 0.55, 0.405, 0.405])
    zoom_left = fig.add_axes([0.015, 0.075, 0.405, 0.405])
    zoom_right = fig.add_axes([0.58, 0.075, 0.405, 0.405])
    cax = fig.add_axes([0.435, 0.12, 0.022, 0.77])
    axes = (left, right, zoom_left, zoom_right)
    for ax in (left, zoom_left):
        im = ax.imshow(
            np.ma.masked_invalid(map_slice.T),
            origin="lower",
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
        )
    left.contour(mask.T, levels=[0.5], colors=["#d0d0d0"], linewidths=0.8)
    for ax in (right, zoom_right):
        ax.imshow(
            image.T,
            origin="lower",
            cmap="gray",
            vmin=lo,
            vmax=hi,
            interpolation="nearest",
        )
    for index, ax in enumerate(axes):
        detail = index >= 2
        ax.set_facecolor("black")
        ax.set_xlim(zoom_xlim if detail else xlim)
        ax.set_ylim(zoom_ylim if detail else ylim)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        # Each score-map cell has its own neighborhood. Draw the selected
        # candidate's sampling geometry only on the source MRI intensities.
        if ax in (right, zoom_right):
            draw_roi(ax, i, j, shape, step, detail)
        if not detail:
            window = Rectangle(
                (zoom_xlim[0], zoom_ylim[0]),
                width,
                width,
                fill=False,
                edgecolor="white",
                linewidth=0.85,
                linestyle=(0, (3, 2)),
                zorder=7,
            )
            window.set_path_effects(
                [pe.Stroke(linewidth=1.45, foreground="#202020"), pe.Normal()]
            )
            ax.add_patch(window)
    left.set_title(
        f"A. Coherence score map\nThreshold T = {threshold:,.1f}",
        loc="left",
        fontsize=17,
        pad=12,
    )
    right.set_title(
        f"B. MRI\nCandidate score = {value:,.1f}", loc="left", fontsize=17, pad=12
    )
    zoom_left.set_title(
        f"C. Coherence map — detail\n{width} × {width} native pixels",
        loc="left",
        fontsize=17,
        pad=12,
    )
    zoom_right.set_title(
        f"D. MRI — detail\nCenter pixel and {n_pixels-1} neighbors",
        loc="left",
        fontsize=17,
        pad=12,
    )
    cb = fig.colorbar(im, cax=cax, extend="max")
    ticks = (
        [0, 2000, 4000, 6000, 8000, threshold]
        if threshold > 8000
        else list(np.linspace(0, threshold, 5))
    )
    cb.set_ticks(ticks)
    cb.ax.yaxis.set_major_formatter(
        FuncFormatter(
            lambda x, pos: f"{x:,.1f}" if abs(x - threshold) < 1e-7 else f"{x:,.0f}"
        )
    )
    cb.set_label("Coherence score", fontsize=13, labelpad=10)
    cb.ax.tick_params(labelsize=12)
    for dx, dy in offsets:
        assert zoom_xlim[0] <= i + dx - 0.5 and i + dx + 0.5 <= zoom_xlim[1]
        assert zoom_ylim[0] <= j + dy - 0.5 and j + dy + 0.5 <= zoom_ylim[1]
    assert left.get_xlim() == right.get_xlim() and left.get_ylim() == right.get_ylim()
    assert (
        zoom_left.get_xlim() == zoom_right.get_xlim()
        and zoom_left.get_ylim() == zoom_right.get_ylim()
    )
    assert np.diff(zoom_left.get_xlim())[0] == np.diff(zoom_left.get_ylim())[0] == width
    assert left.images[0].norm is zoom_left.images[0].norm
    assert right.images[0].get_clim() == zoom_right.images[0].get_clim()
    # Verify that labels stay on the page without producing a separate preview.
    assert len(left.patches) == 1 and not zoom_left.patches  # overview zoom box only
    for ax in (right, zoom_right):
        assert sum(p.get_gid() == "candidate-center" for p in ax.patches) == 1
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in axes:
        box = ax._left_title.get_window_extent(renderer)
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(
            box.x1, box.y1
        ), "Panel title exceeds page bounds"
    out = ROOT / "figures/score_map_examples"
    out.mkdir(parents=True, exist_ok=True)
    stem = (
        "Figure_3" if confirmed else "Example"
    ) + f"_{args.case}_rank{args.rank}_{i}_{j}_{z}_ROI"
    # Match the lower margin to the left margin. Explanations belong in the caption.
    w, h = fig.get_size_inches()
    bottom = zoom_left.get_position().y0 * h - left.get_position().x0 * w
    fig.savefig(
        out / f"{stem}.png",
        dpi=300,
        facecolor="white",
        bbox_inches=Bbox.from_extents(0, bottom, w, h),
    )
    plt.close(fig)
    print(out / f"{stem}.png")


if __name__ == "__main__":
    main()

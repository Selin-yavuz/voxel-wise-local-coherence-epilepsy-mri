"""Reproducible workflow diagram for the corrected manuscript calculation."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from vic.manuscript import SEQUENCES
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch


def workflow(output):
    fig = plt.figure(figsize=(12, 7))
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")
    positions = {
        "A": (0.2, 3.8),
        "B": (4.2, 3.8),
        "C": (8.2, 3.8),
        "D": (8.2, 0.3),
        "E": (4.2, 0.3),
        "F": (0.2, 0.3),
    }
    contents = {
        "A": (
            "MRI preprocessing",
            "DICOM → NIfTI\nSkull stripping\n1st–99th percentile normalization\nNative image grid retained",
        ),
        "B": (
            "2D neighborhood ROIs",
            "Square or circular ROI\nStep n = 1, 2, 3, 4, 5 pixels\nComplete valid neighborhoods only\nCenter voxel included in full ROI",
        ),
        "C": (
            "Local variability and ratios",
            r"$\sigma_{all}$: full ROI standard deviation"
            + "\n"
            + r"$\sigma_{nbh}$: neighbors only"
            + "\n"
            + r"$CR_1=\sigma_{all}/\sigma_{nbh}$"
            + "\n"
            + r"$CR_2=(\sigma_{all}-\sigma_{nbh})/\sigma_{all}$"
            + "\n"
            + r"$CR_3=(\sigma_{all}-\sigma_{nbh})/\sigma_{nbh}$",
        ),
        "D": (
            "Direct voxel-wise score",
            r"$f(v)=\frac{(CR_x(v))^p}{AO_y(v)}$"
            + "\n\nx ∈ {1, 2, 3}; y ∈ {1, …, 8}\np ∈ {1, 2}\nPower applies to the complete ratio\nNo additional score median-centering",
        ),
        "E": (
            "Subject-level evaluation",
            "Subject score = maximum voxel score\nFive-fold cross-validation\nTrain AUC ≥ 0.70, specificity ≥ 0.90\nApply training threshold to test fold\nMean held-out sensitivity ≥ 0.50\nRank and retain the top 10",
        ),
        "F": (
            "Candidate localization",
            "Generate maps using the same score\nFor exploratory visualization:\nuse mean training-fold threshold\nExport candidate coordinates\nAnatomical review of candidate locations",
        ),
    }
    for letter, (x, y) in positions.items():
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                3.6,
                2.85,
                boxstyle="round,pad=0.07",
                linewidth=1.1,
                edgecolor="#1c3954",
                facecolor="#f4f8fc",
            )
        )
        title, body = contents[letter]
        ax.text(
            x + 0.12,
            y + 2.56,
            f"{ord(letter)-64}. {title}",
            fontsize=11.2,
            fontweight="bold",
            va="top",
            color="#17354b",
        )
        ax.text(
            x + 0.12,
            y + 2.12,
            body,
            fontsize=9.7,
            va="top",
            linespacing=1.65,
            color="#172b3a",
        )
    for start, end in [
        ((3.86, 5.2), (4.1, 5.2)),
        ((7.86, 5.2), (8.1, 5.2)),
        ((10, 3.65), (10, 3.24)),
        ((8.1, 1.7), (7.86, 1.7)),
        ((4.1, 1.7), (3.86, 1.7)),
    ]:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=12,
                color="#17354b",
                linewidth=1.2,
            )
        )
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)


def heatmap(rows, measure, output):
    colors = [
        "#edf1f7",
        "#d7e7fa",
        "#92c4f6",
        "#5099e8",
        "#f4a000",
        "#bd1f26",
        "#777777",
        "#CBBCE3",
    ]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, 8, 1), 8)
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.2))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.88, bottom=0.22, hspace=0.38)
    reviewed = measure == "in_brain"
    title = (
        "Candidates within brain tissue"
        if reviewed
        else "Pipeline-detected candidate counts"
    )
    seqs = rows.sequence.unique()
    if len(seqs) == 1:
        title += " on " + SEQUENCES.get(seqs[0], seqs[0]) + " MRI"
    fig.suptitle(title, fontsize=15, y=0.96)
    ranks = sorted(rows["rank"].unique())
    for ax, cohort, label in zip(
        axes, ["patients", "controls"], ["Patients", "Controls"]
    ):
        sub = rows[rows.cohort == cohort]
        ids = sorted(sub.case_id.unique())
        total = len(ids)

        def grid(key):
            return (
                sub.pivot(index="rank", columns="case_id", values=key)
                .loc[ranks, ids]
                .to_numpy(dtype=float)
            )

        counts = grid(measure)
        missing = np.isnan(grid("total"))
        pending = np.isnan(counts) & ~missing
        bins = np.select(
            [counts == 0, counts == 1, counts <= 5, counts <= 20, counts <= 100],
            [0, 1, 2, 3, 4],
            default=5,
        )
        bins[missing] = 6
        bins[pending] = 7
        ax.imshow(bins, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        detail = f", available n = {int((~missing[0]).sum())}" if len(seqs) == 1 else ""
        ax.set_title(
            f"{label} (N = {total}{detail})",
            loc="left",
            fontsize=12,
            fontweight="bold",
            pad=8,
        )
        ax.set_xticks(range(total), ids, rotation=90, fontsize=8)
        ax.set_yticks(
            range(len(ranks)),
            [
                f"Set {i}"
                + (f" {sub[sub['rank']==i].sequence.iloc[0]}" if len(seqs) > 1 else "")
                for i in ranks
            ],
            fontsize=9,
        )
        ax.set_xticks(np.arange(-0.5, total, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(ranks), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.5)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_ylabel("Parameter sets")
        for y, x in zip(*np.where(missing)):
            ax.text(x, y, "NA", ha="center", va="center", fontsize=6, color="white")
    if len(seqs) > 1:
        fig.subplots_adjust(left=0.22)
    labels = ["0", "1", "2–5", "6–20", "21–100", ">100", "NA"]
    if reviewed:
        labels.append("Pending")
    fig.legend(
        handles=[
            Patch(facecolor=c, edgecolor="#64748b", label=l)
            for c, l in zip(colors, labels)
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.075),
        ncol=len(labels),
        frameon=False,
        title="Candidate voxels",
    )
    fig.text(
        0.065,
        0.045,
        "Each set uses the mean training-fold threshold. NA indicates an unavailable sequence.",
        fontsize=9,
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)

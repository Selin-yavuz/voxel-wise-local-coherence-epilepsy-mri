"""Create the review form or read it to update Table 4 and review figures."""

from pathlib import Path
from vic.paths import VICPaths
import argparse
from vic.review import DEFAULT_REVIEW, candidate_counts, read_review, write_review
from vic.manuscript import review_table, review_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["create", "read"])
    parser.add_argument("--file", type=Path, default=DEFAULT_REVIEW)
    args = parser.parse_args()
    counts = candidate_counts()
    dest = VICPaths.from_env().outputs_dir / "tables"
    if args.action == "create":
        if args.file.exists():
            parser.error("Review already exists. Use read, or specify another --file.")
        write_review(counts, args.file)
        print(args.file)
    data = read_review(counts, args.file)
    data.to_csv(dest / "candidate_counts.csv", index=False)
    review_table(data).to_csv(
        dest / "Table_4.csv", na_rep="Pending", float_format="%.2f", index=False
    )
    summary = review_summary(data)
    summary.to_csv(dest / "review_summary.csv", index=False)
    from vic.figures import heatmap

    heatmap(data, "total", (VICPaths.from_env().outputs_dir / "figures/Figure_2.png"))
    if args.action == "read":
        heatmap(
            data,
            "in_brain",
            (VICPaths.from_env().outputs_dir / "figures/Reviewed_counts.png"),
        )
    print(f"{summary.cases_pending.sum()} case/set entries pending review.")


if __name__ == "__main__":
    main()

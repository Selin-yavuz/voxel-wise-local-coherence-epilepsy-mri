"""Plot unreviewed candidate counts from the ranked detections."""

from pathlib import Path
from vic.paths import VICPaths
from vic.figures import heatmap
from vic.review import candidate_counts

if __name__ == "__main__":
    heatmap(
        candidate_counts(),
        "total",
        (VICPaths.from_env().outputs_dir / "figures/Figure_2.png"),
    )

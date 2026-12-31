"""Draw the manuscript workflow for the default configuration."""

from pathlib import Path
from vic.paths import VICPaths
from vic.figures import workflow

if __name__ == "__main__":
    workflow((VICPaths.from_env().outputs_dir / "figures/Figure_1.png"))

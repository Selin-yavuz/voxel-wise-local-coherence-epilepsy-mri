"""Verify plotted pixels against the scoring function for every supported ROI."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle
from vic.feature_extraction import Feature_Extraction
from scripts_visualization.plot_figure3 import (
    candidate_from_png,
    draw_roi,
    candidate_by_number,
    direct_detections,
    resolve_rank,
    detail_width,
)
from types import SimpleNamespace
from unittest.mock import patch


class FigureROITests(unittest.TestCase):
    def test_auto_zoom_and_override(self):
        for n in range(1, 6):
            self.assertEqual((detail_width(n) - (2 * n + 1)) / 2, 5)
        self.assertEqual(detail_width(1, 25), 25)
        for invalid in [3, 10, 0]:
            with self.assertRaises(ValueError):
                detail_width(1, invalid)

    def test_exact_configuration_and_candidate(self):
        opts = dict(
            sequence="t1_tra",
            shape="circle",
            primary_rate=3,
            secondary_rate=3,
            step=1,
            power=2,
        )
        top = pd.DataFrame([opts, dict(opts, step=4), dict(opts, step=4, power=1)])
        self.assertEqual(resolve_rank(top, "t1_tra", "circle", 3, 3, 4, 1), 3)
        with self.assertRaises(ValueError):
            resolve_rank(top, "t1_tra", "circle", 3, 3, 2, 1)
        with self.assertRaises(ValueError):
            resolve_rank(pd.DataFrame([opts, opts]), "t1_tra", "circle", 3, 3, 1, 2)
        rows = pd.DataFrame(dict(rate_value=[5, 2, 10], orig_i=[12, 14, 15]))
        self.assertEqual(candidate_by_number(rows, 2).orig_i, 12)
        for invalid in [0, 4]:
            with self.assertRaises(ValueError):
                candidate_by_number(rows, invalid)

    def test_direct_detection_without_review_images_or_tables(self):
        with TemporaryDirectory() as tmp:
            paths = SimpleNamespace(
                ordered_dir=Path(tmp) / "original", stripped_dir=Path(tmp) / "stripped"
            )
            for base in (paths.ordered_dir, paths.stripped_dir):
                source = base / "patients/t1_tra/S01.nii.gz"
                source.parent.mkdir(parents=True)
                source.touch()
            m = pd.Series(dict(sequence="t1_tra", thr_star_mean=4.0))
            values = np.zeros((5, 6, 7))
            values[1, 3, 5], values[4, 2, 6], values[0, 0, 0] = 4.0, 7.0, np.nan
            for axis in (0, 1, 2):
                with patch(
                    "scripts_visualization.plot_figure3.score_map",
                    return_value=(None, values, axis),
                ):
                    rows, _ = direct_detections(m, "S01", paths)
                self.assertEqual(len(rows), 2)
                self.assertEqual(candidate_by_number(rows, 2).tolist(), [1, 3, 5, 4])

    def test_png_resolves_folder_rank_and_native_voxel(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "review_pngs/tables"
            directory.mkdir(parents=True)
            model = dict(
                sequence="t1_tra",
                shape="square",
                primary_rate=2,
                secondary_rate=8,
                power=2,
                step=2,
                thr_star_mean=50.0,
            )
            top = pd.DataFrame([dict(model, shape="circle", step=1), model])
            row = dict(
                model,
                case_id="S01",
                proc_axis0=1,
                proc_axis1=2,
                proc_axis2=3,
                orig_i=13,
                orig_j=24,
                orig_k=5,
                rate_value=77.0,
                threshold=50.0,
            )
            csv = directory / "rank_02_all_voxels.csv"
            pd.DataFrame([row]).to_csv(csv, index=False)
            folder = root / "Parameter_Set_02/t1_tra_square_PR2_SR8_PW2_STEP2"
            folder.mkdir(parents=True)
            for kind in ("slice", "zoom"):
                png = folder / f"S01_z1_x2_y3_rank001_{kind}.png"
                png.touch()
                rank, m, case, _, voxel = candidate_from_png(png, top, root)
                self.assertEqual(
                    (rank, m["shape"], m.step, case, voxel),
                    (2, "square", 2, "S01", [13, 24, 5]),
                )
            for field in ("step", "threshold"):
                pd.DataFrame([{**row, field: 3}]).to_csv(csv, index=False)
                with self.assertRaisesRegex(ValueError, "disagree"):
                    candidate_from_png(png, top, root)

    def test_scored_pixels_and_outlines(self):
        # Leave two full radii to each edge so no response is masked by padding.
        i, j = 14, 11
        for shape in ("circle", "square"):
            for step in range(1, 6):
                with self.subTest(shape=shape, step=step):
                    # A lone nonzero pixel changes the SD at precisely the centers
                    # whose neighborhood includes it. Both kernels are symmetric.
                    fe = object.__new__(Feature_Extraction)
                    fe.data = np.zeros((1, 27, 24))
                    fe.ROI_shape = shape
                    fe.data[0, i, j] = 1.0
                    full, neighbors = fe.neighborhood_standard_deviations(step)
                    expected = set(zip(*np.where(full[0] > 0)))
                    self.assertEqual(
                        set(zip(*np.where(neighbors[0] > 0))), expected - {(i, j)}
                    )
                    for detail in (False, True):
                        ax = Figure().subplots()
                        outline = draw_roi(ax, i, j, shape, step, detail)
                        if shape == "circle":
                            self.assertIsInstance(outline, Circle)
                            self.assertEqual(outline.center, (i, j))
                            self.assertEqual(outline.radius, step)
                        else:
                            self.assertIsInstance(outline, Rectangle)
                            self.assertEqual(
                                outline.get_xy(), (i - step - 0.5, j - step - 0.5)
                            )
                            self.assertEqual(outline.get_width(), 2 * step + 1)
                            self.assertEqual(outline.get_height(), 2 * step + 1)
                        (dot,) = (
                            p for p in ax.patches if p.get_gid() == "candidate-center"
                        )
                        self.assertEqual(dot.center, (i, j))
                        self.assertLess(dot.radius, 0.5)
                        self.assertGreater(dot.get_zorder(), outline.get_zorder())
                        cells = {
                            (p.get_x() + 0.5, p.get_y() + 0.5)
                            for p in ax.patches
                            if p is not outline and p is not dot
                        }
                        self.assertEqual(cells, expected if detail else set())

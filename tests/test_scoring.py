import tempfile
import unittest
from pathlib import Path
import nibabel as nib
import numpy as np
from vic.feature_extraction import Feature_Extraction


class ScoringTests(unittest.TestCase):
    def make_object(self, pr="all", power=1):
        fe = object.__new__(Feature_Extraction)
        fe.data = np.ones((1, 2, 2))
        fe.std_all = np.array([[[0.6, 0.2], [0, np.nan]]])
        fe.std_ngb = np.array([[[0.2, 0.6], [0, np.nan]]])
        fe.std_diff = fe.std_all - fe.std_ngb
        fe.primary_rate = pr
        fe.power = power
        fe.power_sq = np.array([1, 2]) if pr == "all" else np.array([power])
        return fe

    def test_powers_whole_ratio_signed_and_undefined(self):
        expected = np.array([[[3.0, 1 / 3]], [[2 / 3, -2.0]], [[2.0, -2 / 3]]])
        batch = self.make_object().primary_rates_calculation()
        for pr in (1, 2, 3):
            for power in (1, 2):
                actual = self.make_object(pr, power).primary_rates_calculation()
                np.testing.assert_allclose(actual[0, 0], expected[pr - 1, 0] ** power)
                self.assertTrue(np.isnan(actual[0, 1]).all())
                np.testing.assert_array_equal(actual, batch[pr - 1, power - 1])

    def test_all_adjustments_are_direct_divisions(self):
        fe = object.__new__(Feature_Extraction)
        fe.data = np.ones((2, 2, 2))
        fe.primary_rate = 3
        fe.secondary_rate_list = list(range(1, 9))
        base = np.arange(1, 9, dtype=float).reshape(2, 2, 2)
        intensity = np.linspace(0.2, 1, 8).reshape(2, 2, 2)
        med = np.linspace(0.1, 0.8, 8).reshape(2, 2, 2)
        mid = np.linspace(0.05, 0.4, 8).reshape(2, 2, 2)
        fe.core_denoms = {"0": intensity, "1": med, "2": mid}
        fe.rates = {"1": base}
        denoms = [
            intensity,
            med,
            mid,
            intensity * med,
            intensity * mid,
            med * mid,
            intensity * med * mid,
        ]
        for ao, denom in enumerate(denoms, 2):
            fe.rates[str(ao)] = fe.rates_calculation(ao)
            np.testing.assert_allclose(fe.rates[str(ao)], base / denom, rtol=1e-14)

    def test_neighborhood_matches_explicit_sample_and_rejects_edges(self):
        for shape in ("circle", "square"):
            fe = object.__new__(Feature_Extraction)
            fe.ROI_shape = shape
            fe.data = np.arange(75, dtype=float).reshape(3, 5, 5) / 75
            fe.data[0, 0, 0] = np.nan
            a, b = fe.neighborhood_standard_deviations(1)
            for z in range(3):
                vals = np.array(
                    [
                        fe.data[z, 2 + i, 2 + j]
                        for i in (-1, 0, 1)
                        for j in (-1, 0, 1)
                        if shape == "square" or i * i + j * j <= 1
                    ]
                )
                np.testing.assert_allclose(
                    a[z, 2, 2], np.std(vals), rtol=1e-14, atol=1e-15
                )
                np.testing.assert_allclose(
                    b[z, 2, 2],
                    np.std(np.delete(vals, len(vals) // 2)),
                    rtol=1e-14,
                    atol=1e-15,
                )
            self.assertTrue(np.isnan(a[:, 0]).all())
            self.assertTrue(np.isnan(a[:, :, 0]).all())
            self.assertTrue(
                np.isnan(a[0, 1, 1]) if shape == "square" else np.isnan(a[0, 0, 1])
            )

    def test_batch_and_single_maps_and_maxima_agree(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "synthetic.nii.gz"
            data = np.zeros((13, 14, 3))
            data[1:-1, 1:-1, :] = np.random.default_rng(42).uniform(
                0.1, 10, (11, 12, 3)
            )
            nib.save(nib.Nifti1Image(data, np.eye(4)), p)
            kw = dict(
                stripped=str(p),
                original=str(p),
                step=1,
                ROI_shape="circle",
                secondary_rate=list(range(1, 9)),
            )
            batch = Feature_Extraction(
                primary_rate="all", min_power=1, max_power=2, all_powers=True, **kw
            )
            batch.calculate_features(calculate_MRC=True)
            for pr in (1, 2, 3):
                for power in (1, 2):
                    single = Feature_Extraction(primary_rate=pr, power=power, **kw)
                    single.calculate_features(calculate_MRC=True)
                    for ao in range(1, 9):
                        np.testing.assert_array_equal(
                            single.rates[str(ao)],
                            batch.rates[str(ao)][pr - 1, power - 1],
                        )
                        row = batch.MRC_results.query(
                            "primary_rate == @pr and power == @power and secondary_rate == @ao"
                        )
                        self.assertEqual(
                            float(row.MRC_value.iloc[0]),
                            np.nanmax(single.rates[str(ao)]),
                        )


if __name__ == "__main__":
    unittest.main()

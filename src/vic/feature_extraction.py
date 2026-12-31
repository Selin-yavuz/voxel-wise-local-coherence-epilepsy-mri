from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple, Union

import numpy as np
import pandas as pd
import nibabel as nib


# =========================
# Small helpers (minimal set)
# =========================


def concat_2_df(df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
    if not df1.empty and not df2.empty:
        return pd.concat([df1, df2], axis=0, ignore_index=True)
    if not df1.empty:
        return df1.copy()
    if not df2.empty:
        return df2.copy()
    return pd.DataFrame()


def make_sequence(value_max: int = 0, value_min: int = 0) -> np.ndarray:
    if value_min > value_max:
        raise ValueError("value_min must be <= value_max")
    return np.arange(value_min, value_max + 1)


def take_pixel_numbers_of_kernel(kernel_len: int, shape: str = "square") -> int:
    if shape == "square":
        return int(np.square(kernel_len))
    if shape == "circle":
        r = int((kernel_len - 1) / 2)
        pixel_number = np.sum(
            [
                1
                for i in range(-r, r + 1)
                for j in range(-r, r + 1)
                if (i**2 + j**2) <= r**2
            ]
        )
        return int(pixel_number)

    raise ValueError(
        f"Unknown ROI shape: '{shape}'. Supported ROI shapes are 'square' and 'circle'."
    )


def take_positive_minimum(data: np.ndarray) -> float:
    valid = data[np.isfinite(data) & (data > 0)]
    return float(valid.min()) if valid.size else np.nan


def reshape_arr(img_arr: np.ndarray) -> Tuple[np.ndarray, list[int]]:
    """Move the slice axis first and record offsets for the inverse mapping."""
    if img_arr.ndim != 3 or not np.isfinite(img_arr).all():
        raise ValueError("Expected finite 3-D MRI intensities.")
    volume = np.moveaxis(img_arr, np.argmin(img_arr.shape), 0)
    coords = np.nonzero(volume)
    if not coords[0].size:
        raise ValueError("Empty brain mask.")
    region = tuple(slice(int(x.min()), int(x.max()) + 1) for x in coords)
    return np.ascontiguousarray(volume[region], dtype=float), [r.start for r in region]


def population_sd(samples):
    """Population SD down axis 0. Equal intensities have exactly zero SD.

    Summing equal non-binary fractions can round their mean. Test equality
    directly, without suppressing genuinely low but nonzero variability.
    """
    sd = np.std(samples, axis=0, ddof=0)
    return np.where(np.min(samples, axis=0) == np.max(samples, axis=0), 0.0, sd)


def rescale(data: np.ndarray) -> np.ndarray:
    lower_percentile = 1
    upper_percentile = 99
    p_low = np.nanpercentile(data, lower_percentile)
    p_high = np.nanpercentile(data, upper_percentile)

    if not p_high > p_low:
        raise ValueError("Percentile normalization needs a nonzero intensity range.")
    data_norm = (data - p_low) / (p_high - p_low)
    data_norm = np.clip(data_norm, 0, 1)
    return data_norm


# =========================
# CSV storage helpers
# =========================


def take_csv_file_path(
    output_folder_path: str | Path,
    original_file_path: str | Path,
    original_file_root_path: str | Path,
) -> Path:
    """
    Builds output CSV path preserving cohort/sequence layout:
      output_folder / {cohort}/{sequence}/{case}_MRC.csv
    """
    output_folder_path = Path(output_folder_path)
    original_file_path = Path(original_file_path)
    original_file_root_path = Path(original_file_root_path)

    rel = original_file_path.relative_to(original_file_root_path)
    case_stem = original_file_path.name.replace(".nii.gz", "").replace(".nii", "")
    return output_folder_path / rel.parent / f"{case_stem}_MRC.csv"


class Feature_Extraction:
    """
    VIC/MRC Feature Extraction class (ported from notebook, minimal dependencies).
    """

    def __init__(
        self,
        stripped: str = "path",
        original: str = "path",
        min_power: int = 0,
        max_power: int = 0,
        power: int = 0,
        min_step: int = 0,
        max_step: int = 0,
        step: int = 0,
        ROI_shape: str = "square",
        primary_rate: Union[str, int] = "all",
        secondary_rate: Union[str, int, list[int]] = "all",
        all_powers: bool = False,
        all_steps: bool = False,
    ):
        self.check_if_file_nifti(stripped)
        self.check_if_file_nifti(original)

        self.stripped_path = stripped
        self.original_path = original
        self.ROI_shape = ROI_shape
        if self.ROI_shape not in {"square", "circle"}:
            raise ValueError(
                f"Unknown ROI_shape: '{self.ROI_shape}'. Supported ROI shapes are 'square' and 'circle'."
            )
        self.primary_rate = primary_rate
        self.secondary_rate = secondary_rate
        self.power = power
        self.secondary_rate_list: list[int] = []

        if isinstance(secondary_rate, list):
            self.secondary_rate_list = secondary_rate
            self.secondary_rate = max(secondary_rate)

        # sequences
        if all_powers:
            self.power_sq = make_sequence(max_power, min_power)
        else:
            self.power_sq = np.array([power])

        if all_steps:
            self.step_sq = make_sequence(max_step, min_step).tolist()
        else:
            self.step_sq = [step]

        if self.primary_rate != "all" and len(self.power_sq) != 1:
            raise ValueError("Single-ratio extraction requires exactly one power")

        if self.primary_rate != "all":
            self.power = int(self.power_sq[0])
        if (
            not len(self.power_sq)
            or not set(self.power_sq) <= {1, 2}
            or not self.step_sq
            or min(self.step_sq) < 1
        ):
            raise ValueError("Use powers 1 or 2 and a positive ROI step.")
        self.columns = [
            "shape",
            "primary_rate",
            "secondary_rate",
            "step",
            "power",
            "MRC_value",
        ]

    def calculate_features(
        self, calculate_MRC: bool = False, *, maxima_only: bool = False
    ):
        self.calculate_MRC = calculate_MRC

        strp_img = nib.load(self.stripped_path)
        org_img = nib.load(self.original_path)

        self.strp_data = strp_img.get_fdata()
        if strp_img.shape != org_img.shape or not np.allclose(
            strp_img.affine, org_img.affine, atol=1e-4
        ):
            raise ValueError("Original and stripped MRI must share a grid.")
        self.org_data = None

        self.data = self.preprocessing_data()
        self.core_denoms = self.take_denominators()

        if self.calculate_MRC:
            self.MRC_results = pd.DataFrame(columns=self.columns)

        for step_size in self.step_sq:
            self.kernel_pix_num = take_pixel_numbers_of_kernel(
                kernel_len=2 * step_size + 1,
                shape=self.ROI_shape,
            )

            self.rates: dict[str, np.ndarray] = {}

            self.std_all, self.std_ngb = self.neighborhood_standard_deviations(
                step_size
            )
            # For large batch grids compute all powers and adjustments only
            # at complete locations. Full-resolution maps use the same methods.
            if maxima_only:
                if not calculate_MRC:
                    raise ValueError("maxima_only requires calculate_MRC=True")
                mask = np.isfinite(self.std_all) & np.isfinite(self.std_ngb)
                if not mask.any():
                    raise ValueError("No complete ROI for this step.")
                volume, factors = self.data, self.core_denoms

                def pack(a):
                    return a[mask].reshape(1, 1, -1)

                self.data = pack(volume)
                self.core_denoms = {k: pack(v) for k, v in factors.items()}
                self.std_all, self.std_ngb = pack(self.std_all), pack(self.std_ngb)
            self.std_diff = self.std_all - self.std_ngb

            self.rates["1"] = self.primary_rates_calculation()

            if self.calculate_MRC:
                self.calculate_MRC_results(step_size=step_size, rate_id=1)

            rates_lim = self.find_secondary_rates_limit()
            for j in range(2, rates_lim):
                self.rates[str(j)] = self.rates_calculation(operation_number=j)
                if self.calculate_MRC:
                    self.calculate_MRC_results(step_size=step_size, rate_id=j)

            if maxima_only:
                self.data, self.core_denoms = volume, factors
                self.rates.clear()

    def take_single_feature_list(self) -> list[float]:
        feature_arr = self.rates["1"][0][0].flatten()
        feature_list = feature_arr[np.logical_not(np.isnan(feature_arr))]
        return feature_list.tolist()

    def calculate_MRC_results(self, step_size: int = 1, rate_id: int = 1):
        MRC_df = self.take_MRC_results_df(step_size, rate_id)
        self.MRC_results = concat_2_df(self.MRC_results, MRC_df)

    def preprocessing_data(self) -> np.ndarray:
        data, self.eliminated_coordinates_number = reshape_arr(self.strp_data)
        data = rescale(data)
        data[data == 0] = np.nan
        del self.org_data, self.strp_data
        return data

    def find_secondary_rates_limit(self) -> int:
        if self.secondary_rate == "all":
            return 9
        return int(self.secondary_rate) + 1

    def primary_rates_calculation(self) -> np.ndarray:
        """Apply power to the entire coherence ratio (manuscript Eq. 20).

        Undefined ratios are NaN. Signed differences are preserved as
        defined by CR2 and CR3; power is applied after division.
        """
        numerators = (self.std_all, self.std_diff, self.std_diff)
        denominators = (self.std_ngb, self.std_all, self.std_ngb)

        def ratio_at(index: int) -> np.ndarray:
            numerator, denominator = numerators[index], denominators[index]
            return np.divide(
                numerator,
                denominator,
                out=np.full_like(numerator, np.nan),
                where=np.isfinite(denominator) & (denominator != 0),
            )

        if self.primary_rate == "all":
            p_rates = np.empty((3, len(self.power_sq), *self.data.shape))
            for index in range(3):
                ratio = ratio_at(index)
                for i, power in enumerate(self.power_sq):
                    p_rates[index, i] = np.power(ratio, power)
        else:
            index = int(self.primary_rate) - 1
            if index not in (0, 1, 2):
                raise ValueError("primary_rate must be 'all' or 1/2/3")
            p_rates = np.power(ratio_at(index), self.power)

        del self.std_all, self.std_ngb
        return p_rates

    def take_MRC_results_df(self, step_size: int = 1, rate_id: int = 1) -> pd.DataFrame:
        MRC_info = []

        if self.primary_rate == "all":
            MRC_values = np.nanmax(self.rates[str(rate_id)], axis=(2, 3, 4))
            for i, p in enumerate(self.power_sq):
                MRC_info.append(
                    [
                        self.ROI_shape,
                        1,
                        rate_id,
                        step_size,
                        int(p),
                        float(MRC_values[0][i]),
                    ]
                )
                MRC_info.append(
                    [
                        self.ROI_shape,
                        2,
                        rate_id,
                        step_size,
                        int(p),
                        float(MRC_values[1][i]),
                    ]
                )
                MRC_info.append(
                    [
                        self.ROI_shape,
                        3,
                        rate_id,
                        step_size,
                        int(p),
                        float(MRC_values[2][i]),
                    ]
                )
            return pd.DataFrame(MRC_info, columns=self.columns)

        # single primary rate
        MRC_value = float(np.nanmax(self.rates[str(rate_id)]))
        for p in self.power_sq:
            MRC_info.append(
                [
                    self.ROI_shape,
                    int(self.primary_rate),
                    rate_id,
                    step_size,
                    int(p),
                    MRC_value,
                ]
            )
        return pd.DataFrame(MRC_info, columns=self.columns)

    def rates_calculation(self, operation_number: int = 0) -> np.ndarray:
        """Direct manuscript score: powered CR divided by one AO (no centering)."""
        self.clean_data(operation_number - 1)
        intensity, ad_med, ad_mid = (self.core_denoms[k] for k in ("0", "1", "2"))
        factors = {
            2: (intensity,),
            3: (ad_med,),
            4: (ad_mid,),
            5: (intensity, ad_med),
            6: (intensity, ad_mid),
            7: (ad_med, ad_mid),
            8: (intensity, ad_med, ad_mid),
        }
        if operation_number not in factors:
            raise ValueError("adjustment operation must be 2 through 8")
        denominator = np.ones_like(self.data)
        for factor in factors[operation_number]:
            denominator *= factor
        base = self.rates["1"]
        return np.divide(
            base,
            denominator,
            out=np.full_like(base, np.nan),
            where=np.isfinite(denominator) & (denominator != 0),
        )

    def neighborhood_standard_deviations(
        self, step: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute population SDs one slice at a time, retaining ROI order.

        Full neighborhoods must lie in the valid normalized brain mask.
        NaN padding excludes incomplete neighborhoods, including image edges.
        Slice-wise allocation limits memory without changing the 2-D ROI.
        """
        coordinates = [
            (i, j)
            for i in range(-step, step + 1)
            for j in range(-step, step + 1)
            if self.ROI_shape == "square" or i * i + j * j <= step * step
        ]
        center = coordinates.index((0, 0))
        data = np.ascontiguousarray(self.data)
        sd_all, sd_nbh = (np.full(data.shape, np.nan) for _ in range(2))
        _, h, w = data.shape
        if step < 1:
            raise ValueError("Neighborhood step must be positive.")
        if min(h, w) <= 2 * step:
            return sd_all, sd_nbh
        # A nonfinite sample or an out-of-bounds offset invalidates a center.
        finite = np.isfinite(data)
        valid = np.ones((len(data), h - 2 * step, w - 2 * step), dtype=bool)
        for i, j in coordinates:
            valid &= finite[:, step + i : h - step + i, step + j : w - step + j]
        centers = np.flatnonzero(np.pad(valid, ((0, 0), (step, step), (step, step))))
        pixels = data.ravel()
        for start in range(0, len(centers), 8192):
            ix = centers[start : start + 8192]
            samples = np.stack([pixels[ix + i * w + j] for i, j in coordinates])
            sd_all.ravel()[ix] = population_sd(samples)
            sd_nbh.ravel()[ix] = population_sd(np.delete(samples, center, axis=0))
        return sd_all, sd_nbh

    def take_denominators(self) -> dict[str, np.ndarray]:
        denom: dict[str, np.ndarray] = {}

        median_value = np.nanmedian(self.data)
        midrange_value = (np.nanmax(self.data) + np.nanmin(self.data)) / 2

        denom["0"] = np.copy(self.data)

        denom["1"] = np.abs(self.data - median_value)
        denom["1"][denom["1"] == 0] = take_positive_minimum(denom["1"])

        denom["2"] = np.abs(self.data - midrange_value)
        denom["2"][denom["2"] == 0] = take_positive_minimum(denom["2"])

        return denom

    def clean_data(self, operation_number: int):
        # Every AO is computed directly from the same powered coherence ratio.
        # Retain requested maps and the base; release unused adjusted maps.
        for key in list(self.rates):
            if (
                key != "1"
                and int(key) <= operation_number
                and int(key) not in self.secondary_rate_list
            ):
                self.rates.pop(key)

    def check_if_file_nifti(self, file_path: str):
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f'File not found: "{file_path}"')
        if not (file_path.endswith(".nii.gz") or file_path.endswith(".nii")):
            raise ValueError(f'Not a NIfTI file: "{file_path}"')

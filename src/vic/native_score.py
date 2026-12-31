"""Restore a single score map to the unresampled NIfTI grid."""

import numpy as np
import nibabel as nib
from vic.feature_extraction import Feature_Extraction


def score_map(stripped, original, model):
    source = nib.load(stripped)
    reference = nib.load(original)
    if source.shape != reference.shape or not np.allclose(
        source.affine, reference.affine, atol=1e-4
    ):
        raise ValueError("Original and stripped scans must share the same grid.")
    fe = Feature_Extraction(
        stripped=str(stripped),
        original=str(original),
        power=int(model.power),
        step=int(model.step),
        ROI_shape=model["shape"],
        primary_rate=int(model.primary_rate),
        secondary_rate=int(model.secondary_rate),
    )
    fe.calculate_features()
    scores = fe.rates[str(int(model.secondary_rate))]
    native = np.full(source.shape, np.nan)
    axis = int(np.argmin(source.shape))
    window = tuple(
        slice(i, i + n) for i, n in zip(fe.eliminated_coordinates_number, scores.shape)
    )
    np.moveaxis(native, axis, 0)[window] = scores
    return source, native, axis

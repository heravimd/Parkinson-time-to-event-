"""Handcrafted PyRadiomics features from the left and right putamen."""
import logging
from collections import OrderedDict

import numpy as np
import SimpleITK as sitk


def to_sitk(volume, mask, affine):
    """numpy (x, y, z) arrays -> SimpleITK image/mask with the voxel spacing of `affine`."""
    spacing = np.sqrt((affine[:3, :3] ** 2).sum(axis=0)).tolist()
    img = sitk.GetImageFromArray(volume.T.astype(np.float32))
    msk = sitk.GetImageFromArray(mask.T.astype(np.uint8))
    img.SetSpacing(spacing)
    msk.SetSpacing(spacing)
    return img, msk


def build_extractor(params):
    from radiomics import featureextractor, setVerbosity
    setVerbosity(logging.ERROR)
    return featureextractor.RadiomicsFeatureExtractor(params)


def extract_features(extractor, volume, mask, affine):
    """Run PyRadiomics on one ROI and return {feature_name: value}."""
    img, msk = to_sitk(volume, mask, affine)
    result = extractor.execute(img, msk)
    # np.real: with recent NumPy, PyRadiomics returns some shape features as
    # complex numbers with a zero imaginary part.
    return OrderedDict(
        (k, float(np.real(v))) for k, v in result.items() if not k.startswith("diagnostics_")
    )

import numpy as np
import pywt
from skimage.transform import resize

from .config import IMAGE_SIZE, RAW_FEATURE_SHAPE, WAVELET_FEATURE_SHAPE, TOTAL_FEATURES


def _resize_and_flatten(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    resized = resize(
        image,
        shape,
        anti_aliasing=True,
        preserve_range=True,
    ).astype(np.float32)

    return resized.reshape(-1)


def raw_pixel_features(image: np.ndarray) -> np.ndarray:
    """
    Convert a 64x64 grayscale image into 2048 normalized raw-pixel features.
    """
    return _resize_and_flatten(image, RAW_FEATURE_SHAPE)


def wavelet_features(image: np.ndarray) -> np.ndarray:
    """
    Compute a one-level 2D Haar wavelet transform and produce
    exactly 2048 deterministic features.

    The four coefficient bands (LL, LH, HL, HH) are concatenated
    spatially and resized to 32x64.
    """
    coeffs = pywt.dwt2(image, "haar")
    ll, (lh, hl, hh) = coeffs

    coefficient_grid = np.block([
        [ll, lh],
        [hl, hh],
    ])

    return _resize_and_flatten(coefficient_grid, WAVELET_FEATURE_SHAPE)


def extract_features(image: np.ndarray) -> np.ndarray:
    raw = raw_pixel_features(image)
    wavelet = wavelet_features(image)

    features = np.concatenate([raw, wavelet]).astype(np.float32)

    if features.shape[0] != TOTAL_FEATURES:
        raise RuntimeError(
            f"Expected {TOTAL_FEATURES} features, got {features.shape[0]}"
        )

    return features


def extract_dataset_features(image_paths, loader) -> np.ndarray:
    feature_rows = []

    total = len(image_paths)

    for index, path in enumerate(image_paths, start=1):
        image = loader(path, IMAGE_SIZE)
        feature_rows.append(extract_features(image))

        if index % 100 == 0 or index == total:
            print(f"Feature extraction: {index}/{total}")

    return np.vstack(feature_rows).astype(np.float32)

"""Dataset-wide bounds from complete model-input exports, never sampled pairs."""
from pathlib import Path

import numpy as np

from .loader import validate_feature_names


def observed_bounds(files: list[Path], features: list[str],
                    ties: tuple[tuple[int, ...], ...] = ()) -> tuple[np.ndarray, np.ndarray]:
    """Tied feature groups must be identical in every export, which also makes their bounds equal."""
    if not files:
        raise ValueError("No full exports were supplied for observed feature bounds.")
    validate_feature_names(features)
    lower = np.full(len(features), np.inf, dtype=np.float32)
    upper = np.full(len(features), -np.inf, dtype=np.float32)
    for path in sorted(files):
        with np.load(path, allow_pickle=False) as data:
            if data["feature_names"].tolist() != features:
                raise ValueError(f"{path}: bounds export feature order differs from model inputs.")
            with np.errstate(over="ignore", invalid="ignore"):
                values = data["features_input"].astype(np.float32)
            if (values.ndim != 2 or values.shape[0] != len(features) or not values.shape[1]
                    or not np.isfinite(values).all()):
                raise ValueError(f"{path}: expected finite, nonempty model-input features.")
            for group in ties:
                if not (values[list(group)] == values[group[0]]).all():
                    raise ValueError(f"{path}: tied features {[features[i] for i in group]} are not identical.")
            lower = np.minimum(lower, values.min(axis=1))
            upper = np.maximum(upper, values.max(axis=1))
    return lower, upper

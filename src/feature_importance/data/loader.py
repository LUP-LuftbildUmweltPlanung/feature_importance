from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class LoadedData:
    """
    Container for loaded model input data.
    """

    dataframe: pd.DataFrame
    features: list[str]
    timestep: str


def validate_feature_names(names: list[str]) -> None:
    """Features must remain distinct from columns added by this pipeline."""
    if not names or any(not name.strip() for name in names):
        raise ValueError("feature_names must be nonempty.")
    if len(names) != len(set(names)):
        raise ValueError("Duplicate feature names.")
    reserved = {"score", "is_top", "rank", "selected", "cell_idx", "stratum", "population_weight"}
    collisions = reserved.intersection(names)
    if collisions:
        raise ValueError(f"Feature names collide with metadata columns: {sorted(collisions)}.")


def load_data(file_path: Path) -> LoadedData:
    """
    Load one CAPTAIN feature data file. Expected format:

    features_input:     shape: (n_features, n_samples)
    feature_names:      list of feature names
    sample_cell_idx:    cell identifiers
    scores:             model-related scores
    sample_is_top:      boolean grouping variable
    rank:               ranking metadata
    selected:           selection metadata
    """

    try:
        with np.load(file_path, allow_pickle=False) as data:
            names = data["feature_names"]
            if names.ndim != 1 or names.dtype.kind not in "US":
                raise ValueError("feature_names must be a one-dimensional string array.")
            feature_names = names.astype(str).tolist()
            validate_feature_names(feature_names)

            values = data["features_input"]
            sample_indices = data["sample_cell_idx"]
            scores = data["scores"]
            rank = data["rank"]
            selected = data["selected"]
            is_top = data["sample_is_top"]
            if values.ndim != 2 or values.shape[0] != len(feature_names):
                raise ValueError("features_input must have shape (features, samples).")
            if (sample_indices.ndim != 1 or not np.issubdtype(sample_indices.dtype, np.integer)
                    or len(sample_indices) == 0 or len(sample_indices) != values.shape[1]):
                raise ValueError("sample_cell_idx must be a nonempty integer vector aligned with inputs.")
            if scores.ndim != 1 or (sample_indices < 0).any() or (sample_indices >= len(scores)).any():
                raise ValueError("Cell indices must be nonnegative and within the score vector.")
            if len(np.unique(sample_indices)) != len(sample_indices):
                raise ValueError("Duplicate cell indices.")
            for name, array in (("rank", rank), ("selected", selected)):
                if array.shape != scores.shape:
                    raise ValueError(f"{name} must have the same population-vector shape as scores.")
            if is_top.shape != sample_indices.shape:
                raise ValueError("sample_is_top must have one entry per sampled cell.")
            for name, flags in (("selected", selected[sample_indices]), ("sample_is_top", is_top)):
                if not np.isin(flags, [0, 1]).all():
                    raise ValueError(f"{name} must contain boolean or 0/1 values.")

            # These are the already-preprocessed inputs consumed by the model.
            with np.errstate(over="ignore", invalid="ignore"):
                inputs = values.astype(np.float32)
            if not np.isfinite(inputs).all():
                raise ValueError("features_input must contain finite float32 model inputs.")
            for name, array in (("scores", scores), ("rank", rank)):
                if not np.isfinite(array[sample_indices]).all():
                    raise ValueError(f"Sampled {name} must be finite.")
            selected = selected[sample_indices].astype(bool)
            is_top = is_top.astype(bool)
            if (selected & ~is_top).any():
                raise ValueError("selected must be a subset of sample_is_top.")
    except (ValueError, KeyError) as error:
        raise ValueError(f"{file_path}: {error}") from error

    features = pd.DataFrame(inputs.T, columns=feature_names)
    features["score"] = scores[sample_indices]
    features["is_top"] = is_top
    features["rank"] = rank[sample_indices]
    features["selected"] = selected
    features["cell_idx"] = sample_indices

    return LoadedData(dataframe=features, features=feature_names, timestep=file_path.stem)


def validate_features(reference: list[str], current: list[str]) -> list[int]:
    """
    Validate feature compatibility.
    Returns indices that reorder current features into reference ordering.
    """

    validate_feature_names(reference)
    validate_feature_names(current)
    if set(reference) != set(current):
        missing = set(reference) - set(current)
        extra = set(current) - set(reference)

        raise ValueError(f"Feature mismatch.\nMissing: {missing}\nExtra: {extra}")

    return [current.index(feature) for feature in reference]


def load_multiple_files(files: list[Path]) -> list[LoadedData]:
    """
    Load multiple timestep files independently.
    """

    datasets = []
    seen_timesteps: set[str] = set()
    reference_features = None

    for file in files:
        loaded = load_data(file)

        if loaded.timestep in seen_timesteps:
            raise ValueError(
                f"Duplicate timestep identifier {loaded.timestep!r}: {file}. "
                "Input filenames must have unique stems."
            )

        seen_timesteps.add(loaded.timestep)

        if reference_features is None:
            reference_features = loaded.features

        else:
            ordering = validate_features(reference_features, loaded.features)

            if ordering != list(range(len(reference_features))):
                dataframe = loaded.dataframe
                dataframe[reference_features] = dataframe[loaded.features].iloc[:, ordering]

                loaded.dataframe = dataframe
                loaded.features = reference_features

        datasets.append(loaded)

    return datasets

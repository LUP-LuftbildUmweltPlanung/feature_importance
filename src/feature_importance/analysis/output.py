from pathlib import Path
import os
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

from ..data.loader import validate_feature_names


def create_attribution_dataframe(timestep: str,
                                 input_dataframe: pd.DataFrame,
                                 features: list[str],
                                 attributions: torch.Tensor,
                                 predictions: torch.Tensor) -> pd.DataFrame:
    """
    Convert attribution tensor into long-format dataframe.
    """

    validate_feature_names(features)
    expected_shape = (len(input_dataframe), len(features))
    if attributions.shape != expected_shape:
        raise ValueError(f"{timestep}: expected attribution shape {expected_shape}, got {tuple(attributions.shape)}.")
    if predictions.shape != (len(input_dataframe),):
        raise ValueError(f"{timestep}: expected one scalar prediction per sample.")
    if not torch.isfinite(attributions).all():
        raise ValueError(f"{timestep}: attributions must be finite.")
    if not torch.isfinite(predictions).all():
        raise ValueError(f"{timestep}: predictions must be finite.")

    attribution_array = attributions.detach().cpu().numpy()
    prediction_array = predictions.detach().cpu().numpy()

    metadata_columns = [
        column
        for column in ["cell_idx", "score", "is_top", "rank", "selected"]
        if column in input_dataframe.columns
    ]


    count = len(features)
    return pd.DataFrame({
        "timestep": timestep,
        "sample_id": np.repeat([f"{timestep}_{i}" for i in range(len(input_dataframe))], count),
        "feature": np.tile(features, len(input_dataframe)),
        "value": input_dataframe[features].to_numpy().reshape(-1),
        "importance": attribution_array.astype(np.float64).reshape(-1),
        "abs_importance": np.abs(attribution_array.astype(np.float64)).reshape(-1),
        "prediction": np.repeat(prediction_array, count),
        **{column: np.repeat(input_dataframe[column].to_numpy(), count) for column in metadata_columns},
    })


def validate_attributions(dataframe: pd.DataFrame,) -> None:
    """
    Validate attribution table before analysis.
    """

    required_columns = {
        "timestep",
        "feature",
        "importance",
        "abs_importance",
        "prediction",
        "sample_id",
    }

    missing = required_columns - set(dataframe.columns)

    if missing:
        raise ValueError(f"Missing attribution columns: {missing}")

    if dataframe.empty:
        raise ValueError("Attribution table is empty.")
    for column in ("importance", "abs_importance", "prediction"):
        if not np.isfinite(dataframe[column].to_numpy()).all():
            raise ValueError(f"Attribution table contains nonfinite {column} values.")
    # Absolute importance is calculated directly from the saved signed values.
    if not np.array_equal(dataframe["abs_importance"].to_numpy(),
                          np.abs(dataframe["importance"].to_numpy())):
        raise ValueError("abs_importance must equal abs(importance).")
    keys = ["timestep", "sample_id", "feature"]
    if dataframe[keys].isna().any().any() or dataframe[keys].eq("").any().any():
        raise ValueError("Attribution identifiers must be non-null and nonempty.")
    if dataframe.duplicated(keys).any():
        raise ValueError("Duplicate sample-feature attribution rows.")


def save_dataframe(dataframe: pd.DataFrame, output_path: Path) -> None:
    """
    Save dataframe as parquet.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.{uuid4().hex}.tmp")
    try:
        dataframe.to_parquet(temporary, index=False)
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)

"""Deterministic stratified reference sampling and explained-cell weights."""
from dataclasses import dataclass
import hashlib

import numpy as np
import pandas as pd

from ..config import ReferenceConfig
from .loader import LoadedData


@dataclass
class ReferencePlan:
    dataframe: pd.DataFrame
    inputs: np.ndarray
    metadata: pd.DataFrame
    population: dict[str, int]
    stratum_sizes: dict[str, int]


def _sample(pool: pd.DataFrame, count: int, seed: int, timestep: str, label: str) -> pd.DataFrame:
    pool = pool.sort_values("cell_idx")
    seed_text = f"{seed}:{timestep}:{label}".encode("utf-8")
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed_text).digest()[:16], "big"))
    return pool.iloc[rng.choice(len(pool), size=count, replace=False)].sort_values("cell_idx")


def build_reference_plan(dataset: LoadedData, config: ReferenceConfig) -> ReferencePlan:
    """Count flags from the full export; all top cells must be in the sample."""
    counts = config.population
    dataframe = dataset.dataframe.copy()
    required = {"cell_idx", "selected", "is_top", *dataset.features}
    if not required.issubset(dataframe.columns):
        raise ValueError(f"{dataset.timestep}: missing columns {required - set(dataframe.columns)}")
    if dataframe["cell_idx"].isna().any() or dataframe["cell_idx"].duplicated().any():
        raise ValueError(f"{dataset.timestep}: cell_idx must be non-null and unique.")
    for column in ("selected", "is_top"):
        if dataframe[column].isna().any() or not dataframe[column].isin([True, False, 0, 1]).all():
            raise ValueError(f"{dataset.timestep}: {column} must contain boolean or 0/1 values.")
        dataframe[column] = dataframe[column].astype(bool)
    if (dataframe["selected"] & ~dataframe["is_top"]).any():
        raise ValueError(f"{dataset.timestep}: selected must be a subset of is_top.")
    selected_count = int(dataframe["selected"].sum())
    top_count = int(dataframe["is_top"].sum())
    if not 0 <= selected_count <= top_count <= counts.total:
        raise ValueError(f"{dataset.timestep}: require 0 <= selected <= top <= total.")
    if not np.isfinite(dataframe[dataset.features].to_numpy(dtype=np.float32)).all():
        raise ValueError(f"{dataset.timestep}: features must be finite float32 model inputs.")

    dataframe["stratum"] = np.where(dataframe["selected"], "selected",
                                    np.where(dataframe["is_top"], "top_unselected", "non_top"))
    sizes = {"selected": selected_count, "top_unselected": top_count - selected_count,
             "non_top": counts.total - top_count}
    inputs, records = [], []
    requested_counts = {**config.stratum_reference_counts, **config.timestep_reference_counts.get(dataset.timestep,{})}
    for name, population_size in sizes.items():
        pool = dataframe.loc[dataframe["stratum"] == name]
        if len(pool) > population_size or (population_size > 0 and pool.empty):
            raise ValueError(f"{dataset.timestep}: invalid or missing sample for stratum {name}.")
        if population_size == 0:
            continue
        sample_count = min(requested_counts[name], len(pool))
        chosen = _sample(pool, sample_count, config.seed, dataset.timestep, name)
        for _, row in chosen.iterrows():
            inputs.append(row[dataset.features].to_numpy(dtype=np.float32))
            records.append({"timestep": dataset.timestep, "cell_idx": row["cell_idx"],
                            "selected": bool(row["selected"]), "is_top": bool(row["is_top"]),
                            "stratum": name, "population_size": population_size,
                            "available_samples": len(pool), "sampled_references": sample_count,
                            "seed": config.seed})
    population = {"total": counts.total, "top": top_count, "selected": selected_count}
    return ReferencePlan(dataframe, np.stack(inputs), pd.DataFrame(records), population, sizes)


def reference_weights(plan: ReferencePlan, group_column: str, group: bool) -> np.ndarray:
    """Normalized opposite-group weights, aligned to the timestep's reference pool."""
    mask = plan.metadata[group_column].to_numpy() != group
    mass = plan.metadata["population_size"].to_numpy() / plan.metadata["sampled_references"].to_numpy()
    mass = np.where(mask, mass, 0.)
    if mass.sum() <= 0:
        raise ValueError(f"No opposite-group references available for {group_column}={group}.")
    return mass / mass.sum()


def reference_metadata(plan: ReferencePlan, weights: np.ndarray) -> pd.DataFrame:
    mask = weights > 0
    metadata = plan.metadata.loc[mask].copy()
    metadata["reference_weight"] = weights[mask]
    metadata["stratum_weight"] = metadata["reference_weight"] * metadata["sampled_references"]
    return metadata.reset_index(drop=True)


def explained_cells(plan: ReferencePlan, group_column: str, group: bool, timestep: str) -> pd.DataFrame:
    """Every exported cell of one group, ordered by cell_idx.

    Expansion weights represent population cells per exported cell within each
    stratum, correcting the non-top export sampling.
    """
    subset = plan.dataframe.loc[plan.dataframe[group_column] == group]
    if subset.empty:
        raise ValueError(f"{timestep}: explained group {group_column}={group} is empty.")
    frames = []
    for name in plan.stratum_sizes:
        pool = subset.loc[subset.stratum == name].copy()
        if pool.empty:
            continue
        pool["population_weight"] = plan.stratum_sizes[name] / len(pool)
        frames.append(pool)
    return pd.concat(frames).sort_values("cell_idx").reset_index(drop=True)

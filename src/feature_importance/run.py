"""Bounded IG2 against population-weighted opposite-group references.

A run directory holds a copy of its YAML configuration and, under
opposite_group/<group_column>/, Parquet attributions, references and summaries.
"""
import logging
import shutil
from datetime import datetime
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

from .analysis import (create_attribution_dataframe, merge_weighted_summaries, save_dataframe,
    validate_attributions, weighted_summary)
from .attribution import IG2Explainer, calculate_reference_attributions
from .data import load_multiple_files
from .data.bounds import observed_bounds
from .data.references import build_reference_plan, explained_cells, reference_weights, reference_metadata
from .model import load_model

logger = logging.getLogger(__name__)

# Criterion under which the model reproduced every exported score; a wrong
# feature order or weight file fails it.
SCORE_ABSOLUTE_TOLERANCE, SCORE_RELATIVE_TOLERANCE = 1e-5, 1e-6


def create_run_directory(config, config_path):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory = config.analysis.output_path/f"run_{timestamp}_{uuid4().hex[:8]}"
    directory.mkdir(parents=True, exist_ok=False)
    shutil.copy(config_path, directory/"config.yaml")
    return directory


def execute(config, config_path):
    if config.runtime.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("runtime.device is 'cuda', but PyTorch reports no usable CUDA device. "
                           "Use a CUDA-enabled environment, or set runtime.device: cpu (much slower; "
                           "results are not bitwise identical to the CUDA route).")
    if config.runtime.torch_threads is not None:
        torch.set_num_threads(config.runtime.torch_threads)
    files = [config.data.path/file for file in config.data.files]
    if not files:
        raise ValueError("At least one input export is required.")
    # Bounds span every export matching the pattern, not only the configured files.
    bounds_files = sorted(config.data.path.glob(config.attribution.search.bounds_pattern))
    if not {p.resolve() for p in files}.issubset({p.resolve() for p in bounds_files}):
        raise ValueError("Every attribution input export must belong to the recorded bounds scope.")
    directory = create_run_directory(config, config_path)
    logger.info("Created run: %s", directory.resolve())
    model = load_model(config.model)
    device = torch.device(config.runtime.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.to(device)
    logger.info("Attribution device: %s", device)
    datasets = load_multiple_files(files)
    ties = tie_indices(config.attribution.tied_features, datasets[0].features)
    explainer = IG2Explainer(steps=config.attribution.steps, step_size=config.attribution.step_size,
        absolute_tolerance=config.attribution.absolute_tolerance, relative_tolerance=config.attribution.relative_tolerance,
        search=config.attribution.search, bounds=observed_bounds(bounds_files, datasets[0].features, ties), ties=ties)
    explainer.validate_model(model)
    execute_reference_analysis(config, directory, model, device, explainer, datasets)
    return directory


def tie_indices(groups, features):
    unknown = sorted({name for group in groups for name in group} - set(features))
    if unknown:
        raise ValueError(f"tied_features names unknown features: {unknown}")
    for group in groups:
        logger.info("Tied features (reported as %s): %s", group[0], ", ".join(group))
    return tuple(tuple(features.index(name) for name in group) for group in groups)


def combine_tied(values, features, ties):
    """The first feature of each tied group reports the group's summed signed attribution; the rest are dropped.

    Paths keep tied coordinates equal, so only this sum is identified; the split
    between the group's features merely mirrors their model weights.
    """
    values, dropped = values.clone(), {index for group in ties for index in group[1:]}
    for group in ties:
        values[:, group[0]] = values[:, list(group)].sum(dim=1)
    keep = [index for index in range(len(features)) if index not in dropped]
    return values[:, keep], [features[index] for index in keep]


def check_scores(timestep, predictions, scores):
    error = np.abs(predictions.cpu().numpy().astype(np.float64) - scores)
    if (error > SCORE_ABSOLUTE_TOLERANCE + SCORE_RELATIVE_TOLERANCE * np.abs(scores)).any():
        raise ValueError(f"{timestep}: model predictions differ from exported scores by up to {error.max()}.")


def execute_reference_analysis(config, run_directory, model, device, explainer, datasets):
    settings = config.attribution.references
    unknown_counts = set(settings.timestep_reference_counts)-{dataset.timestep for dataset in datasets}
    if unknown_counts:
        raise ValueError(f"Reference-count overrides refer to unknown timesteps: {sorted(unknown_counts)}")
    group_column = config.analysis.group_column
    directory = run_directory/"opposite_group"/group_column
    scopes = {"global": ["feature"], "timestep": ["timestep", "feature"],
        "group_comparison": [group_column, "feature"],
        "timestep_group": ["timestep", group_column, "feature"], "stratum": ["timestep", "stratum", "feature"]}
    # Validate every timestep and group before the long attribution loop.
    for dataset in datasets:
        plan = build_reference_plan(dataset, settings)
        for group in settings.explained_groups:
            explained_cells(plan, group_column, group, dataset.timestep)
            reference_weights(plan, group_column, group)

    model.eval()
    parts = {name: [] for name in scopes}
    for dataset in datasets:
        timestep = dataset.timestep
        plan = build_reference_plan(dataset, settings)
        result_frames, reference_frames = [], []
        for group in settings.explained_groups:
            frame = explained_cells(plan, group_column, group, timestep)
            weights = reference_weights(plan, group_column, group)
            inputs = torch.tensor(frame[dataset.features].to_numpy(), dtype=torch.float32, device=device)
            references = torch.tensor(plan.inputs, dtype=torch.float32, device=device)
            with torch.no_grad():
                predictions = torch.cat([model(batch) for batch in inputs.split(config.attribution.batch_size)])
            check_scores(timestep, predictions, frame.score.to_numpy(dtype=np.float64))
            values = calculate_reference_attributions(model, inputs, references, weights, explainer,
                config.attribution.batch_size, settings.pair_batch_size)
            values, features = combine_tied(values, dataset.features, explainer.ties)
            result = create_attribution_dataframe(timestep, frame, features, values, predictions)
            cells = frame.set_index("cell_idx")
            result["stratum"] = result.cell_idx.map(cells.stratum)
            result["population_weight"] = result.cell_idx.map(cells.population_weight)
            result["sample_id"] = timestep+"_"+result.cell_idx.astype(str)
            result["method"], result["reference_mode"], result["group_column"] = "ig2", "opposite_group", group_column
            result["explained_group"] = f"{group_column}={group}"
            validate_attributions(result)
            result_frames.append(result)
            metadata = reference_metadata(plan, weights)
            metadata["reference_mode"], metadata["group_column"] = "opposite_group", group_column
            metadata["explained_group"] = f"{group_column}={group}"
            reference_frames.append(metadata)
        result = pd.concat(result_frames, ignore_index=True)
        validate_attributions(result)
        save_dataframe(result, directory/"attributions"/f"{timestep}.parquet")
        save_dataframe(pd.concat(reference_frames, ignore_index=True), directory/"references"/f"{timestep}.parquet")
        for name, by in scopes.items():
            parts[name].append(weighted_summary(result, by))
        logger.info("Saved timestep: %s", timestep)

    # Merge per-timestep moments; pooling all attribution rows instead would change the last digits.
    for name, by in scopes.items():
        save_dataframe(merge_weighted_summaries(parts[name], by), directory/"summaries"/f"{name}.parquet")

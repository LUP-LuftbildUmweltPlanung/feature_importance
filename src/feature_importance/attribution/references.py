"""Weighted single-reference IG2 calculations without a full Cartesian tensor."""
import logging
import time

import numpy as np
import torch

from .integrated_gradients import IG2Explainer

logger = logging.getLogger(__name__)


def calculate_reference_attributions(model: torch.nn.Module,
                                     inputs: torch.Tensor,
                                     references: torch.Tensor,
                                     weights: np.ndarray,
                                     explainer: IG2Explainer,
                                     batch_size: int,
                                     pair_batch_size: int) -> torch.Tensor:
    """Average signed pair attributions; absolute values belong downstream.

    batch_size limits explained cells; pair_batch_size limits simultaneous
    input/reference paths. Pair order is fixed so batching does not resample
    references or change the weighted sum's accumulation order.
    """
    if inputs.ndim != 2 or references.ndim != 2 or inputs.shape[1] != references.shape[1]:
        raise ValueError("Inputs and references must be matrices with matching feature dimensions.")
    if not len(references) or batch_size <= 0 or pair_batch_size <= 0:
        raise ValueError("References and positive batch sizes are required.")
    if inputs.device != references.device or inputs.dtype != references.dtype:
        raise ValueError("Inputs and references must use the same device and dtype.")
    weights = np.asarray(weights, dtype=np.float64)
    if (weights.ndim != 1 or len(weights) != len(references)
            or not np.isfinite(weights).all() or (weights < 0).any()):
        raise ValueError("Each reference requires a finite nonnegative weight.")
    if not np.isclose(weights.sum(), 1., rtol=1e-10, atol=1e-12):
        raise ValueError("Reference weights must sum to one.")
    if not torch.isfinite(inputs).all() or not torch.isfinite(references).all():
        raise ValueError("Inputs and references must be finite.")

    active = weights > 0
    references = references[torch.as_tensor(active, device=references.device)]
    weights = weights[active]
    result = np.zeros(inputs.shape, dtype=np.float64)
    reference_count = len(references)
    total_pairs = len(inputs) * reference_count
    last_logging = time.monotonic()
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start:start + batch_size]
        for pair_start in range(0, len(batch) * reference_count, pair_batch_size):
            pairs = np.arange(pair_start, min(pair_start + pair_batch_size, len(batch) * reference_count))
            cell_indices = pairs // reference_count
            reference_indices = pairs % reference_count
            cell_index = torch.as_tensor(cell_indices, device=inputs.device)
            reference_index = torch.as_tensor(reference_indices, device=inputs.device)
            attribution = explainer.explain(model, batch[cell_index], references[reference_index])
            if attribution.shape != (len(pairs), inputs.shape[1]) or not torch.isfinite(attribution).all():
                raise ValueError("Pair attribution has an invalid shape or contains non-finite values.")
            values = attribution.detach().cpu().to(torch.float64).numpy()
            np.add.at(result, start + cell_indices, values * weights[reference_indices, None])
            time_now = time.monotonic()
            if time_now - last_logging >= 30:
                completed_pairs = start * reference_count + pair_start + len(pairs)
                logger.info("Explained %s/%s input/reference pairs", completed_pairs, total_pairs)
                last_logging = time_now
    return torch.from_numpy(result)

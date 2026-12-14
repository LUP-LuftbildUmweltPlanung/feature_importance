"""Per-pair projected normalized descent with bounded Armijo backtracking."""
import torch

from .cuda_relu import CudaSearch


def bounded_path(model, inputs, references, bounds, settings, steps, step_size, cuda_workspace=None, ties=()):
    """Distances are squared L2 in the original float32 hidden representation.

    Close means L2 <= close_atol + close_rtol * initial L2 (per pair); close
    pairs stop moving. A trial must decrease distance by more than
    progress_rtol * current distance AND satisfy Armijo using the actual
    clipped displacement. Every finite stopping outcome keeps its last accepted
    endpoint. These algorithmic criteria do not establish scientific
    feature/figure stability.

    ``ties`` holds groups of feature indices that are equal in every input,
    reference and bound; their coordinates stay equal along the whole path.
    """
    if (inputs.ndim != 2 or inputs.shape != references.shape or not len(inputs)
            or inputs.dtype != references.dtype or inputs.device != references.device):
        raise ValueError("Bounded search requires aligned, nonempty input/reference matrices.")
    lower, upper = [torch.as_tensor(v, dtype=inputs.dtype, device=inputs.device) for v in bounds]
    if (lower.shape != inputs.shape[1:] or upper.shape != lower.shape
            or not torch.isfinite(lower).all() or not torch.isfinite(upper).all()
            or (lower > upper).any()):
        raise ValueError("Feature bounds must be finite ordered vectors matching the input features.")
    for name, values in (("inputs", inputs), ("references", references)):
        invalid = (~torch.isfinite(values) | (values < lower) | (values > upper)).any(dim=1)
        if invalid.any():
            raise ValueError(f"{name} outside recorded bounds at batch indices "
                             f"{invalid.nonzero().flatten().tolist()}; inputs were not clipped.")
    for group in ties:
        for name, values in (("inputs", inputs), ("references", references), ("bounds", torch.stack([lower, upper]))):
            if not (values[:, list(group)] == values[:, [group[0]]]).all():
                raise ValueError(f"Tied features {list(group)} differ in the {name}; they cannot be kept equal.")
    if inputs.dtype != torch.float32 or inputs.device.type not in ("cuda", "cpu"):
        raise ValueError("cuda_relu search requires CUDA or CPU float32 inputs.")
    if next(model.parameters()).device != inputs.device:
        raise ValueError("Search inputs and model must use the same device.")
    with torch.no_grad():
        target = model.get_representation(references).detach()
        initial = (model.get_representation(inputs) - target).square().sum(dim=1)
    close = (settings.close_atol + settings.close_rtol * initial.sqrt()).square()
    hidden = model.model.net[0]
    with torch.no_grad():
        points, *_ = (cuda_workspace or CudaSearch())(
            inputs.detach(), target, lower, upper, close, hidden.weight.detach(), hidden.bias.detach(),
            steps, step_size, settings.max_backtracks, settings.backtrack_factor,
            settings.armijo, settings.progress_rtol, ties)
    return list(points.unbind())

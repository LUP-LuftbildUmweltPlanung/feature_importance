import math

import torch

from .bounded_search import bounded_path
from .cuda_relu import CudaSearch, integrate_cuda, validate_analytical_model, validate_float32_precision
from ..config import BoundedSearchConfig


class IG2Explainer:
    """
    IG2: Iterative Gradient path Integrated Gradients (Zhuo & Ge, 2024).

    Based on:
    https://github.com/JoeZhuo-ZY/IG2

    Workflow:
    1. Search a bounded GradPath from input towards the reference representation.
    2. Integrate gradients exactly along the stored piecewise-linear path.

    Tied feature groups (``ties``, index tuples) stay equal along the path, so
    the sum of a group's attributions is that of one combined input.
    """

    def __init__(self,
                 steps: int,
                 step_size: float,
                 absolute_tolerance: float,
                 relative_tolerance: float,
                 search: BoundedSearchConfig,
                 bounds: tuple,
                 ties: tuple[tuple[int, ...], ...] = ()):
        if steps <= 0:
            raise ValueError("steps must be positive.")
        if not math.isfinite(step_size) or step_size <= 0:
            raise ValueError("step_size must be finite and positive.")
        for name, value in (("absolute_tolerance", absolute_tolerance),
                            ("relative_tolerance", relative_tolerance)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        ties = tuple(tuple(int(index) for index in group) for group in ties)
        indices = [index for group in ties for index in group]
        if (any(len(group) < 2 for group in ties) or len(set(indices)) != len(indices)
                or any(index < 0 or index >= len(bounds[0]) for index in indices)):
            raise ValueError("Tied features need disjoint groups of at least two valid feature indices.")
        self.steps = steps
        self.step_size = step_size
        self.absolute_tolerance = absolute_tolerance
        self.relative_tolerance = relative_tolerance
        self.search = search
        self.bounds = bounds
        self.ties = ties
        self._cuda_workspace = CudaSearch()

    def explain(self,
                model: torch.nn.Module,
                inputs: torch.Tensor,
                baselines: torch.Tensor) -> torch.Tensor:
        model.eval()
        self.validate_model(model)

        path = bounded_path(model, inputs, baselines, self.bounds, self.search,
                            self.steps, self.step_size, self._cuda_workspace, self.ties)
        attributions = self.integrate_path(model, path)

        self.check_completeness(path, attributions, model)

        return attributions

    def validate_model(self, model):
        validate_analytical_model(model)
        validate_float32_precision(next(model.parameters()).device)

    def integrate_path(self, model, path):
        """Exact segment integral with float64 contributions.

        Preserve float64 attributions for downstream reference averaging.
        """
        device = next(model.parameters()).device
        if (not path or any(point.device != device or point.dtype != torch.float32
                            or point.ndim != 2 or point.shape != path[0].shape for point in path)):
            raise ValueError("analytical_relu requires float32 path matrices with equal shapes on the model device.")
        return integrate_cuda(model, path)

    def check_completeness(self,
                           path: list[torch.Tensor],
                           attributions: torch.Tensor,
                           model: torch.nn.Module):
        with torch.no_grad():
            score_difference = model(path[0]) - model(path[-1])

        if torch.any(~torch.isfinite(score_difference)):
            raise ValueError("Score residuals contain nonfinite components.")
        if torch.any(~torch.isfinite(attributions)):
            raise ValueError("Feature attributions contain nonfinite components.")

        total_tolerance = self.absolute_tolerance + self.relative_tolerance * abs(score_difference)
        attribution_sums = attributions.sum(dim=1)
        absolute_residuals = torch.abs(attribution_sums - score_difference)
        failed_pairs = absolute_residuals > total_tolerance

        if torch.any(failed_pairs):
            largest_residual = torch.max(absolute_residuals)
            number_of_failed_pairs = torch.sum(failed_pairs)

            raise ValueError(f"{number_of_failed_pairs} out of {len(failed_pairs)} pairs report "
                             f"residuals outside of their completeness tolerance. Largest reported "
                             f"absolute residual is {largest_residual}.")

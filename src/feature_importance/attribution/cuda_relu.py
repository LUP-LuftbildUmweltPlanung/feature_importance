"""CUDA bounded search and float64 exact segment integration for CAPTAIN.

Full pair batches retain their order. All backtracking trials are evaluated
together, and masks select the first acceptable step. Stopped pairs never move.
Device synchronization for early exit occurs every 16 updates; extra stationary
states are harmless. Nonfinite work is accumulated and rejected before return.

On CPU the identical search block runs eagerly instead of as a captured CUDA
graph. The algorithm is unchanged, but float32 rounding differs between devices.

Tied feature groups (identical in every export) move together: each group's
gradient components are replaced by their mean, the projection onto equal
coordinates. Without ties the search is unchanged.
"""
import torch
from torch.nn.functional import linear

from ..model.captain import CaptainModel, CaptainCellNN


def validate_analytical_model(model):
    """Restrict use to the known float32 CAPTAIN forward rule on CUDA or CPU."""
    message = ("analytical_relu requires a CUDA or CPU float32 CaptainModel with one "
               "Linear -> ReLU -> Linear hidden layer and a scalar output.")
    if (type(model) is not CaptainModel or type(model.model) is not CaptainCellNN
            or type(model.model.net) is not torch.nn.Sequential):
        raise ValueError(message)
    layers = list(model.model.net)
    if (len(layers) != 3 or type(layers[0]) is not torch.nn.Linear
            or type(layers[1]) is not torch.nn.ReLU or type(layers[2]) is not torch.nn.Linear
            or layers[2].out_features != 1 or layers[0].bias is None or layers[2].bias is None):
        raise ValueError(message)
    for parameter in model.parameters():
        if parameter.device.type not in ("cuda", "cpu") or parameter.dtype != torch.float32:
            raise ValueError(message)
        if not torch.isfinite(parameter).all():
            raise ValueError("analytical_relu requires finite model parameters.")
    if len({parameter.device for parameter in model.parameters()}) != 1:
        raise ValueError("analytical_relu requires parameters on one device.")


def validate_float32_precision(device: torch.device):
    """The search must run in full float32 on whichever device is used."""
    if device.type == "cuda":
        if torch.backends.cuda.matmul.allow_tf32 or torch.is_autocast_enabled():
            raise ValueError("cuda_relu requires TF32 and CUDA autocast disabled (full float32 search).")
    elif torch.is_autocast_enabled("cpu") or torch.get_float32_matmul_precision() != "highest":
        raise ValueError("CPU search requires CPU autocast disabled and float32 matmul "
                         "precision 'highest' (full float32 search).")


def tie_gradient(gradient: torch.Tensor, ties: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Every feature of a tied group gets the group's mean component; one written value keeps them equal."""
    for group in ties:
        mean = gradient.index_select(1, group).mean(dim=1, keepdim=True)
        gradient.index_copy_(1, group, mean.expand(-1, group.numel()))
    return gradient


def search_block(current: torch.Tensor, target: torch.Tensor,
                 lower: torch.Tensor, upper: torch.Tensor, close: torch.Tensor,
                 weight: torch.Tensor, bias: torch.Tensor, sizes: torch.Tensor,
                 state: torch.Tensor, finite: torch.Tensor, updates: int,
                 armijo: float, progress_rtol: float, ties: tuple[torch.Tensor, ...] = ()):
    """Fixed-size block without host reads or dynamic-shape masked indexing."""
    status, accepted_steps, backtracks = state[0], state[1], state[2]
    coordinates = torch.empty((updates, current.size(0), current.size(1)),
                              dtype=current.dtype, device=current.device)
    for iteration in range(updates):
        representation = linear(current, weight, bias).relu()
        difference = representation - target
        distance = difference.square().sum(dim=1)
        gradient = (2.0 * difference).masked_fill(representation <= 0, 0.0).matmul(weight)
        gradient = tie_gradient(gradient, ties)
        finite.logical_and_(torch.isfinite(distance).all() & torch.isfinite(gradient).all())
        norm = torch.linalg.vector_norm(gradient, 2, [1])
        status = torch.where((status < 0) & (distance <= close), 0, status)
        status = torch.where((status < 0) & (norm == 0), 1, status)
        direction = gradient / norm.clamp(min=1e-6)[:, None]
        blocked = (((current <= lower) & (direction > 0))
                   | ((current >= upper) & (direction < 0)) | (direction == 0))
        status = torch.where((status < 0) & blocked.all(dim=1), 2, status)
        pending = status < 0
        candidates = torch.clamp(current[None] - sizes[:, None, None] * direction[None],
                                 min=lower, max=upper)
        displacement = candidates - current[None]
        representations = linear(candidates.reshape(-1, current.size(1)), weight, bias).relu()
        trials = (representations.reshape(sizes.size(0), current.size(0), -1)
                  - target[None]).square().sum(dim=2)
        finite.logical_and_(torch.isfinite(trials).all())
        slopes = (gradient[None] * displacement).sum(dim=2)
        valid = ((slopes < 0) & (trials <= distance[None] + armijo * slopes)
                 & (distance[None] - trials > progress_rtol * distance[None]))
        success = valid.any(dim=0) & pending
        first = valid.to(torch.int64).argmax(dim=0)
        chosen = candidates.gather(0, first[None, :, None].expand(1, current.size(0), current.size(1)))[0]
        current = torch.where(success[:, None], chosen, current)
        accepted_steps = accepted_steps + success.to(torch.int64)
        backtracks = backtracks + torch.where(pending, torch.where(success, first, sizes.size(0) - 1), 0)
        status = torch.where(pending & ~success, 3, status)
        coordinates[iteration] = current
    state[0].copy_(status)
    state[1].copy_(accepted_steps)
    state[2].copy_(backtracks)
    return coordinates


class CudaSearch:
    """One reusable 16-update graph per explainer, replaced on batch shape change.

    Capture buffers hold only one block, not the full production path. Keeping
    a single shape avoids accumulating graph memory across partial batches.
    CPU inputs reuse the same buffers but evaluate every block eagerly.
    """
    def __init__(self):
        self.key = None

    def __call__(self, inputs, target, lower, upper, close, weight, bias,
                 steps, step_size, max_backtracks, backtrack_factor, armijo, progress_rtol, ties=()):
        key = (inputs.shape, inputs.device, weight.data_ptr(), weight._version,
               bias.data_ptr(), bias._version, step_size, max_backtracks,
               backtrack_factor, armijo, progress_rtol, ties)
        if key != self.key:
            self.key = None
            self.graph = None
            self.current = inputs.clone()
            self.target, self.lower, self.upper, self.close = [v.clone() for v in (target, lower, upper, close)]
            self.state = torch.zeros((3, len(inputs)), dtype=torch.int64, device=inputs.device)
            self.finite = torch.ones((), dtype=torch.bool, device=inputs.device)
            self.ties = tuple(torch.tensor(group, dtype=torch.int64, device=inputs.device) for group in ties)
            sizes = torch.full((max_backtracks + 1,), step_size, dtype=inputs.dtype, device=inputs.device)
            for retry in range(1, len(sizes)):
                sizes[retry] = sizes[retry - 1] * backtrack_factor
            self.args = (self.current, self.target, self.lower, self.upper, self.close,
                         weight, bias, sizes, self.state, self.finite, 16, armijo, progress_rtol, self.ties)
            if inputs.device.type == "cuda":
                stream = torch.cuda.Stream(device=inputs.device)
                stream.wait_stream(torch.cuda.current_stream(inputs.device))
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        search_block(*self.args)
                torch.cuda.current_stream(inputs.device).wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.block = search_block(*self.args)
                    self.current.copy_(self.block[-1])
            self.key = key
        self.current.copy_(inputs)
        for destination, source in zip((self.target, self.lower, self.upper, self.close), (target, lower, upper, close)):
            destination.copy_(source)
        self.state.zero_()
        self.state[0].fill_(-1)
        self.finite.fill_(True)
        coordinates = torch.empty((steps + 1, *inputs.shape), dtype=inputs.dtype, device=inputs.device)
        coordinates[0].copy_(inputs)
        last = 0
        for offset in range(0, steps, 16):
            updates = min(16, steps - offset)
            if updates == 16 and self.graph is not None:
                self.graph.replay()
                block = self.block
            else:
                args = (*self.args[:10], updates, *self.args[11:])
                block = search_block(*args)
                self.current.copy_(block[-1])
            coordinates[offset + 1:offset + updates + 1].copy_(block)
            last = offset + updates
            if not bool((self.state[0] < 0).any()):
                break
        # Classify the actual final endpoint, even when the last update used
        # the complete budget. Stopped paths have stationary padded states.
        representation = linear(self.current, weight, bias).relu()
        difference = representation - target
        distance = difference.square().sum(dim=1)
        gradient = tie_gradient((2.0 * difference).masked_fill(representation <= 0, 0.).matmul(weight), self.ties)
        norm = torch.linalg.vector_norm(gradient, 2, [1])
        status = self.state[0]
        status = torch.where((status < 0) & (distance <= close), 0, status)
        status = torch.where((status < 0) & (norm == 0), 1, status)
        direction = gradient / norm.clamp(min=1e-6)[:, None]
        blocked = (((self.current <= lower) & (direction > 0))
                   | ((self.current >= upper) & (direction < 0)) | (direction == 0))
        status = torch.where((status < 0) & blocked.all(dim=1), 2, status)
        status = torch.where(status < 0, 4, status)
        if not bool(self.finite & torch.isfinite(distance).all() & torch.isfinite(gradient).all()):
            raise ValueError("Nonfinite CUDA bounded-search objective or gradient.")
        return coordinates[:last + 1], status, self.state[1].clone(), self.state[2].clone(), distance, norm


def integrate_cuda(model, path):
    """Exact per-unit active segment fractions; no quadrature or root sorting.

    A ReLU preactivation is affine on a segment. Its positive fraction is one
    for two positive endpoints, zero for two nonpositive endpoints, and the
    positive endpoint divided by the absolute endpoint change at a crossing.
    Linearity lets us sum units separately, including coincident zeros/kinks.
    Work in bounded chunks so float64 temporaries do not duplicate full paths.
    """
    hidden, _, output = model.model.net
    weight, bias = hidden.weight.detach().double(), hidden.bias.detach().double()
    readout = output.weight.detach().double()[0]
    result = torch.zeros_like(path[0], dtype=torch.float64)
    finite = torch.isfinite(path[0]).all()
    # At most 65,536 pair-segments per temporary (about 32 MiB).
    chunk = max(1, 65536 // len(path[0]))
    for offset in range(0, len(path) - 1, chunk):
        points = torch.stack([point.detach() for point in path[offset:offset + chunk + 1]]).double()
        finite.logical_and_(torch.isfinite(points).all())
        z = points.matmul(weight.T) + bias
        start, end = z[:-1], z[1:]
        positive_start, positive_end = start > 0, end > 0
        crossing = positive_start != positive_end
        denominator = torch.where(crossing, (end - start).abs(), 1.)
        fraction = torch.where(crossing, torch.maximum(start, end) / denominator,
                               positive_start.to(torch.float64))
        mean_gradient = (fraction * readout).matmul(weight)
        result += ((points[:-1] - points[1:]) * mean_gradient).sum(dim=0)
    if not bool(finite):
        raise ValueError("analytical_relu path contains nonfinite coordinates.")
    if not bool(torch.isfinite(result).all()):
        raise ValueError("analytical_relu produced nonfinite feature attributions.")
    return result

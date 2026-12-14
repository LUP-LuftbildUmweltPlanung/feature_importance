import numpy as np
import torch
import torch.nn as nn


class CaptainCellNN(nn.Module):
    """
    Reimplementation of CAPTAIN CellNN with one hidden ReLU layer.

    Parameters are intentionally registered in the same order as
    CAPTAIN so that flat vectors generated with
    parameters_to_vector() can be restored with
    vector_to_parameters().
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()

        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Feature importance uses batch-first inputs:
            (batch, features)

        CAPTAIN internally uses:
            (features, cells)

        Both represent the same mathematical operation.
        """

        if x.ndim != 2:
            raise ValueError("Expected tensor with shape (batch, features)")

        return self.net(x).squeeze(-1)

    def get_representation(self, x):
        """Hidden ReLU activations; IG2 searches paths in this space."""
        return self.net[:-1](x)


class CaptainModel(nn.Module):
    def __init__(self, input_features: int, hidden_dim: int):
        super().__init__()

        self.model = CaptainCellNN(input_dim=input_features, hidden_dim=hidden_dim)

        self.input_features = input_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.validate_input(x)
        return self.model(x)

    def validate_input(self, x: torch.Tensor) -> None:
        if x.ndim != 2:
            raise ValueError("Input must have shape (batch, features)")
        if x.shape[1] != self.input_features:
            raise ValueError(f"Expected {self.input_features} features, got {x.shape[1]}")

    def set_flat_weights(self, weights: np.ndarray) -> None:
        tensor = torch.from_numpy(weights).float()
        expected_parameters = sum(p.numel() for p in self.parameters())

        if tensor.numel() != expected_parameters:
            raise ValueError("Weight vector length mismatch. "
                             f"Expected {expected_parameters}, got {tensor.numel()}.")

        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(tensor, self.parameters())

    def get_representation(self, x):
        return self.model.get_representation(x)

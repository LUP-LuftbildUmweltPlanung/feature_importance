import numpy as np

from .captain import CaptainModel
from ..config import ModelConfig


def load_model(config: ModelConfig) -> CaptainModel:
    model = CaptainModel(
        input_features=config.architecture.input_features,
        hidden_dim=config.architecture.hidden_dim,
    )

    weights = np.load(config.path)
    model.set_flat_weights(weights)
    model.eval()

    return model

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, PositiveInt, model_validator


def _forward_slashes(value):
    """Windows accepts "/" as well as "\\"; POSIX treats "\\" as a filename character.

    Normalizing lets configurations written on Windows (including the copies
    saved in run directories) resolve identically on Linux.
    """
    return value.replace("\\", "/") if isinstance(value, str) else value


PortablePath = Annotated[Path, BeforeValidator(_forward_slashes)]
PortableName = Annotated[str, BeforeValidator(_forward_slashes)]


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(ConfigModel):
    path: PortablePath
    files: list[PortableName]


class ModelArchitectureConfig(ConfigModel):
    input_features: int
    hidden_dim: int
    activation: Literal["relu"] = "relu"


class ModelConfig(ConfigModel):
    type: Literal["captain"] = "captain"
    path: PortablePath
    architecture: ModelArchitectureConfig


class PopulationConfig(ConfigModel):
    total: int = Field(gt=0)


class ReferenceConfig(ConfigModel):
    mode: Literal["opposite_group"] = "opposite_group"
    explained_groups: list[bool] = Field(default_factory=lambda: [True, False])
    population: PopulationConfig
    stratum_reference_counts: dict[Literal["selected", "top_unselected", "non_top"], PositiveInt]
    timestep_reference_counts: dict[str, dict[Literal["selected", "top_unselected", "non_top"], PositiveInt]] = Field(default_factory=dict)
    seed: int = Field(default=42, ge=0)
    pair_batch_size: int = Field(default=128, gt=0)

    @model_validator(mode="after")
    def validate_groups(self):
        if not self.explained_groups or len(set(self.explained_groups)) != len(self.explained_groups):
            raise ValueError("explained_groups must contain unique boolean values and cannot be empty.")
        if set(self.stratum_reference_counts) != {"selected", "top_unselected", "non_top"}:
            raise ValueError("stratum_reference_counts requires selected, top_unselected and non_top.")
        return self


class BoundedSearchConfig(ConfigModel):
    policy: Literal["bounded_backtracking"] = "bounded_backtracking"
    execution: Literal["cuda_relu"] = "cuda_relu"
    endpoint_policy: Literal["finite_path"] = "finite_path"
    bounds_pattern: str = Field(default="step_*.npz", min_length=1)
    max_backtracks: int = Field(default=24, ge=0)
    backtrack_factor: float = Field(default=0.5, gt=0, lt=1, allow_inf_nan=False)
    armijo: float = Field(default=1e-4, gt=0, lt=1, allow_inf_nan=False)
    close_atol: float = Field(default=1e-6, ge=0, allow_inf_nan=False)
    close_rtol: float = Field(default=1e-5, ge=0, allow_inf_nan=False)
    progress_rtol: float = Field(default=1e-7, ge=0, lt=1, allow_inf_nan=False)


class AttributionConfig(ConfigModel):
    method: Literal["ig2"] = "ig2"
    steps: int = Field(gt=0)
    step_size: float = Field(gt=0, allow_inf_nan=False)
    integration_method: Literal["analytical_relu"] = "analytical_relu"
    absolute_tolerance: float = Field(default=1e-3, ge=0, allow_inf_nan=False)
    relative_tolerance: float = Field(default=1e-3, ge=0, allow_inf_nan=False)
    batch_size: int = Field(default=512, gt=0)
    references: ReferenceConfig
    search: BoundedSearchConfig
    # Groups of features with identical inputs in every export (c45: sp_present and sp_future).
    # The search keeps each group equal; its first feature reports the group's summed
    # attribution and the other features are left out of the saved results.
    tied_features: list[list[str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_ties(self):
        names = [name for group in self.tied_features for name in group]
        if any(len(group) < 2 for group in self.tied_features) or len(set(names)) != len(names):
            raise ValueError("tied_features needs disjoint groups of at least two distinct feature names.")
        return self


class AnalysisConfig(ConfigModel):
    output_path: PortablePath
    group_column: Literal["selected", "is_top"]


class RuntimeConfig(ConfigModel):
    # "cuda" is the reference route. "cpu" runs the same search/integration
    # kernels without CUDA graphs: slower and not bitwise identical to CUDA.
    device: Literal["cuda", "cpu"] = "cuda"
    torch_threads: int | None = Field(default=None, gt=0)
    log_level: str = "INFO"


class Config(ConfigModel):
    data: DataConfig
    model: ModelConfig
    attribution: AttributionConfig
    analysis: AnalysisConfig
    runtime: RuntimeConfig


def load_config(path: Path) -> Config:
    with path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file)

    return Config.model_validate(raw_config)

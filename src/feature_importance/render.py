"""Render publication figures and spatial maps from saved runs.

    python -m feature_importance.render --config config/figures.yaml [--dataset c45 ...] [--publication]

Reads only saved summaries and cell attributions, the export grid coordinates
(cells.npz) and a GeoTIFF template. It loads no model and computes no
attributions. Every output goes to the configured figure directory; the run
directory is only read. With an inventory, every source file must match its
recorded SHA-256 before anything is drawn.
"""
import argparse
import hashlib
import json
import logging
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import yaml
from pydantic import Field, PositiveFloat, PositiveInt, field_validator, model_validator

from .analysis import publication_figures as pub
from .analysis.basemap import basemap_record, load_basemap
from .analysis.figures import create_publication_figures, figure_protocol
from .analysis.maps import (COVERAGE_CLASSES, COVERAGE_NODATA, GEO_ASCII, cell_raster, load_grid,
                            save_coverage_map, save_magnitude_map, save_overview, write_geotiff)
from .analysis.visualization import group_label, rank_features, timestep_labels
from .config import ConfigModel, PortableName, PortablePath
from .logging_utils import setup_logging

logger = logging.getLogger(__name__)

SUMMARIES = ("global", "timestep", "group_comparison", "timestep_group")
DEFAULT_MAP_TIMESTEPS = ("step_000_u00", "step_032_u00", "step_064_u00")
STATISTIC_COLUMNS = ["mean_signed_importance", "mean_abs_importance", "std_importance",
                     "std_abs_importance", "samples", "represented_population"]
MAP_VALUE = ("Absolute value of the population-weighted signed reference mean attribution of each "
             "exported cell (abs_importance), in model score units.")


class MapSettings(ConfigModel):
    template: PortablePath
    timesteps: list[PortableName] | Literal["all"] = Field(default_factory=lambda: list(DEFAULT_MAP_TIMESTEPS))
    # PNG display only: draw each exported cell as an n × n pixel block (odd n); GeoTIFFs stay exact.
    png_cell_size: PositiveInt = 1

    @field_validator("timesteps")
    @classmethod
    def _unique(cls, value):
        if value != "all" and (not value or len(set(value)) != len(value)):
            raise ValueError("maps.timesteps must be 'all' or a nonempty list of distinct timestep names.")
        return value

    @field_validator("png_cell_size")
    @classmethod
    def _odd(cls, value):
        if value % 2 == 0:
            raise ValueError("maps.png_cell_size must be odd, so each block is centred on its cell.")
        return value


class DatasetSettings(ConfigModel):
    run: PortablePath
    cells: PortablePath
    output: PortablePath
    inventory: PortablePath | None = None


class SeriesSettings(ConfigModel):
    colour: str
    marker: str = "o"           # used only where two datasets share an axis (Fig. 1, S1)
    label: str | None = None    # name in legends, panel titles and captions (default: the dataset key)


class PublicationSettings(ConfigModel):
    # Two configured datasets in legend order, with colour and marker; Fig. 3 shows the first alone.
    datasets: dict[str, SeriesSettings] = Field(min_length=2, max_length=2)
    # Theme groups in display order (top to bottom; Fig. 2 panels row by row). Group names are
    # bold header rows; together the groups must list exactly the displayed features.
    groups: dict[str, list[str]] = Field(min_length=1)
    # Fig. 5 (dominant theme group per cell): one distinct colour per group, in any order.
    group_colours: dict[str, str]
    # Short names in the Fig. 5 captions' group listing (default: the feature label). Figure rows under a
    # group header use the full feature labels, as the Fig. 2 panel titles.
    short_labels: dict[str, str] = Field(default_factory=dict)
    # Fig. 2: shared y axis from 0 to clip_y; IQR bands only at steps with at least min_band_cells cells.
    clip_y: PositiveFloat
    min_band_cells: PositiveInt = 10
    # Fig. 4 and the 10 km supplement: timestep files (columns) and block size in grid pixels.
    map_timesteps: list[PortableName] = Field(min_length=1)
    block_size: PositiveInt = 10
    # Feature maps: neighbouring countries prepared by scripts/prepare_basemap.py (CRS of the map grid);
    # None draws the study area alone.
    basemap: PortablePath | None = None
    # Source lines under every map, after the projection line (taken from the map grid). Empty: the basemap's
    # own credit ("Basemap: Made with Natural Earth"), if a basemap is configured.
    map_credits: list[str] = Field(default_factory=list)
    # Further configured datasets with a colour; every model in datasets and single_models gets its own
    # single-model figure set in models/<name>/. No figure combines them with other models.
    single_models: dict[str, SeriesSettings] = Field(default_factory=dict)
    output: PortablePath

    @property
    def features(self) -> list[str]:
        return [feature for features in self.groups.values() for feature in features]

    @property
    def models(self) -> dict[str, SeriesSettings]:
        return self.datasets | self.single_models

    @model_validator(mode="after")
    def _consistent(self):
        if not all(self.groups.values()):
            raise ValueError("Every publication group needs at least one feature.")
        if len(set(self.features)) != len(self.features):
            raise ValueError("A feature may appear only once in publication.groups.")
        if set(self.short_labels) - set(self.features):
            raise ValueError("publication.short_labels may only name grouped features.")
        if set(self.group_colours) != set(self.groups):
            raise ValueError(f"publication.group_colours needs one colour for each group of publication.groups: "
                             f"{list(self.groups)}.")
        if len({colour.lower() for colour in self.group_colours.values()}) != len(self.group_colours):
            raise ValueError("publication.group_colours must be distinct.")
        if len(set(self.map_timesteps)) != len(self.map_timesteps):
            raise ValueError("publication.map_timesteps must be distinct.")
        if set(self.single_models) & set(self.datasets):
            raise ValueError("publication.single_models must not repeat publication.datasets.")
        shown = [series.label or name for name, series in self.datasets.items()]
        if len(set(shown)) != len(shown):
            raise ValueError("publication.datasets need distinct labels: both appear in the same legends.")
        return self


class FigureConfig(ConfigModel):
    dpi: PositiveInt = 300
    drop_zero_features: bool = True
    labels: dict[str, str] = Field(default_factory=dict)
    maps: MapSettings
    datasets: dict[str, DatasetSettings] = Field(min_length=1)
    publication: PublicationSettings | None = None

    @model_validator(mode="after")
    def _known_datasets(self):
        if self.publication is not None:
            unknown = sorted(set(self.publication.models) - set(self.datasets))
            if unknown:
                raise ValueError(f"publication names unconfigured datasets {unknown}.")
        return self

    def outputs(self) -> dict[str, Path]:
        return ({name: settings.output for name, settings in self.datasets.items()}
                | ({"publication": self.publication.output} if self.publication else {}))


def load_figure_config(path: Path) -> FigureConfig:
    with path.open("r", encoding="utf-8") as file:
        return FigureConfig.model_validate(yaml.safe_load(file))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Sources:
    """Hash every file read from the run and, with an inventory, require its recorded hash."""

    def __init__(self, run: Path, inventory: Path | None):
        self.run, self.hashes, self.expected, self.inventory = run, {}, None, None
        if inventory is not None:
            self.inventory = json.loads(inventory.read_text(encoding="utf-8"))
            inventory_run = inventory.parent / self.inventory["run_directory"]
            if inventory_run.resolve() != run.resolve():
                raise ValueError(f"{inventory} records {inventory_run}, not the configured run {run}.")
            self.expected, self.prefix = self.inventory["artifacts_sha256"], self.inventory["run_directory"]
            self.root = inventory.parent

    def path(self, relative: str) -> Path:
        path = self.run / relative
        digest = sha256(path)
        if self.expected is not None:
            key = f"{self.prefix}/{relative}"
            if key not in self.expected:
                raise ValueError(f"{key} is not part of the inventory.")
            if self.expected[key] != digest:
                raise ValueError(f"{key} differs from its recorded SHA-256; refusing to render.")
        self.hashes[relative] = digest
        return path

    def verify(self) -> None:
        """Hash every file read again; each must still match its recorded (or first-read) SHA-256."""
        for relative, digest in self.hashes.items():
            if sha256(self.run / relative) != digest:
                raise ValueError(f"{self.run / relative} changed during rendering.")


def git_state() -> dict | None:
    root = Path(__file__).resolve().parents[2]
    try:
        revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                                  text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True,
                                text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"revision": revision, "dirty": bool(status.strip())}


def prepare_output(output: Path, protected: list[Path]) -> None:
    """Replace a previous render; never write into, or over, a run or an inventoried archive."""
    target = output.resolve()
    for path in protected:
        path = path.resolve()
        if target == path or target.is_relative_to(path) or path.is_relative_to(target):
            raise ValueError(f"Figure output {output} overlaps {path} (saved results or another figure output).")
    if target.exists():
        if any(target.iterdir()) and not (target / "figure_manifest.json").exists():
            raise ValueError(f"{output} exists and is not a previous figure output; choose an empty directory.")
        shutil.rmtree(target)
    target.mkdir(parents=True)


def analysis_directory(run: Path) -> tuple[str, str]:
    directories = sorted(path for path in (run / "opposite_group").iterdir() if path.is_dir())
    if len(directories) != 1:
        raise ValueError(f"{run}: expected exactly one opposite_group/<group_column> analysis.")
    return f"opposite_group/{directories[0].name}", directories[0].name


def load_summaries(sources: Sources, analysis: str, group_column: str) -> dict[str, pd.DataFrame]:
    """Read the saved summaries and check that they describe one analysis scope."""
    summaries = {name: pd.read_parquet(sources.path(f"{analysis}/summaries/{name}.parquet")) for name in SUMMARIES}
    features = set(summaries["global"].feature)
    for name, frame in summaries.items():
        for column, expected in (("reference_mode", "opposite_group"), ("group_column", group_column)):
            if set(frame[column].unique()) != {expected}:
                raise ValueError(f"{name} summary: {column} must be {expected!r} only.")
        if frame["method"].nunique() != 1 or frame["method"].iloc[0] != summaries["global"]["method"].iloc[0]:
            raise ValueError(f"{name} summary: mixed attribution methods.")
        if set(frame.feature) != features:
            raise ValueError(f"{name} summary: feature set differs from the global summary.")
    for name in ("group_comparison", "timestep_group"):
        if not set(summaries[name][group_column].unique()) <= {True, False}:
            raise ValueError(f"{name} summary: {group_column} must be boolean.")
    if set(summaries["timestep"].timestep) != set(summaries["timestep_group"].timestep):
        raise ValueError("timestep and timestep_group summaries cover different timesteps.")
    if summaries["global"].feature.duplicated().any():
        raise ValueError("global summary: one row per feature expected.")
    return summaries


def select_features(summaries, group_column: str, labels: dict[str, str],
                    drop_zero: bool, absorbed=frozenset()) -> tuple[list[str], list[str], list[str]]:
    """One order per analysis, ranked within the Selected (or Top-ranked) group; drop all-zero features.

    ``absorbed`` features were tied into another feature by the run and have no rows of their own.
    """
    by_group = summaries["group_comparison"]
    order = rank_features(by_group.loc[by_group[group_column].eq(True)])
    unknown = set(labels) - set(order) - set(absorbed)
    if unknown:
        raise ValueError(f"Labels given for features not in this run: {sorted(unknown)}")
    peak = summaries["timestep_group"].groupby("feature").mean_abs_importance.max()
    zero = [feature for feature in order if peak[feature] == 0]
    omitted = zero if drop_zero else []
    displayed = [feature for feature in order if feature not in omitted]
    missing = [feature for feature in displayed if feature not in labels]
    if labels and missing:
        logger.warning("No display label for: %s (feature names used).", ", ".join(missing))
    return order, displayed, omitted


def appendix_tables(directory: Path, summaries, group_column: str, order, displayed, labels) -> list[dict]:
    """All features, including those omitted from figures, from the saved summaries only."""
    def tidy(frame, scope):
        frame = frame.copy()
        frame.insert(0, "scope", scope if isinstance(scope, str) else frame[group_column].map(
            lambda value: group_label(group_column, value)))
        frame.insert(1, "label", frame.feature.map(lambda feature: labels.get(feature, feature)))
        frame["shown_in_figures"] = frame.feature.isin(displayed)
        frame["rank"] = frame.feature.map({feature: rank for rank, feature in enumerate(order, 1)})
        return frame
    every = "All explained cells"
    pooled = pd.concat([tidy(summaries["global"], every), tidy(summaries["group_comparison"], None)])
    pooled = pooled[["scope", "rank", "feature", "label", *STATISTIC_COLUMNS, "shown_in_figures"]]
    by_time = pd.concat([tidy(summaries["timestep"], every), tidy(summaries["timestep_group"], None)])
    by_time = by_time[["scope", "timestep", "rank", "feature", "label", *STATISTIC_COLUMNS, "shown_in_figures"]]
    scopes = [every] + [group_label(group_column, value) for value in (True, False)]
    pooled = pooled.sort_values(["scope", "rank"], key=lambda column: column.map(scopes.index)
                                if column.name == "scope" else column)
    by_time = by_time.sort_values(["scope", "timestep", "rank"], key=lambda column: column.map(scopes.index)
                                  if column.name == "scope" else column)
    directory.mkdir(parents=True, exist_ok=True)
    tables = []
    for name, frame, source in (("feature_summary_pooled", pooled, "global, group_comparison"),
                                ("feature_summary_by_timestep", by_time, "timestep, timestep_group")):
        frame.to_csv(directory / f"{name}.csv", index=False)
        tables.append({"table": f"appendix/{name}.csv", "rows": len(frame), "features": order,
                       "source_summaries": source})
    return tables


def display_note(grid, cell_size: int, cells: str = "exported cell") -> str:
    if cell_size == 1:
        return f"Each {cells} is drawn at its grid footprint."
    left, right = grid.extent[:2]
    pixel = (right - left) / grid.shape[1]
    block = f"{cell_size * pixel / 1000:g} × {cell_size * pixel / 1000:g} km" if grid.metre_units \
        else f"{cell_size} × {cell_size} pixels"
    return (f"For visibility, each {cells} is drawn as a {block} block over adjacent unscored pixels; "
            "the GeoTIFFs hold the exact cells.")


def render_maps(directory: Path, sources: Sources, analysis: str, grid, timesteps, displayed, labels,
                dataset: str, dpi: int, cell_size: int) -> dict:
    """GeoTIFF and PNG per mapped timestep and feature, plus coverage; colour scales fixed across timesteps."""
    tables, flags = {}, {}
    for timestep in timesteps:
        frame = pd.read_parquet(sources.path(f"{analysis}/attributions/{timestep}.parquet"),
                                columns=["cell_idx", "feature", "abs_importance", "selected"])
        wide = frame.pivot(index="cell_idx", columns="feature", values="abs_importance")
        if wide[displayed].isna().any().any():
            raise ValueError(f"{timestep}: some exported cells lack a score for a displayed feature.")
        tables[timestep] = wide[displayed]
        flags[timestep] = frame.drop_duplicates("cell_idx").set_index("cell_idx").selected.reindex(wide.index)
    vmax = {feature: float(max(table[feature].max() for table in tables.values())) for feature in displayed}
    names = dict(zip(timesteps, timestep_labels(timesteps)))
    shown = ", ".join(names[step] for step in timesteps)
    drawing = display_note(grid, cell_size)
    records = []
    for timestep, table in tables.items():
        folder = directory / timestep
        step = f"time step {names[timestep]}" if names[timestep] != timestep else timestep
        note = (f"Exported cells only (n = {len(table):,}); grey: study area without exported input; "
                f"no interpolation. {drawing} Colour scale per feature, fixed across mapped time steps ({shown}).")
        source = f"{analysis}/attributions/{timestep}.parquet"
        rasters, files = {}, []
        for feature in displayed:
            label = labels.get(feature, feature)
            raster = cell_raster(grid, table.index, table[feature].to_numpy())
            rasters[feature] = raster
            stem = folder / f"{dataset}_{timestep}_{feature}_abs"
            write_geotiff(stem.with_suffix(".tif"), raster, grid, nodata="nan", description=label, metadata={
                "dataset": dataset, "timestep": timestep, "feature": feature, "label": label,
                "statistic": "abs_importance", "units": "model score units", "source": source})
            save_magnitude_map(stem.with_suffix(".png"), raster, grid, vmax[feature], cell_size=cell_size,
                               title=f"{label}\n{dataset}, {step}", note=note, dpi=dpi)
            files.append({"feature": feature, "label": label, "vmax": vmax[feature],
                          "tif": stem.with_suffix(".tif").relative_to(directory.parent).as_posix(),
                          "png": stem.with_suffix(".png").relative_to(directory.parent).as_posix()})
        overview = folder / f"{dataset}_{timestep}_overview.png"
        save_overview(overview, rasters, grid, vmax, labels=labels, dpi=dpi, note=note, cell_size=cell_size,
                      title=f"{dataset} | {step}: absolute attribution per exported cell")
        selected = flags[timestep].to_numpy(dtype=bool)
        coverage = np.full(grid.shape, COVERAGE_NODATA, dtype=np.uint8)
        coverage[grid.valid] = 0
        coverage[grid.rows[table.index], grid.cols[table.index]] = 1 + selected
        coverage_stem = folder / f"{dataset}_{timestep}_coverage"
        legend = "; ".join(f"{code} = {name}" for code, (name, _) in COVERAGE_CLASSES.items())
        write_geotiff(coverage_stem.with_suffix(".tif"), coverage, grid, nodata=str(COVERAGE_NODATA),
                      description="Coverage", metadata={"dataset": dataset, "timestep": timestep,
                                                        "classes": legend, "source": source})
        save_coverage_map(coverage_stem.with_suffix(".png"), coverage, grid, dpi=dpi, cell_size=cell_size,
                          title=f"Scored cells\n{dataset}, {step}",
                          note=f"Locations without exported input have no score; nothing is interpolated. "
                               f"{drawing} Counts are exact cells.")
        records.append({
            "timestep": timestep, "source": source, "cells": len(table), "selected_cells": int(selected.sum()),
            "overview": overview.relative_to(directory.parent).as_posix(),
            "coverage": {"tif": coverage_stem.with_suffix(".tif").relative_to(directory.parent).as_posix(),
                         "png": coverage_stem.with_suffix(".png").relative_to(directory.parent).as_posix(),
                         "classes": legend, "nodata": COVERAGE_NODATA},
            "features": files})
        logger.info("%s: maps for %s", dataset, timestep)
    return {"value": MAP_VALUE, "nodata": "NaN (outside the study area or not exported)",
            "colour_scale": "Per feature from 0 to its maximum over all mapped timesteps.",
            "png_cell_size": cell_size, "png_drawing": drawing,
            "geotiff": "Single band; float32 (coverage: uint8 classes); LZW; template georeferencing.",
            "timesteps": records}


@dataclass
class SavedRun:
    """One saved run's summaries, checked for scope and against its inventory."""
    name: str
    settings: DatasetSettings
    sources: Sources
    analysis: str
    group_column: str
    summaries: dict[str, pd.DataFrame]
    timesteps: list[str]
    order: list[str]
    displayed: list[str]
    omitted: list[str]
    method: str
    model_path: str
    # tied_features of the run configuration: the first feature of a group reports the group's sum.
    tied: list[list[str]] = field(default_factory=list)

    @property
    def absorbed(self) -> set[str]:
        """Features without rows of their own: tied into the first feature of their group."""
        return {feature for group in self.tied for feature in group[1:]}

    @property
    def summary_paths(self) -> dict[str, str]:
        return {key: f"{self.analysis}/summaries/{key}.parquet" for key in SUMMARIES}

    @property
    def protected(self) -> list[Path]:
        return [self.settings.run] + ([self.sources.root] if self.sources.inventory else [])

    def inventory_record(self) -> dict | None:
        if not self.sources.inventory:
            return None
        inventory = self.sources.inventory
        return {"path": self.settings.inventory.as_posix(), "ticket": inventory.get("ticket"),
                "frozen_at_utc": inventory.get("frozen_at_utc"),
                "review": (self.sources.root / inventory["review"]).as_posix(), "all_sources_match": True}


def load_run(name: str, settings: DatasetSettings, config: FigureConfig) -> SavedRun:
    if not (settings.run / "config.yaml").is_file():
        raise ValueError(f"{settings.run} is not a run directory (no config.yaml).")
    sources = Sources(settings.run, settings.inventory)
    analysis, group_column = analysis_directory(settings.run)
    run_config = yaml.safe_load(sources.path("config.yaml").read_text(encoding="utf-8"))
    tied = (run_config.get("attribution") or {}).get("tied_features") or []
    summaries = load_summaries(sources, analysis, group_column)
    timesteps = sorted(summaries["timestep"].timestep.unique())
    saved = sorted(path.stem for path in (settings.run / analysis / "attributions").glob("*.parquet"))
    if saved != timesteps:
        raise ValueError(f"{name}: attribution files and summaries cover different timesteps.")
    absorbed = {feature for group in tied for feature in group[1:]}
    if absorbed & set(summaries["global"].feature):
        raise ValueError(f"{name}: tied features {sorted(absorbed)} must not have rows of their own.")
    order, displayed, omitted = select_features(summaries, group_column, config.labels, config.drop_zero_features,
                                                absorbed)
    return SavedRun(name, settings, sources, analysis, group_column, summaries, timesteps, order, displayed,
                    omitted, method=summaries["global"]["method"].iloc[0],
                    model_path=str(run_config["model"]["path"]).replace("\\", "/"), tied=tied)


def tie_note(runs: list[SavedRun], feature: str | None = None, display: dict[str, str] | None = None) -> str:
    """Caption sentence for runs with tied features; with ``feature``, only for groups that contain it.

    ``display`` maps run names to the names shown in captions (default: the run name).
    """
    display = display or {}
    return " ".join(
        f"In {display.get(run.name, run.name)}, {_listing(f'`{name}`' for name in group)} are identical inputs in "
        f"every export; their attribution paths keep them equal and `{group[0]}` reports their summed attribution, "
        f"so {_listing(f'`{name}`' for name in group[1:])} has no separate {display.get(run.name, run.name)} value."
        for run in runs for group in run.tied if feature is None or feature in group)


def other_outputs(config: FigureConfig, name: str) -> list[Path]:
    return [output for key, output in config.outputs().items() if key != name]


def write_outputs(output: Path, manifest: dict, config: dict, captions: list[str]) -> None:
    (output / "figure_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "figure_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (output / "figure_captions.md").write_text("\n".join(captions), encoding="utf-8")


def render_dataset(name: str, settings: DatasetSettings, config: FigureConfig) -> Path:
    run = load_run(name, settings, config)
    timesteps, group_column, displayed = run.timesteps, run.group_column, run.displayed
    requested = timesteps if config.maps.timesteps == "all" else config.maps.timesteps
    unknown = sorted(set(requested) - set(timesteps))
    if unknown:
        raise ValueError(f"{name}: no saved attributions for map timesteps {unknown}; available: "
                         f"{timesteps[0]} ... {timesteps[-1]}.")
    grid = load_grid(config.maps.template, settings.cells)

    output = settings.output
    prepare_output(output, run.protected + other_outputs(config, name))
    logger.info("%s: rendering %s into %s", name, settings.run, output)
    context = {"dataset": name, "group_column": group_column, "timesteps": timesteps, "method": run.method,
               "model_path": run.model_path, "summary_paths": run.summary_paths}
    figures, captions = create_publication_figures(output, run.summaries, context, features=displayed,
                                                   labels=config.labels, omitted=run.omitted, dpi=config.dpi)
    tables = appendix_tables(output / "appendix", run.summaries, group_column, run.order, displayed, config.labels)
    maps = render_maps(output / "maps", run.sources, run.analysis, grid, requested, displayed, config.labels,
                       name, config.dpi, config.maps.png_cell_size)
    protocol = figure_protocol(group_column, run.omitted)
    inventory = run.inventory_record()
    manifest = {
        "dataset": name, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": {"command": "python -m feature_importance.render", "git": git_state()},
        "settings": {"dpi": config.dpi, "drop_zero_features": config.drop_zero_features,
                     "labels": config.labels, "map_timesteps": requested,
                     "png_cell_size": config.maps.png_cell_size},
        "run_directory": settings.run.as_posix(), "analysis_directory": run.analysis, "inventory": inventory,
        "sources": run.sources.hashes, "method": run.method, "group_column": group_column,
        "model_path": run.model_path, "timesteps": timesteps,
        "features": {"ranked": run.order, "displayed": displayed, "omitted": run.omitted,
                     "labels": {feature: config.labels.get(feature, feature) for feature in run.order},
                     "tied": run.tied},
        "grid": {"template": config.maps.template.as_posix(), "template_sha256": sha256(config.maps.template),
                 "cells": settings.cells.as_posix(), "cells_sha256": sha256(settings.cells), "crs": grid.crs,
                 "shape": list(grid.shape), "extent": list(grid.extent), "study_area_cells": int(grid.valid.sum())},
        "figure_protocol": protocol, "figures": figures, "maps": maps, "appendix": tables,
    }
    write_outputs(output, manifest,
                  {**config.model_dump(mode="json", exclude={"datasets", "publication"}),
                   "datasets": {name: settings.model_dump(mode="json")}},
                  caption_header(name, settings, inventory, context, protocol, displayed, run.omitted,
                                 config.labels, tie_note([run]))
                  + captions + map_captions(maps, grid) + appendix_captions(tables, inventory))
    logger.info("%s: finished %s", name, output)
    return output


# Axis and colour-bar labels without units; the captions give them (model score units). Figure text and captions
# call the absolute attribution "feature importance" (user request of 2026-11-26).
ABS_LABEL = "Mean feature importance"
MAP_LABEL = "Feature importance"              # one value per cell, not a mean
MEDIAN_LABEL = "Median feature importance"
SIGNED_LABEL = "Mean signed attribution"
SHARE_LABEL = "Share of total mean feature importance (%)"
MARKER_NAMES = {"o": "circles", "s": "squares", "D": "diamonds", "d": "diamonds", "^": "triangles",
                "v": "triangles", "<": "triangles", ">": "triangles", "P": "crosses", "X": "crosses"}
COLOUR_MAP_CITATION = ("Crameri, F. (2023). Scientific colour maps (version 8.0). Zenodo. "
                       "https://doi.org/10.5281/zenodo.8035877")
COLOUR_MAP = f"Colour map: davos, reversed ({COLOUR_MAP_CITATION})."
SQRT_SCALE = ("square-root colour scale (colour follows the square root of the value, so small values stay "
              "visible; the colour bar is labelled in values)")
# Fig. 5 maps every exported cell ("all": mean over the time steps at which it was exported) and the Selected
# cells alone ("selected": mean over the time steps at which it was Selected).
CELL_SETS = ("all", "selected")


def _selected_summary(run: SavedRun) -> pd.DataFrame:
    rows = run.summaries["group_comparison"]
    rows = rows.loc[rows[run.group_column].eq(True)].set_index("feature")
    if rows.empty:
        raise ValueError(f"{run.name}: no saved summary rows for {run.group_column}=True.")
    return rows


def _step_numbers(timesteps: list[str]) -> dict[str, int]:
    names = timestep_labels(timesteps)
    if names == [str(step) for step in timesteps]:
        raise ValueError("Publication figures need step_XXX_u00 timestep names.")
    return {timestep: int(name) for timestep, name in zip(timesteps, names)}


def _read_cells(run: SavedRun, steps: dict[str, int], map_timesteps: list[str], groups: dict[str, list[str]]):
    """Fig. 2 quantiles of the Selected cells at every step; every exported cell at the map steps; Fig. 5
    group attributions per cell, averaged over the time steps at which it was exported ("all") and over those
    at which it was Selected ("selected").

    Features the run tied into another one have no cells and no map column. Returns the quantiles, the
    map tables and, per cell set, the mean group attribution per cell (groups in configured order) and the
    steps per cell.
    """
    columns = ["cell_idx", "feature", "abs_importance", "importance", run.group_column, "population_weight"]
    features = [feature for members in groups.values() for feature in members]
    present = [feature for feature in features if feature not in run.absorbed]
    group_of = {feature: group for group, members in groups.items() for feature in members if feature in present}
    selected, maps, sums = [], {}, {cell_set: [] for cell_set in CELL_SETS}
    for timestep in run.timesteps:
        frame = pd.read_parquet(run.sources.path(f"{run.analysis}/attributions/{timestep}.parquet"), columns=columns)
        frame = frame.loc[frame.feature.isin(features)]
        if (frame.duplicated(["cell_idx", "feature"]).any() or not frame.feature.isin(present).all()
                or not frame.groupby("cell_idx").size().eq(len(present)).all()):
            raise ValueError(f"{run.name} {timestep}: some exported cells lack a score for a displayed feature "
                             "or repeat one.")
        chosen = frame.loc[frame[run.group_column].eq(True)]
        selected.append(chosen.assign(step=steps[timestep]))
        step_sums = pub.group_attribution(frame, group_of)
        sums["all"].append(step_sums)
        sums["selected"].append(step_sums.loc[step_sums.index.isin(chosen.cell_idx)])
        if timestep in map_timesteps:
            maps[timestep] = frame.pivot(index="cell_idx", columns="feature",
                                         values="abs_importance").reindex(columns=present)
    order = [group for group in groups if group in sums["all"][0].columns]
    per_set = {}
    for cell_set, parts in sums.items():
        by_cell = pd.concat(parts).groupby(level="cell_idx")
        per_set[cell_set] = (by_cell.mean()[order], by_cell.size())
    return pub.step_quantiles(pd.concat(selected, ignore_index=True)), maps, per_set


def lettered(titles: list[str]) -> list[str]:
    """Panel names for the manifest and GeoTIFF metadata: "(a) <title>", "(b) <title>", …"""
    return [f"({chr(97 + index)}) {title}" for index, title in enumerate(titles)]


def _listing(items) -> str:
    items = [str(item) for item in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _cells_note(counts: pd.Series, minimum: int, group: str) -> str:
    """'364 Selected cells per time step, except step 64 (2 cells; no band)' from cells per step."""
    common = int(counts.mode().iloc[0])
    note = f"{common:,} {group} cells per time step"
    rare = counts[counts != common]
    if not rare.empty:
        note += ", except " + _listing(f"step {step} ({int(n):,} cells)" for step, n in rare.items())
    thin = counts[counts < minimum]
    if not thin.empty:
        note += (f"; no band is drawn at {_listing(f'step {step}' for step in thin.index)} "
                 f"(fewer than {minimum} cells)")
    return note


def render_publication(settings: PublicationSettings, config: FigureConfig) -> Path:
    """Main-text and supplement figures of two saved runs, and one single-model set per configured model."""
    runs = [load_run(name, config.datasets[name], config) for name in settings.models]
    by_name = {run.name: run for run in runs}
    first, second = runs[:2]
    for run in runs[1:]:
        for attribute in ("group_column", "method", "timesteps"):
            if getattr(first, attribute) != getattr(run, attribute):
                raise ValueError(f"publication: {first.name} and {run.name} differ in {attribute}.")
    order = list(dict.fromkeys(feature for run in runs for feature in run.order))
    shown = set(first.displayed) | set(second.displayed)
    omitted = [feature for feature in order if feature not in shown]
    features = settings.features
    if set(features) != shown:
        raise ValueError(f"publication.groups must list exactly the displayed features; missing: "
                         f"{sorted(shown - set(features))}, not displayed: {sorted(set(features) - shown)}.")
    # A feature a run tied into another one stays an empty row, panel or map for that run.
    gaps = {run.name: run.absorbed & set(features) for run in runs}
    for run in runs:
        if set(run.displayed) != set(features) - gaps[run.name]:
            raise ValueError(f"publication: {run.name} displays {sorted(run.displayed)}; its single-model figures "
                             f"need exactly the grouped features {sorted(set(features) - gaps[run.name])}.")
    unknown = sorted(set(settings.map_timesteps) - set(first.timesteps))
    if unknown:
        raise ValueError(f"publication: no saved attributions for map timesteps {unknown}.")
    steps = _step_numbers(first.timesteps)
    grids = {run.name: load_grid(config.maps.template, run.settings.cells) for run in runs}
    # Every grid comes from the one template, so one basemap (in its CRS) serves all maps.
    template = grids[first.name]
    basemap = load_basemap(settings.basemap, template.crs) if settings.basemap else None
    if basemap:
        # The panels reach further south than the study area where the scale bar needs room (most in the
        # narrowest panels); the basemap must still fill them. Checked before the output folder is emptied.
        xmin, ymin, xmax, ymax = basemap_record(settings.basemap)["clip_bounds"]
        with pub.style():                   # the room depends on the text metrics
            extents = [pub.panel_extent(template, width, columns) for width, columns in
                       ((pub.WIDE, 3), (pub.WIDE, 2), (pub.NARROW, 1))]
        if any(x0 < xmin or x1 > xmax or y0 < ymin or y1 > ymax for x0, x1, y0, y1 in extents):
            raise ValueError(f"publication: the map panels reach beyond the clip bounds of the basemap "
                             f"{settings.basemap}; prepare it with a larger margin (scripts/prepare_basemap.py).")
    output = settings.output
    prepare_output(output, [path for run in runs for path in run.protected] + other_outputs(config, "publication"))
    logger.info("publication: rendering %s and single-model sets for %s into %s", " vs ".join(settings.datasets),
                ", ".join(settings.models), output)

    a, b = names = list(settings.datasets)
    # Names in legends, panel titles and captions; file names, folders and the manifest keep the dataset keys.
    display = {name: series.label or name for name, series in settings.models.items()}
    da, db = display[a], display[b]
    shape = {name: MARKER_NAMES.get(series.marker, f"'{series.marker}' markers")
             for name, series in settings.datasets.items()}
    group, other_group = group_label(first.group_column, True), group_label(first.group_column, False)
    labels = {feature: config.labels.get(feature, feature) for feature in order}
    model_styles = {name: pub.SeriesStyle(display[name], series.colour, series.marker)
                    for name, series in settings.models.items()}
    styles = {name: model_styles[name] for name in names}
    rows = pub.theme_rows(settings.groups, labels)
    pooled = {run.name: _selected_summary(run) for run in runs}
    cells = {run.name: _read_cells(run, steps, settings.map_timesteps, settings.groups) for run in runs}
    logger.info("publication: read %d attribution files per dataset", len(first.timesteps))
    # Fig. 5: dominant theme group per cell (among all groups), for every exported cell and the Selected cells.
    # Listed (legend, class codes in configured order): the groups that are the largest in at least one cell of
    # any model and cell set; a group that never is would only add an empty legend row.
    group_names = list(settings.groups)
    dominance = {name: {} for name in cells}
    for name, (_, _, per_set) in cells.items():
        for cell_set, (means, steps_per_cell) in per_set.items():
            top, ties = pub.dominant_group(means)
            dominance[name][cell_set] = {"top": top, "ties": ties, "cells": len(means), "steps": steps_per_cell}
    listed = [group for group in group_names
              if any(info["top"].eq(group).any() for sets in dominance.values() for info in sets.values())]
    unlisted = [group for group in group_names if group not in listed]
    group_classes = [(group, settings.group_colours[group]) for group in listed]
    for name, sets in dominance.items():
        for info in sets.values():
            info["share"] = info["top"].value_counts(normalize=True).mul(100).reindex(listed, fill_value=0.0)
            codes = info["top"].map({group: code for code, group in enumerate(listed)}).to_numpy(np.float32)
            info["raster"] = cell_raster(grids[name], info["top"].index, codes)
    pair = {name: pooled[name] for name in names}
    feature_panels = [(feature, labels[feature]) for feature in features]          # Fig. 2 panel order

    grid = grids[a]
    left, right, _, top = grid.extent
    pixel = (right - left) / grid.shape[1]
    block = settings.block_size * pixel
    block_name = f"{block / 1000:g} km" if grid.metre_units else f"{settings.block_size}-pixel"
    block_tag = block_name.replace(" ", "")
    crs_name = str(grid.geotags.get(GEO_ASCII, ("",))[0]).split("|")[0].strip()
    crs = f"{grid.crs} ({crs_name})" if crs_name else grid.crs
    # Under every map: the projection, then the configured source lines (default: the basemap's own credit).
    map_credits = [f"{crs_name} ({grid.crs})" if crs_name else grid.crs]
    if settings.map_credits:
        map_credits += settings.map_credits
    elif basemap:
        source = basemap_record(settings.basemap).get("source", {})
        map_credits.append(f"Basemap: {source.get('credit') or source.get('name', settings.basemap.name)}")
    offset = (round(left % block, 2), round(top % block, 2))

    comparability = (f"{da} and {db} come from separately trained models; each is shown in its own model score "
                     "units, and comparing magnitudes assumes compatible score scales, which is not shown here."
                     if first.model_path != second.model_path else
                     f"{da} and {db} use the same model weights on different inputs.")
    def definition(name: str) -> str:
        """Caption placeholder; it names the dataset key, since several models may share a label."""
        return f"{display[name]}: [DEFINE {display[name]}" + (f" ({name})" if display[name] != name else "") + "]."

    define = " ".join(definition(name) for name in names)
    span = f"time steps {min(steps.values())}–{max(steps.values())}"
    samples = {name: int(frame.reindex(features)["samples"].max()) for name, frame in pooled.items()}
    pooled_n = f"n = {samples[a]:,} ({da}) and {samples[b]:,} ({db}) {group} cell–time steps"
    reference = f"{group} cells are explained against reference cells drawn from the {other_group} cells."
    not_shown = (f"Not shown: {_listing(f'`{feature}`' for feature in omitted)} (every attribution is exactly zero; "
                 "constant inputs)." if omitted else "")
    map_steps = settings.map_timesteps
    step_names = _listing(steps[timestep] for timestep in map_steps)
    tables = {(name, timestep): cells[name][1][timestep] for name in names for timestep in map_steps}
    model_tables = {name: [cells[name][1][timestep] for timestep in map_steps] for name in settings.models}
    # Panel titles; the figures draw each panel's letter themselves (bold, at its left edge, as in Fig. 2), the
    # manifest and the GeoTIFF metadata name panels as "(a) <title>".
    titles = [f"{display[name]}, step {steps[timestep]}" for name, timestep in tables]
    exported_by = {name: f"{display[name]}: {_listing(f'{len(table):,}' for table in model_tables[name])}."
                   for name in settings.models}
    exported = " ".join(exported_by[name] for name in names)
    summary_sources = {run.name: run.summary_paths["group_comparison"] for run in runs}
    attribution_sources = {run.name: f"{run.analysis}/attributions/<timestep>.parquet" for run in runs}
    sources = {"summary": {name: summary_sources[name] for name in names},
               "attributions": {name: attribution_sources[name] for name in names}}
    selected = {first.group_column: True}
    main_dir, supplement_dir, models_dir = output / "main", output / "supplement", output / "models"
    figures, captions = [], []

    def record(stem: Path, caption: str, **details) -> None:
        caption_file = stem.with_name(f"{stem.name}_caption.md")
        caption_file.write_text(caption + "\n", encoding="utf-8")
        files = [path.relative_to(output).as_posix()
                 for path in (stem.with_suffix(".pdf"), stem.with_suffix(".png"), caption_file)]
        figures.append({"figure": stem.name, "files": files, **details, "caption": caption})
        captions.extend([f"## {stem.name}", "", caption, ""])

    def map_panels(feature: str) -> list[tuple]:
        """A panel without a raster (None) is drawn empty: the feature is tied into another one there."""
        return [(title, cell_raster(grids[name], table.index, table[feature].to_numpy())
                 if feature in table else None, grids[name])
                for title, ((name, _), table) in zip(titles, tables.items())]

    def gaps_of(shown: list[str]) -> set[str]:
        return set().union(*(gaps[name] for name in shown))

    def tied(shown: list[str], feature: str | None = None) -> str:
        note = tie_note([by_name[name] for name in shown], feature, display)
        return f" {note}" if note else ""

    def feature_total(shown: list[str]) -> str:
        counts = {name: len(by_name[name].order) for name in shown}
        return (f"all {counts[shown[0]]} features" if len(set(counts.values())) == 1 else
                "all features: " + _listing(f"{count} in {display[name]}" for name, count in counts.items()))

    def map_frame(no_data: str, fill: str = "Light grey") -> str:
        """All maps (Fig. 4, 5, S2, S3): what the colours outside the colour map or classes mean; ``fill``
        names the colour of the study area without a value (Fig. 5: near-white)."""
        return (f"{fill}: {no_data}; dark line: study-area boundary; "
                + ("near-white with light grey borders: neighbouring countries (Natural Earth, public domain); "
                   "white: sea and other areas outside the study area." if basemap else
                   "white: outside the study area."))

    cell_frame = map_frame("study area without an exported cell (no attribution computed, nothing interpolated)")
    block_frame = map_frame("blocks without an exported cell")

    # Fig. 5 caption parts (dominant theme group). A figure's entries map its legend columns (models, or the
    # one cell set of a single-model figure) to (model, cell set).
    mapped_cells = {"all": "exported cell", "selected": f"{group} cell"}
    no_cell = {"all": "Study area, no exported cell", "selected": f"Study area, no {group} cell"}
    averaged = {"all": f"every time step at which the cell was exported ({group} or {other_group})",
                "selected": f"the time steps at which the cell was {group} (those at which it was exported as "
                            f"{other_group} are left out)"}
    fig5_frame = {"all": map_frame("study area without an exported cell at any time step", "Near-white"),
                  "selected": map_frame(f"study area without a {group} cell at any time step (cells exported only "
                                        f"as {other_group} included)", "Near-white")}
    group_members = "Groups as in Fig. 1: " + "; ".join(
        f"{group_name}: {_listing(settings.short_labels.get(feature, labels[feature]) for feature in members)}"
        for group_name, members in settings.groups.items()) + "."
    dominance_mixing = (f"{group} and {other_group} cells are explained against reference cells of the opposite "
                        "group, so a cell's mean can combine time steps with different reference backgrounds.")

    def dominance_method(cell_sets: list[str]) -> str:
        """Group attribution sentence; ``cell_sets`` per panel."""
        over = (averaged[cell_sets[0]] if len(set(cell_sets)) == 1 else
                "; ".join(f"({chr(97 + index)}) {averaged[cell_set]}" for index, cell_set in enumerate(cell_sets)))
        return (f"Group attribution: per cell and time step, the absolute value of the summed signed attributions "
                f"of the group's features, averaged over {over}.")

    def cell_count(name: str, cell_set: str) -> str:
        info = dominance[name][cell_set]
        low, high = int(info["steps"].min()), int(info["steps"].max())
        spread = (f"{low} time step{'s' if low != 1 else ''} per cell" if low == high else
                  f"{low}–{high} time steps per cell, median {info['steps'].median():g}")
        return f"{info['cells']:,} ({spread})"

    def dominance_notes(entries: dict[str, tuple[str, str]], where: dict[str, str]) -> str:
        """Ties (located by ``where``: entry key → text), groups left out of the legend, tied features."""
        ties = [f"{dominance[name][cell_set]['ties']:,} in {where[key]}"
                for key, (name, cell_set) in entries.items() if dominance[name][cell_set]["ties"]]
        models = list(dict.fromkeys(name for name, _ in entries.values()))
        note = (f" Cells where two groups tie show the earlier group of the legend ({_listing(ties)})." if ties else "")
        if unlisted:
            note += (f" Not listed: {_listing(unlisted)}, the largest group in no cell of any model (all exported "
                     f"or {group} cells).")
        if gaps_of(models):
            note += (" Since signed attributions are summed within a group, a feature reporting the summed "
                     "attribution of tied inputs counts as those inputs would separately.")
        return note + tied(models)

    def dominance_details(entries: dict[str, tuple[str, str]]) -> dict:
        info = {key: dominance[name][cell_set] for key, (name, cell_set) in entries.items()}
        return dict(timesteps="all", statistic="dominant_group",
                    cell_sets={key: cell_set for key, (_, cell_set) in entries.items()},
                    groups_listed=listed, groups_not_listed=unlisted,
                    shares={key: item["share"].round(4).to_dict() for key, item in info.items()},
                    cells={key: item["cells"] for key, item in info.items()},
                    steps_per_cell={key: {"min": int(item["steps"].min()), "median": float(item["steps"].median()),
                                          "max": int(item["steps"].max())} for key, item in info.items()},
                    ties={key: item["ties"] for key, item in info.items()})

    def model_set(name: str) -> None:
        """Every figure of the set for one model alone, in models/<name>/ (called inside pub.style())."""
        directory, style, model_label = models_dir / name, {name: model_styles[name]}, display[name]
        frame, define_one = pooled[name], definition(name)
        n = f"n = {samples[name]:,} {group} cell–time steps"
        summary, attributions = {name: summary_sources[name]}, {name: attribution_sources[name]}
        row = {a: "top", b: "bottom"}.get(name)
        model_titles = [f"{model_label}, step {steps[timestep]}" for timestep in map_steps]
        # No map figures for a tied feature: every panel would be empty.
        mapped = [feature for feature in features if feature not in gaps[name]]

        def model_panels(feature: str) -> list[tuple]:
            return [(title, cell_raster(grids[name], table.index, table[feature].to_numpy()), grids[name])
                    for title, table in zip(model_titles, model_tables[name])]

        def save_and_record(stem: str, figure, caption: str, **details) -> None:
            pub.save(figure, directory / stem, config.dpi)
            record(directory / stem, caption, dataset=name, **details)

        def geotiffs(feature: str, panels: list[tuple]) -> list[dict]:
            """The original cells of each map panel: models/<name>/geotiff/fig4_<name>_<feature>_step<N>.tif."""
            written = []
            for title, (_, raster, grid_), timestep in zip(lettered(model_titles), panels, map_steps):
                path = directory / "geotiff" / f"fig4_{name}_{feature}_step{steps[timestep]}.tif"
                write_geotiff(path, raster, grid_, nodata="nan", description=labels[feature], metadata={
                    "dataset": name, "timestep": timestep, "step": str(steps[timestep]), "panel": title,
                    "feature": feature, "label": labels[feature], "statistic": "abs_importance",
                    "units": "model score units", "source": attribution_sources[name].replace("<timestep>", timestep)})
                written.append({"panel": title, "timestep": timestep, "tif": path.relative_to(output).as_posix()})
            return written

        fig, clipped = pub.time_series_figure({name: cells[name][0]}, style, feature_panels, clip_y=settings.clip_y,
                                              min_band_cells=settings.min_band_cells, ylabel=MEDIAN_LABEL,
                                              gaps=gaps[name])
        save_and_record(f"fig2_{name}", fig, series_caption([name], clipped, " Same axes as Fig. 2."),
                        **series_details([name], clipped))
        save_and_record(f"fig3_{name}", pub.bar_figure({name: frame.mean_abs_importance}, style, rows, xlabel=ABS_LABEL,
                                                       gaps=gaps[name]),
                        f"Mean feature importance (model score units) of each feature for {group} cells in "
                        f"{model_label}, pooled over {span} ({n}). {define_one} {reference} Features are grouped "
                        f"by theme. {not_shown}" + (" Same as Fig. 3." if name == a else "") + tied([name]),
                        source=summary, source_filter=selected, statistic="pooled_mean of |a|", width_mm=pub.NARROW)

        model_scales = {}
        for feature in mapped:
            vmax = model_scales[feature] = float(max(table[feature].max() for table in model_tables[name]))
            if not vmax > 0:
                raise ValueError(f"publication: every mapped {name} value of {feature} is zero; no colour scale.")
            compared = ("" if row is None else
                        f" These panels are the {row} row of Fig. 4, there on a scale to {scales[feature]:.3g}"
                        + (" (the same)." if vmax == scales[feature] else
                           " that also covers the other model, so colours are not comparable between the figures."))
            panels = model_panels(feature)
            tifs = geotiffs(feature, panels)
            save_and_record(f"fig4_{name}_{feature}",
                            pub.map_figure(panels, vmax=vmax, label=MAP_LABEL, cell_size=config.maps.png_cell_size,
                                           scale="sqrt", basemap=basemap, credits=map_credits)[0],
                            f"Feature importance of {labels[feature]} per exported cell in {model_label} at time steps "
                            f"{step_names}. {define_one} Time step: [DEFINE time step]. Map grid: {crs}, "
                            f"{pixel / 1000:g} km cells. Exported cells per panel, left to right: {exported_by[name]} "
                            f"{drawing} {cell_frame} "
                            f"One {SQRT_SCALE} from 0 to the maximum over the {len(map_steps)} panels ({vmax:.3g} model "
                            f"score units), shared by all time steps; scales differ between models and features."
                            f"{compared} {reference} {COLOUR_MAP}{tied([name], feature)}",
                            source=attributions, timesteps=map_steps, statistic="map_value", vmax=vmax, scale="sqrt",
                            panels=lettered(model_titles), geotiffs=tifs, width_mm=pub.WIDE)

        # Fig. 5 for this model, one single-panel figure per cell set: fig5a (every exported cell) and fig5b (the
        # Selected cells), each with a class GeoTIFF of the same name.
        for cell_set, stem in zip(CELL_SETS, (f"fig5a_{name}", f"fig5b_{name}")):
            info = dominance[name][cell_set]
            classes = np.full(grids[name].shape, COVERAGE_NODATA, dtype=np.uint8)
            classes[grids[name].valid] = 0
            scored = np.isfinite(info["raster"])
            classes[scored] = info["raster"][scored].astype(np.uint8) + 1
            legend = "; ".join([f"0 = {no_cell[cell_set]}"]
                               + [f"{code} = {group_name}" for code, group_name in enumerate(listed, start=1)])
            tif = directory / "geotiff" / f"{stem}.tif"
            write_geotiff(tif, classes, grids[name], nodata=str(COVERAGE_NODATA),
                          description="Dominant theme group" + ("" if cell_set == "all" else f" ({group} cells)"),
                          metadata={"dataset": name, "statistic": "dominant_group", "cell_set": cell_set,
                                    "classes": legend, "timesteps": "all", "source": attribution_sources[name]})
            entries = {cell_set: (name, cell_set)}
            counted = f"{mapped_cells[cell_set].capitalize()}s"
            other = (f"fig5b_{name}: the {group} cells alone" if cell_set == "all" else
                     f"fig5a_{name}: every exported cell")
            same = {a: "(a)", b: "(b)"}.get(name)
            combined = (f" Same map as panel {same} of {'Fig. 5' if cell_set == 'all' else 'fig5_selected'}."
                        if same else "")
            save_and_record(stem,
                            pub.dominance_figure([(None, info["raster"], grids[name])], group_classes,
                                                 {model_label: info["share"].tolist()},
                                                 cell_size=config.maps.png_cell_size, width_mm=pub.NARROW,
                                                 basemap=basemap, credits=map_credits, no_data=no_cell[cell_set])[0],
                            f"Theme group with the largest mean group attribution per {mapped_cells[cell_set]} in "
                            f"{model_label}. {dominance_method([cell_set])} {counted}: {cell_count(name, cell_set)}; "
                            f"percentages: share of these cells. {group_members} {define_one} Map grid: {crs}, "
                            f"{pixel / 1000:g} km cells. "
                            f"{display_note(grids[name], config.maps.png_cell_size, mapped_cells[cell_set])} "
                            f"{fig5_frame[cell_set]} {dominance_mixing if cell_set == 'all' else reference} "
                            f"See {other}.{combined}{dominance_notes(entries, {cell_set: model_label})}",
                            source=attributions, **({"source_filter": selected} if cell_set == "selected" else {}),
                            **dominance_details(entries),
                            geotiffs=[{"tif": tif.relative_to(output).as_posix(), "cell_set": cell_set,
                                       "classes": legend, "nodata": COVERAGE_NODATA}], width_mm=pub.NARROW)

        save_and_record(f"figS1_share_{name}",
                        pub.bar_figure({name: share[name]}, style, rows, xlabel=SHARE_LABEL, gaps=gaps[name]),
                        f"Share of each feature in {model_label}'s total mean feature importance (sum over "
                        f"{feature_total([name])}), for {group} cells pooled over {span}. Same data as "
                        f"fig3_{name}. {define_one} {not_shown}{tied([name])}",
                        source=summary, source_filter=selected, statistic="share", width_mm=pub.NARROW)

        for feature in mapped:
            blocks = [(title, pub.blocks_to_grid(pub.block_statistics(raster, settings.block_size)[0], grid_,
                                                 settings.block_size), grid_)
                      for title, raster, grid_ in model_panels(feature)]
            save_and_record(f"figS2_{name}_{feature}_{block_tag}",
                            pub.map_figure(blocks, vmax=model_scales[feature], label=ABS_LABEL, scale="sqrt",
                                           basemap=basemap, credits=map_credits)[0],
                            f"Mean feature importance of {labels[feature]} per {block_name} cell in {model_label} at time "
                            f"steps {step_names}: the unweighted mean over the exported {pixel / 1000:g} km cells "
                            f"({group} and {other_group}) within each block; blocks as in Fig. S2. "
                            f"{block_frame} Colour scale as in fig4_{name}_{feature} "
                            f"(square root, 0–{model_scales[feature]:.3g} model score units). {define_one} "
                            f"{COLOUR_MAP}{tied([name], feature)}",
                            source=attributions, timesteps=map_steps, statistic="block_mean", scale="sqrt",
                            vmax=model_scales[feature], block_size=settings.block_size, panels=lettered(model_titles),
                            width_mm=pub.WIDE)

        counts_panels = []
        for title, table in zip(model_titles, model_tables[name]):
            ones = cell_raster(grids[name], table.index, np.ones(len(table), dtype=np.float32))
            count = pub.block_statistics(ones, settings.block_size)[1].astype(float)
            counts_panels.append((title, pub.blocks_to_grid(np.where(count > 0, count, np.nan), grids[name],
                                                            settings.block_size), grids[name]))
        most = float(max(np.nanmax(raster) for _, raster, _ in counts_panels))
        save_and_record(f"figS3_count_{name}_{block_tag}",
                        pub.map_figure(counts_panels, vmax=most, label=f"Exported cells per {block_name} cell",
                                       basemap=basemap, credits=map_credits)[0],
                        f"Number of exported {pixel / 1000:g} km cells per {block_name} cell in {model_label} at time steps "
                        f"{step_names} (at most {settings.block_size ** 2}); blocks as in Fig. S2. Exported cells per "
                        f"panel, left to right: {exported_by[name]} All {group} cells are exported; {other_group} "
                        "cells are a sample, weighted in the summaries by population expansion weights. "
                        f"{block_frame} Linear colour scale. {define_one} {COLOUR_MAP}",
                        source=attributions, timesteps=map_steps, statistic="block_count", vmax=most, scale="linear",
                        block_size=settings.block_size, panels=lettered(model_titles), width_mm=pub.WIDE)

        save_and_record(f"figS4_signed_{name}",
                        pub.bar_figure({name: signed[name]}, style, rows, xlabel=SIGNED_LABEL, signed=True,
                                       gaps=gaps[name]),
                        f"Mean signed attribution (model score units) of each feature for {group} cells in {model_label}, "
                        f"pooled over {span} ({n}). {reference} The sign is therefore relative to that reference "
                        "background, and "
                        f"positive and negative cell contributions can cancel. {define_one} {not_shown}"
                        + tied([name]),
                        source=summary, source_filter=selected, statistic="pooled_mean of signed a",
                        width_mm=pub.NARROW)

    with pub.style():
        mean_abs = {name: frame.mean_abs_importance for name, frame in pair.items()}
        pub.save(pub.dumbbell_figure(mean_abs, styles, rows, xlabel=ABS_LABEL, gaps=gaps_of(names)),
                 main_dir / "fig1", config.dpi)
        record(main_dir / "fig1",
               f"Mean feature importance (model score units) of each feature for {group} cells in {da} "
               f"({shape[a]}) and {db} ({shape[b]}), pooled over {span} ({pooled_n}). {define} {reference} "
               f"{comparability} Features are grouped by theme. {not_shown}{tied(names)}",
               source=sources["summary"], source_filter=selected, statistic="pooled_mean of |a|",
               width_mm=pub.NARROW)

        stats = {name: cells[name][0] for name in names}
        fig, clipped = pub.time_series_figure(stats, styles, feature_panels, clip_y=settings.clip_y,
                                              min_band_cells=settings.min_band_cells, ylabel=MEDIAN_LABEL,
                                              gaps=gaps_of(names))
        pub.save(fig, main_dir / "fig2", config.dpi)
        counts = {name: cells[name][0].groupby(level="step").cells.max() for name in settings.models}

        def series_caption(shown: list[str], clipped: dict, note: str = "") -> str:
            first_counts = counts[shown[0]]
            cell_notes = ([_cells_note(first_counts, settings.min_band_cells, group)]
                          if all(counts[name].equals(first_counts) for name in shown) else
                          [f"{display[name]}: {_cells_note(counts[name], settings.min_band_cells, group)}"
                           for name in shown])
            maxima = [f"{labels[feature]} in {display[name]}: {info['max_median']:.2f} at step {info['step']}"
                      for feature, by_name in clipped.items() for name, info in by_name.items()]
            return (f"Feature importance over time for {group} cells in "
                    f"{' and '.join(display[name] for name in shown)}.{note} Lines: median "
                    f"across cells per time step; bands: interquartile range (25th–75th percentile). Time step: "
                    f"[DEFINE time step]. {'; '.join(cell_notes)}. The y axis is shared and clipped at "
                    f"{settings.clip_y:g} model score units"
                    + (f"; triangles mark time steps whose median exceeds it, labelled with the series maximum "
                       f"({'; '.join(maxima)})" if maxima else "")
                    + ". Lines are medians, whereas Figs. 1 and 3 show means. "
                    + " ".join(definition(name) for name in shown) + f" {reference}"
                    + (f" {comparability}" if len(shown) > 1 else "") + tied(shown))

        def series_details(shown: list[str], clipped: dict) -> dict:
            return dict(source={name: attribution_sources[name] for name in shown}, source_filter=selected,
                        statistic="step_quantiles", clip_y=settings.clip_y, clipped=clipped,
                        cells_per_step={name: {int(step): int(n) for step, n in counts[name].items()}
                                        for name in shown},
                        min_band_cells=settings.min_band_cells, width_mm=pub.WIDE)

        record(main_dir / "fig2", series_caption(names, clipped), **series_details(names, clipped))

        pub.save(pub.bar_figure({a: mean_abs[a]}, {a: styles[a]}, rows, xlabel=ABS_LABEL, gaps=gaps[a]),
                 main_dir / "fig3", config.dpi)
        record(main_dir / "fig3",
               f"Mean feature importance (model score units) of each feature for {group} cells in {da}, pooled "
               f"over {span} (n = {samples[a]:,} cell–time steps). {definition(a)} {reference} Features are "
               f"grouped by theme. {not_shown}{tied([a])}",
               source={a: sources["summary"][a]}, source_filter=selected, statistic="pooled_mean of |a|",
               width_mm=pub.NARROW)

        drawing = display_note(grid, config.maps.png_cell_size)
        scales = {}
        for feature in features:
            scales[feature] = float(max(table[feature].max() for table in tables.values() if feature in table))
            if not scales[feature] > 0:
                raise ValueError(f"publication: every mapped value of {feature} is zero; no colour scale.")
            fig, _ = pub.map_figure(map_panels(feature), vmax=scales[feature], label=MAP_LABEL,
                                    cell_size=config.maps.png_cell_size, scale="sqrt", basemap=basemap,
                                    credits=map_credits)
            pub.save(fig, main_dir / f"fig4_{feature}", config.dpi)
            record(main_dir / f"fig4_{feature}",
                   f"Feature importance of {labels[feature]} per exported cell in {da} (top row) and {db} (bottom "
                   f"row) at time steps {step_names}. {define} Time step: [DEFINE time step]. Map grid: {crs}, "
                   f"{pixel / 1000:g} km cells. Exported cells per panel, left to right: {exported} {drawing} "
                   f"{cell_frame} "
                   f"One {SQRT_SCALE} from 0 to the maximum over all {len(tables)} panels ({scales[feature]:.3g} "
                   f"model score units), shared by both datasets and all time steps. {comparability} {reference} "
                   f"{COLOUR_MAP}{tied(names, feature)}",
                   source=sources["attributions"], timesteps=map_steps, statistic="map_value",
                   vmax=scales[feature], scale="sqrt", panels=lettered(titles), width_mm=pub.WIDE)

        # Fig. 5: every exported cell (fig5) and the Selected cells alone (fig5_selected), both models side by side.
        dominance_titles = [display[name] for name in names]
        for cell_set, stem in (("all", "fig5"), ("selected", "fig5_selected")):
            entries = {name: (name, cell_set) for name in names}
            pub.save(pub.dominance_figure([(title, dominance[name][cell_set]["raster"], grids[name])
                                           for title, name in zip(dominance_titles, names)], group_classes,
                                          {display[name]: dominance[name][cell_set]["share"].tolist()
                                           for name in names},
                                          cell_size=config.maps.png_cell_size, basemap=basemap, credits=map_credits,
                                          no_data=no_cell[cell_set])[0], main_dir / stem, config.dpi)
            counted = f"{mapped_cells[cell_set].capitalize()}s"
            record(main_dir / stem,
                   f"Theme group with the largest mean group attribution per {mapped_cells[cell_set]} in {da} (a) "
                   f"and {db} (b). {dominance_method([cell_set])} {counted}: {cell_count(a, cell_set)} in {da} and "
                   f"{cell_count(b, cell_set)} in {db}; percentages: share of these cells per model. "
                   f"{group_members} {define} The dominant group is ranked within each model, so it does not "
                   f"depend on the models' score scales. Map grid: {crs}, {pixel / 1000:g} km cells. "
                   f"{display_note(grid, config.maps.png_cell_size, mapped_cells[cell_set])} {fig5_frame[cell_set]} "
                   f"{dominance_mixing if cell_set == 'all' else reference}{dominance_notes(entries, display)}",
                   source=sources["attributions"], **({"source_filter": selected} if cell_set == "selected" else {}),
                   **dominance_details(entries), panels=lettered(dominance_titles), width_mm=pub.WIDE)


        share = {name: 100 * frame.mean_abs_importance / frame.mean_abs_importance.sum() for name, frame in pooled.items()}
        pub.save(pub.dumbbell_figure({name: share[name] for name in names}, styles, rows, xlabel=SHARE_LABEL,
                                     gaps=gaps_of(names)), supplement_dir / "figS1_share", config.dpi)
        record(supplement_dir / "figS1_share",
               f"Share of each feature in its dataset's total mean feature importance (sum over "
               f"{feature_total(names)}), for {group} cells pooled over {span}, in {da} ({shape[a]}) and {db} "
               f"({shape[b]}). Same data and layout as Fig. 1. {define} {not_shown}{tied(names)}",
               source=sources["summary"], source_filter=selected, statistic="share", width_mm=pub.NARROW)

        for feature in features:
            blocks = [(title, None if raster is None else pub.blocks_to_grid(
                           pub.block_statistics(raster, settings.block_size)[0], grid_, settings.block_size), grid_)
                      for title, raster, grid_ in map_panels(feature)]
            fig, _ = pub.map_figure(blocks, vmax=scales[feature], label=ABS_LABEL, scale="sqrt", basemap=basemap,
                                    credits=map_credits)
            pub.save(fig, supplement_dir / f"figS2_{feature}_{block_tag}", config.dpi)
            record(supplement_dir / f"figS2_{feature}_{block_tag}",
                   f"Mean feature importance of {labels[feature]} per {block_name} cell in {da} (top row) and {db} "
                   f"(bottom row) at time steps {step_names}: the unweighted mean over the exported "
                   f"{pixel / 1000:g} km cells ({group} and {other_group}) within each block. Blocks are "
                   f"{settings.block_size} × {settings.block_size} cells of the map grid ({crs}) from its origin, "
                   f"offset by {offset[0]:,.2f} m (x) and {offset[1]:,.2f} m (y) from the EEA {block_name} "
                   "reference grid. Each block value is drawn over the block's study-area cells. "
                   f"{block_frame} Colour scale as in Fig. 4 (square root, "
                   f"0–{scales[feature]:.3g} model score units). {define} {comparability} "
                   f"{COLOUR_MAP}{tied(names, feature)}",
                   source=sources["attributions"], timesteps=map_steps, statistic="block_mean", scale="sqrt",
                   vmax=scales[feature], block_size=settings.block_size, panels=lettered(titles), width_mm=pub.WIDE)

        counts_panels = []
        for title, ((name, _), table) in zip(titles, tables.items()):
            ones = cell_raster(grids[name], table.index, np.ones(len(table), dtype=np.float32))
            count = pub.block_statistics(ones, settings.block_size)[1].astype(float)
            counts_panels.append((title, pub.blocks_to_grid(np.where(count > 0, count, np.nan), grids[name],
                                                            settings.block_size), grids[name]))
        most = float(max(np.nanmax(raster) for _, raster, _ in counts_panels))
        fig, _ = pub.map_figure(counts_panels, vmax=most, label=f"Exported cells per {block_name} cell",
                                basemap=basemap, credits=map_credits)
        pub.save(fig, supplement_dir / f"figS3_count_{block_tag}", config.dpi)
        record(supplement_dir / f"figS3_count_{block_tag}",
               f"Number of exported {pixel / 1000:g} km cells per {block_name} cell in {da} (top row) and {db} "
               f"(bottom row) at time steps {step_names} (at most {settings.block_size ** 2}); blocks as in "
               f"Fig. S2. Exported cells per panel, left to right: {exported} All {group} cells are exported; "
               f"{other_group} cells are a sample, weighted in the summaries by population expansion weights. "
               f"{block_frame} Linear colour scale. {define} {COLOUR_MAP}",
               source=sources["attributions"], timesteps=map_steps, statistic="block_count", vmax=most, scale="linear",
               block_size=settings.block_size, panels=lettered(titles), width_mm=pub.WIDE)

        signed = {name: frame.mean_signed_importance for name, frame in pooled.items()}
        pub.save(pub.bar_figure({name: signed[name] for name in names}, styles, rows, xlabel=SIGNED_LABEL, signed=True,
                                gaps=gaps_of(names)), supplement_dir / "figS4_signed", config.dpi)
        record(supplement_dir / "figS4_signed",
               f"Mean signed attribution (model score units) of each feature for {group} cells, pooled over "
               f"{span}, in {da} and {db} ({pooled_n}). {reference} The sign is therefore relative to that reference background, and "
               f"positive and negative cell contributions can cancel. {define} {comparability} {not_shown}"
               + tied(names),
               source=sources["summary"], source_filter=selected, statistic="pooled_mean of signed a",
               width_mm=pub.NARROW)

        for name in settings.models:
            model_set(name)
            logger.info("publication: single-model set %s done", name)

    for run in runs:
        run.sources.verify()
    protocol = figure_protocol(first.group_column, omitted)
    definitions = {key: protocol[key] for key in ("target", "cell_attribution", "population", "weighting",
                                                  "pooled_time_aggregation", "reference_definition",
                                                  "reference_time_scope", "interpretation")} | {
        "feature_order": "Theme groups in the configured order (publication.groups), the same in every figure "
                         "and in the Fig. 2 panels; replaces the Selected ranking for this set.",
        "pooled_mean": f"Saved group_comparison rows with {first.group_column}=True: population-weighted mean over "
                       f"cell–time steps, pooled over all timesteps ({group} cells all have weight 1).",
        "share": "Pooled mean |a| of a feature divided by the sum of pooled mean |a| over all features of the "
                 "same dataset, in %.",
        "step_quantiles": f"Per timestep: median and 25th/75th percentiles (linear interpolation) of per-cell |a| "
                          f"over the {group} cells, from the saved cell attributions; unweighted, which equals the "
                          "population quantiles because every cell carries the same weight (checked). Bands only "
                          "where a step has at least min_band_cells cells.",
        "clip": "Fig. 2 y axis from 0 to clip_y for every panel; medians above it are marked by triangles at the "
                "top edge and labelled with the series maximum.",
        "map_value": MAP_VALUE,
        "map_scale": "Per feature from 0 to the maximum per-cell |a| over all panels (both datasets, all mapped "
                     "timesteps); nothing clipped. Single-model maps (models/<name>/fig4_<name>_<feature> and the "
                     "10 km figS2_<name>_<feature>): the maximum over that model's cell-map panels. Cell and block "
                     "maps (Fig. 4, S2) use a square-root colour stretch (matplotlib PowerNorm, gamma 0.5: colour "
                     "position = sqrt(value / maximum)); the count maps (Fig. S3) a linear one. Colour map davos, "
                     "reversed (white at 0).",
        "map_frame": "All maps (Fig. 4, 5, S2, S3): study area without a value in light grey "
                     f"({pub.MAP_STUDY_AREA}; Fig. 5: near-white, {pub.DOMINANCE_STUDY_AREA}), its boundary traced "
                     "from the template's valid pixels; "
                     + (f"neighbouring countries near-white ({pub.NEIGHBOUR_FILL}) with light grey borders "
                        f"({pub.NEIGHBOUR_EDGE}) from the prepared basemap (grid.basemap: Natural Earth, public "
                        "domain; context only, not used in any statistic)." if basemap else
                        "no basemap configured.") + " Panel letters in bold at each panel's left edge, titles "
                     "centred (as in Fig. 2); a north arrow (grid north) near the top-right corner of the top-right "
                     "map panel; a segmented scale bar in map units (four alternating segments, the numbers above, "
                     "km to the right) inside the bottom-left map panel, every panel reaching as far south as the "
                     "scale bar needs to keep clear of the study area. The projection and sources "
                     f"({'; '.join(map_credits)}) in the bottom-right corner. Fig. 5: legend below the maps on the "
                     "left; in the 85 mm single-model fig5a/fig5b, the projection and sources in a strip under the "
                     "legend.",
        "block_mean": f"Unweighted mean of per-cell |a| over the exported cells ({group} and {other_group}) of each "
                      "block of block_size × block_size grid pixels from the grid origin; no value without "
                      "exported cells. Same colour scale as the cell maps.",
        "block_count": "Number of exported cells per block; no value where it is zero.",
        "dominant_group": f"Fig. 5: per cell, theme group (publication.groups) with the largest group "
                          f"attribution, where a group's attribution is |sum of the signed cell attributions "
                          f"(importance) of its features| per time step, averaged without weights over the cell's "
                          f"time steps of the cell set: 'all' (fig5, single-model fig5a_<name>): every time step at "
                          f"which the cell was exported ({group} and {other_group}); 'selected' (fig5_selected, "
                          f"fig5b_<name>): only those at which it was {group}. Ties go to the earlier group. The "
                          f"dominant group is chosen among all groups; listed (legend, class codes) are the groups "
                          f"that are the largest in at least one cell of any model and cell set (groups_listed; "
                          f"not listed: {', '.join(unlisted) or 'none'}). Shares: % of the cells of the set. "
                          f"Single-model GeoTIFFs models/<name>/geotiff/fig5a_<name>.tif ('all') and "
                          f"fig5b_<name>.tif ('selected'): uint8, 0 = study area without a cell of the set, "
                          f"1 … n = the listed groups in configured order, {COVERAGE_NODATA} = outside the study "
                          "area (nodata).",
        "geotiff": f"Single-model cell maps (fig4_<name>_<feature>), one file per time step in "
                   f"models/<name>/geotiff/fig4_<name>_<feature>_step<N>.tif (listed under each figure's geotiffs): "
                   f"float32 map_value per exported cell on the template grid ({grid.crs}, {pixel / 1000:g} km "
                   "pixels), LZW; NaN outside the study area and at unexported cells. Original cells only: not "
                   "enlarged, aggregated or averaged. The colour scale is not part of the files.",
    }
    manifest = {
        "set": "publication", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": {"command": "python -m feature_importance.render --publication", "git": git_state()},
        "settings": {"dpi": config.dpi, "labels": labels, "publication": settings.model_dump(mode="json"),
                     "png_cell_size": config.maps.png_cell_size, "font": pub.font_in_use(),
                     "colour_map": pub.colour_map_record()},
        "datasets": {run.name: {"label": display[run.name], "run_directory": run.settings.run.as_posix(),
                                "analysis_directory": run.analysis,
                                "inventory": run.inventory_record(), "sources": run.sources.hashes,
                                "method": run.method, "model_path": run.model_path} for run in runs},
        "group": {"column": first.group_column, "value": True, "label": group},
        "timesteps": first.timesteps,
        "features": {"groups": settings.groups, "displayed": features, "omitted": omitted, "labels": labels,
                     "tied": {run.name: run.tied for run in runs if run.tied},
                     "empty": {name: sorted(missing) for name, missing in gaps.items() if missing}},
        "grid": {"template": config.maps.template.as_posix(), "template_sha256": sha256(config.maps.template),
                 "cells": {run.name: {"path": run.settings.cells.as_posix(), "sha256": sha256(run.settings.cells)}
                           for run in runs},
                 "crs": grid.crs, "crs_name": crs_name, "shape": list(grid.shape), "extent": list(grid.extent),
                 "study_area_cells": int(grid.valid.sum()), "block_size": settings.block_size,
                 "block_offset_m": list(offset),
                 "basemap": ({"path": settings.basemap.as_posix(), "sha256": sha256(settings.basemap),
                              **basemap_record(settings.basemap)} if settings.basemap else None)},
        "definitions": definitions, "figures": figures, "sources_verified_after_render": True,
    }
    keyed = {name: display[name] + (f" (`{name}`)" if display[name] != name else "") for name in settings.models}
    header = [f"# Publication figures: {keyed[a]} vs {keyed[b]}; single-model sets: "
              f"{', '.join(keyed.values())}", "",
              "Draft captions; replace the [DEFINE …] placeholders. Definitions, sources and SHA-256 hashes are in "
              "figure_manifest.json. File and folder names use the dataset keys.", ""]
    header += [f"- {keyed[run.name]}: run `{run.settings.run.as_posix()}`, model weights `{run.model_path}`; "
               + (f"sources verified against `{run.settings.inventory.as_posix()}` before and after rendering."
                  if run.sources.inventory else "no inventory configured.") for run in runs]
    write_outputs(output, manifest,
                  {**config.model_dump(mode="json", exclude={"datasets", "publication"}),
                   "datasets": {run.name: run.settings.model_dump(mode="json") for run in runs},
                   "publication": settings.model_dump(mode="json")},
                  header + [""] + captions)
    logger.info("publication: finished %s", output)
    return output


def caption_header(name, settings, inventory, context, protocol, displayed, omitted, labels, tied=""):
    lines = [f"# {name} figure captions", "",
             f"Run: `{settings.run.as_posix()}`. Model weights: `{context['model_path']}`.",
             (f"Sources verified against the inventory `{inventory['path']}`." if inventory else
              "No inventory configured; source SHA-256 hashes are recorded in figure_manifest.json."), "",
             f"Displayed features ({len(displayed)}), as label (feature name): "
             + ", ".join(f"{labels.get(f, f)} (`{f}`)" for f in displayed) + ".", ""]
    if tied:
        lines += [tied, ""]
    if omitted:
        lines += [f"Omitted from figures: {', '.join(f'`{f}`' for f in omitted)}. Every saved attribution of these features is "
                  "exactly zero (their inputs are constant across the supplied exports, so the bounded paths "
                  "keep them fixed); this does not show global irrelevance to the model. They remain in the "
                  "appendix tables.", ""]
    lines += [f"Figures have no error bars. Standard deviations in the appendix tables: "
              f"{protocol['standard_deviation']}", ""]
    return lines


def map_captions(maps, grid):
    lines = ["# Spatial maps", "", maps["value"],
             f"Grid: {grid.crs}, {grid.shape[1]} × {grid.shape[0]} pixels; nodata {maps['nodata']}.",
             f"Colour scale: {maps['colour_scale']} Only exported cells are scored; unexported locations "
             "are shown as grey study area, not filled or interpolated. Selected and unselected cells use "
             f"different opposite-group reference backgrounds. PNG drawing: {maps['png_drawing']}", ""]
    for record in maps["timesteps"]:
        lines.append(f"- `{record['timestep']}`: {record['cells']:,} exported cells, {record['selected_cells']:,} "
                     f"selected; source `{record['source']}`; overview `{record['overview']}`.")
    return lines + [""]


def appendix_captions(tables, inventory):
    lines = ["# Appendix tables", "",
             "All features, including those omitted from figures, from the saved summaries. "
             "`mean_signed_importance` is the population-weighted mean signed cell attribution; "
             "`mean_abs_importance` the population-weighted mean of absolute cell attributions (signed "
             "reference averaging first). Standard deviations are weighted population variability (ddof=0), "
             "not confidence intervals or sampling uncertainty. `samples` counts exported cell-times; "
             "`represented_population` sums the population weights. `rank` is the figure order: the Selected "
             "(or Top-ranked) group's mean absolute attribution pooled over timesteps, in every scope.", "",
             "Stability: feature order and temporal curves are descriptive. Small and sensitive estimates are "
             "retained without the robustness of primary findings. Reference-sampling and numerical "
             "sensitivity were assessed only where recorded in the review referenced by the inventory; other "
             "timesteps, groups and features are unassessed.", ""]
    if inventory:
        lines += [f"Review with sensitivity tables: `{inventory['review']}`.", ""]
    lines += [f"- `{table['table']}`: {table['rows']} rows from {table['source_summaries']}." for table in tables]
    return lines + [""]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Render publication figures and maps from saved runs.")
    parser.add_argument("--config", required=True, type=Path, help="Figure configuration (YAML).")
    parser.add_argument("--dataset", nargs="+", help="Render only these configured datasets.")
    parser.add_argument("--publication", action="store_true",
                        help="Render only the publication figure set (with --dataset: also those datasets).")
    args = parser.parse_args(argv)
    setup_logging("INFO")
    logging.getLogger("fontTools").setLevel(logging.WARNING)    # PDF font subsetting logs every table
    config = load_figure_config(args.config)
    if args.publication and config.publication is None:
        parser.error("--publication needs a publication section in the configuration")
    # Without either option, render everything; with one, only what it names.
    everything = args.dataset is None and not args.publication
    names = list(config.datasets) if everything else args.dataset or []
    unknown = sorted(set(names) - set(config.datasets))
    if unknown:
        parser.error(f"unknown datasets {unknown}; configured: {sorted(config.datasets)}")
    for name in names:
        render_dataset(name, config.datasets[name], config)
    if config.publication is not None and (everything or args.publication):
        render_publication(config.publication, config)


if __name__ == "__main__":
    main()

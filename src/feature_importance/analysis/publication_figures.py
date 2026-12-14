"""Publication figure set (two datasets): print sizes in mm, theme-grouped features, PDF + PNG.

The functions here draw from data that ``render.render_publication`` prepares
from saved runs (saved summaries and per-cell attributions); nothing here
reads a run. Figures are saved without tight bounding boxes, so their widths
stay exactly at the print size.
"""
import functools
import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, Normalize, PowerNorm
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import PathPatch, Polygon, Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.textpath import TextToPath
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import ScaledTranslation, blended_transform_factory, offset_copy

from .maps import Grid, enlarge

MM = 1 / 25.4
NARROW, WIDE = 85, 180            # print widths (mm)
# Feature maps: light grey study area, so exported cells near 0 (white end of the colour map) stay visible; worst
# OKLab ΔE × 100 against davos (reversed): 6.5 normal, 6.0 deuteranopia, 6.4 protanopia.
MAP_STUDY_AREA = "#D9D9D9"
# Fig. 5 (categorical classes, no white end): study area without a mapped cell as light as the neighbouring
# countries (user request of 2026-11-26); worst ΔE × 100 against the shown group colours: 21.3 (Biodiversity
# green, protanopia; 12.9 against the light grey).
DOMINANCE_STUDY_AREA = "#FAFAFA"
OUTLINE, OUTLINE_WIDTH = "#404040", 0.6          # study-area outline (pt)
NEIGHBOUR_FILL, NEIGHBOUR_EDGE, NEIGHBOUR_WIDTH = "#FAFAFA", "#D9D9D9", 0.3      # basemap countries (user request)
SCALES = ("linear", "sqrt")
PT_PER_MM = 72 / 25.4
# Scale bar in the bottom-left corner of the bottom-left map panel (user requests of 2026-11-26 and -27, after an
# example): alternating black and white segments, "0" and the length centred above its ends, "km" right of it.
# Positions in mm from the panel's bottom-left corner; the panels reach as far south as the bar needs to keep
# clear of the study area (_scale_bar_room).
SCALE_BAR_KM = (10, 20, 50, 100, 200, 500)       # the longest that fits a third of a panel
SCALE_BAR_PARTS = 4
SCALE_BAR_MM = 0.7                               # bar height (1.35 mm before; as in the example)
SCALE_BAR_PT = 7                                 # numbers and "km" (user choice; the other map text is 9 pt)
SCALE_BAR_INSET_MM = (2.0, 1.0)                  # the bar's left end and bottom edge from the panel's edges
SCALE_BAR_LABEL_GAP_MM = 1.4                     # bar top to the numbers' baseline: the end number clears "km"
SCALE_BAR_KM_GAP_MM = 0.8                        # bar end to "km"
SCALE_BAR_CLEARANCE_MM = 1.0                     # scale bar and its text to the nearest study-area pixel
FURNITURE_STRIP_MM = 7                           # narrow Fig. 5: strip under the legend for the credits
CREDIT_GREY = "#555555"                          # projection and source credits under the maps (user request)
CREDIT_PT = 6                                    # credit text size (pt): not enlarged with the other map text
COLOUR_BAR_SHRINK = 0.4                          # feature-map colour bar length as a share of the figure width
# North arrow in the top-right map panel (user requests of 2026-11-26 and -27; shape, size, letter and position
# after the user's example, drawn on Fig. 5): an arrowhead with a notched base, its left half filled and its right half
# outlined, drawn with a thick round-joined line, so the corners are soft and the right half keeps a small white
# triangle; a serif "N" under it. It points to grid north; over Germany, EPSG:3035 grid north is within ~4 degrees
# of true north (meridian convergence, 0 at the projection centre, 10 degrees E).
NORTH_ARROW_MM = (3.1, 4.1)                      # arrowhead width and height along the line (outside: 3.8 x 4.8)
NORTH_ARROW_NOTCH = 0.2                          # notch depth as a share of the height
NORTH_ARROW_LINE_MM = 0.7                        # line width
# Outer right edge and tip from the panel's right and top edges, as shares of the panel width (the example: 5.6
# and 2.5 mm in the 86 mm Fig. 5 panels), so the arrow keeps clear of Rügen in the narrower Fig. 4 panels too.
NORTH_ARROW_INSET = (0.065, 0.029)
NORTH_ARROW_COLOUR = "#333333"                   # arrow and "N"
NORTH_LETTER_PT = 5                              # "N", as in the example (user choice; below the 6 pt credits)
SERIF_FONTS = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]   # Liberation Serif has Times' metrics
CONNECTOR = "#BFBFBF"             # dumbbell connector
SEPARATOR = "0.85"                # rule above each later group header
GRIDLINE = "0.9"
NOTE_GREY = "0.45"                # text in an empty map panel (feature tied into another one)
PATCH_EDGE = "0.35"               # outline of class legend patches, so light classes stay visible on white
LEGEND_ROW_MM = 4.4               # class legend (Fig. 5): height per row (1.4 × the 9 pt map text)
LEGEND_PATCH_PT = 7               # class legend (Fig. 5): side of the colour patches
FONTS = ["Arial", "Liberation Sans", "DejaVu Sans"]    # Liberation Sans has Arial's metrics
RC = {
    "font.family": "sans-serif", "font.sans-serif": FONTS, "font.serif": SERIF_FONTS, "font.size": 7,
    "axes.titlesize": 7, "axes.labelsize": 8, "figure.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.facecolor": "white", "savefig.facecolor": "white",
}
TEXT_SIZES = ("font.size", "axes.titlesize", "axes.labelsize", "figure.labelsize", "legend.fontsize",
              "xtick.labelsize", "ytick.labelsize")


def larger_text(step: int) -> dict:
    """rcParams with every text size of ``RC`` ``step`` points larger."""
    return {key: RC[key] + step for key in TEXT_SIZES}


# User requests of 2026-11-26; the other charts (Figs. 1, 3, S1, S4) keep RC.
# Maps (Figs. 4, 5, S2, S3): all text 2 pt larger (panel titles and legend 9 pt, colour-bar label 10 pt),
# except the credits (CREDIT_PT), the scale bar (SCALE_BAR_PT) and the north arrow's "N" (NORTH_LETTER_PT).
MAP_FONT_STEP = 2
MAP_RC = larger_text(MAP_FONT_STEP)
MAP_TEXT_PT = MAP_RC["font.size"]
MAP_TITLE_MM = 6                  # map figure heights: room for a panel title row
# Fig. 2 time series: 1 pt larger (8 pt text, 9 pt axis labels, 7 pt "max" labels); at 2 pt larger, three panel
# titles wrap onto two lines.
SERIES_FONT_STEP = 1
SERIES_RC = larger_text(SERIES_FONT_STEP)
SERIES_NOTE_PT = 6 + SERIES_FONT_STEP     # "max <value>" labels of clipped medians
ROW_MM, FRAME_MM = 4.0, 14.0      # grouped bar charts: height per row, plus axis and legend


@dataclass(frozen=True)
class SeriesStyle:
    label: str
    colour: str
    marker: str


@dataclass(frozen=True)
class Row:
    text: str
    feature: str | None           # None: a bold group header without data


@contextmanager
def style():
    with mpl.rc_context(RC):
        yield


def text_sizes(sizes: dict):
    """Draw a figure with the text ``sizes`` (rcParams) on top of the current style.

    Text takes its size from rcParams when it is created, so everything the figure function creates gets these
    sizes; tick labels created later (when the figure is saved, outside the context) need explicit sizes.
    """
    def decorate(draw):
        @functools.wraps(draw)
        def wrapper(*args, **kwargs):
            with mpl.rc_context(sizes):
                return draw(*args, **kwargs)
        return wrapper
    return decorate


def font_in_use() -> str:
    """Name of the font the style resolves to on this machine (recorded in the manifest)."""
    with style():
        return FontProperties(fname=findfont(FontProperties(family=["sans-serif"]))).get_name()


def save(fig, stem: Path, dpi: int) -> list[Path]:
    """Vector PDF (TrueType fonts) and PNG at ``dpi``; map layers are rasterized at ``dpi`` in the PDF."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".pdf"), stem.with_suffix(".png")]
    fig.savefig(paths[0], dpi=dpi, metadata={"CreationDate": None})
    fig.savefig(paths[1], dpi=dpi)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------- statistics

def step_quantiles(frame: pd.DataFrame) -> pd.DataFrame:
    """Per step and feature: median, 25th and 75th percentile (linear) of per-cell ``abs_importance``.

    Plain quantiles equal population quantiles only if every cell carries the
    same population weight (Selected cells: 1); anything else is refused.
    """
    if frame.population_weight.nunique() > 1:
        raise ValueError("Cells carry different population weights; plain quantiles would misweight them.")
    if frame.duplicated(["step", "cell_idx", "feature"]).any():
        raise ValueError("Duplicate cell attributions within a step.")
    values = frame.groupby(["step", "feature"]).abs_importance
    return pd.DataFrame({"median": values.median(), "q25": values.quantile(0.25),
                         "q75": values.quantile(0.75), "cells": values.size()})


def block_statistics(raster: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and count of finite pixels in ``size`` × ``size`` blocks from the grid origin (top left).

    Partial blocks at the right and bottom edges keep the pixels they have.
    The mean is NaN where a block holds no finite pixel.
    """
    height, width = raster.shape
    rows, columns = -(-height // size), -(-width // size)
    padded = np.full((rows * size, columns * size), np.nan)
    padded[:height, :width] = raster
    blocks = padded.reshape(rows, size, columns, size)
    finite = np.isfinite(blocks)
    count = finite.sum(axis=(1, 3))
    total = np.where(finite, blocks, 0.0).sum(axis=(1, 3))
    mean = np.full(count.shape, np.nan)
    np.divide(total, count, out=mean, where=count > 0)
    return mean, count


def blocks_to_grid(blocks: np.ndarray, grid: Grid, size: int) -> np.ndarray:
    """Paint each block value over its study-area pixels; everything else NaN."""
    pixels = np.repeat(np.repeat(blocks.astype(np.float64), size, axis=0), size, axis=1)
    pixels = pixels[:grid.shape[0], :grid.shape[1]]
    return np.where(grid.valid, pixels, np.nan)


def group_attribution(frame: pd.DataFrame, group_of: dict[str, str]) -> pd.DataFrame:
    """One time step: per cell (rows) and theme group (columns), |sum of the signed attributions| of its features.

    Signed values are summed before the absolute value is taken, so a group's value does not depend on
    how its inputs are split (a tied pair reporting its sum counts like the two inputs separately).
    """
    grouped = frame.assign(group=frame.feature.map(group_of))
    if grouped.group.isna().any():
        raise ValueError(f"Features without a theme group: {sorted(grouped.loc[grouped.group.isna(), 'feature'].unique())}.")
    return grouped.groupby(["cell_idx", "group"]).importance.sum().abs().unstack()


def dominant_group(means: pd.DataFrame) -> tuple[pd.Series, int]:
    """The column with the largest value per row, and the number of rows where two columns tie for it.

    A tie goes to the earlier column (the earlier group in the configured order).
    """
    values = means.to_numpy()
    if np.isnan(values).any():
        raise ValueError("Every cell needs a mean for every theme group.")
    top = pd.Series(means.columns[values.argmax(axis=1)], index=means.index)
    ordered = np.sort(values, axis=1)
    ties = int((ordered[:, -1] == ordered[:, -2]).sum()) if values.shape[1] > 1 else 0
    return top, ties


def share_text(percent: float) -> str:
    """'93.6%'; '<0.1%' for a small nonzero share; '0%' for none."""
    return "0%" if percent == 0 else "<0.1%" if percent < 0.05 else f"{percent:.1f}%"


# ---------------------------------------------------------------- shared axes

def theme_rows(groups: dict[str, list[str]], labels: dict[str, str]) -> list[Row]:
    """A bold header row per group, then its features under their full labels (as the Fig. 2 panel titles)."""
    rows = []
    for group, features in groups.items():
        rows.append(Row(group, None))
        rows += [Row(labels.get(feature, feature), feature) for feature in features]
    return rows


def grouped_axis(ax, rows: list[Row]) -> dict[str, int]:
    """Rows top to bottom; bold header rows without data; a thin rule above every later header."""
    positions = range(len(rows))
    ax.set_yticks(positions, labels=[row.text for row in rows])
    for label, row in zip(ax.get_yticklabels(), rows):
        if row.feature is None:
            label.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    for position, row in zip(positions, rows):
        if row.feature is None and position > 0:
            ax.axhline(position - 0.5, color=SEPARATOR, linewidth=0.5, zorder=0)
    return {row.feature: position for position, row in zip(positions, rows) if row.feature}


def value_grid(ax, axis: str = "x") -> None:
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRIDLINE, linewidth=0.6)


def _fit_xlabel(fig, ax) -> None:
    """Move the units onto a second line where the centred x label would run off the figure.

    Constrained layout ignores the width of axis labels, so a label wider than
    its axes plus margin is clipped at the figure edge otherwise.
    """
    fig.canvas.draw()
    box = ax.xaxis.label.get_window_extent(fig.canvas.get_renderer())
    if box.x0 < 0 or box.x1 > fig.bbox.width:
        ax.set_xlabel(ax.get_xlabel().replace(" (", "\n(", 1))


def _legend_above(fig, ax) -> None:
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False,
               handletextpad=0.3, columnspacing=1.5)


def _grouped_figure(rows):
    return plt.subplots(figsize=(NARROW * MM, (FRAME_MM + ROW_MM * len(rows)) * MM), layout="constrained")


# ---------------------------------------------------------------- Figs. 1, 3, S1, S4

def _values_frame(values: dict[str, pd.Series], y: dict[str, int], gaps) -> pd.DataFrame:
    """One column per dataset; only features in ``gaps`` (tied into another feature) may lack values."""
    frame = pd.DataFrame(values).reindex(list(y))
    if frame.drop(index=[feature for feature in gaps if feature in frame.index]).isna().any().any():
        raise ValueError("Every displayed feature needs a value in every dataset.")
    return frame


def dumbbell_figure(values: dict[str, pd.Series], styles: dict[str, SeriesStyle], rows: list[Row], *,
                    xlabel: str, gaps=()):
    """Two datasets per feature: grey connector, then one marker per dataset on top.

    A feature in ``gaps`` keeps only the markers it has, without a connector.
    """
    fig, ax = _grouped_figure(rows)
    y = grouped_axis(ax, rows)
    value_grid(ax)
    frame = _values_frame(values, y, gaps)
    positions = [y[feature] for feature in frame.index]
    both = frame.notna().all(axis=1).to_numpy()
    ax.hlines(np.array(positions)[both], frame.min(axis=1)[both], frame.max(axis=1)[both], color=CONNECTOR,
              linewidth=1.5, zorder=2)
    for name, series in styles.items():
        ax.plot(frame[name], positions, linestyle="none", marker=series.marker, markersize=4,
                markeredgewidth=0, color=series.colour, label=series.label, zorder=3)
    ax.set_xlim(0, frame.max().max() * 1.05)
    ax.set_xlabel(xlabel)
    _legend_above(fig, ax)
    _fit_xlabel(fig, ax)
    return fig


def bar_figure(values: dict[str, pd.Series], styles: dict[str, SeriesStyle], rows: list[Row], *,
               xlabel: str, signed: bool = False, gaps=()):
    """Horizontal bars per feature: one dataset alone, or two side by side (the first above).

    A feature in ``gaps`` has no bar for a dataset without a value; its slot stays empty.
    """
    fig, ax = _grouped_figure(rows)
    y = grouped_axis(ax, rows)
    value_grid(ax)
    frame = _values_frame(values, y, gaps)
    positions = np.array([y[feature] for feature in frame.index], dtype=float)
    height = 0.7 / len(values)
    for index, (name, series) in enumerate(styles.items()):
        offset = (index - (len(values) - 1) / 2) * height
        present = frame[name].notna().to_numpy()
        ax.barh(positions[present] + offset, frame[name][present], height=height, color=series.colour,
                label=series.label, linewidth=0, zorder=2)
    if signed:
        ax.axvline(0, color="black", linewidth=0.6, zorder=3)
    else:
        ax.set_xlim(left=0)
    ax.set_xlabel(xlabel)
    if len(values) > 1:
        _legend_above(fig, ax)
    _fit_xlabel(fig, ax)
    return fig


# ---------------------------------------------------------------- Fig. 2

def panel_title(ax, index: int, text: str | None):
    """Bold panel letter (a, b, … by ``index``) ending at the panel's left edge, ``text`` centred above the
    panel (Fig. 2; the maps since 2026-11-26). Returns the centred title."""
    ax.set_title(chr(97 + index), loc="left", fontweight="bold", x=0, horizontalalignment="right")
    return ax.set_title(text or "", loc="center")


def _fit_titles(fig, titles) -> None:
    """Break a centred panel title onto two lines where it is wider than its panel.

    The panel letter ends at the panel's left edge, so a title within the panel never reaches it.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, title in titles:
        limit = ax.get_window_extent(renderer).width
        words = title.get_text().split(" ")
        if title.get_window_extent(renderer).width <= limit or len(words) < 2:
            continue
        for split in range(len(words) - 1, 0, -1):
            title.set_text(" ".join(words[:split]))
            if title.get_window_extent(renderer).width <= limit:
                break
        title.set_text(" ".join(words[:split]) + "\n" + " ".join(words[split:]))


@text_sizes(SERIES_RC)
def time_series_figure(stats: dict[str, pd.DataFrame], styles: dict[str, SeriesStyle],
                       panels: list[tuple[str, str]], *, clip_y: float, min_band_cells: int, ylabel: str,
                       columns: int = 4, height_mm: float = 115, gaps=()):
    """Small multiples, one per feature: median line and IQR band per dataset on a shared, clipped y axis.

    ``stats[dataset]`` is indexed by (step, feature) with median, q25, q75 and cells.
    Medians above ``clip_y`` get a triangle at the top edge (stacked per dataset)
    and one ``max <value>`` label per series; bands are cut at the edge and left
    out at steps with fewer than ``min_band_cells`` cells. A legend only with two or more datasets.
    A dataset without cells for a feature in ``gaps`` draws nothing in that panel.
    Each panel has a bold letter just left of its top-left corner and the feature label centred above it.
    """
    rows = -(-len(panels) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(WIDE * MM, height_mm * MM), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    steps = sorted({step for frame in stats.values() for step in frame.index.get_level_values("step")})
    titles, clipped = [], {}
    for index, (ax, (feature, label)) in enumerate(zip(axes.flat, panels)):
        value_grid(ax)
        stacked = 0
        for name, series in styles.items():
            if feature in gaps and feature not in stats[name].index.get_level_values("feature"):
                continue
            data = stats[name].xs(feature, level="feature").reindex(steps)
            x = data.index.to_numpy()
            ax.fill_between(x, data.q25, data.q75, where=(data.cells >= min_band_cells).to_numpy(),
                            color=series.colour, alpha=0.2, linewidth=0, interpolate=False)
            ax.plot(x, data["median"], color=series.colour, linewidth=1, label=series.label)
            over = (data["median"] > clip_y).to_numpy()
            if over.any():
                shift = offset_copy(ax.transData, fig=fig, y=-3.5 * stacked, units="points")
                ax.plot(x[over], np.full(over.sum(), clip_y), linestyle="none", marker="^", markersize=3.5,
                        markeredgewidth=0, color=series.colour, clip_on=False, transform=shift, zorder=4)
                peak = float(data["median"].max())
                ax.annotate(f"max {peak:.1f}", (x[over][-1], clip_y), xytext=(6, -7.5 * stacked),
                            textcoords="offset points", va="center", ha="left", fontsize=SERIES_NOTE_PT,
                            color=series.colour, annotation_clip=False, zorder=5,
                            path_effects=[withStroke(linewidth=2, foreground="white")])
                clipped.setdefault(feature, {})[name] = {"max_median": peak, "step": int(data["median"].idxmax()),
                                                         "steps_above": [int(step) for step in x[over]]}
                stacked += 1
        titles.append((ax, panel_title(ax, index, label)))
    for ax in axes.flat[len(panels):]:
        ax.set_axis_off()
    for ax in axes.flat:                    # also for tick labels created when saving
        ax.tick_params(labelsize=SERIES_RC["xtick.labelsize"])
    ax = axes.flat[0]
    ax.set_ylim(0, clip_y)
    ax.set_xlim(steps[0], steps[-1])
    ticks = list(range(steps[0], steps[-1] + 1, 16))
    ax.set_xticks(ticks if ticks[-1] == steps[-1] else ticks + [steps[-1]])
    if len(styles) > 1:                     # one dataset alone: the caption names it, as for Fig. 3
        ax.legend(frameon=False, loc="upper right", handlelength=1.2)
    fig.supxlabel("Time step")
    fig.supylabel(ylabel)
    _fit_titles(fig, titles)
    return fig, clipped


# ---------------------------------------------------------------- Fig. 4 and 10 km maps

def map_cmap():
    """davos, reversed: white at 0, through pale yellow, sage and blue, to dark navy at the maximum."""
    from cmcrameri import cm as crameri    # imported here: only the map figures need it
    return crameri.davos.reversed().with_extremes(bad=(0, 0, 0, 0))


def map_norm(scale: str, vmax: float):
    """Colour scale from 0 to ``vmax``: linear, or square root (PowerNorm, gamma 0.5) so small values stay visible."""
    if scale not in SCALES:
        raise ValueError(f"Unknown map scale {scale!r}; expected one of {SCALES}.")
    return PowerNorm(0.5, vmin=0, vmax=vmax) if scale == "sqrt" else Normalize(vmin=0, vmax=vmax)


def sqrt_ticks(vmax: float) -> list[float]:
    """Colour-bar ticks for a square-root scale: 1-2-5 ticks from 0 to ``vmax``, plus the 1-2-5 values between a
    fifth and two thirds of the first nonzero tick, where the stretched low end would otherwise stay unlabelled
    (vmax 10.5: 0, 0.5, 1, 2, 4, 6, 8, 10)."""
    ticks = [float(f"{t:.12g}") for t in MaxNLocator(nbins=6, steps=[1, 2, 5, 10]).tick_values(0, vmax)
             if 0 <= t <= vmax * (1 + 1e-9)]
    if len(ticks) < 2:
        return ticks
    first = ticks[1]
    exponent = int(np.floor(np.log10(first))) - 1
    extra = [round(m * 10.0 ** e, 12) for e in (exponent, exponent + 1) for m in (1, 2, 5)]
    return sorted(set(ticks) | {t for t in extra if first / 5 <= t < first / 1.5})


def colour_map_record() -> dict:
    """Source of the map colours and a hash of the RGBA table actually used."""
    import cmcrameri
    cmap = map_cmap()
    table = np.round(cmap(np.linspace(0, 1, cmap.N)), 6)
    return {"name": "davos", "reversed": True, "package": "cmcrameri",
            "package_version": getattr(cmcrameri, "__version__", None),
            "scientific_colour_maps": "8.0", "doi": "https://doi.org/10.5281/zenodo.8035877", "licence": "MIT",
            "entries": cmap.N, "rgba_sha256": hashlib.sha256(table.tobytes()).hexdigest()}


def _panel_mm(width_mm: float, columns: int) -> float:
    """Width of a map panel in a figure ``width_mm`` wide (4 mm between panels, 2 mm at the edges)."""
    return (width_mm - 4 * (columns - 1) - 2) / columns


def _pixel_sizes(grid: Grid) -> tuple[float, float]:
    left, right, bottom, top = grid.extent
    return (right - left) / grid.shape[1], (top - bottom) / grid.shape[0]


def panel_extent(grid: Grid, width_mm: float, columns: int) -> tuple[float, float, float, float]:
    """Left, right, bottom, top (map units) of every map panel in a figure ``width_mm`` wide with ``columns``
    panels per row: the study area with a 5-pixel margin (as maps._crop), reaching further south where the
    scale bar needs room (metre grids)."""
    rows, cols = np.nonzero(grid.valid)
    left, _, _, top = grid.extent
    size_x, size_y = _pixel_sizes(grid)
    room = _scale_bar_room(grid, _panel_mm(width_mm, columns)) if grid.metre_units else 0.0
    return (left + (cols.min() - 5) * size_x, left + (cols.max() + 6) * size_x,
            top - (rows.max() + 6) * size_y - room, top - (rows.min() - 5) * size_y)


def _map_height(grid: Grid, rows: int, columns: int) -> float:
    left, right, bottom, top = panel_extent(grid, WIDE, columns)
    return rows * (_panel_mm(WIDE, columns) * (top - bottom) / (right - left) + MAP_TITLE_MM) + 19.5  # + colour bar


def _scale_bar_length(width: float) -> int:
    """Scale bar length (km) for a panel ``width`` metres wide."""
    return max([km for km in SCALE_BAR_KM if km * 1000 <= width / 3], default=SCALE_BAR_KM[0])


def _text_mm(text: str) -> tuple[float, float]:
    """Width and height above the baseline (mm) of ``text`` in the map font at the scale-bar size."""
    width, height, descent = TextToPath().get_text_width_height_descent(text, FontProperties(size=SCALE_BAR_PT),
                                                                         ismath=False)
    return width / PT_PER_MM, (height - descent) / PT_PER_MM


def _scale_bar_room(grid: Grid, panel_mm: float) -> float:
    """How far (map units) the panels of a figure reach below the 5-pixel margin, so that the scale bar in the
    bottom-left corner of a panel ``panel_mm`` wide keeps SCALE_BAR_CLEARANCE_MM from the study area; 0 where
    it fits already."""
    valid_rows, valid_cols = np.nonzero(grid.valid)
    size, size_y = _pixel_sizes(grid)
    first, shown = valid_cols.min() - 5, np.ptp(valid_cols) + 11                 # columns as the panels show them
    per_mm = shown * size / panel_mm
    length = _scale_bar_length(shown * size)
    # Free height (map units) above the margin's bottom edge per column: up to the lowest study-area pixel.
    lowest = np.where(grid.valid.any(axis=0), grid.shape[0] - np.argmax(grid.valid[::-1], axis=0), -np.inf)
    free = (valid_rows.max() + 6 - lowest) * size_y
    left, bottom = SCALE_BAR_INSET_MM
    right = left + length * 1000 / per_mm
    top = bottom + SCALE_BAR_MM
    km_width, km_height = _text_mm("km")
    boxes = [(left, right + SCALE_BAR_KM_GAP_MM + km_width, max(top, bottom + SCALE_BAR_MM / 2 + km_height / 2))]
    for x, text in ((left, "0"), (right, f"{length:g}")):
        width, height = _text_mm(text)
        boxes.append((x - width / 2, x + width / 2, top + SCALE_BAR_LABEL_GAP_MM + height))
    room = 0.0
    for x0, x1, y1 in boxes:
        columns = np.arange(int(np.floor(x0 * per_mm / size)), int(np.ceil(x1 * per_mm / size))) + first
        columns = columns[(columns >= 0) & (columns < grid.shape[1])]
        if len(columns):
            room = max(room, (y1 + SCALE_BAR_CLEARANCE_MM) * per_mm - free[columns].min())
    return room


def _scale_bar(fig, ax) -> list:
    """Scale bar in the bottom-left corner of panel ``ax``: four alternating black and white segments, "0" and the
    length centred above its ends, "km" right of it.

    Lengths in map units, positions in mm from the corner (blended transform: x from the data plus an offset, y
    from the panel's bottom edge), so it follows the final layout; kept out of the layout. Returns the segments.
    """
    left, right = sorted(ax.get_xlim())
    length = _scale_bar_length(right - left)
    x, bottom = SCALE_BAR_INSET_MM
    above_corner = fig.dpi_scale_trans + ScaledTranslation(0, 0, ax.transAxes)      # inches above the bottom edge
    place = blended_transform_factory(ax.transData + ScaledTranslation(x * MM, 0, fig.dpi_scale_trans), above_corner)
    part = length * 1000 / SCALE_BAR_PARTS
    segments = []
    for index in range(SCALE_BAR_PARTS):
        segment = Rectangle((left + index * part, bottom * MM), part, SCALE_BAR_MM * MM, transform=place,
                            linewidth=0.5, facecolor="black" if index % 2 == 0 else "white", edgecolor="black",
                            zorder=6)
        segment.set_in_layout(False)
        segments.append(ax.add_artist(segment))
    numbers = (bottom + SCALE_BAR_MM + SCALE_BAR_LABEL_GAP_MM) * MM
    for at, text in ((left, "0"), (left + length * 1000, f"{length:g}")):
        ax.text(at, numbers, text, transform=place, ha="center", va="baseline", fontsize=SCALE_BAR_PT,
                zorder=6).set_in_layout(False)
    ax.text(left + length * 1000, (bottom + SCALE_BAR_MM / 2) * MM, "km",
            transform=offset_copy(place, fig=fig, x=SCALE_BAR_KM_GAP_MM * MM, units="inches"), ha="left",
            va="center", fontsize=SCALE_BAR_PT, zorder=6).set_in_layout(False)
    return segments


def _credits(fig, ax, lines: list[str]) -> None:
    """Small grey lines (projection, data sources) in the bottom-right corner, right-aligned with panel ``ax``:
    right of the centred colour bar (kept short enough to leave them room), or of the Fig. 5 legend."""
    if lines:
        place = offset_copy(blended_transform_factory(ax.transAxes, fig.transFigure), fig=fig, y=3, units="points")
        fig.text(1, 0, "\n".join(lines), transform=place, ha="right", va="bottom", fontsize=CREDIT_PT,
                 color=CREDIT_GREY, linespacing=1.35).set_in_layout(False)


def _neighbours(ax, basemap) -> None:
    """Near-white countries with light grey borders around the study area (below everything else); clipped by
    the axes."""
    for path in basemap or ():
        ax.add_patch(PathPatch(path, facecolor=NEIGHBOUR_FILL, edgecolor=NEIGHBOUR_EDGE, linewidth=NEIGHBOUR_WIDTH,
                               zorder=0.5))


def _outline(ax, grid: Grid) -> None:
    """Study-area boundary from the grid mask (vector), along the pixel edges."""
    ax.contour(grid.valid.astype(float), levels=[0.5], colors=OUTLINE, linewidths=OUTLINE_WIDTH,
               extent=grid.extent, origin="upper", zorder=3)


def _frame(ax, extent: tuple[float, float, float, float]) -> None:
    """Equal-aspect panel without axes showing ``extent`` (left, right, bottom, top; see panel_extent)."""
    left, right, bottom, top = extent
    ax.set_aspect("equal")
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_axis_off()


def _north_arrow(fig, ax) -> list:
    """North arrow near the top-right corner of panel ``ax``: the arrowhead (an outlined whole with a filled left
    half on top, both drawn with a round-joined line) and a serif "N" centred under it. Sized in mm, placed at
    NORTH_ARROW_INSET (shares of the panel width; the panel's height follows from its equal-aspect limits);
    kept out of the layout. Returns the two parts and the letter."""
    width, height = (size * MM for size in NORTH_ARROW_MM)
    line = NORTH_ARROW_LINE_MM * MM
    (left, right), (bottom, top) = ax.get_xlim(), ax.get_ylim()
    from_right, from_top = NORTH_ARROW_INSET
    anchor = ScaledTranslation(1 - from_right, 1 - from_top * abs(right - left) / abs(top - bottom), ax.transAxes)
    corner = fig.dpi_scale_trans + anchor                       # inches from the arrow's top-right corner
    x, tip = -line / 2 - width / 2, -line / 2                   # the line's outer edge at the corner
    base = tip - height
    notch = base + NORTH_ARROW_NOTCH * height
    parts = [Polygon(points, closed=True, transform=corner, facecolor=fill, edgecolor=NORTH_ARROW_COLOUR,
                     linewidth=NORTH_ARROW_LINE_MM * PT_PER_MM, joinstyle="round", clip_on=False, zorder=6)
             for points, fill in (([(x, tip), (x - width / 2, base), (x, notch), (x + width / 2, base)], "white"),
                                  ([(x, tip), (x - width / 2, base), (x, notch)], NORTH_ARROW_COLOUR))]
    for part in parts:
        ax.add_patch(part).set_in_layout(False)
    letter = ax.text(x, base - line / 2, "N", transform=corner, ha="center", va="top", fontsize=NORTH_LETTER_PT,
                     family="serif", color=NORTH_ARROW_COLOUR, zorder=6, clip_on=False)
    letter.set_in_layout(False)
    return parts + [letter]


@text_sizes(MAP_RC)
def map_figure(panels: list[tuple[str, np.ndarray, Grid]], *, vmax: float, label: str, cell_size: int = 1,
               columns: int = 3, extend: str = "neither", scale: str = "linear", basemap=None,
               credits: list[str] | None = None):
    """Panels on one colour scale from 0 to ``vmax`` (linear or square root); light grey study area with a dark
    outline, neighbouring countries (``basemap``: matplotlib paths in the grid CRS) near-white with light grey
    borders, white elsewhere; NaN never drawn.

    Each panel is (title, raster on its grid, grid); its letter (a, b, … in reading order) ends at the panel's
    left edge and the title is centred above it, as in Fig. 2. ``cell_size`` > 1 draws each
    scored pixel as a block over adjacent unscored study-area pixels (display only).
    A panel without a raster (None: the feature is tied into another one for that
    dataset) stays empty apart from its title and a short note.
    A north arrow near the top-right corner of the rightmost drawn panel of the top row with drawn panels; a
    scale bar in the bottom-left corner of the first drawn panel of the bottom row (metre grids only; every
    panel reaches as far south as it needs). Right of the centred colour bar: the ``credits`` lines
    (projection, data sources) under the last column.
    Returns the figure and the value images (for checks).
    """
    if not np.isfinite(vmax) or vmax <= 0:
        raise ValueError("The colour scale needs a positive finite maximum.")
    if all(raster is None for _, raster, _ in panels):
        raise ValueError("A map figure needs at least one panel with a raster.")
    norm = map_norm(scale, vmax)
    rows = -(-len(panels) // columns)
    grid = panels[0][2]
    extent = panel_extent(grid, WIDE, columns)
    fig, axes = plt.subplots(rows, columns, figsize=(WIDE * MM, _map_height(grid, rows, columns) * MM),
                             layout="constrained", squeeze=False)
    cmap, images, drawn, titles = map_cmap(), [], [], []
    for index, (ax, (title, raster, grid)) in enumerate(zip(axes.flat, panels)):
        titles.append((ax, panel_title(ax, index, title)))
        if raster is None:
            ax.set_axis_off()
            ax.text(0.5, 0.5, "No separate value", transform=ax.transAxes, ha="center", va="center",
                    fontsize=MAP_TEXT_PT, color=NOTE_GREY)
            continue
        drawn.append(ax)
        _neighbours(ax, basemap)
        study_area = np.ma.masked_array(np.ones(grid.shape), mask=~grid.valid)
        ax.imshow(study_area, cmap=ListedColormap([MAP_STUDY_AREA]), extent=grid.extent, interpolation="nearest",
                  rasterized=True, zorder=1)
        shown = enlarge(raster, np.isfinite(raster), grid, cell_size)
        images.append(ax.imshow(np.ma.masked_invalid(shown), cmap=cmap, norm=norm,
                                extent=grid.extent, interpolation="nearest", rasterized=True, zorder=2))
        _outline(ax, grid)
        _frame(ax, extent)
    for ax in axes.flat[len(panels):]:
        ax.set_axis_off()
    # 40 % of the width, centred: leaves room for the credits on the right.
    bar = fig.colorbar(images[0], ax=axes.ravel().tolist(), location="bottom", shrink=COLOUR_BAR_SHRINK,
                       aspect=COLOUR_BAR_SHRINK * 80, pad=0.01, extend=extend)    # thickness 1/80 of the width
    if scale == "sqrt":
        ticks = sqrt_ticks(vmax)
        bar.set_ticks(ticks, labels=[f"{tick:g}" for tick in ticks])
    bar.set_label(label)
    bar.ax.tick_params(labelsize=MAP_RC["xtick.labelsize"])      # also for tick labels created when saving
    bar.outline.set_linewidth(0.5)
    row_of = {ax: index // columns for index, ax in enumerate(axes.flat)}
    bottom, top = max(row_of[ax] for ax in drawn), min(row_of[ax] for ax in drawn)
    _north_arrow(fig, [ax for ax in drawn if row_of[ax] == top][-1])
    if grid.metre_units:
        _scale_bar(fig, next(ax for ax in drawn if row_of[ax] == bottom))
    _credits(fig, axes[bottom, -1], credits or [])
    _fit_titles(fig, titles)
    return fig, images


# ---------------------------------------------------------------- Fig. 5: dominant theme group

def _class_legend(fig, ax, rows, headers: list[str] | None) -> None:
    """Colour patch, label and right-aligned share columns, laid out from the axes' top-left corner.

    ``rows`` are (label, colour, shares per column or None); ``headers`` title the share columns
    (None: one column without a header row). Columns are placed after the widest label.
    """
    ax.set_axis_off()
    renderer = fig.canvas.get_renderer()
    first = 1 if headers else 0

    def at(x: float, row: int):
        return ax.transAxes + ScaledTranslation(x, -(row + 0.5) * LEGEND_ROW_MM * MM, fig.dpi_scale_trans)

    def width(text) -> float:
        return text.get_window_extent(renderer).width / fig.dpi

    labels = []
    for row, (label, colour, _) in enumerate(rows, start=first):
        ax.plot([0], [1], marker="s", markersize=LEGEND_PATCH_PT, linestyle="none", color=colour,
                markeredgecolor=PATCH_EDGE, markeredgewidth=0.3, transform=at(1.6 * MM, row), clip_on=False)
        labels.append(ax.text(0, 1, label, transform=at(4 * MM, row), va="center", ha="left"))
    x = 4 * MM + max(width(text) for text in labels)
    for column in range(len(headers) if headers else 1):
        texts = {row: ax.text(0, 1, shares[column], va="center", ha="right")
                 for row, (_, _, shares) in enumerate(rows, start=first) if shares is not None}
        if headers:
            texts[0] = ax.text(0, 1, headers[column], va="center", ha="right")
        x += 5 * MM + max(width(text) for text in texts.values())
        for row, text in texts.items():
            text.set_transform(at(x, row))


@text_sizes(MAP_RC)
def dominance_figure(panels: list[tuple[str | None, np.ndarray, Grid]], classes: list[tuple[str, str]],
                     shares: dict[str, list[float]], *, cell_size: int = 1, width_mm: float = WIDE, basemap=None,
                     credits: list[str] | None = None, no_data: str = "Study area, no exported cell"):
    """Categorical maps of one class code per mapped cell (0 … len(classes) − 1; NaN: no mapped cell), in the
    frame of the feature maps, but with a near-white study area (``DOMINANCE_STUDY_AREA``, as light as the
    neighbouring countries) inside the dark outline; neighbouring countries (``basemap``: matplotlib paths in
    the grid CRS) near-white with light grey borders, white elsewhere.

    ``panels`` are (title or None, codes on the grid, grid), side by side; with two or more, each gets a
    letter at its left edge and its title centred, as in Fig. 2. ``classes`` are (label, colour)
    in code order. ``shares`` maps a column header to the % of mapped cells per class; with one column
    the legend has no header row. ``no_data`` labels the study-area colour in the legend.
    ``cell_size`` > 1 draws each cell as a block over adjacent cells without one (display only).
    A north arrow near the top-right corner of the last panel, a scale bar in the bottom-left corner of the first
    (metre grids only; the panels reach as far south as it needs).
    Below the maps: the legend on the left, the ``credits`` lines (projection, data sources) in the bottom-right
    corner. Narrower than ``WIDE``, there is no room beside the legend: the credits get a strip under it.
    Returns the figure and the class images (for checks).
    """
    columns, grid = len(panels), panels[0][2]
    extent = panel_extent(grid, width_mm, columns)
    left, right, bottom, top = extent
    map_mm = _panel_mm(width_mm, columns) * (top - bottom) / (right - left) + MAP_TITLE_MM
    header = len(shares) > 1
    legend_mm = (len(classes) + 1 + header) * LEGEND_ROW_MM + 2
    heights = [map_mm, legend_mm] + ([FURNITURE_STRIP_MM] if width_mm < WIDE else [])
    fig = plt.figure(figsize=(width_mm * MM, (sum(heights) + 4) * MM), layout="constrained")
    spec = fig.add_gridspec(len(heights), columns, height_ratios=heights)
    cmap = ListedColormap([colour for _, colour in classes]).with_extremes(bad=(0, 0, 0, 0))
    images, axes, titles = [], [], []
    for index, (title, codes, grid) in enumerate(panels):
        ax = fig.add_subplot(spec[0, index])
        _neighbours(ax, basemap)
        study_area = np.ma.masked_array(np.ones(grid.shape), mask=~grid.valid)
        ax.imshow(study_area, cmap=ListedColormap([DOMINANCE_STUDY_AREA]), extent=grid.extent,
                  interpolation="nearest", rasterized=True, zorder=1)
        shown = enlarge(codes, np.isfinite(codes), grid, cell_size)
        images.append(ax.imshow(np.ma.masked_invalid(shown), cmap=cmap, vmin=-0.5, vmax=len(classes) - 0.5,
                                extent=grid.extent, interpolation="nearest", rasterized=True, zorder=2))
        _outline(ax, grid)
        _frame(ax, extent)
        if columns > 1:
            titles.append((ax, panel_title(ax, index, title)))
        elif title:
            titles.append((ax, ax.set_title(title, loc="center")))
        axes.append(ax)
    _north_arrow(fig, axes[-1])
    if grid.metre_units:
        _scale_bar(fig, axes[0])
    rows = [(label, colour, [share_text(column[code]) for column in shares.values()])
            for code, (label, colour) in enumerate(classes)]
    rows.append((no_data, DOMINANCE_STUDY_AREA, None))
    legend = fig.add_subplot(spec[1, :])
    _class_legend(fig, legend, rows, list(shares) if header else None)
    if len(heights) > 2:            # narrow: an empty strip under the legend holds the credits
        fig.add_subplot(spec[2, :]).set_axis_off()
    _credits(fig, axes[-1], credits or [])
    if titles:
        _fit_titles(fig, titles)
    return fig, images

"""Spatial attribution maps on the export grid, as GeoTIFF and PNG.

Cell IDs index the export grid coordinates in ``cells.npz`` (``coords_row``,
``coords_col``, ``grid_shape``). A GeoTIFF template supplies the georeferencing
and the study area (its valid pixels). Only exported cells receive values;
every other pixel stays nodata. Nothing is interpolated or filled.
"""
import textwrap
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from PIL import Image, TiffImagePlugin

from .visualization import DPI

PIXEL_SCALE, TIEPOINT, TRANSFORMATION = 33550, 33922, 34264
GEO_KEYS, GEO_DOUBLES, GEO_ASCII = 34735, 34736, 34737
GDAL_METADATA, GDAL_NODATA = 42112, 42113
ASCII = 2
RASTER_TYPE, PROJECTED_CRS, LINEAR_UNITS = 1025, 3072, 3076
PIXEL_IS_POINT, METRE = 2, 9001

# Single-hue sequential ramp (light = near zero) and coverage classes.
MAGNITUDE_CMAP = LinearSegmentedColormap.from_list(
    "attribution_magnitude", ["#9ec5f4", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"])
STUDY_AREA = "#e4e3df"
COVERAGE_CLASSES = {0: ("Study area, not exported", STUDY_AREA),
                    1: ("Exported, unselected", "#6da7ec"),
                    2: ("Exported, selected", "#eb6834")}
COVERAGE_NODATA = 255


@dataclass(frozen=True)
class Grid:
    shape: tuple[int, int]
    valid: np.ndarray           # study area: valid template pixels
    rows: np.ndarray            # grid row of each cell ID
    cols: np.ndarray            # grid column of each cell ID
    geotags: dict               # tag -> (value, TIFF type), copied unchanged
    extent: tuple[float, float, float, float]   # left, right, bottom, top in CRS units
    crs: str
    metre_units: bool


def _geokeys(directory) -> dict[int, int]:
    """Short-valued keys of a GeoKeyDirectory; others (ASCII/double references) are skipped."""
    keys = {}
    for start in range(4, 4 + 4 * directory[3], 4):
        key, location, _, value = directory[start:start + 4]
        if location == 0:
            keys[key] = value
    return keys


def load_grid(template: Path, cells: Path) -> Grid:
    """Read the template georeferencing and verify that every cell maps onto its study area."""
    with Image.open(template) as image:
        tags = image.tag_v2
        missing = [tag for tag in (PIXEL_SCALE, TIEPOINT, GEO_KEYS) if tag not in tags]
        if missing or TRANSFORMATION in tags:
            raise ValueError(f"{template}: expected a north-up GeoTIFF with pixel scale and tiepoint tags.")
        geotags = {tag: (tags[tag], tags.tagtype[tag])
                   for tag in (PIXEL_SCALE, TIEPOINT, GEO_KEYS, GEO_DOUBLES, GEO_ASCII) if tag in tags}
        values = np.asarray(image, dtype=np.float64)
        nodata = str(tags.get(GDAL_NODATA, "")).strip("\x00 ")
    valid = np.isfinite(values)
    if nodata and nodata.lower() != "nan":
        valid &= values != float(nodata)
    keys = _geokeys(tags[GEO_KEYS])
    scale_x, scale_y = tags[PIXEL_SCALE][:2]
    i, j, _, x, y, _ = tags[TIEPOINT][:6]
    if keys.get(RASTER_TYPE) == PIXEL_IS_POINT:     # the tiepoint marks a pixel centre, half a pixel inside
        i, j = i + 0.5, j + 0.5
    left, top = x - i * scale_x, y + j * scale_y
    height, width = values.shape
    extent = (left, left + width * scale_x, top - height * scale_y, top)
    crs = f"EPSG:{keys[PROJECTED_CRS]}" if PROJECTED_CRS in keys else str(tags.get(GEO_ASCII, "unknown"))

    with np.load(cells, allow_pickle=False) as data:
        rows, cols = data["coords_row"].astype(np.int64), data["coords_col"].astype(np.int64)
        shape = tuple(int(n) for n in data["grid_shape"])
    if shape != values.shape:
        raise ValueError(f"{cells}: grid shape {shape} differs from template {values.shape}.")
    if rows.shape != cols.shape or rows.ndim != 1:
        raise ValueError(f"{cells}: coords_row and coords_col must be aligned vectors.")
    if ((rows < 0) | (rows >= shape[0]) | (cols < 0) | (cols >= shape[1])).any():
        raise ValueError(f"{cells}: cell coordinates fall outside the grid.")
    if np.unique(rows * shape[1] + cols).size != rows.size:
        raise ValueError(f"{cells}: several cell IDs share one grid position.")
    if not valid[rows, cols].all() or rows.size != valid.sum():
        raise ValueError(f"{cells}: cell coordinates do not match the template study area "
                         f"({rows.size} cells, {int(valid.sum())} valid template pixels).")
    return Grid(shape, valid, rows, cols, geotags, extent, crs,
                keys.get(LINEAR_UNITS) == METRE)


def cell_raster(grid: Grid, cell_idx, values, *, fill=np.nan, dtype=np.float32) -> np.ndarray:
    """Place one value per cell ID on the grid; all other pixels keep ``fill``."""
    cell_idx = np.asarray(cell_idx, dtype=np.int64)
    if ((cell_idx < 0) | (cell_idx >= grid.rows.size)).any():
        raise ValueError("Cell IDs fall outside the export grid.")
    if np.unique(cell_idx).size != cell_idx.size:
        raise ValueError("Each cell ID may receive only one value.")
    raster = np.full(grid.shape, fill, dtype=dtype)
    raster[grid.rows[cell_idx], grid.cols[cell_idx]] = values
    return raster


def write_geotiff(path: Path, raster: np.ndarray, grid: Grid, *, nodata: str,
                  description: str, metadata: dict[str, str]) -> None:
    """Single-band, LZW-compressed GeoTIFF with the template's georeferencing tags."""
    if raster.shape != grid.shape or raster.dtype not in (np.float32, np.uint8):
        raise ValueError("GeoTIFF rasters must be float32 or uint8 on the template grid.")
    directory = TiffImagePlugin.ImageFileDirectory_v2()
    for tag, (value, kind) in grid.geotags.items():
        directory[tag] = value
        directory.tagtype[tag] = kind
    items = [f'<Item name="{escape(key)}">{escape(value)}</Item>' for key, value in metadata.items()]
    items.append(f'<Item name="DESCRIPTION" sample="0" role="description">{escape(description)}</Item>')
    directory[GDAL_METADATA] = "<GDALMetadata>" + "".join(items) + "</GDALMetadata>"
    directory[GDAL_NODATA] = nodata
    directory.tagtype[GDAL_METADATA] = directory.tagtype[GDAL_NODATA] = ASCII
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(raster).save(path, compression="tiff_lzw", tiffinfo=directory)


def enlarge(raster: np.ndarray, scored: np.ndarray, grid: Grid, size: int) -> np.ndarray:
    """PNG display only: spread each scored cell over a size × size block.

    Only unscored study-area pixels are filled, each from its nearest scored cell;
    scored pixels keep their own value. GeoTIFFs always hold the exact cells.
    """
    if size == 1:
        return raster
    if size < 1 or size % 2 == 0:
        raise ValueError("The PNG cell size must be a positive odd number of grid pixels.")
    half, height, width = size // 2, *raster.shape
    offsets = sorted(((dr, dc) for dr in range(-half, half + 1) for dc in range(-half, half + 1)
                      if (dr, dc) != (0, 0)), key=lambda offset: (offset[0] ** 2 + offset[1] ** 2, offset))
    result, taken = raster.copy(), scored.copy()
    for dr, dc in offsets:
        target = (slice(max(dr, 0), height + min(dr, 0)), slice(max(dc, 0), width + min(dc, 0)))
        source = (slice(max(-dr, 0), height + min(-dr, 0)), slice(max(-dc, 0), width + min(-dc, 0)))
        shifted_scored = np.zeros_like(scored)
        shifted_scored[target] = scored[source]
        shifted = np.empty_like(raster)
        shifted[target] = raster[source]
        fill = shifted_scored & ~taken & grid.valid
        result[fill] = shifted[fill]
        taken |= fill
    return result


def _note(fig, text: str, width: int, size: int) -> None:
    fig.supxlabel(textwrap.fill(text, width), fontsize=size)


def _crop(ax, grid: Grid, margin: int = 5) -> None:
    rows, cols = np.nonzero(grid.valid)
    left, right, bottom, top = grid.extent
    size_x = (right - left) / grid.shape[1]
    size_y = (top - bottom) / grid.shape[0]
    ax.set_xlim(left + (cols.min() - margin) * size_x, left + (cols.max() + 1 + margin) * size_x)
    ax.set_ylim(top - (rows.max() + 1 + margin) * size_y, top - (rows.min() - margin) * size_y)


def _base_map(ax, grid: Grid, scale_bar: bool) -> None:
    ax.imshow(np.where(grid.valid, 1.0, np.nan), cmap=ListedColormap([STUDY_AREA]),
              extent=grid.extent, interpolation="nearest")
    ax.set_aspect("equal")
    _crop(ax, grid)
    ax.set_axis_off()
    if scale_bar and grid.metre_units:
        # Largest round length up to a quarter of the shown width (100 km for the 641 km grid).
        width = abs(np.diff(ax.get_xlim())[0])
        length = max([km for km in (1, 2, 5, 10, 20, 50, 100, 200, 500) if km * 1000 <= width / 4], default=1)
        ax.add_artist(AnchoredSizeBar(ax.transData, length * 1000, f"{length} km", "lower left", frameon=False,
                                      size_vertical=length * 20, fontproperties={"size": 8}))


def draw_magnitude(ax, raster: np.ndarray, grid: Grid, vmax: float, *, cell_size: int = 1,
                   scale_bar: bool = False):
    """Exported cells on the grey study area; one colour scale per feature, from zero."""
    _base_map(ax, grid, scale_bar)
    shown = enlarge(raster, np.isfinite(raster), grid, cell_size)
    return ax.imshow(np.ma.masked_invalid(shown), cmap=MAGNITUDE_CMAP, vmin=0, vmax=vmax or 1,
                     extent=grid.extent, interpolation="nearest")


def _save(fig, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def save_magnitude_map(path: Path, raster: np.ndarray, grid: Grid, vmax: float, *, title: str,
                       note: str, cell_size: int = 1, dpi: int = DPI) -> None:
    fig, ax = plt.subplots(figsize=(6, 7), layout="constrained")
    image = draw_magnitude(ax, raster, grid, vmax, cell_size=cell_size, scale_bar=True)
    fig.colorbar(image, ax=ax, shrink=0.7, label="Absolute attribution (model score units)")
    ax.set_title(title, fontsize=11)
    _note(fig, note, 95, 7)
    _save(fig, path, dpi)


def save_overview(path: Path, rasters: dict[str, np.ndarray], grid: Grid, vmax: dict[str, float], *,
                  labels: dict[str, str], title: str, note: str, cell_size: int = 1, dpi: int = DPI,
                  columns: int = 4) -> None:
    """All displayed features at one timestep; panels keep at least one output pixel per grid cell."""
    rows = -(-len(rasters) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.9 * columns, 4.6 * rows), layout="constrained",
                             squeeze=False)
    for ax, (feature, raster) in zip(axes.flat, rasters.items()):
        image = draw_magnitude(ax, raster, grid, vmax[feature], cell_size=cell_size)
        ax.set_title(labels.get(feature, feature), fontsize=10)
        fig.colorbar(image, ax=ax, shrink=0.65, pad=0.02).ax.tick_params(labelsize=7)
    for ax in axes.flat[len(rasters):]:
        ax.set_axis_off()
    fig.suptitle(title)
    _note(fig, note, 180, 9)
    _save(fig, path, dpi)


def save_coverage_map(path: Path, raster: np.ndarray, grid: Grid, *, title: str, note: str,
                      cell_size: int = 1, dpi: int = DPI) -> None:
    fig, ax = plt.subplots(figsize=(6, 7), layout="constrained")
    _base_map(ax, grid, scale_bar=True)
    scored = (raster != COVERAGE_NODATA) & (raster > 0)
    shown = enlarge(raster, scored, grid, cell_size)
    classes = np.where(shown == COVERAGE_NODATA, np.nan, shown.astype(np.float64))
    colours = ListedColormap([colour for _, colour in COVERAGE_CLASSES.values()])
    ax.imshow(np.ma.masked_invalid(classes), cmap=colours, vmin=-0.5, vmax=len(COVERAGE_CLASSES) - 0.5,
              extent=grid.extent, interpolation="nearest")
    counts = {code: int((raster == code).sum()) for code in COVERAGE_CLASSES}
    ax.legend(handles=[Patch(color=colour, label=f"{name} ({counts[code]:,})")
                       for code, (name, colour) in COVERAGE_CLASSES.items()],
              loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=1, fontsize=8, frameon=False)
    ax.set_title(title, fontsize=11)
    _note(fig, note, 95, 7)
    _save(fig, path, dpi)

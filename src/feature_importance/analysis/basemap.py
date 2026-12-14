"""Neighbouring-country polygons for the publication maps (context only; no data are drawn from them).

``scripts/prepare_basemap.py`` reprojects Natural Earth country polygons once into the map grid's CRS and
clips them to a rectangle around the grid with the functions here; the renderer only loads the result
(``load_basemap``), so drawing needs neither pyproj nor network access.

File format (JSON): {"crs": "EPSG:3035", "source": {...}, "countries": [{"name", "code",
"polygons": [[exterior ring, hole, ...], ...]}]}; rings are lists of [x, y] in CRS units, exteriors
counter-clockwise and holes clockwise, not repeating the first vertex.
"""
import json
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath


def signed_area(ring) -> float:
    """Shoelace area; positive for counter-clockwise rings (x right, y up)."""
    points = np.asarray(ring, dtype=float)
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def clip_ring(ring, bounds) -> list[list[float]]:
    """Sutherland–Hodgman clip of a closed ring to the rectangle (xmin, ymin, xmax, ymax).

    A concave ring that leaves and re-enters the rectangle keeps zero-width edges along its border; they
    fill nothing and lie outside the drawn map area when the rectangle is larger than the map.
    """
    xmin, ymin, xmax, ymax = bounds
    edges = ((0, xmin, True), (0, xmax, False), (1, ymin, True), (1, ymax, False))
    points = [tuple(map(float, point[:2])) for point in ring]
    if len(points) > 1 and points[0] == points[-1]:
        points = points[:-1]
    for axis, limit, lower in edges:
        if not points:
            break
        inside = (lambda p: p[axis] >= limit) if lower else (lambda p: p[axis] <= limit)
        clipped = []
        for index, current in enumerate(points):
            previous = points[index - 1]
            if inside(current) != inside(previous):
                t = (limit - previous[axis]) / (current[axis] - previous[axis])
                crossing = [previous[0] + t * (current[0] - previous[0]), previous[1] + t * (current[1] - previous[1])]
                crossing[axis] = limit
                clipped.append(tuple(crossing))
            if inside(current):
                clipped.append(current)
        points = clipped
    return [list(point) for point in points]


def prepare_polygons(polygons, bounds, *, decimals: int = 0) -> list[list[list[list[float]]]]:
    """Clip each polygon's rings to ``bounds``, drop empty rings (and polygons without an exterior), round
    to ``decimals`` and orient exteriors counter-clockwise, holes clockwise."""
    prepared = []
    for rings in polygons:
        kept = []
        for position, ring in enumerate(rings):
            clipped = [[round(x, decimals), round(y, decimals)] for x, y in clip_ring(ring, bounds)]
            if len(clipped) < 3 or abs(signed_area(clipped)) == 0:
                if position == 0:
                    break                           # exterior outside the rectangle: holes are too
                continue
            if (signed_area(clipped) > 0) != (position == 0):
                clipped.reverse()
            kept.append(clipped)
        if kept:
            prepared.append(kept)
    return prepared


def basemap_paths(document: dict) -> list[MplPath]:
    """One compound path per country (all its polygons and holes)."""
    paths = []
    for country in document["countries"]:
        vertices, codes = [], []
        for rings in country["polygons"]:
            for ring in rings:
                vertices += ring + [ring[0]]
                codes += [MplPath.MOVETO] + [MplPath.LINETO] * (len(ring) - 1) + [MplPath.CLOSEPOLY]
        if vertices:
            paths.append(MplPath(np.asarray(vertices, dtype=float), codes))
    return paths


def load_basemap(path: Path, crs: str) -> list[MplPath]:
    """Country paths from a prepared basemap file; its CRS must be the map grid's."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("crs") != crs:
        raise ValueError(f"{path}: basemap CRS {document.get('crs')!r} differs from the map grid's {crs!r}.")
    paths = basemap_paths(document)
    if not paths:
        raise ValueError(f"{path}: the basemap has no country polygons.")
    return paths


def basemap_record(path: Path) -> dict:
    """Source metadata of a prepared basemap file (for the figure manifest)."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    return {key: document[key] for key in ("source", "crs", "clip_bounds", "excluded", "prepared_with")
            if key in document} | {"countries": sorted(country["code"] for country in document["countries"])}

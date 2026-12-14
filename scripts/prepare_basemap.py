"""Prepare the neighbouring-country polygons of the publication maps from Natural Earth (one-off).

    python scripts/prepare_basemap.py --source <ne_10m_admin_0_countries.geojson> --config config/figures.yaml

Source: Natural Earth 1:10m Cultural Vectors, Admin 0 – Countries, v5.1.2 (public domain), as GeoJSON from
https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_admin_0_countries.geojson
The download is checked against SHA256 below. Countries are reprojected from WGS 84 to the map grid's CRS
(pyproj; needed here only, not by the renderer), clipped to the grid extent plus MARGIN_M and written with
their source to publication.basemap. The country of the study area (EXCLUDE) is left out: the maps draw its
outline from the study-area mask instead.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyproj
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from feature_importance.analysis.basemap import prepare_polygons  # noqa: E402
from feature_importance.analysis.maps import load_grid  # noqa: E402

URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/"
       "ne_10m_admin_0_countries.geojson")
SHA256 = "239eec57ac17f100a11e2536cffc56752c318b50ae765b0918ff7aab4ce8f255"     # download of 2026-11-18
MARGIN_M = 50_000
EXCLUDE = ["DEU"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "figures.yaml")
    args = parser.parse_args()

    digest = hashlib.sha256(args.source.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"{args.source}: SHA-256 {digest} is not the expected Natural Earth v5.1.2 file {SHA256}.")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    first = next(iter(config["publication"]["datasets"]))
    grid = load_grid(ROOT / config["maps"]["template"], ROOT / config["datasets"][first]["cells"])
    left, right, bottom, top = grid.extent
    bounds = (left - MARGIN_M, bottom - MARGIN_M, right + MARGIN_M, top + MARGIN_M)
    to_grid = pyproj.Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)

    countries = []
    for feature in json.loads(args.source.read_text(encoding="utf-8"))["features"]:
        code, geometry = feature["properties"]["ADM0_A3"], feature["geometry"]
        if code in EXCLUDE:
            continue
        parts = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
        projected = []
        for rings in parts:
            exterior = np.asarray(rings[0], dtype=float)
            (lon_min, lat_min), (lon_max, lat_max) = exterior.min(axis=0), exterior.max(axis=0)
            if lat_max < 30 or lat_min > 70 or lon_max < -20 or lon_min > 40:       # far from Europe: skip
                continue
            projected.append([np.column_stack(to_grid.transform(*np.asarray(ring, dtype=float).T)).tolist()
                              for ring in rings])
        polygons = prepare_polygons(projected, bounds)
        if polygons:
            countries.append({"name": feature["properties"]["ADMIN"], "code": code, "polygons": polygons})

    output = ROOT / config["publication"]["basemap"]
    output.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "crs": grid.crs,
        "source": {"name": "Natural Earth 1:10m Cultural Vectors, Admin 0 – Countries", "version": "5.1.2",
                   "url": URL, "sha256": SHA256, "licence": "Public domain (Natural Earth terms of use)",
                   "credit": "Made with Natural Earth"},
        "clip_bounds": list(bounds), "excluded": EXCLUDE,
        "prepared_with": {"script": "scripts/prepare_basemap.py", "pyproj": pyproj.__version__,
                          "proj": pyproj.proj_version_str, "rounding": "1 m"},
        "countries": sorted(countries, key=lambda country: country["code"]),
    }
    output.write_text(json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8")
    vertices = sum(len(ring) for country in countries for rings in country["polygons"] for ring in rings)
    print(f"{output}: {len(countries)} countries ({', '.join(c['code'] for c in document['countries'])}), "
          f"{vertices:,} vertices, {output.stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()

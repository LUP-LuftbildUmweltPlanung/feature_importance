# CAPTAIN feature importance with IG2

This code computes feature attributions for trained CAPTAIN conservation
prioritization models (Silvestro et al., 2022). For every exported grid cell and
timestep, it attributes the model's scalar cell score to the 15 model input
features with IG2, Iterative Gradient path Integrated Gradients
(Zhuo & Ge, 2024). Selected cells are explained against references drawn from
unselected cells, and unselected cells against selected cells. Cell
attributions are aggregated with population weights into global, per-timestep,
per-group and per-stratum summaries, and a plotting module turns these
summaries into figures.

The code was used to compute the attributions for four CAPTAIN models: c45
(current climate, RCP 4.5) and f26, f45 and f85 (far future, RCP 2.6, 4.5 and
8.5). [config/example.yaml](config/example.yaml) is the c45 run configuration.
The other three models use the same settings with their own data, model and
output paths, and without `tied_features` (see [Tied features](#tied-features)).
[config/figures.yaml](config/figures.yaml) renders the figures for all four.

The pipeline is configurable and separates model loading, data handling,
attribution calculation and analysis. It currently supports CAPTAIN neural
networks with a single scalar output and uses IG2 as its attribution method.
It processes model inputs together with metadata, calculates feature
contributions, stores detailed attribution results, and generates summary
tables and visualizations.

## Dependencies

The following software is required:

* Windows or Linux (see [Supported systems](#supported-systems))
* Conda package manager
* Python 3.11 or newer
* For the CUDA route: an NVIDIA GPU with a CUDA build of PyTorch.
  Without CUDA, the CPU route runs the same method much more slowly.

The project environment includes:

* PyTorch
* NumPy
* Pandas
* PyYAML
* Pydantic
* Matplotlib
* PyArrow (Parquet input/output via pandas)

Two Conda environment files are provided. Both work on Windows and Linux and pin
the same versions:

| File | Environment | PyTorch build | Use |
|---|---|---|---|
| `environment/environment_cuda.yaml` | `feature_importance_cuda` | 2.5.1, CUDA 12.1 (`pytorch-cuda=12.1`) | CUDA route, `runtime.device: cuda`; NVIDIA GPU, driver for CUDA 12.1 or newer |
| `environment/environment.yaml` | `feature_importance` | 2.5.1, CPU only (`cpuonly`) | CPU route, `runtime.device: cpu`; development, figures |

Pinned in both: Python 3.11.16, NumPy 2.4.6, pandas 3.0.5, PyArrow 25.0.0,
Pydantic 2.13.5, PyYAML 6.0.3 and Matplotlib 3.11.2. Both files also pin
cmcrameri 1.10 (Crameri's Scientific colour maps 8.0, MIT licence) for the
publication figure maps; it is used only for rendering figures. The map basemap
(Natural Earth, public domain) is prepared once with pyproj
(`scripts/prepare_basemap.py`) and included in `resources/`; rendering does not
need pyproj. Build dependencies such as MKL and OpenMP are left to the solver.
The `pytorch`-channel builds need a different OpenMP runtime on Linux than on
Windows, so no single MKL pin solves on both.

## Supported systems

The code runs on Windows and Linux. It has been used on:

* Windows 11 with an NVIDIA GeForce RTX 3070 (8 GiB), CUDA route
  (`environment_cuda.yaml`);
* Ubuntu Linux without a usable GPU, CPU route (`environment.yaml`).

Platform notes:

* **Paths in YAML configurations** use forward slashes (`data/CURRENT_rcp45/...`),
  which work on both systems. Backslashes are converted when a configuration is
  loaded, so Windows-written files (including the `config.yaml` copies saved in
  run directories) also load on Linux. Relative paths resolve against the
  working directory, so run commands from the repository root. Linux file names
  are case-sensitive.
* **Shell syntax:** blocks marked `powershell` also work in bash, except for
  environment variables. Replace `$env:NAME = "1"` with `export NAME=1`, or
  prefix a single command (`NAME=1 python ...`).
* **Launcher:** on both systems, prefer `python -m feature_importance.cli` with
  the intended environment active. The `feature-importance` launcher can start a
  different environment's Python.
* **File order:** directory listings are sorted before use. NTFS and ext4 return
  files in different orders.

## Installing

Clone the repository:

```bash
git clone <repository-url>
cd <repository-folder>
```

Create and activate the Conda environment for your route (same commands in
PowerShell and bash):

```bash
# CUDA route: NVIDIA GPU with a driver for CUDA 12.1 or newer
conda env create -f environment/environment_cuda.yaml
conda activate feature_importance_cuda

# CPU route: no CUDA device
conda env create -f environment/environment.yaml
conda activate feature_importance
```

Both files list only the `pytorch` channel (plus `nvidia` for CUDA) and
`conda-forge`. Conda also adds the channels from your own configuration, which
is `defaults` in a standard Miniconda install. On Linux the solver then takes MKL
and Intel OpenMP from Anaconda's `defaults` channel. Without `defaults`
configured, it uses conda-forge's MKL 2022.1 with LLVM OpenMP instead. All four
combinations (both files on Windows and Linux) also solve from the files'
channels alone. Check that your use of Anaconda's `defaults` channel is covered
by Anaconda's terms of service. Conda may ask you to accept them on first use.
The files deliberately do not list `nodefaults`: conda 26.7 queries it as an
ordinary anaconda.org channel name instead of excluding `defaults`.

Install the project in editable mode:

```bash
pip install -e .
```

The project uses a Python `src` layout. Installing in editable mode ensures that
the feature importance package is available during development.

On Windows, use PowerShell with the Conda environment active. The interpreter
is under `%USERPROFILE%\miniconda3\envs\<environment>\python.exe`. The system
`python` may refer to a different installation. Reports and metadata use UTF-8
explicitly, so Python's UTF-8 mode is not required.

After `pip install -e .`, check the active interpreter and whether PyTorch sees
a CUDA device:

```bash
python -c "import sys, torch; print(sys.executable, torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

In the CPU environment, `torch.version.cuda` is `None`. In the CUDA environment
it is `12.1`, and `torch.cuda.is_available()` must be `True` for the CUDA route.

## Executing program

The analysis is controlled through a YAML configuration file. Unknown keys in
any configuration section raise a validation error before execution, with the
location of the unrecognized key.

### 1. Prepare the configuration

Copy the [example configuration](config/example.yaml) and modify it:

```bash
cp config/example.yaml config/my_analysis.yaml
```

Configure:

* input data files,
* model weights,
* model architecture,
* attribution settings,
* output location,
* analysis options.

### 2. Run the feature importance pipeline

Using the Python module:

```bash
python -m feature_importance.cli --config config/my_analysis.yaml
```

or using the installed command:

```bash
feature-importance --config config/my_analysis.yaml
```

Each exported cell is explained relative to references from the other group
(`opposite_group`, the only reference mode). Set `analysis.group_column` to
`selected` (as in the example configuration) or `is_top`. By default both boolean
groups are explained; `attribution.references.explained_groups: [true]` explains
only the positive group.

The sampler uses three disjoint strata:

* `selected`: cells where `selected` is true;
* `top_unselected`: cells where `is_top` is true and `selected` is false;
* `non_top`: cells where `is_top` is false.

It samples `stratum_reference_counts` references from each stratum
independently without replacement (capped at the available cells; seeded per
`seed`, timestep and stratum), then weights them by the stratum's share of the
applicable reference population. `timestep_reference_counts` overrides the counts
for named timesteps; its keys must match input filename stems. The configured
`population.total` describes the complete population. Top and selected counts are
calculated automatically from the full timestep export. All top cells must be
present in the input sample; completeness cannot be verified from the sampled data
alone.

Every exported cell of an explained group is analyzed. Each input/reference pair
receives its own IG2 path. Signed pair attributions are population-weighted and
averaged first; absolute importance is calculated only from that signed result.

Summaries use `population_weight = stratum population / analyzed stratum count`.
This corrects the original top-cell oversampling (non-top cells are a sample).
Global summaries pool timestep populations (larger represented populations carry
more weight); `samples` reports actual analyzed cells and `represented_population`
reports the total represented cell-timestep count. Standard deviations are
weighted population variability (`ddof=0`), not confidence intervals.

Opposite-group explanations use different reference distributions in each
direction. Their group differences compare directional explanation magnitudes,
not attributions against one common reference distribution.

### CPU route (machines without CUDA)

The example configuration sets `runtime.device: cuda`. If PyTorch finds no
CUDA device, the run stops before it creates a run directory. To run on CPU,
copy a configuration and set:

```yaml
runtime:
  device: cpu
  torch_threads: 1
```

The CPU route uses the same bounded search, float64 analytical integration,
feature bounds, score check and completeness tolerances. `search.execution:
cuda_relu` names the search algorithm. On CPU each 16-update block is evaluated
eagerly, without CUDA graph capture. Limits:

* **Not bitwise identical to CUDA.** Float32 rounding differs between devices.
  For a check, c45 timestep 64 was rerun on a Linux CPU machine for both
  selected cells against all 9,164 references (18,328 pairs). This is the one
  timestep where the references are not subsampled, so inputs, references and
  weights matched the CUDA run exactly. Results against the CUDA scores:
  * Signed importances differ by at most 1.7e-5 score units (median 7.9e-7;
    largest importance 0.89).
  * The largest relative difference is 7.8e-4, counting features above 0.1% of
    the largest value.
  * Feature rankings are identical.
  * Predictions differ by at most one float32 ULP (1.2e-7).

  This single-timestep check does not establish agreement for every timestep
  or dataset.
* **Slow.** The check above ran at about 57 pairs/s (5 min 42 s, peak memory
  1.0 GiB). The RTX 3070 reaches about 1,560 pairs/s, so the CPU is roughly
  25–35 times slower. A full rerun of the original analysis (54.5 million pairs)
  would take on the order of 10 or more days. More Torch threads were not faster for
  these small matrices.
* **Do not mix devices.** Use the CPU route for development, small subsets and
  checks. Do not pool CPU and CUDA runs in one analysis.

### 3. Generated outputs

A completed run creates a new output directory under `analysis.output_path`:

```
<analysis.output_path>/run_<YYYYmmdd_HHMMSS_ffffff>_<id>/
├── config.yaml                      copy of the run configuration
└── opposite_group/<group_column>/
    ├── attributions/<timestep>.parquet
    ├── references/<timestep>.parquet
    └── summaries/
        ├── global.parquet           by feature
        ├── timestep.parquet         by timestep, feature
        ├── group_comparison.parquet by group, feature
        ├── timestep_group.parquet   by timestep, group, feature
        └── stratum.parquet          by timestep, stratum, feature
```

* `attributions/` holds one row per explained cell and feature. Cell-based
  sample IDs remain unique across both explanation directions. A tied feature
  group has one row per cell, under its first feature
  ([tied features](#tied-features)).
* `references/` records every sampled reference cell, its stratum and weight,
  the seed and the explanation direction.
* `summaries/` holds the population-weighted global, timestep, group,
  timestep-by-group and stratum summaries, merged from per-timestep moments.

**Attributions:** one row per explained cell and feature.

| Column | Content |
| --- | --- |
| `timestep`, `cell_idx` | file stem and grid-cell index |
| `sample_id` | `<timestep>_<cell_idx>` |
| `feature`, `value` | feature name and model input value |
| `importance` | signed attribution (float64, score units) |
| `abs_importance` | `abs(importance)` |
| `prediction` | recomputed model score |
| `score`, `rank`, `is_top`, `selected` | exported score, rank and flags |
| `stratum`, `population_weight` | stratum and expansion weight `N_s / n_s` |
| `explained_group` | e.g. `selected=True` |
| `method`, `reference_mode`, `group_column` | `ig2`, `opposite_group`, group column |

**References:** one row per reference cell and explained group.

| Column | Content |
| --- | --- |
| `timestep`, `cell_idx`, `selected`, `is_top`, `stratum` | reference cell |
| `population_size` | stratum population `N_s` |
| `available_samples`, `sampled_references` | exported and sampled cells of the stratum |
| `seed` | sampling seed |
| `reference_weight` | normalized weight `w_r` |
| `stratum_weight` | total weight of the stratum |
| `explained_group`, `reference_mode`, `group_column` | direction of use |

**Summaries:** one row per key combination, sorted by `mean_abs_importance`.

| Column | Content |
| --- | --- |
| key columns | e.g. `timestep`, `selected`, `stratum`, `feature` |
| `mean_signed_importance`, `std_importance` | weighted mean and SD of `importance` |
| `mean_abs_importance`, `std_abs_importance` | weighted mean and SD of `abs_importance` |
| `prediction_mean`, `prediction_std` | weighted mean and SD of `prediction` |
| `samples` | number of cell-timestep rows |
| `represented_population` | sum of population weights |
| `explained_group` | group, or `pooled configured groups` |
| `method`, `reference_mode`, `group_column` | run identifiers |

Runs write no plots; render figures from the saved run (step 4). Sampled reference
backgrounds vary by timestep, so temporal comparisons include these background
changes.

### 4. Render publication figures and maps

```bash
python -m feature_importance.render --config config/figures.yaml            # all datasets and the publication set
python -m feature_importance.render --config config/figures.yaml --dataset c45
python -m feature_importance.render --config config/figures.yaml --publication
```

With `--dataset` or `--publication`, only the named outputs are rendered. The
publication set, including the four single-model sets, takes about 6
minutes on a CPU machine (most of it the map figures).

The renderer reads only the saved summaries and cell attributions of a run, the
export grid coordinates (`cells.npz`) and a GeoTIFF template. It loads no model
and computes no attributions, so it also runs without CUDA (about 45 s per
dataset). [config/figures.yaml](config/figures.yaml) holds all display settings,
separately from the run configurations. Its `run`, `inventory`, `cells` and
`template` paths point to the original runs and data; adapt them to your own.

* `labels`: display names for features. Figures, map titles and GeoTIFF band
  descriptions use them; appendix tables list name and label.
* `drop_zero_features`: leaves out features whose every saved attribution is
  exactly zero (`cost`, `disturbance` and `protection_matrix` in all four
  datasets, which are constant inputs). The appendix tables keep all saved features.
* `dpi`: PNG resolution (300).
* `maps.timesteps`: timestep files to map (default `step_000_u00`,
  `step_032_u00`, `step_064_u00`), or `all` for every saved timestep.
* `maps.template`: georeferencing and study area of the maps
  (`data/CURRENT_rcp45/global/inference/protection_matrix_binary.tif`: EPSG:3035,
  1 km, 641 × 867 pixels). The four datasets' copies share georeferencing and
  study area; only their 0/1 values differ, which the renderer does not use.
  The renderer checks that every cell in `cells.npz` lies on a valid template
  pixel and that the counts agree.
* `maps.png_cell_size`: PNG display only. `3` draws each exported 1 km cell as a
  3 × 3 km block over adjacent unscored pixels so that the sparse sample is
  visible; `1` draws the exact footprint. GeoTIFFs always hold the exact cells.
* `publication`: the manuscript figures, c45 vs f45, Selected cells only:
  * `datasets`: two configured datasets with `colour`, `marker` and display
    `label` (c45 `#BB4400` square, "CAPTAIN baseline"; f45 `#006666`
    triangle, "CAPTAIN far future"); Fig. 3 shows the first alone. The label
    replaces the dataset key in legends, panel titles and captions; file and
    folder names keep the key, and so do the caption placeholders
    (`[DEFINE CAPTAIN far future (f45)]`). The two labels must differ;
  * `single_models`: further configured datasets with a `colour` and an
    optional `label` (f26 and f85: `#006666`, "CAPTAIN far future"; labels may
    repeat here). Every model in `datasets` and `single_models`
    gets its own single-model set in `models/<model>/`; only the two
    `datasets` are combined;
  * `groups`: theme groups in display order, which must list exactly the
    displayed features; group names become bold header rows, and the rows
    under a header carry the full feature labels, as the Fig. 2 panel titles
    ("CR – Critically Endangered", …); `short_labels` (CR, EN, …) only
    shorten the group listing in the Fig. 5 captions;
  * `group_colours`: one distinct colour per group for Fig. 5 (dominant theme
    group per cell): purple `#773B84`, light green `#7BC87E`, orange `#CF7B26`,
    sky blue `#43C0F3`, checked as a set and against the near-white Fig. 5 study
    area for colour-vision deficiency;
  * `clip_y` (8) and `min_band_cells` (10): Fig. 2 y-axis limit and the fewest
    cells per step that get an IQR band;
  * `map_timesteps` (0/32/64) and `block_size` (10 pixels = 10 km): Fig. 4 and
    the 10 km supplement maps;
  * `basemap`: neighbouring countries drawn near-white (`#FAFAFA`) with light
    grey borders (`#D9D9D9`) around every map (Fig. 4, 5, S2, S3),
    `resources/basemap/ne_10m_admin0_countries_epsg3035.json`.
    It holds Natural Earth 1:10m Admin 0 – Countries v5.1.2 (public domain),
    reprojected to EPSG:3035 and clipped to the grid extent plus 50 km by
    `scripts/prepare_basemap.py` (needs pyproj, which is not pinned in the
    environment files; the renderer does not need it). Germany is left out: its
    outline is traced from the study-area mask. The Fig. 4 maps reach 27.5 km
    below the grid (scale bar room), within the 50 km. Omit `basemap` to draw the
    study area alone;
  * `map_credits`: source lines under every map, after the projection line
    (`Basemap: Natural Earth (2026)`, `Border of Germany: © GeoBasis-DE / BKG
    (2024)`); empty: the basemap's own credit;
  * `output`: `results/figures/publication`.
* `datasets.<name>`: `run`, an optional `inventory` (JSON with the SHA-256 of
  every source file), `cells` and `output`. With an inventory, every source file
  must match its recorded SHA-256 before anything is drawn.

A run with [tied features](#tied-features) (c45) has no rows for the features
tied into another one (`sp_future`). Their `labels` and `groups` entries stay,
for the other models. In every figure with c45, its `sp_future` row, Fig. 2
panel or map panel stays empty ("No separate value"), while the other model
keeps its value; c45 alone gets no `sp_future` maps. Captions of these figures
say that c45's `sp_present` is the summed attribution of both identical inputs.
Any other feature missing from a run is still an error.

Each output directory is replaced on every render, but only if it holds a
previous render. The renderer refuses to write into a run directory or an
archive with an inventory.

```
results/figures/<dataset>/
├── figure_manifest.json       sources and hashes, settings, figure/map records
├── figure_captions.md         captions, definitions, omitted features, disclaimers
├── figure_config.yaml         display settings used for this render
├── plots/*.png                per group: magnitude, signed, time series; group comparison
├── appendix/*.csv             all saved features: pooled and per timestep, by group
└── maps/<timestep>/
    ├── <dataset>_<timestep>_<feature>_abs.tif / .png
    ├── <dataset>_<timestep>_coverage.tif / .png
    └── <dataset>_<timestep>_overview.png

results/figures/publication/
├── figure_manifest.json, figure_captions.md, figure_config.yaml
├── main/                      fig1 (dumbbell), fig2 (time series), fig3 (c45 bars), fig4_<feature> (maps),
│                              fig5 / fig5_selected (dominant theme group per exported / Selected cell)
├── supplement/                figS1_share, figS2_<feature>_10km, figS3_count_10km, figS4_signed
└── models/<model>/            each figure for one model alone (c45, f45, f26, f85): fig2_<model>,
    │                          fig3_<model>, fig4_<model>_<feature>, fig5a_<model> / fig5b_<model>,
    │                          figS1_share_<model>, figS2_<model>_<feature>_10km, figS3_count_<model>_10km,
    │                          figS4_signed_<model>
    └── geotiff/               fig4_<model>_<feature>_step<N>.tif: original 1 km cells of each map panel;
                               fig5a_<model>.tif / fig5b_<model>.tif: dominant theme group per
                               exported / Selected cell (uint8 classes)
```

All maps (Fig. 4, 5, S2, S3) share one frame, described below. The feature
maps (Fig. 4, S2, S3) use Crameri's davos, reversed: white at 0,
through pale yellow, sage and blue, to dark navy at the maximum. Fig. 4 and S2
have a square-root colour scale (colour follows √(value / maximum), so the
small values of later time steps stay visible; the colour bar is labelled in
values). S3 (cell counts) is linear. The study area without an exported cell is
light grey (`#D9D9D9`) with a dark outline; neighbouring countries come from
the `basemap`. Panels have a bold letter at their left edge and a centred title,
as in Fig. 2. The top-right map panel has a north arrow (grid north, within ~4°
of true north over Germany) with a serif "N". The bottom-left map panel has a
segmented scale bar inside the map (four alternating black and white parts,
e.g. 0–200 km, with the numbers above it and "km" to its right). The panels
reach as far south as the scale bar needs to keep 1 mm clear of the study area
(22.5 km further for Fig. 4, S2 and S3; Fig. 5 needs none), and the render
stops if they would reach beyond the basemap. The colour bar is centred (40 % of
the width). The credits sit in the bottom-right corner in `#555555`: the
projection (`ETRS89-extended / LAEA Europe (EPSG:3035)`, from the template),
then the `map_credits` lines. Fig. 5 has the same frame, but a near-white
(`#FAFAFA`) study area without a cell, with its legend below the maps on the
left; in the 85 mm single-model `fig5a`/`fig5b`, the credits sit in a strip
under the legend.

Fig. 5 shows the theme group with the largest group attribution per cell. Per
cell and time step, a group's attribution is the absolute value of the summed
signed attributions of its features. `fig5` maps every cell exported at least
once, averaged without weights over every time step at which it was exported
(Selected and Unselected alike). `fig5_selected` maps the Selected cells,
averaged over the time steps at which they were Selected only (in the original
runs, each Selected cell is Selected at exactly one step). For each model alone,
`fig5a_<model>` maps every exported cell and `fig5b_<model>` the Selected cells
(one untitled 85 mm panel each). Summing signed values makes
c45's tied `sp_present` (the sum of both identical inputs) count as the two
inputs would separately. The dominant group is chosen among all groups, but the
legend lists only groups that are the largest in at least one cell of some
model and cell set; in the original runs, Other (`time`) never is, so it is left
out. The legend gives each listed group's share of the mapped cells. The
GeoTIFF classes are 0 = study area without a cell of the set, 1 … n = the
listed groups in configured order, 255 = outside the study area (nodata).

Each publication figure is a vector PDF (TrueType fonts, map layers rasterized)
and a 300 dpi PNG at print width (85 mm for Figs. 1, 3, S1 and S4 and the
single-model `fig5a`/`fig5b`; 180 mm otherwise), with a draft caption
`<figure>_caption.md` containing `[DEFINE …]` placeholders. The style uses
Arial, else Liberation Sans (Arial metrics), else DejaVu Sans; the manifest
records the font used. Charts use 7 pt text (8 pt axis labels), the Fig. 2 time
series 8 pt (9 pt axis labels), and maps 9 pt (10 pt colour-bar label) with
6 pt credits. After rendering, every source file is hashed again and must still
match the inventory.

Map values are `abs_importance`: the absolute value of each exported cell's
population-weighted signed reference mean, in model score units. The
publication figures and captions call this absolute attribution "feature
importance"; the manifest and GeoTIFF metadata keep `abs_importance`. GeoTIFFs are
single-band float32, LZW-compressed, with the template's georeferencing and
NaN nodata outside the study area and at unexported cells. Coverage GeoTIFFs are
uint8: 0 = study area not exported, 1 = exported unselected, 2 = exported
selected, 255 = nodata. Each feature has one colour scale from zero, fixed
across the mapped timesteps. Nothing is interpolated.

The publication set also writes each panel of the single-model cell maps as a
GeoTIFF (`models/<model>/geotiff/`), in the same format: the original 1 km
cells, nothing aggregated. The 10 km maps have no GeoTIFFs. The manifest lists
the files under each figure.

### Summary figures from Python

Simple summary figures can also be created directly from a run's saved
summaries:

```python
from pathlib import Path

import pandas as pd

from feature_importance.analysis.figures import create_publication_figures

run = Path("results/publication/c45/run_<name>/opposite_group/selected")
summaries = {name: pd.read_parquet(run/"summaries"/f"{name}.parquet")
             for name in ("global", "timestep", "group_comparison", "timestep_group")}
manifest = {"group_column": "selected", "method": "ig2",
            "timesteps": sorted(summaries["timestep"].timestep.unique()),
            "model_path": "data/CURRENT_rcp45/global/trained_weights.npy"}
create_publication_figures(Path("figures/c45"), summaries, manifest)
```

This writes seven PNG files to `plots/`:

- global mean absolute attribution with SD error bars;
- global signed mean;
- mean absolute attribution over time;
- group comparison;
- group difference (Selected − Unselected);
- one time series per group.

It also writes `figure_captions.md` and `analysis.json`, which record the source
summary, statistic, aggregation and feature order of each figure. All panels use
one feature order, ranked by pooled mean absolute attribution.

## Method details

### Bounded search and integration

The code has one search and integration method. `policy`, `execution`,
`endpoint_policy` and `attribution.integration_method` each accept a single
value; the numerical controls default to the values in the example
configuration:

```yaml
search:
  policy: bounded_backtracking
  execution: cuda_relu
  endpoint_policy: finite_path
  bounds_pattern: step_*.npz
  max_backtracks: 24
  backtrack_factor: 0.5
  armijo: 0.0001
  close_atol: 0.000001
  close_rtol: 0.00001
  progress_rtol: 0.0000001
```

Bounds use every matching full export under `data.path`, including timesteps
not listed in `data.files`. For the intended datasets this means all 65
exports. Every analyzed export must belong to this scope and use the same feature
order. Inputs and references outside the limits are rejected, rather than
clipped. Constant features stay fixed; dataset-wide bounds allow `time` to move.
No scaling or ecological-state constraint is implied.

Each trial clips a normalized-gradient candidate to these limits. Acceptance
uses its actual displacement for Armijo and requires strict objective progress.
Close is hidden-representation L2 <= `close_atol + close_rtol * initial_L2`.
This numerical stopping criterion is separate from scientific feature/figure
acceptance. Stopped paths remain fixed. `endpoint_policy: finite_path`
integrates every actual accepted path, including stalled and budget-limited
paths. Exact reference input/representation matching is not an IG2 requirement.
Increasing `steps` extends the search at the configured `step_size`; it is not
finer quadrature over a fixed path. The example configuration uses 4,000
updates at maximum step 0.25.

Search runs in float32. Integration (`analytical_relu`) is exact over each stored
path segment, accounting for hidden-unit ReLU crossings, with float64 parameters,
geometry and accumulation; pair outputs, signed reference means and saved
importance columns stay float64. Completeness compares each pair's attribution
sum with the float32 model's input score minus its **actual generated endpoint**
score, within `absolute_tolerance + relative_tolerance * |score difference|`;
nonfinite values or a failed check raise. Only float32 CAPTAIN models with one
hidden ReLU layer and a scalar output (15 -> 16 -> 1 for the models used here)
are supported, on CUDA or CPU; anything else raises before the search starts.

### Tied features

In c45, `sp_present` and `sp_future` are identical in every export (current
climate), but the model weighs them with different weights. An unconstrained
search moves them apart, through inputs that never occur in the data, and their
split of the attribution only mirrors those weights. The c45 configuration
therefore ties them:

```yaml
attribution:
  tied_features:
  - [sp_present, sp_future]
```

Every bounds export must hold identical values for a tied group; the search
also rejects inputs, references or bounds that differ. During the search each
group's gradient components are replaced by their mean (the projection onto
equal coordinates), so the group moves together along the whole path; without
`tied_features` the search is unchanged. Integration is unchanged. The group's
attributions are summed per cell before the absolute value, saved under the
first feature (`sp_present`) and the other features of the group get no rows.
A c45 run thus reports 14 features. The f26, f45 and f85 configurations tie
nothing; there, `sp_present` and `sp_future` differ.

## Reproducibility

Reference sampling is seeded, and the order of search, integration and
accumulation is fixed. With the same inputs, configuration, hardware and
software, a run therefore reproduces its tables exactly. A rerun of four c45
timesteps (`step_000`, `step_001`, `step_032` and `step_064`) on the Windows
system above matched the original attributions, references and summaries
exactly. On other GPUs, drivers, or CUDA or PyTorch versions, float32 rounding
in the search can differ, so paths and attributions may change slightly.
Compare such results with tolerances. Parquet files record the library versions
that wrote them, so compare table contents rather than file hashes.

## Help

### Attribution results contain unexpected values

Check:

* input feature ordering,
* model architecture (the flat weight vector must follow the CAPTAIN model
  parameter ordering),
* reference configuration,
* attribution settings.

The attribution pipeline assumes:

* the model produces one scalar output per input,
* inputs are numerical feature vectors,
* feature names match between datasets.

## Known issues and limitations

* Only single-output models are supported.
* CAPTAIN model loading requires the original neural network architecture to be
  reproduced correctly.
* The generated IG2 path endpoint need not exactly equal its reference input;
  `steps` and `step_size` control the iterative search and require numerical
  stability checks on production data.
* All top cells must be present and non-top cells must be uniformly sampled.
  Completeness and original sampling randomness cannot be established from the
  sample alone. Requested empty groups or empty opposite reference populations
  produce an error before attribution starts.
* Attributions explain the model, not the ecological system. They are not
  ground truth for which features drive conservation priority.

## Authors

- Malik-Manel Hashim, LUP

## AI usage disclaimer

Parts of the code, tests and documentation in this repository were written
with the help of an AI coding assistant (Claude Code by Anthropic). The author
reviewed, tested and revised all AI-assisted contributions and is responsible
for the published code and its results. The AI assistant was not used to
produce or alter the attribution results themselves; these come from running
the pipeline described above.

## License

Copyright (C) 2026 LUP - Luftbild Umwelt Planung GmbH

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the GNU General Public License in
[LICENSE.txt](LICENSE.txt) for more details.

The basemap in `resources/basemap/` is derived from Natural Earth (public
domain). The publication maps credit the border of Germany as
© GeoBasis-DE / BKG (2024) (dl-de/by-2-0).

## References

- Silvestro, D., Goria, S., Sterner, T., Antonelli, A. (2022). Improving
  biodiversity protection through artificial intelligence. *Nature
  Sustainability* 5, 415–424. Code: https://github.com/captain-project/captain3preview
- Zhuo, Y., Ge, Z. (2024). IG²: Integrated Gradient on Iterative Gradient Path
  for Feature Attribution. *IEEE Transactions on Pattern Analysis and Machine
  Intelligence*. Code: https://github.com/JoeZhuo-ZY/IG2
- Sundararajan, M., Taly, A., Yan, Q. (2017). Axiomatic Attribution for Deep
  Networks. *ICML 2017*. https://arxiv.org/abs/1703.01365
- Chan, T. F., Golub, G. H., LeVeque, R. J. (1983). Algorithms for computing the
  sample variance: analysis and recommendations. *The American Statistician*
  37(3), 242–247.

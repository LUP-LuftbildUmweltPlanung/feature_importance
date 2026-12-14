import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DPI = 300
_STEP = re.compile(r"step_(\d+)_u00")


def save_plot(path: Path, dpi: int = DPI) -> None:
    """Save the current matplotlib figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()


def rank_features(summary: pd.DataFrame, top_n: int | None = None) -> list[str]:
    """Rank by pooled mean absolute attribution, breaking ties by feature name."""
    ranked = summary.sort_values(["mean_abs_importance", "feature"], ascending=[False, True])
    return ranked.head(top_n)["feature"].tolist() if top_n is not None else ranked["feature"].tolist()


def group_label(group_column: str, value) -> str:
    labels = {"selected": {True: "Selected", False: "Unselected"},
              "is_top": {True: "Top-ranked", False: "Other cells"}}
    return labels.get(group_column, {}).get(value, f"{group_column}={value}")


# One colour per group value in every chart: True (Selected / Top-ranked), False (Unselected / Other cells).
GROUP_COLORS = {True: "#1f77b4", False: "#ff7f0e"}


def group_color(value) -> str | None:
    return GROUP_COLORS.get(value) if isinstance(value, (bool, np.bool_)) else None


def timestep_labels(timesteps) -> list[str]:
    """Show 'step_032_u00' as '32' when every timestep is a first update; otherwise keep names."""
    matches = [_STEP.fullmatch(str(step)) for step in timesteps]
    if all(matches):
        return [str(int(match.group(1))) for match in matches]
    return [str(step) for step in timesteps]


def _display(features, labels):
    return [labels.get(feature, feature) for feature in features] if labels else list(features)


def _feature_order(summary, top_n, feature_order):
    if feature_order is None:
        # Standalone callers can supply the global order to match other panels.
        pooled = summary.groupby("feature", as_index=False)["mean_abs_importance"].mean()
        return rank_features(pooled, top_n)
    return feature_order[:top_n] if top_n is not None else feature_order


def _group_pivot(summary, group_column, feature_order):
    pivot = summary.pivot(index="feature", columns=group_column, values="mean_abs_importance")
    if group_column in ("selected", "is_top"):
        pivot = pivot.reindex(columns=[value for value in (True, False) if value in pivot.columns])
    return pivot.reindex(feature_order[::-1])


def _title(title, scope_label):
    return f"{title}: {scope_label}" if scope_label else title


def plot_global_importance(summary: pd.DataFrame, output_path: Path,
                           top_n: int | None = None, *, feature_order: list[str] | None = None,
                           labels: dict[str, str] | None = None, dpi: int = DPI,
                           scope_label: str | None = None, color: str | None = None) -> None:
    """Mean absolute attribution, without error bars."""
    order = _feature_order(summary, top_n, feature_order)
    data = summary.set_index("feature").reindex(order[::-1])
    plt.figure(figsize=(9, 7))
    plt.barh(_display(data.index, labels), data["mean_abs_importance"], color=color)
    plt.xlabel("Mean absolute score attribution (model score units)")
    plt.ylabel("Feature")
    plt.title(_title("Mean absolute score attribution", scope_label))
    save_plot(output_path, dpi)


def plot_signed_importance(summary: pd.DataFrame, output_path: Path,
                           top_n: int | None = None, *, feature_order: list[str] | None = None,
                           labels: dict[str, str] | None = None, dpi: int = DPI,
                           scope_label: str | None = None, color: str | None = None) -> None:
    order = _feature_order(summary, top_n, feature_order)
    data = summary.set_index("feature").reindex(order[::-1])
    plt.figure(figsize=(9, 7))
    plt.barh(_display(data.index, labels), data["mean_signed_importance"], color=color)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Mean signed score attribution (model score units)")
    plt.ylabel("Feature")
    plt.title(_title("Mean signed score attribution", scope_label))
    save_plot(output_path, dpi)


def plot_group_comparison(summary: pd.DataFrame, group_column: str, output_path: Path,
                          top_n: int | None = None, *, feature_order: list[str] | None = None,
                          labels: dict[str, str] | None = None, dpi: int = DPI) -> None:
    order = _feature_order(summary, top_n, feature_order)
    pivot = _group_pivot(summary, group_column, order)
    colors = [group_color(value) for value in pivot.columns]
    pivot = pivot.rename(columns=lambda value: group_label(group_column, value))
    pivot.index = _display(pivot.index, labels)
    ax = pivot.plot(kind="barh", figsize=(10, 7), color=colors)
    ax.set_xlabel("Mean absolute score attribution (model score units)")
    ax.set_ylabel("Feature")
    ax.set_title("Mean absolute score attribution by group")
    ax.legend(title=None)
    save_plot(output_path, dpi)


def _timestep_pivot(summary, order, labels):
    pivot = summary.pivot(index="timestep", columns="feature", values="mean_abs_importance").reindex(columns=order)
    pivot.columns = _display(pivot.columns, labels)
    return pivot


def _time_axis(ax, timesteps) -> None:
    # Explicit ticks retain both endpoints even for a two-timestep preview.
    positions = list(range(0, len(timesteps), max(1, len(timesteps) // 8)))
    if positions[-1] != len(timesteps) - 1:
        positions.append(len(timesteps) - 1)
    names = timestep_labels(timesteps)
    numeric = names != [str(step) for step in timesteps]
    ax.set_xticks(positions, labels=[names[i] for i in positions],
                  rotation=0 if numeric else 30, ha="center" if numeric else "right")
    ax.set_xlabel("Time step" if numeric else "Timestep")
    ax.set_ylabel("Mean absolute score attribution (model score units)")


def plot_timestep_importance(summary: pd.DataFrame, output_path: Path,
                             top_n: int | None = None, *, feature_order: list[str] | None = None,
                             scope_label: str | None = None, labels: dict[str, str] | None = None,
                             dpi: int = DPI) -> None:
    order = _feature_order(summary, top_n, feature_order)
    pivot = _timestep_pivot(summary, order, labels)
    ax = pivot.plot(figsize=(11, 7), marker="o", colormap="tab20")
    _time_axis(ax, pivot.index)
    ax.set_title(_title("Mean absolute score attribution over time", scope_label))
    ax.legend(title="Feature", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_plot(output_path, dpi)

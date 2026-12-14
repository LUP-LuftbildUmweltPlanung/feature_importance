"""Create publication figures and describe exactly which saved summaries they show."""
import json
from pathlib import Path

import pandas as pd

from .visualization import (
    DPI, group_color, group_label, plot_global_importance, plot_signed_importance, plot_group_comparison,
    plot_timestep_importance,
)


def _timestep_scope(timesteps):
    return f"{len(timesteps)} timesteps ({timesteps[0]} to {timesteps[-1]})" if len(timesteps) > 2 else ", ".join(timesteps)


def figure_protocol(group_column: str, omitted: list[str]) -> dict[str, str]:
    """Definitions shared by every figure and appendix table of one analysis."""
    ranking_group = group_label(group_column, True)
    omission = (f" Omitted from figures because every saved attribution is exactly zero: {', '.join(omitted)}; "
                "they remain in the appendix tables." if omitted else "")
    return {
        "target": "The model's scalar score, in model score units.",
        "population": ("Represented cell–timestep population for the configured explained groups. "
                       "Expansion weights assume all top cells were exported and non-top cells were uniformly sampled."),
        "weighting": "Population expansion weights from population_weight.",
        "pooled_time_aggregation": ("Pool cell–timestep observations; timesteps contribute in proportion "
                                    "to represented population."),
        "cell_attribution": ("Population-weighted signed mean over reference-pair attributions, "
                             "followed by absolute value for magnitude figures."),
        "standard_deviation": ("Weighted population standard deviation of cell attributions (ddof=0). Pooled "
                               "over timesteps, it mixes variability between cells and changes over time; it is "
                               "not a confidence interval or sampling uncertainty."),
        "reference_definition": (f"Population-weighted references from the opposite {group_column} group. "
                                 "The two explained groups therefore use different reference distributions; "
                                 "their difference also reflects this directional reference design."),
        "reference_time_scope": ("Reference backgrounds are sampled separately at each timestep; temporal changes "
                                 "include changes in explained inputs and reference backgrounds."),
        "feature_order": (f"Features ranked by the {ranking_group} group's mean absolute score attribution, "
                          f"pooled over all timesteps (appendix scope '{ranking_group}'); feature-name order "
                          "breaks ties. Every bar chart, including those of the other group, reads from top to "
                          "bottom in this order; line legends use the same order." + omission),
        "axis_range": "Each panel has its own value-axis range; compare values between groups on the axis labels.",
        "interpretation": ("Attributions describe model-score contributions along generated IG2 paths. "
                           "The generated endpoint need not equal the reference input; shared references do not "
                           "imply shared endpoints. These contributions do not establish causal ecological effects "
                           "or explain every conservation decision constraint. Absolute magnitudes across models "
                           "require compatible score scales and preprocessing."),
    }


def create_publication_figures(output: Path, summaries: dict[str, pd.DataFrame], context: dict, *,
                               features: list[str], labels: dict[str, str], omitted: list[str],
                               dpi: int = DPI) -> tuple[list[dict], list[str]]:
    """Render the summary figures into output/plots and return their records and caption lines.

    Nothing is written outside ``output``. ``features`` is the display order (one
    global ranking per analysis); ``context`` supplies dataset, group_column,
    timesteps, method, model_path and summary_paths (source paths relative to the run).
    """
    group_column = context["group_column"]
    group_values = summaries["group_comparison"][group_column].unique().tolist()
    group_values = [value for value in (True, False) if value in group_values]
    group_names = [group_label(group_column, value) for value in group_values]
    timesteps = sorted(context["timesteps"])
    protocol = figure_protocol(group_column, omitted)
    shown = [labels.get(feature, feature) for feature in features]
    figures, captions = [], []

    def record(filename, title, source, statistic, aggregation, *, groups=None,
               source_filter=None, error_bars="None."):
        shown_groups = group_names if groups is None else groups
        description = {
            "plot": f"plots/{filename}.png", "title": title,
            "source_summary": context["summary_paths"][source], "source_filter": source_filter or {},
            "target": protocol["target"], "statistic": statistic, "aggregation": aggregation,
            "method": context["method"], "population": protocol["population"], "weighting": protocol["weighting"],
            "reference_mode": "opposite_group", "reference_definition": protocol["reference_definition"],
            "reference_time_scope": protocol["reference_time_scope"], "groups": shown_groups,
            "group_column": group_column, "timesteps": timesteps, "units": "model score units",
            "displayed_features": features, "displayed_labels": shown, "omitted_features": omitted,
            "feature_selection": protocol["feature_order"], "error_bars": error_bars, "dpi": dpi,
        }
        caption = (f"{statistic} {aggregation} Target: {protocol['target']} Method: {context['method']}. "
                   f"Groups: {', '.join(shown_groups)} (group column: {group_column}). "
                   f"Timesteps: {_timestep_scope(timesteps)}. Population: {protocol['population']} "
                   f"{protocol['weighting']} Reference mode: opposite_group. {protocol['reference_definition']} "
                   f"{protocol['reference_time_scope']} {protocol['cell_attribution']} Error bars: {error_bars} "
                   f"{protocol['feature_order']} {protocol['interpretation']}")
        description["caption"] = caption
        figures.append(description)
        captions.extend([f"## {filename}.png — {title}", "", caption, "",
                         f"Source: `{description['source_summary']}`; filter: `{json.dumps(description['source_filter'])}`.",
                         f"Displayed features: {', '.join(shown)}.", ""])

    plot_dir = output / "plots"
    style = {"feature_order": features, "labels": labels, "dpi": dpi}
    pooling = protocol["pooled_time_aggregation"]
    within_group = f"Calculate a separate mean within each group with that group's own denominator. {pooling}"
    within_time = ("Calculate a separate mean within each group and timestep using the stated cell weights.")
    by_group = summaries["group_comparison"]
    by_group = by_group.loc[by_group.feature.isin(features)]
    by_time = summaries["timestep_group"]
    by_time = by_time.loc[by_time.feature.isin(features)]
    axis = protocol["axis_range"]
    for value in group_values:
        name = group_label(group_column, value)
        slug = name.lower().replace(" ", "_")
        group_style = {**style, "scope_label": name}
        frame = by_group.loc[by_group[group_column] == value]
        plot_global_importance(frame, plot_dir / f"abs_importance_{slug}.png", color=group_color(value),
                               **group_style)
        record(f"abs_importance_{slug}", f"Mean absolute score attribution: {name}", "group_comparison",
               f"Mean absolute cell-level score attribution for each feature within this group. {axis}",
               within_group, groups=[name], source_filter={group_column: value})
        plot_signed_importance(frame, plot_dir / f"signed_importance_{slug}.png", color=group_color(value),
                               **group_style)
        record(f"signed_importance_{slug}", f"Mean signed score attribution: {name}", "group_comparison",
               "Mean signed cell-level score attribution for each feature within this group; positive and "
               "negative contributions can cancel. The sign is relative to this group's reference background, "
               f"drawn from the other group. {axis}",
               within_group, groups=[name], source_filter={group_column: value})

    if len(group_values) == 2:
        plot_group_comparison(summaries["group_comparison"], group_column,
                              plot_dir / "group_comparison.png", **style)
        record("group_comparison", "Mean absolute score attribution by group", "group_comparison",
               "Mean absolute cell-level score attribution for each feature, separately for each group.", within_group)
    for value in group_values:
        frame = by_time.loc[by_time[group_column] == value]
        name = group_label(group_column, value)
        filename = f"timestep_{name.lower().replace(' ', '_')}"
        plot_timestep_importance(frame, plot_dir / f"{filename}.png", scope_label=name, **style)
        record(filename, f"Mean absolute score attribution over time: {name}", "timestep_group",
               f"Mean absolute cell-level score attribution for each feature and timestep within this group. {axis}",
               within_time, groups=[name], source_filter={group_column: value})
    return figures, captions

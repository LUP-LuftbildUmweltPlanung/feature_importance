"""Population-weighted attribution summaries; keep reference modes separate."""
import numpy as np
import pandas as pd


def weighted_summary(attributions: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Expansion-weighted moments over the represented cell/timestep population.

    Standard deviations describe weighted population variability (ddof=0),
    not uncertainty or unbiased sample estimates. `samples` counts actual cells.
    """
    for column in ("reference_mode", "group_column"):
        if column not in attributions or attributions[column].nunique(dropna=False) != 1:
            raise ValueError(f"Weighted summaries require exactly one {column}.")
    if attributions.duplicated(["timestep", "cell_idx", "feature"]).any():
        raise ValueError("Duplicate cell-feature attributions would double-count population weights.")
    records = []
    for key, frame in attributions.groupby(by, sort=True, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        weights = frame.population_weight.to_numpy(dtype=np.float64)
        if not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Population weights must be finite and positive.")
        record = dict(zip(by, key))
        for source, mean_name, std_name in (
            ("importance", "mean_signed_importance", "std_importance"),
            ("abs_importance", "mean_abs_importance", "std_abs_importance"),
            ("prediction", "prediction_mean", "prediction_std"),
        ):
            values = frame[source].to_numpy(dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite values in {source}.")
            mean = np.average(values, weights=weights)
            record[mean_name] = mean
            record[std_name] = np.sqrt(np.average((values - mean) ** 2, weights=weights))
        record["samples"] = len(frame)
        record["represented_population"] = weights.sum()
        record["method"] = "ig2"
        record["reference_mode"] = frame.reference_mode.iloc[0]
        record["group_column"] = frame.group_column.iloc[0]
        record["explained_group"] = (f"{record['group_column']}={record[record['group_column']]}"
                                     if record["group_column"] in by
                                     else (frame.explained_group.iloc[0] if frame.explained_group.nunique() == 1
                                           else "pooled configured groups"))
        records.append(record)
    return pd.DataFrame(records).sort_values("mean_abs_importance", ascending=False)


def merge_weighted_summaries(parts: list[pd.DataFrame], by: list[str]) -> pd.DataFrame:
    """Merge timestep moments, retaining population ddof=0 and signed means.

    Each partial describes disjoint cell-timestep observations. Chan's centered
    moment combination avoids a large pooled attribution table and cancellation
    from subtracting two raw squared moments. Only small summary tables load.
    """
    combined = pd.concat(parts, ignore_index=True)
    for column in ("reference_mode", "group_column", "method"):
        if combined[column].nunique(dropna=False) != 1:
            raise ValueError(f"Cannot merge different {column} values.")
    records = []
    moments = (("mean_signed_importance", "std_importance"),
               ("mean_abs_importance", "std_abs_importance"), ("prediction_mean", "prediction_std"))
    for key, frame in combined.groupby(by, sort=True, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        record = dict(zip(by, key))
        weights = frame.represented_population.to_numpy(np.float64)
        if not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Summary population weights must be finite and positive.")
        for mean_column, std_column in moments:
            total, mean, m2 = 0., 0., 0.
            for weight, value, std in zip(weights, frame[mean_column], frame[std_column]):
                if not np.isfinite([value, std]).all() or std < 0:
                    raise ValueError("Summary moments must be finite with nonnegative standard deviations.")
                difference = value - mean
                new_total = total + weight
                m2 += weight * std**2 + difference**2 * total * weight / new_total
                mean += difference * weight / new_total
                total = new_total
            record[mean_column], record[std_column] = mean, np.sqrt(m2 / total)
        record.update(samples=int(frame.samples.sum()), represented_population=float(weights.sum()),
            method=frame.method.iloc[0], reference_mode=frame.reference_mode.iloc[0],
            group_column=frame.group_column.iloc[0],
            explained_group=frame.explained_group.iloc[0] if frame.explained_group.nunique()==1 else "pooled configured groups")
        records.append(record)
    return pd.DataFrame(records).sort_values("mean_abs_importance", ascending=False)

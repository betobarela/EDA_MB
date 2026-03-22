"""Information value (IV), weight of evidence (WOE), and binning helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def group_sparse_classes(
    df: pd.DataFrame,
    percent: str,
    thres_sparse_class: float = 0.008,
) -> pd.DataFrame | None:
    """Recursively merge the two smallest bins when the smallest ``percent`` share is below threshold."""
    df = df.sort_values(by=percent, ascending=False)
    if df.iloc[-1][percent] <= thres_sparse_class:
        df = df.drop(["good_perc", "bad_perc"], axis=1)
        df_dropped = df.iloc[:-2]
        df_to_group = df.iloc[-2:]
        df_to_group.loc[:, "bin"] = str(df_to_group.iloc[0, 0]) + "+" + str(df_to_group.iloc[1, 0])
        df_grouped_row = df_to_group.groupby("bin", observed=True).agg({"good": "sum", "bad": "sum"}).reset_index()
        df = pd.concat([df_dropped, df_grouped_row])
        df["good_perc"] = df["good"] / df["good"].sum()
        df["bad_perc"] = df["bad"] / df["bad"].sum()
        df2 = df.copy(deep=True).sort_values(by=percent, ascending=False).reset_index(drop=True)
        if df2.iloc[-1][percent] < thres_sparse_class and len(df2) >= 3:
            return group_sparse_classes(df2, percent, thres_sparse_class)
        return df2
    return None


def _bin_variable(var: pd.Series, thres_cat: int, n_bins: int) -> pd.Series:
    unique_values = pd.unique(var)
    if len(unique_values) <= thres_cat or var.dtype == "object":
        return var.astype("category").cat.add_categories("NaN").fillna("NaN")
    return pd.qcut(var, n_bins, duplicates="drop").astype("category").cat.add_categories("NaN").fillna("NaN")


def iv_calc(
    data: pd.DataFrame,
    target: str,
    *,
    drop_sparse_classes: bool,
    join_sparse_classes: bool,
    thres_sparse_classes: float,
    weight_col: str | None = None,
) -> tuple[pd.DataFrame, Any]:
    """Compute WOE/IV per ``bin`` column; returns grouped frame and total IV."""
    data = data.copy(deep=True)
    if weight_col is None:
        data["good"] = data[target]
        data["bad"] = 1 - data[target]
    else:
        w = pd.to_numeric(data[weight_col], errors="coerce").fillna(0.0).astype(float)
        t = pd.to_numeric(data[target], errors="coerce").fillna(0.0)
        data["good"] = t * w
        data["bad"] = (1.0 - t) * w
    grouped = data.groupby("bin", observed=True).agg({"good": "sum", "bad": "sum"}).reset_index()
    grouped["good_perc"] = grouped["good"] / grouped["good"].sum()
    grouped["bad_perc"] = grouped["bad"] / grouped["bad"].sum()
    if drop_sparse_classes:
        dropped = grouped[
            (grouped["good_perc"] < thres_sparse_classes) | (grouped["bad_perc"] < thres_sparse_classes)
        ]
        grouped = grouped[
            (grouped["good_perc"] >= thres_sparse_classes) & (grouped["bad_perc"] >= thres_sparse_classes)
        ]
        grouped["good_perc"] = grouped["good"] / grouped["good"].sum()
        grouped["bad_perc"] = grouped["bad"] / grouped["bad"].sum()
    grouped["woe"] = np.log(grouped["good_perc"] / grouped["bad_perc"])
    grouped["iv"] = (grouped["good_perc"] - grouped["bad_perc"]) * grouped["woe"]
    if drop_sparse_classes:
        dropped["bin"] = "DROPPED"
        grouped = pd.concat([grouped, dropped])
        grouped["woe"] = grouped["woe"].fillna(0)
    if join_sparse_classes:
        grouped["bin"] = grouped["bin"].astype(object)
        grouped = group_sparse_classes(grouped, "good_perc", thres_sparse_class=thres_sparse_classes)
        grouped["woe"] = np.log(grouped["good_perc"] / grouped["bad_perc"])
        grouped["iv"] = (grouped["good_perc"] - grouped["bad_perc"]) * grouped["woe"]
    if not drop_sparse_classes and not join_sparse_classes:
        grouped["iv"] = (grouped["good_perc"] - grouped["bad_perc"]) * grouped["woe"]
    return grouped, grouped["iv"].sum()


def bin_column(
    series: pd.Series,
    *,
    thres_cat: int,
    n_bins: int,
) -> pd.Series:
    """Assign each row to a categorical bin or quantile bin (same rules as original ``bin_variable``)."""
    return _bin_variable(series, thres_cat, n_bins)

"""Distribution plots against a binary target."""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib import pyplot as plt

PLOT_BLUE = (0 / 255, 51 / 255, 135 / 255)

DEFAULT_PLOT_LABELS: dict[str, str] = {
    "count_ylabel": "Count",
    "positive_rate_label": "Positive rate",
    "title_template": 'Distribution of "{name}"',
    "bar_counts_legend": "Counts",
}


def plot_distribution(
    dataset: pd.DataFrame,
    target: str,
    column_name: str,
    bins,
    plotsize: tuple = (8, 6),
    drop_first: float = 0.001,
    drop_last: float = 0.001,
    is_numeric: bool = False,
    *,
    show: bool = True,
    labels: Mapping[str, str] | None = None,
) -> Figure:
    """
    Histogram or bar chart with overlaid positive rate.

    ``labels`` overrides default English strings (keys: count_ylabel, positive_rate_label,
    title_template with ``{name}`` placeholder, bar_counts_legend).
    """
    L: dict[str, Any] = {**DEFAULT_PLOT_LABELS, **dict(labels or {})}

    if (pd.api.types.is_numeric_dtype(dataset[column_name])) or is_numeric:
        df = dataset[~dataset[column_name].isnull()]
        df = df.sort_values(by=column_name, ascending=True)
        df = df[round((drop_first) * len(df)) : round((1 - drop_last) * len(df))]
        numerical_column = df[column_name]

        resp_bins, bin_edges = pd.cut(numerical_column, bins=bins, retbins=True, right=False)

        binned_data = pd.DataFrame({"numerical": numerical_column, "target": df[target], "bin": resp_bins})
        percentage_positive = binned_data.groupby("bin")["target"].mean()

        sns.set(style="white")

        fig, ax1 = plt.subplots(figsize=plotsize)

        ax1.hist(numerical_column, bins=bin_edges, edgecolor="black", color=PLOT_BLUE, alpha=0.7)
        ax1.set_xticks(bin_edges)
        ax1.set_xlabel(column_name)
        ax1.set_ylabel(L["count_ylabel"], color=PLOT_BLUE)
        ax1.tick_params(axis="y", labelcolor=PLOT_BLUE)
        ax1.grid(True)
        ax1.set_xticklabels(ax1.get_xticklabels(), rotation=90)

        ax2 = ax1.twinx()
        ax2.plot(
            (bin_edges[:-1] + bin_edges[1:]) / 2,
            percentage_positive,
            color="red",
            linestyle="-",
            label=L["positive_rate_label"],
        )
        ax2.tick_params(axis="y", labelcolor="red")

        ax2.legend(loc="upper right")

        plt.title(L["title_template"].format(name=column_name))
        if show:
            plt.show()
        return fig

    category_counts = dataset[column_name].value_counts()
    category_percentage_positive = dataset.groupby(column_name).apply(
        lambda x: (dataset[target][x.index].mean() * 100)
    )
    category_percentage_positive = category_percentage_positive.reindex(category_counts.index)

    sns.set(style="white")

    fig, ax1 = plt.subplots(figsize=plotsize)

    ax1.bar(
        category_counts.index,
        category_counts.values,
        color=PLOT_BLUE,
        alpha=0.75,
        label=L["bar_counts_legend"],
    )
    ax1.set_xlabel(column_name)
    ax1.set_ylabel(L["count_ylabel"], color=PLOT_BLUE)
    ax1.tick_params(axis="y", labelcolor=PLOT_BLUE)

    for label in ax1.get_xticklabels():
        label.set_rotation(90)

    ax2 = ax1.twinx()
    color = "red"
    ax2.plot(
        category_counts.index,
        category_percentage_positive.values,
        color=color,
        marker="o",
        linestyle="None",
        label=L["positive_rate_label"],
    )
    ax2.tick_params(axis="y", labelcolor=color)

    ax2.legend(loc="upper right")

    plt.xticks(rotation=90)

    plt.title(L["title_template"].format(name=column_name))

    if show:
        plt.show()
    return fig

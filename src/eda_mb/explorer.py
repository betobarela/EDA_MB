"""Main explorer class for IV/WOE, summaries, correlations, and plots."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from tabulate import tabulate

from .correlation import compute_correlation_exploration
from .iv import bin_column, iv_calc
from .plots import plot_distribution
from .utils import sort_df_mixed_col


def _validate_binary_target(df: pd.DataFrame, col: str) -> None:
    s = df[col]
    if int(s.notna().sum()) == 0:
        raise ValueError(f"Target column {col!r} has no non-null values.")
    vn = pd.to_numeric(s.dropna(), errors="coerce")
    if vn.isna().any():
        raise ValueError(
            f"Target column {col!r} must be binary (0/1). Non-numeric values are not allowed when validation is enabled."
        )
    if not ((vn == 0) | (vn == 1)).all():
        uniq = sorted(pd.unique(vn).tolist())
        raise ValueError(
            f"Target column {col!r} must contain only 0 and 1 (after coercion). Found unique values: {uniq}."
        )


def _validate_weight_col(df: pd.DataFrame, col: str) -> None:
    if col not in df.columns:
        raise ValueError(f"weight_col {col!r} is not a column of the dataset.")
    w = pd.to_numeric(df[col], errors="coerce")
    if w.lt(0).any():
        raise ValueError(f"weight_col {col!r} must be non-negative.")


class DataFrameExplorer:
    """
    Exploratory helpers for a tabular dataset with a binary target (0/1).

    Mutates the provided DataFrame in place when converting ``decimal.Decimal`` columns.
    ``get_collin_expl`` prints to stdout; ``get_distribution_plot`` can call ``plt.show()``.
    """

    def __init__(
        self,
        dataset: pd.DataFrame,
        target: str,
        id_cols: Optional[Iterable[str]] = None,
        thres_cat: int = 10,
        n_bins: int = 10,
        drop_sparse_classes: bool = True,
        join_sparse_classes: bool = False,
        thres_sparse_classes: float = 0.008,
        show_additional_rate: Optional[str] = None,
        *,
        validate_binary_target: bool = True,
        weight_col: Optional[str] = None,
        plot_labels: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.dataset = dataset

        for col in self.dataset.columns:
            for value in self.dataset[col]:
                if pd.notna(value):
                    if type(value).__name__ == "Decimal":
                        self.dataset[col] = pd.to_numeric(self.dataset[col])
                        print(f"Column {col} was converted to numeric (e.g. SQL decimal → float).")
                    break

        self.target = target
        self.id_cols = id_cols
        self.thres_cat = thres_cat
        self.n_bins = n_bins
        self.drop_sparse_classes = drop_sparse_classes
        self.join_sparse_classes = False if self.drop_sparse_classes else join_sparse_classes
        self.thres_sparse_classes = thres_sparse_classes
        self.show_additional_rate = show_additional_rate
        self.weight_col = weight_col
        self.plot_labels: Mapping[str, str] = dict(plot_labels) if plot_labels is not None else {}

        if validate_binary_target:
            _validate_binary_target(self.dataset, target)
        if weight_col is not None:
            _validate_weight_col(self.dataset, weight_col)

        if id_cols is not None:
            self.expl_cols = list(set(dataset.columns) - set(id_cols))
        else:
            self.expl_cols = dataset.columns

    def get_iv_expl(self) -> pd.DataFrame:
        """Compute per-bin IV/WOE table for each feature; sets ``iv_info`` and ``iv_summary``."""
        dataset = self.dataset
        target = self.target
        id_cols = self.id_cols
        thres_cat = self.thres_cat
        n_bins = self.n_bins
        drop_sparse_classes = self.drop_sparse_classes
        join_sparse_classes = self.join_sparse_classes
        thres_sparse_classes = self.thres_sparse_classes
        weight_col = self.weight_col

        df = dataset.copy(deep=True)
        results: list[dict[str, Any]] = []
        if id_cols is not None:
            expl_cols = list(set(df.columns) - set(id_cols))
        else:
            expl_cols = df.columns

        for col in expl_cols:
            if col != target:
                df["bin"] = bin_column(df[col], thres_cat=thres_cat, n_bins=n_bins)
                grouped, iv_value = iv_calc(
                    df,
                    target,
                    drop_sparse_classes=drop_sparse_classes,
                    join_sparse_classes=join_sparse_classes,
                    thres_sparse_classes=thres_sparse_classes,
                    weight_col=weight_col,
                )
                extra_by_bin: pd.Series | None = None
                if self.show_additional_rate is not None:
                    extra_by_bin = df.groupby("bin", observed=True)[self.show_additional_rate].mean()

                for _, row in grouped.iterrows():
                    good_rate = row["good"] / (row["bad"] + row["good"])
                    if self.show_additional_rate is None:
                        results.append(
                            {
                                "variable": col,
                                "class": row["bin"],
                                "good_rate": good_rate,
                                "good_nbr": row["good"],
                                "bad_nbr": row["bad"],
                                "good_perc": row["good_perc"],
                                "bad_perc": row["bad_perc"],
                                "woe": row["woe"],
                                "IV": iv_value,
                            }
                        )
                    else:
                        assert extra_by_bin is not None
                        extra_rate = float(extra_by_bin.loc[row["bin"]]) if row["bin"] in extra_by_bin.index else np.nan
                        results.append(
                            {
                                "variable": col,
                                "class": row["bin"],
                                "good_rate": good_rate,
                                "extra_rate": extra_rate,
                                "good_nbr": row["good"],
                                "bad_nbr": row["bad"],
                                "good_perc": row["good_perc"],
                                "bad_perc": row["bad_perc"],
                                "woe": row["woe"],
                                "IV": iv_value,
                            }
                        )

        result_df = pd.DataFrame(results).sort_values(by="IV", ascending=False).reset_index(drop=True)
        result_df["good_perc"] = (result_df["good_perc"] * 100).map("{:.3f}%".format)
        result_df["bad_perc"] = (result_df["bad_perc"] * 100).map("{:.3f}%".format)
        result_df["IV"] = result_df["IV"].astype("object")
        dropped_mask = result_df["class"].astype(str) == "DROPPED"
        result_df.loc[dropped_mask, "IV"] = "DROPPED"

        result_df = result_df[(result_df["good_nbr"] > 0) & (result_df["bad_nbr"] > 0)]
        summary = result_df[["variable", "IV"]].groupby(["variable", "IV"]).first().reset_index()
        summary = sort_df_mixed_col(summary, "IV")
        summary["IV"] = summary["IV"].astype("object")

        summary.loc[summary["IV"] == 0, "IV"] = "BAD_DIST"
        summary.loc[summary["IV"] == "DROPPED", "IV"] = "HAS_DROPPED_COL"

        self.iv_info = result_df
        self.iv_summary = summary

        return result_df

    def get_iv_summary(self) -> pd.DataFrame:
        if not hasattr(self, "iv_summary"):
            self.get_iv_expl()
        return self.iv_summary

    def get_basic_expl(self) -> pd.DataFrame:
        """Univariate stats plus IV label from ``iv_summary``."""
        df = self.dataset
        if not hasattr(self, "iv_summary"):
            self.get_iv_expl()
        iv_summary = self.iv_summary
        results: list[dict[str, Any]] = []

        for col in self.expl_cols:
            if col != self.target:
                na_frac_val = df[col].isna().sum() / len(df)
                iv_val = ((iv_summary.loc[iv_summary["variable"] == col]).iloc[0]).loc["IV"]
                avg_val = median_val = mode_val = min_val = max_val = std_val = np.nan

                if pd.api.types.is_numeric_dtype(df[col]) and len(pd.unique(df[col])) > self.thres_cat:
                    avg_val = df[col].mean()
                    min_val = df[col].min()
                    max_val = df[col].max()
                    median_val = df[col].median()
                    std_val = df[col].std()
                else:
                    mode_val = df[col].mode()[0]

                results.append(
                    {
                        "variable": col,
                        "average": avg_val,
                        "median": median_val,
                        "mode": mode_val,
                        "min": min_val,
                        "max": max_val,
                        "std_dev": std_val,
                        "NA_frac": na_frac_val,
                        "IV": iv_val,
                    }
                )

        return pd.DataFrame(results)

    def get_corr_expl(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Populate correlation / association matrices.

        Returns ``corr_matrix_num``, ``cat_df`` (Cramér's V), ``cat_num_df`` (ANOVA p-values),
        and ``cat_chi2_p`` (chi-square independence p-values for each categorical pair).

        The association p-values use classical tests (see ``eda_mb.correlation`` module
        docstring): interpret cautiously for small samples or sparse crosstabs; alternatives
        such as Kruskal–Wallis, Fisher exact, or permutation tests are not implemented here.
        """
        df = self.dataset
        (
            self.numeric_cols,
            self.corr_matrix_num,
            self.cat_cols,
            self.cat_df,
            self.cat_num_df,
            self.cat_chi2_p,
        ) = compute_correlation_exploration(df, self.expl_cols, self.thres_cat)
        return self.corr_matrix_num, self.cat_df, self.cat_num_df, self.cat_chi2_p

    def get_collin_expl(self, collin_num_thres: float = 0.9, assoc_cat_thres: float = 0.3) -> None:
        """Print numeric and categorical collinearity / association tables (side effect)."""
        if not hasattr(self, "corr_matrix_num"):
            self.get_corr_expl()

        self.collinears = set()
        for index, row in self.corr_matrix_num.iterrows():
            for col in self.numeric_cols:
                value = row[col]
                if pd.notna(value) and value >= collin_num_thres and index != col:
                    self.collinears.add((tuple(sorted([index, col])), value))

        self.collinears = [(c[0][0], c[0][1], c[1]) for c in self.collinears]

        if len(self.collinears) > 0:
            print("###########################################")
            print(f"The following numeric variable pairs are collinear (correlation > {collin_num_thres}):")
            print("###########################################")
            print(tabulate(self.collinears, headers=["Variable 1", "Variable 2", "Correlation"], tablefmt="grid"))

        self.collinears_cat = set()
        for index, row in self.cat_df.iterrows():
            for col in self.cat_df.columns:
                value = row[col]
                if pd.notna(value) and value >= assoc_cat_thres and index != col:
                    self.collinears_cat.add((tuple(sorted([index, col])), value))

        if len(self.collinears_cat) > 0:
            self.collinears_cat = [(c[0][0], c[0][1], c[1]) for c in self.collinears_cat]
            print("\n\n")
            print("###########################################")
            print(
                f"The following categorical variable pairs are strongly associated (Cramers' V > {assoc_cat_thres}):"
            )
            print("###########################################")
            print(tabulate(self.collinears_cat, headers=["Variable 1", "Variable 2", "Cramers V"], tablefmt="grid"))

    def get_distribution_plot(
        self,
        column_name: str,
        bins,
        plotsize: tuple = (8, 6),
        drop_first: float = 0.001,
        drop_last: float = 0.001,
        is_numeric: bool = False,
        *,
        show: bool = True,
    ) -> Figure:
        """Plot distribution with positive rate overlay; returns the matplotlib ``Figure``."""
        return plot_distribution(
            self.dataset,
            self.target,
            column_name,
            bins,
            plotsize=plotsize,
            drop_first=drop_first,
            drop_last=drop_last,
            is_numeric=is_numeric,
            show=show,
            labels=self.plot_labels,
        )

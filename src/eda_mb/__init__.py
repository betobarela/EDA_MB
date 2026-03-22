"""EDA helpers for binary-target tabular data (IV/WOE, correlations, plots)."""

from .explorer import DataFrameExplorer
from .iv import bin_column, group_sparse_classes, iv_calc
from .plots import DEFAULT_PLOT_LABELS
from .utils import sort_df_mixed_col

__all__ = [
    "DEFAULT_PLOT_LABELS",
    "DataFrameExplorer",
    "bin_column",
    "group_sparse_classes",
    "iv_calc",
    "sort_df_mixed_col",
]

__version__ = "0.2.0"

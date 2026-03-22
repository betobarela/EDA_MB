"""Small DataFrame utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sort_df_mixed_col(df: pd.DataFrame, col: str, ascending: bool = False) -> pd.DataFrame:
    """Sort numeric values in ``col`` descending (by default); non-numeric rows follow, order preserved."""
    numbers = df[col].apply(lambda x: x if isinstance(x, (int, float)) else np.nan)
    strings = df[col].apply(lambda x: x if isinstance(x, str) else np.nan)

    numbers_df = df.loc[numbers.dropna().index].copy()
    strings_df = df.loc[strings.dropna().index].copy()

    sorted_numbers_df = numbers_df.sort_values(by=col, ascending=ascending).reset_index(drop=True)
    sorted_strings_df = strings_df.reset_index(drop=True)

    return pd.concat([sorted_numbers_df, sorted_strings_df]).reset_index(drop=True)

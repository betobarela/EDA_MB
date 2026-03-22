"""
Numeric and categorical association summaries.

Statistical choices (and limits)
--------------------------------
Categorical × categorical pairs use Cramér's V plus a standard Pearson chi-square test of
independence (``chi2_contingency``). Numeric × categorical links use one-way ANOVA
(``f_oneway``) on the numeric column split by category.

Those are common defaults for EDA, but they are not always the best inference tools:

* **Chi-square** p-values rely on large counts; sparse contingency tables (many cells with
  expected frequency near zero) make asymptotic p-values unreliable. **Yates' correction**,
  **Fisher's exact** test (2×2 or small tables), or **Monte Carlo** methods are often safer.
* **ANOVA** assumes roughly normal residuals and similar variance across groups. For small
  groups, heavy tails, or outliers, **Kruskal–Wallis** or **permutation tests** may align
  better with how you want to rank features.

The package keeps the simple scipy calls on purpose for speed and familiarity; the README
caveats summarise the same trade-offs for users of the API.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import scipy.stats as stats


def compute_correlation_exploration(
    df: pd.DataFrame,
    expl_cols: Sequence,
    thres_cat: int,
) -> tuple[list, pd.DataFrame, list, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build numeric correlation matrix, categorical Cramér's V matrix, matching chi-square p-values
    for categorical pairs, and numeric×categorical ANOVA p-value matrix.
    """
    dtypes = df.dtypes
    numeric_cols = [
        col
        for col in expl_cols
        if not (dtypes[col] == "object" or len(pd.unique(df[col])) <= thres_cat)
    ]
    num_df = df[numeric_cols]
    corr_matrix_num = num_df.corr()
    cat_cols = list(set(expl_cols) - set(numeric_cols))
    cat_df = pd.DataFrame(columns=cat_cols, index=cat_cols, dtype=float)
    cat_chi2_p = pd.DataFrame(columns=cat_cols, index=cat_cols, dtype=float)

    for col in cat_cols:
        for idx in cat_cols:
            cross_tab_cat_test = pd.crosstab(df[col], df[idx])
            # Effect size (0–1 scale); does not replace a significance check for sparse tables.
            try:
                cramers_v = stats.contingency.association(cross_tab_cat_test)
                cat_df.loc[idx, col] = cramers_v
            except ValueError:
                cat_df.loc[idx, col] = np.nan
            # Standard χ² independence test; asymptotic p-values — weak when expected counts are tiny.
            try:
                _chi2, p, _dof, _exp = stats.chi2_contingency(cross_tab_cat_test)
                cat_chi2_p.loc[idx, col] = p
            except ValueError:
                cat_chi2_p.loc[idx, col] = np.nan

    cat_num_df = pd.DataFrame(columns=cat_cols, index=numeric_cols)

    for col in cat_cols:
        for idx in numeric_cols:
            grouped_series = df.groupby(col)[idx].apply(list)
            # One-way ANOVA F-test; assumes approximate normality / homoscedasticity — fragile for small n.
            try:
                anova = stats.f_oneway(*grouped_series, nan_policy="omit")[1]
                cat_num_df.loc[idx, col] = anova
            except ValueError:
                cat_num_df.loc[idx, col] = np.nan

    return numeric_cols, corr_matrix_num, cat_cols, cat_df, cat_num_df, cat_chi2_p

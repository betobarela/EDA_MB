# eda-mb

I put this very simple module together for my own exploratory work on tabular data with a **binary target**. This was around 2023, before one could do magic, pathetically better stuff with an LLM aider in around 2.5 minutes.   

Still, **even at the time**, this was better than popular analogous libs because I knew exactly what it did, and what it did, it did the way I wanted. And, **even at this time**, that is very important when it comes to analytical work.

Perhaps this basic put-together of useful exploratory routines, on top of Pandas, can be useful to you as well.

## What you get

- **IV / WOE** — per-feature bins, weighted or unweighted counts, rates, and information value.
- **Basic profile** — means/medians/modes (depending on whether a column is treated as numeric or low-cardinality), missing share, and the IV label from the summary table.
- **Correlations** — Pearson-style matrix for numeric columns, Cramér’s V between categoricals, **chi-square p-values** for the same categorical pairs, and one-way ANOVA p-values for numeric vs categorical columns.
- **Collinearity report** — prints pairs above thresholds only when there is something to show.
- **Distribution plots** — histogram or bar chart with an overlaid positive-rate line; returns a matplotlib `Figure` and optional `plt.show()`.

## Install

From the repo root:

```bash
pip install -e .
```

## Quick start

```python
import pandas as pd
from eda_mb import DataFrameExplorer, DEFAULT_PLOT_LABELS

df = pd.read_csv("your_data.csv")
# Target must be 0/1 (validated by default).
ex = DataFrameExplorer(
    df,
    target="y",
    id_cols=["id"],
    thres_cat=10,
    n_bins=10,
    weight_col=None,  # optional column of non-negative weights for IV/WOE
    plot_labels={"positive_rate_label": "Positive rate (%)"},
)

iv_detail = ex.get_iv_expl()
summary = ex.get_iv_summary()

basic = ex.get_basic_expl()
num_r, cat_v, cat_num_p, cat_chi2_p = ex.get_corr_expl()
ex.get_collin_expl(collin_num_thres=0.9, assoc_cat_thres=0.3)

fig = ex.get_distribution_plot("some_column", bins=20, show=False)
fig.savefig("dist.png")
```

## API sketch

| Method | What it does |
|--------|----------------|
| `get_iv_expl()` | Builds `iv_info` and `iv_summary`, returns the long IV table. |
| `get_iv_summary()` | Runs IV if needed, returns summary. |
| `get_basic_expl()` | Univariate table with IV column from summary. |
| `get_corr_expl()` | Sets `numeric_cols`, `corr_matrix_num`, `cat_cols`, `cat_df`, `cat_num_df`, `cat_chi2_p`; returns those last four frames (numeric corr, Cramér V, ANOVA p, χ² p). |
| `get_collin_expl(...)` | Prints collinear / associated pairs when any exist. |
| `get_distribution_plot(..., show=True)` | Builds the figure; calls `plt.show()` only if `show` is true. |

**Constructor highlights**

- `validate_binary_target=True` — raises if non-null target values are not 0/1 after numeric coercion. Set `False` only if you know what you are doing.
- `weight_col` — optional column name; IV/WOE uses weighted sums of “good” and “bad” (weights must be non-negative; NaNs treated as 0).
- `plot_labels` — optional dict overriding default English strings (see `DEFAULT_PLOT_LABELS` in `eda_mb.plots`).

## Caveats

- Association p-values from **`get_corr_expl`** use **standard χ²** (categorical × categorical) and **one-way ANOVA** (numeric × categorical). Those are fine for a first pass, but they have known limits: χ² is shaky when many cells have **tiny expected counts**; ANOVA prefers **roughly normal** outcomes and **similar variance** across categories. For stricter screening you might prefer Fisher exact or Monte Carlo χ² for sparse tables, or Kruskal–Wallis / permutation tests instead of ANOVA — see the notes at the top of [`src/eda_mb/correlation.py`](src/eda_mb/correlation.py).

## License

MIT — see [LICENSE](LICENSE).

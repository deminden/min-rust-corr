"""Optional pandas helpers returning labelled DataFrames."""

from __future__ import annotations

from . import corr as _corr


def _align(obj, samples, name):
    """Match observations one to one before dropping the pandas labels."""
    import pandas as pd

    axis = obj.ndim - 1  # DataFrame columns or a Series index
    labels = obj.axes[axis]
    if not samples.is_unique or not labels.is_unique:
        raise ValueError(f"df and {name} must have unique sample labels")
    mismatch = f"{name} must have the same sample labels as df"
    if len(labels) != len(samples) or labels.nlevels != samples.nlevels:
        raise ValueError(mismatch)

    # Comparing integer and floating indexes can round two distinct sample
    # IDs to the same float. Keep the scalar values when the dtypes differ.
    if isinstance(labels, pd.MultiIndex) and isinstance(samples, pd.MultiIndex):
        if any(a.dtype != b.dtype for a, b in zip(labels.levels, samples.levels)):
            labels = labels.set_levels([level.astype(object) for level in labels.levels])
            samples = samples.set_levels([level.astype(object) for level in samples.levels])
    elif labels.dtype != samples.dtype:
        labels, samples = labels.astype(object), samples.astype(object)

    if labels.equals(samples):
        return obj
    order = labels.get_indexer(samples)
    if (order < 0).any() or not pd.Index(order).is_unique or not labels.take(order).equals(samples):
        raise ValueError(mismatch)
    return obj.take(order, axis=axis)


def corr_frame(df, other=None, method="pearson", pvalues=False, **kwargs):
    """Correlate the rows of a DataFrame (rows = variables).

    Match columns of ``other`` and pandas ``covariates`` (index for a Series)
    to the columns of ``df``. Sample labels must be unique and match exactly,
    in any order. Unlabelled covariates follow the column order of ``df``.

    Returns a labelled DataFrame, or ``(corr_df, pvalue_df)`` with ``pvalues=True``.
    """
    import pandas as pd  # imported lazily: pandas is optional

    if other is not None:
        other = _align(other, df.columns, "other")
    cov = kwargs.get("covariates")
    if isinstance(cov, (pd.Series, pd.DataFrame)):
        kwargs["covariates"] = _align(cov, df.columns, "covariates")

    cols = df.index if other is None else other.index
    out = _corr(df.to_numpy(), None if other is None else other.to_numpy(), method=method,
                layout="full" if other is None else "cross", pvalues=pvalues, **kwargs)
    wrap = lambda m: pd.DataFrame(m, index=df.index, columns=cols)  # noqa: E731
    return (wrap(out[0]), wrap(out[1])) if pvalues else wrap(out)

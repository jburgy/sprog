# Copyright (c) 2024 Jan Burgy
"""Pandas-aware aggregation functions."""

from typing import TYPE_CHECKING, cast

import pandas as pd
from pandas.api.typing import SeriesGroupBy

from sprog.sparse import scatter

if TYPE_CHECKING:
    from sprog.extension import LinearVariableArray


def sum(groups: SeriesGroupBy) -> pd.Series:  # noqa: A001
    """Faster sum aggregates for LinearVariableArray series."""
    row = groups.ngroup().to_numpy()
    array = cast("LinearVariableArray", groups.obj.array)
    return groups._wrap_applied_output(  # noqa: SLF001
        data=groups.obj,
        values=scatter(row, grouping=True) @ array,
        not_indexed_same=True,
        is_transform=False,
    )

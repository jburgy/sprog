# Copyright (c) 2024 Jan Burgy
"""Common functions in Linear Programming."""

# ruff: noqa: S101

from typing import cast, overload

import pandas as pd

from sprog.extension import LinearVariable, LinearVariableArray


@overload
def pos(s: pd.Series) -> pd.Series: ...
@overload
def pos(s: LinearVariableArray) -> LinearVariableArray: ...
def pos(s: pd.Series | LinearVariableArray) -> pd.Series | LinearVariableArray:
    """Positive part of :code:`s`.

    Args:
        s: input series (:code:`dtype` must be :class:`sprog.extension.LinearVariable`)

    Returns:
        new Series (and side-effect on slacks)

    """
    assert isinstance(s, LinearVariableArray) or isinstance(s.dtype, LinearVariable)

    excess = LinearVariableArray(len(s))
    array = cast("LinearVariableArray", s.array) if isinstance(s, pd.Series) else s
    excess.slacks.append(array - excess)
    return (
        pd.Series(
            excess,
            index=s.index,
            name=f"({s.name})₊" if s.name else None,
        )
        if isinstance(s, pd.Series)
        else excess
    )

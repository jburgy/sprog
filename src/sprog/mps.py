# Copyright (c) 2024 Jan Burgy
"""Parse and solve fixed MPS problems."""

# ruff: noqa: S101

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import partial
from itertools import count
from typing import Any, cast

import numpy as np
from scipy import optimize, sparse

_OFFSETS = 14, 39


def _ignore(_: float) -> None:
    """Discard the objective function constant."""


@dataclass(slots=True)
class CscBuilder:
    """Build CSC sparse array incrementally.

    :class:`scipy.sparse.csc_array` is made up of three :class:`numpy.array`
    which are not optimized for appending.  Simple python :class:`list` perform
    better.
    """

    indptr: list[int] = field(default_factory=list)
    indices: list[int] = field(default_factory=list)
    data: list[float] = field(default_factory=list)

    def insert(self, row: int, col: int, value: float) -> None:
        """Insert `value` at `(row, col)`."""
        while col >= len(self.indptr):
            self.indptr.append(len(self.indices))
        self.indices.append(row)
        self.data.append(value)

    def build(self, shape: tuple[int, int]) -> sparse.csc_array:
        """Convert to :class:`scipy.sparse.csc_array` of given `shape`."""
        return sparse.csc_array(
            (np.array(self.data), np.array(self.indices), np.array(self.indptr)),
            shape=shape,
        )


def _declare_row(
    kind: str,
    c: dict[int, float],
    ub: tuple[CscBuilder, dict[int, float], Iterator[int]],
    eq: tuple[CscBuilder, dict[int, float], Iterator[int]],
) -> tuple[Callable[[int, float], None], Callable[[float], None]]:
    """Return the coefficient and right-hand side setters for a new row."""
    if kind == "N":
        return c.__setitem__, _ignore
    if kind not in {"G", "L", "E"}:
        msg = f"unsupported row type {kind!r}"
        raise ValueError(msg)
    builder, bound, counter = eq if kind == "E" else ub
    index = next(counter)
    return partial(builder.insert, index), partial(bound.__setitem__, index)


def _array_from_dict(n: int, values: dict[int, float]) -> np.ndarray:
    a = np.zeros(n)
    a.put(list(values.keys()), list(values.values()))
    return a


def solve_mps(lines: Iterable[str]) -> optimize.OptimizeResult:
    """Solve linear program in Mathematical Programming System."""
    flip = set()
    setter: dict[str, Callable[[int, float], None]] = {}
    count_ub = count()
    count_eq = count()
    columns: dict[str, int] = {}

    c: dict[int, float] = {}
    a_ub = CscBuilder()
    a_eq = CscBuilder()
    b_ub: dict[int, float] = {}
    b_eq: dict[int, float] = {}
    rhs: dict[str, Callable[[float], None]] = {}
    bounds: dict[str, dict[int, float]] = {"LO": {}, "UP": {}}
    section = ""
    for line in lines:
        if not line[:1].isspace():
            section = line[:14].strip()
            continue
        if section == "ROWS":
            kind = line[1]
            row = line[4:].rstrip()
            if kind == "G":
                flip.add(row)
            setter[row], rhs[row] = _declare_row(
                kind, c, (a_ub, b_ub, count_ub), (a_eq, b_eq, count_eq)
            )
        elif section in "COLUMNS":
            col = columns.setdefault(line[4:14].rstrip(), len(columns))
            for offset in _OFFSETS:
                row = line[offset : offset + 7].rstrip()  # noqa: E203
                if not row:
                    continue
                value = float(line[offset + 10 : offset + 25])  # noqa: E203
                setter[row](col, -value if row in flip else value)
        elif section == "RHS":
            for offset in _OFFSETS:
                row = line[offset : offset + 7].rstrip()  # noqa: E203
                if not row:
                    continue
                value = float(line[offset + 10 : offset + 25])  # noqa: E203
                rhs[row](-value if row in flip else value)
        elif section == "BOUNDS":
            col = columns[line[14:21].rstrip()]
            bounds[line[1:3]][col] = float(line[24:39])
    assert section == "ENDATA"

    n_ub = next(count_ub)
    n_eq = next(count_eq)
    a_ub.indptr.append(len(a_ub.indices))
    a_eq.indptr.append(len(a_eq.indices))

    tmp = np.zeros((len(columns), 2))
    tmp[:, 1] = np.nan
    for key, val in bounds.items():
        tmp[list(val), ["LO", "UP"].index(key)] = list(val.values())

    return optimize.linprog(
        c=_array_from_dict(len(columns), c),
        A_ub=cast("Any", a_ub.build((n_ub, len(columns)))),
        b_ub=_array_from_dict(n_ub, b_ub),
        A_eq=cast("Any", a_eq.build((n_eq, len(columns)))),
        b_eq=_array_from_dict(n_eq, b_eq),
        # scipy-stubs reject sparse constraints and per-variable bounds
        bounds=cast("Any", tmp),
    )

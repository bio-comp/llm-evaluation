"""Exact population moments for the frozen two-pool shared-error diagnostic."""

import json
import re
from fractions import Fraction as F
from itertools import product
from typing import Annotated, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

DesignVersion = Literal["shared-error-population-v1"]


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


class Cell(_Record):
    w: Literal["0", "1/2"]
    g: Literal["0", "1/4"]
    s: Literal["0", "1/8"]
    c: Literal["0", "1/4"]


def _check_grid(cells: tuple[Cell, ...]) -> None:
    grid = product(("0", "1/2"), ("0", "1/4"), ("0", "1/8"), ("0", "1/4"))
    if [(x.w, x.g, x.s, x.c) for x in cells] != list(grid):
        raise ValueError("expected the 16 distinct cells in ascending w,g,s,c order")


class _Law(_Record):
    law: Literal["uniform-q-common-sign-v1"]
    pool_size: Annotated[int, Field(ge=5, le=5)]
    q: tuple[Literal["1/4"], Literal["3/4"]]


class Design(_Law):
    version: DesignVersion
    cells: tuple[Cell, ...]

    @model_validator(mode="after")
    def complete(self) -> Self:
        _check_grid(self.cells)
        return self


def _exact(value: object) -> F:
    # Strict JSON mode alone permits numeric inputs for Pydantic fractions.
    if isinstance(value, F):
        return value
    if isinstance(value, str):
        if re.fullmatch(r"[0-9]+(?:/[1-9][0-9]*)?", value):
            result = F(value)
            if str(result) == value:
                return result
    raise ValueError("expected a reduced fraction string")


Exact = Annotated[F, BeforeValidator(_exact)]


class Row(Cell):
    target: Exact
    same: Exact
    cross: Exact
    known: Exact
    same_minus_target: Exact
    cross_minus_target: Exact
    known_minus_target: Exact


class Report(_Law):
    version: Literal["shared-error-result-v1"]
    design_version: DesignVersion
    rows: tuple[Row, ...]

    @model_validator(mode="after")
    def complete(self) -> Self:
        _check_grid(self.rows)
        return self


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON member")
        obj[key] = value
    return obj


def load_design(raw: bytes) -> Design:
    """Check UTF-8 and duplicate keys before validating the complete frozen law."""
    try:
        json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError("excessive JSON nesting") from exc
    return Design.model_validate_json(raw)


def _row(cell: Cell, v: F) -> Row:
    w, g, s, c = F(cell.w), F(cell.g), F(cell.s), F(cell.c)
    # The common fair sign gives E[delta] = 0, even when both signs coincide.
    # All residuals have this mean, so their population centering term is zero.
    target = s * s
    u = v - target
    known = target + c * u
    cross = known + g * v
    # The iid part of Var(A | item) cancels E[A(1-A)/(m-1)] exactly.
    same = known + (g + (1 - g) * w) * v
    return Row(
        w=cell.w,
        g=cell.g,
        s=cell.s,
        c=cell.c,
        target=target,
        same=same,
        cross=cross,
        known=known,
        same_minus_target=same - target,
        cross_minus_target=cross - target,
        known_minus_target=known - target,
    )


def evaluate(raw: bytes) -> Report:
    """Validate the design and return all population covariances in grid order."""
    design = load_design(raw)
    v = sum((q * (1 - q) for q in map(F, design.q)), F(0)) / 2
    return Report(
        version="shared-error-result-v1",
        design_version=design.version,
        law=design.law,
        pool_size=design.pool_size,
        q=design.q,
        rows=tuple(_row(cell, v) for cell in design.cells),
    )

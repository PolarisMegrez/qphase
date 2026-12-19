"""qphase_sde: Delayed Field-Product Observables (2.0)
---------------------------------------------------------
Shared definition, validation and backend evaluation of real sampled
observables built from delayed products of complex field amplitudes:

    y_c(t_n) = sum_terms  scale * project_part( prod_factors sample(n + lag) )

All channels of one instance share **one** anchor grid: with ``S`` valid
samples and a maximum lag ``L`` over *every* factor of *every* term of
*every* channel, anchor ``n`` runs from ``0`` to ``S - L - 1`` and reads the
samples ``n .. n + L``. That is what keeps a left sample product and its
forward difference aligned sample by sample, and it is why the anchor grid of a
channel never depends on that channel's own largest lag.

The request is compiled once into a fixed column selection and a vectorisable
expression list. Terms that repeat a product (for example the left sample
product shared by a value channel and its forward difference) share one
evaluated subexpression per window. Configuration is never interpreted as
code: there is no ``eval``, no project callback and no string-assembled kernel.

Both the ``multitime_observable`` transform and the ``trajectory_statistics``
reduction call :func:`compile_multitime` / :func:`evaluate_multitime`; there is
no second evaluator.

Public API
----------
``MultitimeFactor`` : One sampled field factor of a delayed product.
``MultitimeTerm`` : One projected, scaled delayed product.
``CompiledMultitime`` : Column selection, shared products and channels.
``compile_multitime`` : Validate a request against a stream's channel labels.
``evaluate_multitime`` : Evaluate every channel over one contiguous window.
``max_multitime_lag`` : Largest lag of a request (the shared anchor lag).
``project_part`` : ``real`` / ``imag`` / ``abs`` / ``angle`` projection.
``real_dtype_of`` : Real projection dtype of a complex sample dtype.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from qphase.backend.xputil import get_xp

__all__ = [
    "AnchorWindow",
    "CompiledChannel",
    "CompiledMultitime",
    "CompiledProduct",
    "CompiledTerm",
    "MultitimeFactor",
    "MultitimeTerm",
    "anchor_window",
    "compile_multitime",
    "evaluate_multitime",
    "max_multitime_lag",
    "project_part",
    "real_dtype_of",
]

#: Projection of one delayed product onto a real number. ``angle`` is the
#: principal argument in radians: it follows ``arctan2(imag, real)`` exactly as
#: ``numpy.angle`` / ``cupy.angle`` define it, so the branch cut lies on the
#: negative real axis with ``angle(-x + 0j) = +pi`` and ``angle(-x - 0j) = -pi``
#: for ``x > 0``. Nothing unwraps a phase across anchors: a term that wants the
#: phase increment of a record has to express it as a delayed product (which is
#: what a ``conjugate`` factor is for).
Part = Literal["real", "imag", "abs", "angle"]


class MultitimeFactor(BaseModel):
    """One sampled field factor of a delayed product.

    ``mode`` is a physical mode index (never a recorded column), ``lag`` a
    non-negative forward delay in sampled signal indices and ``conjugate``
    whether the sample enters the product conjugated.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    mode: int = Field(ge=0, description="Physical mode index of the factor")
    lag: int = Field(0, ge=0, description="Forward delay in sampled signal indices")
    conjugate: bool = Field(
        False, description="Whether the delayed sample enters conjugated"
    )


class MultitimeTerm(BaseModel):
    """One term: a delayed field product, projected, then scaled.

    ``factors`` must be non-empty; the term is the product of all its factors
    in the listed order. ``scale`` must be finite and real. ``part`` selects
    the real projection applied *before* the scale.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    factors: list[MultitimeFactor] = Field(
        min_length=1, description="Non-empty ordered factors of the product"
    )
    scale: float = Field(1.0, description="Finite real coefficient of the term")
    part: Part = Field("real", description="Real projection of the product")


def real_dtype_of(dtype: Any) -> np.dtype:
    """Return the real projection dtype of a complex sample dtype."""
    resolved = np.dtype(dtype)
    if resolved.kind != "c":
        raise TypeError(
            "delayed field products need complex field samples, got dtype "
            f"{resolved.name}"
        )
    return np.zeros(0, dtype=resolved).real.dtype


@dataclass(frozen=True)
class CompiledProduct:
    """One distinct delayed product, evaluated once per window.

    ``factors`` holds ``(column, lag, conjugate)`` triples in evaluation order:
    ``column`` indexes the incoming stream's channel columns, ``lag`` the
    forward sample offset and ``conjugate`` whether that sample is conjugated.
    """

    factors: tuple[tuple[int, int, bool], ...]
    lag: int


@dataclass(frozen=True)
class CompiledTerm:
    """One projected, scaled term of a channel."""

    product: int
    part: Part
    scale: float


@dataclass(frozen=True)
class CompiledChannel:
    """One output channel: its name and its ordered terms."""

    name: str
    terms: tuple[CompiledTerm, ...]


@dataclass(frozen=True)
class CompiledMultitime:
    """A validated delayed-product request resolved against one stream.

    ``modes`` are the physical modes the request reads, in column order, and
    ``columns`` the incoming stream columns they occupy. ``products`` are the
    distinct delayed products (the shared subexpressions) and ``channels`` the
    requested output channels, in configuration order.
    """

    names: tuple[str, ...]
    modes: tuple[int, ...]
    columns: tuple[int, ...]
    products: tuple[CompiledProduct, ...]
    channels: tuple[CompiledChannel, ...]
    max_lag: int

    @property
    def n_channels(self) -> int:
        """Number of output channels."""
        return len(self.channels)


def max_multitime_lag(specs: Mapping[str, Sequence[MultitimeTerm]]) -> int:
    """Return the largest lag over every factor of every term."""
    lags = [
        int(factor.lag)
        for terms in specs.values()
        for term in terms
        for factor in term.factors
    ]
    return max(lags) if lags else 0


def distinct_product_count(specs: Mapping[str, Sequence[MultitimeTerm]]) -> int:
    """Return how many distinct delayed products a request evaluates.

    A product is identified by its factor list, exactly as
    :func:`compile_multitime` deduplicates them, so the count does not depend
    on the stream the request is resolved against: two channels built from the
    same factors share one product, and sixteen different factor lists need
    sixteen.
    """
    return len(
        {
            tuple(
                (int(factor.mode), int(factor.lag), bool(factor.conjugate))
                for factor in term.factors
            )
            for terms in specs.values()
            for term in terms
        }
    )


def compile_multitime(
    observables: Mapping[str, Sequence[MultitimeTerm]],
    *,
    stream_modes: Sequence[int],
) -> CompiledMultitime:
    """Validate a request and resolve it against a stream's channel labels.

    ``stream_modes`` are the physical mode labels of the incoming stream's
    columns, in column order (the recorded ``mode_indices`` for the record
    itself, the propagated channel labels for a transformed stream). A factor
    naming a mode the stream does not carry fails here, before any evaluation.

    Every channel must be named, and every channel must carry at least one
    term; the request is refused otherwise — an empty channel would silently
    publish a zero column. Repeated factor lists share one compiled product.
    """
    if not observables:
        raise ValueError("a delayed-product request needs at least one observable")
    labels = tuple(int(mode) for mode in stream_modes)
    position = {mode: column for column, mode in enumerate(labels)}
    names: list[str] = []
    modes: list[int] = []
    columns: list[int] = []
    products: dict[tuple[tuple[int, int, bool], ...], int] = {}
    compiled_products: list[CompiledProduct] = []
    channels: list[CompiledChannel] = []
    missing: dict[int, list[str]] = {}
    for name, terms in observables.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("every observable channel needs a non-blank name")
        if not terms:
            raise ValueError(f"observable channel {name!r} needs at least one term")
        compiled_terms: list[CompiledTerm] = []
        for term in terms:
            factors: list[tuple[int, int, bool]] = []
            for factor in term.factors:
                mode = int(factor.mode)
                column = position.get(mode)
                if column is None:
                    missing.setdefault(mode, []).append(name)
                    continue
                if column not in columns:
                    columns.append(column)
                    modes.append(mode)
                factors.append((column, int(factor.lag), bool(factor.conjugate)))
            key = tuple(factors)
            index = products.get(key)
            if index is None:
                index = len(compiled_products)
                products[key] = index
                compiled_products.append(
                    CompiledProduct(
                        factors=key,
                        lag=max((lag for _c, lag, _n in key), default=0),
                    )
                )
            compiled_terms.append(
                CompiledTerm(product=index, part=term.part, scale=float(term.scale))
            )
        names.append(name)
        channels.append(CompiledChannel(name=name, terms=tuple(compiled_terms)))
    if missing:
        detail = "; ".join(
            f"mode {mode} (channel(s) {sorted(set(users))})"
            for mode, users in sorted(missing.items())
        )
        raise ValueError(
            f"the delayed-product request reads {detail}, which the stream "
            f"carries no column for; the stream's modes are {list(labels)}"
        )
    return CompiledMultitime(
        names=tuple(names),
        modes=tuple(modes),
        columns=tuple(columns),
        products=tuple(compiled_products),
        channels=tuple(channels),
        max_lag=max_multitime_lag(observables),
    )


def project_part(xp: Any, product: Any, part: Part) -> Any:
    """Project one complex product onto its real part, modulus or argument."""
    if part == "real":
        return xp.real(product)
    if part == "imag":
        return xp.imag(product)
    if part == "abs":
        return xp.abs(product)
    if part == "angle":
        return xp.angle(product)
    raise ValueError(f"unknown delayed-product projection {part!r}")


def evaluate_multitime(compiled: CompiledMultitime, window: Any) -> Any:
    """Evaluate every channel of ``compiled`` over one contiguous window.

    ``window`` is a backend array of shape ``(n_traj, n_window, n_channel)``
    holding the incoming stream columns of one contiguous sample range.
    ``compiled.products`` and ``compiled.columns`` index the columns of
    ``window``. The result has shape ``(n_traj, n_window - L, n_channels)`` in
    the real projection dtype of the samples: entry ``[t, a, c]`` is channel
    ``c`` of the anchor ``a`` samples after the window start, built from the
    samples ``a .. a + L`` of trajectory ``t``. The window must therefore carry
    at least ``L + 1`` samples; a window without one complete anchor returns an
    empty anchor axis rather than a wrong value.
    """
    xp = get_xp(window)
    n_window = int(window.shape[1])
    n_anchor = n_window - int(compiled.max_lag)
    real_dtype = real_dtype_of(window.dtype)
    n_traj = int(window.shape[0])
    if n_anchor <= 0:
        return xp.zeros((n_traj, 0, compiled.n_channels), dtype=real_dtype)
    products: list[Any] = []
    for product in compiled.products:
        value: Any = None
        for column, lag, conjugate in product.factors:
            sample = window[:, int(lag) : int(lag) + n_anchor, int(column)]
            if conjugate:
                sample = sample.conj()
            value = sample if value is None else value * sample
        products.append(value)
    values = xp.zeros((n_traj, n_anchor, compiled.n_channels), dtype=real_dtype)
    for index, channel in enumerate(compiled.channels):
        column = values[:, :, index]
        for term in channel.terms:
            column += float(term.scale) * project_part(
                xp, products[term.product], term.part
            )
    return values


@dataclass(frozen=True)
class AnchorWindow:
    """The contiguous sample window one chunk's pending anchors read.

    ``samples`` starts at stream sample ``sample_start`` and ``n_anchors`` is
    how many anchors starting at ``next_anchor`` it completes; ``anchor_start``
    is that first anchor index.
    """

    samples: Any
    sample_start: int
    anchor_start: int
    n_anchors: int

    @property
    def anchor_stop(self) -> int:
        """Index one past the last anchor this window completes."""
        return int(self.anchor_start) + int(self.n_anchors)


def anchor_window(
    samples: Any,
    *,
    sample_start: int,
    next_anchor: int,
    max_lag: int,
    history: Any | None = None,
    who: str = "delayed-observable consumer",
) -> AnchorWindow:
    """Assemble the window of one chunk's pending anchors (§5.2).

    The samples ``[sample_start, sample_start + n_new)`` of ``samples`` are
    first reached by this call. Pending anchors start at ``next_anchor`` (the
    next anchor not yet emitted) and each one reads ``max_lag + 1`` contiguous
    samples, so the window starts at the earlier of the two and takes the
    missing prefix from the bounded history window the runtime owns. The
    returned window is either a view of ``samples`` or a fresh array of this
    call; nothing outlives the call.

    A chunk smaller than ``max_lag + 1`` simply completes no anchor
    (``n_anchors`` is zero), and so does the first chunk of a short record.
    """
    start = int(sample_start)
    n_new = int(samples.shape[1])
    if n_new <= 0:
        return AnchorWindow(samples, start, int(next_anchor), 0)
    first = int(next_anchor)
    if first >= start:
        window = samples if first == start else samples[:, first - start :, :]
        window_start = first
    else:
        take = start - first
        if history is None:
            raise ValueError(
                f"{who} needs {take} history sample(s) before sample {start} to "
                f"complete the anchor(s) of its maximum lag {int(max_lag)}, but "
                "the stream handed no history window; the consumer must "
                "declare that it retains history"
            )
        available = int(getattr(history, "n_samples", 0))
        stop = int(getattr(history, "sample_stop", -1))
        if stop != start or available < take:
            raise ValueError(
                f"{who} needs the contiguous history [{start - take}, {start}) "
                f"before its chunk but the runtime window covers "
                f"[{getattr(history, 'sample_start', None)}, "
                f"{getattr(history, 'sample_stop', None)})"
            )
        tail = history.samples[:, available - take :, :]
        window = get_xp(samples).concatenate([tail, samples], axis=1)
        window_start = first
    n_anchors = int(window.shape[1]) - int(max_lag)
    if n_anchors <= 0:
        return AnchorWindow(window, window_start, first, 0)
    return AnchorWindow(window, window_start, first, n_anchors)

"""Integer integration-step time grid, sampling and chunk boundaries.

Every sample, chunk boundary and termination condition of a run is an
integer integration step: the run integrates ``W + N`` steps from physical
time 0, where ``W = t0/dt`` is the warm-up and ``N = (t1 - t0)/dt`` the
observation length. Observation states are numbered ``x[0] .. x[N]`` and
``x[j]`` is the state after ``W + j`` integration steps. Stride ``s``
selects ``x[0], x[s], ... x[floor(N/s)*s]`` — ``floor(N/s) + 1`` samples,
with no extra tail sample when ``s`` does not divide ``N``.

Timestamps are always derived from the grid origin and the integer step or
sample index; no code path accumulates a floating-point clock to decide a
boundary. Analysis sampling and trajectory output sampling are separate
schedules over the same grid.

A *chunk* is the half-open integration-step interval ``(k0, k1]``: the
states ``y[k0+1] .. y[k1]`` are produced by one fused integrator call. The
sample index range ``[start, stop)`` returned for a chunk covers exactly
the samples whose state is first reached inside that chunk, so consuming a
run chunk by chunk and consuming it as one interval deliver the same
samples.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

__all__ = [
    "ChunkSampling",
    "SamplingSchedule",
    "SDETimeGrid",
    "mode_columns",
    "mode_union",
    "recorded_modes",
    "requested_modes",
    "resolve_time_grid",
    "schedule_chunks",
]


@dataclass(frozen=True)
class SDETimeGrid:
    """Resolved integration and observation intervals for one SDE run."""

    integration_t0: float
    observation_t0: float
    integration_t1: float
    dt: float
    total_steps: int
    warmup_steps: int
    observation_steps: int

    @property
    def observation_t0_step(self) -> int:
        """Integration step index of the first observation state ``x[0]``."""
        return self.warmup_steps

    def step_time(self, step: int) -> float:
        """Physical time after ``step`` integration steps."""
        return self.integration_t0 + int(step) * self.dt

    def sample_count(self, stride: int) -> int:
        """Return how many samples a stride keeps from the observation window."""
        return self.observation_steps // _positive_stride(stride) + 1

    def sample_step(self, index: int, stride: int) -> int:
        """Integration step of observation sample ``index`` under ``stride``."""
        stride = _positive_stride(stride)
        if not 0 <= index < self.sample_count(stride):
            raise IndexError(
                f"sample index {index} is outside 0..{self.sample_count(stride) - 1}"
            )
        return self.warmup_steps + int(index) * stride

    def sample_time(self, index: int, stride: int) -> float:
        """Physical time of observation sample ``index`` under ``stride``."""
        return self.step_time(self.sample_step(index, stride))


def resolve_time_grid(*, t0: float, t1: float, dt: float) -> SDETimeGrid:
    """Resolve ``[0, t0)`` warm-up and ``[t0, t1]`` observation intervals."""
    dt = float(dt)
    observation_t0 = float(t0)
    integration_t1 = float(t1)
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if observation_t0 < 0.0:
        raise ValueError("t0 must be non-negative")
    if integration_t1 <= observation_t0:
        raise ValueError("t1 must be greater than t0")

    total_steps = _aligned_step_count(integration_t1, dt, "t1")
    warmup_steps = _aligned_step_count(observation_t0, dt, "t0")
    observation_steps = total_steps - warmup_steps
    if observation_steps < 1:
        raise ValueError("the configured observation interval contains no steps")
    return SDETimeGrid(
        integration_t0=0.0,
        observation_t0=observation_t0,
        integration_t1=integration_t1,
        dt=dt,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        observation_steps=observation_steps,
    )


def _aligned_step_count(value: float, dt: float, name: str) -> int:
    raw = value / dt
    rounded = round(raw)
    if not math.isclose(raw, rounded, rel_tol=1e-10, abs_tol=1e-9):
        raise ValueError(
            f"{name}={value:.12g} must be an integer multiple of dt={dt:.12g}"
        )
    return int(rounded)


def _positive_stride(stride: int) -> int:
    value = int(stride)
    if value < 1:
        raise ValueError(f"stride must be a positive integer, got {stride!r}")
    return value


@dataclass(frozen=True)
class ChunkSampling:
    """The samples one integration chunk ``(k0, k1]`` must return and return-to.

    ``steps`` are the absolute integration steps the chunk has to save — the
    union of the sampling grids that are active in this run — and ``offsets``
    are the same values relative to ``k0``. ``analysis_rows`` selects which
    rows of the returned sample block belong to the analysis grid
    (``None`` means every row, the common single-grid case), and
    ``analysis_range`` is the half-open range of analysis sample indices the
    chunk first reaches. The output grid of the published trajectory carries
    the same two fields.
    """

    k0: int
    k1: int
    steps: tuple[int, ...]
    offsets: tuple[int, ...]
    analysis_rows: tuple[int, ...] | None
    analysis_range: tuple[int, int]
    output_rows: tuple[int, ...] | None
    output_range: tuple[int, int] | None

    @property
    def n_saved(self) -> int:
        """Number of samples the chunk returns."""
        return len(self.steps)


@dataclass(frozen=True)
class SamplingSchedule:
    """Analysis and trajectory-output sampling over one integer time grid.

    ``analysis_stride`` fixes the root analysis signal sampling; the
    optional ``output_stride`` fixes the retained trajectory sampling. Both
    are counted in integration steps and are independent of the chunking of
    the integration itself.
    """

    grid: SDETimeGrid
    analysis_stride: int = 1
    output_stride: int | None = None

    def __post_init__(self) -> None:
        """Reject non-positive strides when the schedule is built."""
        _positive_stride(self.analysis_stride)
        if self.output_stride is not None:
            _positive_stride(self.output_stride)

    @property
    def analysis_count(self) -> int:
        """Samples the analysis signal carries."""
        return self.grid.sample_count(self.analysis_stride)

    @property
    def output_count(self) -> int | None:
        """Samples the retained trajectory carries, or ``None`` without output."""
        if self.output_stride is None:
            return None
        return self.grid.sample_count(self.output_stride)

    def analysis_time(self, index: int) -> float:
        return self.grid.sample_time(index, self.analysis_stride)

    def output_time(self, index: int) -> float:
        if self.output_stride is None:
            raise ValueError("this schedule retains no trajectory output")
        return self.grid.sample_time(index, self.output_stride)

    def initial_samples(self, stride: int) -> tuple[int, ...]:
        """Sample indices delivered before the first integration step.

        With ``t0 = 0`` the initial state is observation sample ``x[0]``
        and is delivered once; with a warm-up the first observation sample
        only exists after integrating to ``W``.
        """
        _positive_stride(stride)
        return (0,) if self.grid.warmup_steps == 0 else ()

    def first_reached(self, k0: int, k1: int, stride: int) -> tuple[int, int]:
        """Half-open sample range first reached by the chunk ``(k0, k1]``."""
        stride = _positive_stride(stride)
        k0 = int(k0)
        k1 = int(k1)
        if k1 <= k0:
            return (0, 0)
        warmup = self.grid.warmup_steps
        count = self.grid.sample_count(stride)
        start = max(0, (k0 - warmup) // stride + 1)
        stop = min(count, (k1 - warmup) // stride + 1)
        return (start, max(start, stop))

    def analysis_range(self, k0: int, k1: int) -> tuple[int, int]:
        """Analysis samples first reached by the chunk ``(k0, k1]``."""
        return self.first_reached(k0, k1, self.analysis_stride)

    def output_range(self, k0: int, k1: int) -> tuple[int, int] | None:
        """Trajectory-output samples first reached by the chunk ``(k0, k1]``."""
        if self.output_stride is None:
            return None
        return self.first_reached(k0, k1, self.output_stride)

    def save_steps(self, k0: int, k1: int) -> tuple[int, ...]:
        """Absolute integration steps this chunk must return, sorted."""
        steps: set[int] = set()
        for stride in self.strides:
            start, stop = self.first_reached(k0, k1, stride)
            base = self.grid.warmup_steps
            steps.update(base + index * stride for index in range(start, stop))
        return tuple(sorted(steps))

    def save_offsets(self, k0: int, k1: int) -> tuple[int, ...]:
        """``save_steps`` relative to the chunk start ``k0``."""
        k0 = int(k0)
        return tuple(step - k0 for step in self.save_steps(k0, k1))

    def chunk_sampling(self, k0: int, k1: int) -> ChunkSampling:
        """Return the union save offsets and the per-grid row selection.

        Two grids that sample the same run at different strides must both be
        served by one integrator call, so the call returns the union of their
        sample steps and each logical consumer picks its own rows and its own
        column mapping afterwards (§5.1). The single-grid case — the analysis
        grid alone, or an output grid that divides it — takes the closed-form
        path and builds no intermediate set.
        """
        k0 = int(k0)
        k1 = int(k1)
        warmup = self.grid.warmup_steps
        analysis_range = self.analysis_range(k0, k1)
        output_range = self.output_range(k0, k1)
        analysis_stride = int(self.analysis_stride)
        output_stride = None if self.output_stride is None else int(self.output_stride)
        if k1 <= k0:
            return ChunkSampling(
                k0=k0,
                k1=k1,
                steps=(),
                offsets=(),
                analysis_rows=(),
                analysis_range=analysis_range,
                output_rows=None if output_range is None else (),
                output_range=output_range,
            )
        if output_stride is None:
            start, stop = analysis_range
            first = warmup + start * analysis_stride
            steps = tuple(
                range(first, warmup + stop * analysis_stride, analysis_stride)
            )
            return ChunkSampling(
                k0=k0,
                k1=k1,
                steps=steps,
                offsets=tuple(step - k0 for step in steps) if steps else (),
                analysis_rows=None if steps else (),
                analysis_range=analysis_range,
                output_rows=None,
                output_range=None,
            )
        # Both grids are active: build the union and remember which row each
        # grid owns, so one physical call serves both without resampling.
        rows: dict[int, list[int]] = {}
        for stride, (start, stop) in (
            (analysis_stride, analysis_range),
            (output_stride, output_range or (0, 0)),
        ):
            for index in range(start, stop):
                rows.setdefault(warmup + index * stride, [])
        steps = tuple(sorted(rows))
        position = {step: index for index, step in enumerate(steps)}
        analysis_steps = [
            warmup + index * analysis_stride for index in range(*analysis_range)
        ]
        output_steps = [
            warmup + index * output_stride for index in range(*(output_range or (0, 0)))
        ]
        analysis_rows = tuple(position[step] for step in analysis_steps)
        output_rows = tuple(position[step] for step in output_steps)
        return ChunkSampling(
            k0=k0,
            k1=k1,
            steps=steps,
            offsets=tuple(step - k0 for step in steps),
            analysis_rows=analysis_rows,
            analysis_range=analysis_range,
            output_rows=output_rows,
            output_range=output_range,
        )

    @property
    def strides(self) -> tuple[int, ...]:
        """The distinct sampling strides of the active consumers."""
        strides = [int(self.analysis_stride)]
        if self.output_stride is not None and self.output_stride not in strides:
            strides.append(int(self.output_stride))
        return tuple(strides)

    def anchor_steps(self, lag: int, stride: int | None = None) -> tuple[int, ...]:
        """Integration steps of the legal anchors for a maximum lag ``lag``.

        A multi-time observable with maximum forward delay ``L`` (in
        *sampled* signal units) has ``S - L`` legal anchors: the first
        ``S - L`` samples of the sampled sequence. ``stride`` defaults to
        the analysis stride.
        """
        stride = _positive_stride(self.analysis_stride if stride is None else stride)
        count = self.grid.sample_count(stride)
        if lag < 0:
            raise ValueError("lag must be non-negative")
        if lag >= count:
            return ()
        base = self.grid.warmup_steps
        return tuple(base + index * stride for index in range(count - lag))


def schedule_chunks(total_steps: int, chunk_steps: int) -> Iterator[tuple[int, int]]:
    """Yield the chunk boundaries ``(k0, k1]`` of a fused-step budget."""
    total = int(total_steps)
    limit = _positive_stride(chunk_steps)
    if total < 0:
        raise ValueError("total_steps must be non-negative")
    step = 0
    while step < total:
        stop = min(step + limit, total)
        yield (step, stop)
        step = stop


def recorded_modes(record_modes: Sequence[int] | None, n_modes: int) -> tuple[int, ...]:
    """Physical modes the engine records, in stored column order."""
    total = int(n_modes)
    if total < 0:
        raise ValueError("n_modes must be non-negative")
    if record_modes is None:
        return tuple(range(total))
    modes = tuple(int(mode) for mode in record_modes)
    if not modes:
        raise ValueError("record_modes must not be empty")
    if len(set(modes)) != len(modes):
        raise ValueError(f"record_modes must not contain duplicates: {list(modes)}")
    outside = [mode for mode in modes if mode < 0 or mode >= total]
    if outside:
        raise ValueError(f"record_modes must be within 0..{total - 1}, got {outside}")
    return modes


def requested_modes(
    modes: Sequence[int] | None, n_modes: int, *, label: str
) -> tuple[int, ...]:
    """Validate physical mode indices selected from a model of ``n_modes``."""
    total = int(n_modes)
    if modes is None:
        return tuple(range(total))
    selected = tuple(int(mode) for mode in modes)
    if not selected:
        raise ValueError(f"{label} must not be empty")
    if len(set(selected)) != len(selected):
        raise ValueError(f"{label} must not contain duplicates: {list(selected)}")
    outside = [mode for mode in selected if mode < 0 or mode >= total]
    if outside:
        raise ValueError(f"{label} must be within 0..{total - 1}, got {outside}")
    return selected


def mode_union(
    first: Sequence[int], second: Sequence[int]
) -> tuple[int, ...]:
    """Modes needed by two channel selections, in a canonical order.

    The integrator carries the union of every mode its consumers need; each
    consumer then maps its own selection out of those returned columns
    (:func:`mode_columns`). Order is analysis order first, then extra modes in
    their requested order, so the common case keeps the analysis prefix intact.
    """
    ordered: list[int] = []
    for mode in (
        *tuple(int(item) for item in first),
        *tuple(int(item) for item in second),
    ):
        if mode not in ordered:
            ordered.append(mode)
    return tuple(ordered)


def mode_columns(
    stored_modes: Sequence[int], requested: Sequence[int] | None = None
) -> tuple[int, ...]:
    """Map physical mode indices to columns of the stored signal."""
    modes = tuple(int(mode) for mode in stored_modes)
    if len(set(modes)) != len(modes):
        raise ValueError(f"stored modes must not contain duplicates: {list(modes)}")
    if requested is None:
        return tuple(range(len(modes)))
    wanted = tuple(int(mode) for mode in requested)
    mapping = {mode: column for column, mode in enumerate(modes)}
    missing = [mode for mode in wanted if mode not in mapping]
    if missing:
        raise ValueError(
            f"requested modes {missing} were not recorded; recorded modes are "
            f"{list(modes)}"
        )
    return tuple(mapping[mode] for mode in wanted)

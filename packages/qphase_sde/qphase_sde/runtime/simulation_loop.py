"""qphase_sde: The SDE integration loop.

One integration pass: build the RNG streams, step the integrator, poll
observers and hand back a retained trajectory set. Analysers never run here -
the typed product layer above decides what gets published.

Physical advancement is shared by both execution strategies: a fixed-step run
advances the integrator one *call boundary* at a time and decides which states
to keep from the integer time grid, never from an accumulated floating clock.
The materialized reference path then writes every sample into a whole-record
buffer, while the time-streamed path hands the samples of each chunk to its
time consumers and keeps nothing else. Both paths therefore produce identical
sample sets, sample times and observer behaviour (task book §5.1, §6.3).

Public API
----------
``run_sde`` : run one integration pass and return the retained trajectory.
``run_sde_streamed`` : run one pass, delivering time chunks to consumers.
"""

from __future__ import annotations

import time as _time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from qphase.backend.base import BackendBase
from qphase.backend.rng_state import RngState, export_rng_state, restore_rng_state
from qphase.backend.xputil import convert_to_numpy, get_xp

from qphase_sde.contracts.streaming import TimeChunk, TimeChunkEnd, TimeTileChunk
from qphase_sde.integrator.base import Integrator
from qphase_sde.model import NoiseSpec, SDEModel
from qphase_sde.numerics.noise_layout import (
    LOGICAL_GROUP_BLOCK,
    FusedNoiseLayout,
    fused_chunk_noise_capability,
)
from qphase_sde.observer.base import (
    ObserverContext,
    ObserverDecision,
    ObserverTriggeredError,
)
from qphase_sde.planning import (
    ChunkSampling,
    SamplingSchedule,
    SDETimeGrid,
    mode_columns,
    mode_union,
    recorded_modes,
    requested_modes,
    require_derivable_output_grid,
    resolve_time_grid,
)
from qphase_sde.runtime.buffers import SDEBufferCache
from qphase_sde.runtime.resume import SdeCheckpointIncompatibleError
from qphase_sde.runtime.rng import (
    _AdaptiveNoiseRNG,
    _GroupedRNG,
    chunk_noise_layout,
    draw_standard_normal_into,
    engine_noise_scale_forced,
    fill_logical_group_blocks,
)
from qphase_sde.state import TrajectorySet


class TrajectoryDivergenceError(RuntimeError):
    """Raised when the solve state of a batch is not usable any more.

    Two criteria of the state guard raise it, and they are deliberately not the
    same one: the solve state became **non-finite** (a singular Cayley matrix
    divided by a vanishing pivoted element, or the state overflowed) — that
    fails the batch whether or not a physical bound is configured — and the
    optional physical bound ``max_state_norm`` was exceeded.  A ``NaN`` in a
    published *statistic* is not a failure of this kind: an undefined quantity,
    such as the SEM of a single sample, is allowed to be ``NaN``.
    """


def _mode_selection(
    config: Any, model: SDEModel
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return ``(analysis_modes, saved_modes, output_modes)`` of one run.

    The physical state index is always the model mode; the integrator saves
    the union of the analysis and output selections and every record maps its
    own columns out of those returned columns.
    """
    analysis = recorded_modes(getattr(config, "record_modes", None), model.n_modes)
    output = getattr(config, "trajectory_output", None)
    if output is None:
        return analysis, analysis, ()
    requested = getattr(output, "modes", None)
    if requested is None:
        selected = analysis
    else:
        selected = requested_modes(
            requested, model.n_modes, label="trajectory_output.modes"
        )
    return analysis, mode_union(analysis, selected), selected


@dataclass
class _RunSetup:
    """Everything both execution strategies resolve before the loop starts.

    The setup is strategy-independent on purpose: the initial state, the RNG
    streams, the observer instances and the safety guards are resolved exactly
    once, so a time-streamed run and the materialized reference of the same job
    differ only in what they do with the samples of each chunk.
    """

    be: Any
    model: Any
    integrator: Any
    config: Any
    dt: float
    t0: float
    observation_t0: float
    steps: int
    warmup_steps: int
    y: Any
    record_modes: tuple[int, ...]
    saved_modes: tuple[int, ...]
    output_modes: tuple[int, ...]
    rng: Any
    observer_items: list[tuple[str, Any]]
    observer_intervals: list[int]
    next_observe_step: int | None
    stop_observer: str | None
    state_norm_limit: float | None
    state_check_interval: int
    use_adaptive: bool
    adaptive_tol: float
    adaptive_noise: Any
    adaptive_rng: Any
    current_dt: float
    chunk_limit: int
    use_chunked: bool
    buf_cache: SDEBufferCache
    n_traj: int
    #: Scan points whose rows the grouped RNG handles cover, in row order. The
    #: fused chunk addressing needs it to find a trajectory's logical group
    #: without a per-row table; one point means "one point's rows".
    rng_group_points: int = 1


def _prepare_run(
    engine: Any,
    model: SDEModel,
    ic: Any,
    time: dict,
    n_traj: int,
    *,
    solver: Integrator | None,
    backend: BackendBase | None,
    seed: int | None,
    master_seed: int | None,
    per_traj_seeds: list[int] | None,
    rng_stream: str,
    rng: Any | None,
    rng_group_seeds: tuple[int, ...] | None,
    rng_group_size: int | None,
    rng_group_counts: tuple[int, ...] | None,
    observers: dict[str, Any] | None,
    chunk_limit: int | None = None,
    chunked: bool | None = None,
    rng_group_points: int = 1,
) -> _RunSetup:
    """Resolve backend, state, RNG, observers and safety guards of one pass."""
    be = backend or engine._default_backend
    if be is None:
        raise RuntimeError("No backend provided or configured.")

    integrator = solver or engine._default_integrator
    if integrator is None:
        raise RuntimeError("No integrator provided or configured.")

    # Parse time config
    t0 = float(time.get("t0", 0.0))
    observation_t0 = float(time.get("observation_start", t0))
    dt = float(time["dt"])
    steps = int(time["steps"])
    if observation_t0 < t0:
        raise ValueError("observation_start must not precede integration t0")
    observation_offset = (observation_t0 - t0) / dt
    warmup_steps = round(observation_offset)
    if not np.isclose(observation_offset, warmup_steps, rtol=1e-10, atol=1e-9):
        raise ValueError("observation_start must align with the integration dt")
    if warmup_steps < 0 or warmup_steps >= steps:
        raise ValueError("observation_start must lie before the integration end")

    # Ensure IC is on the correct backend
    if hasattr(ic, "to_backend"):
        ic_be = ic.to_backend(be)
        y0 = ic_be.data
    else:
        # Handle string ICs (e.g. from YAML)
        def _parse_complex(val):
            if isinstance(val, str):
                try:
                    return complex(val.replace(" ", ""))
                except ValueError:
                    return val
            return val

        if isinstance(ic, list):
            # Handle 1D or 2D lists
            if ic and isinstance(ic[0], list):
                ic = [[_parse_complex(x) for x in row] for row in ic]
            else:
                ic = [_parse_complex(x) for x in ic]

        # Determine target dtype from backend config
        target_dtype = None
        if hasattr(be, "config") and hasattr(be.config, "float_dtype"):

            def _is_complex_recursive(obj):
                if isinstance(obj, complex):
                    return True
                dtype = getattr(obj, "dtype", None)
                if getattr(dtype, "kind", None) == "c":
                    return True
                if isinstance(obj, list):
                    return any(_is_complex_recursive(x) for x in obj)
                return False

            if _is_complex_recursive(ic):
                float_dtype = be.config.float_dtype
                target_dtype = "complex64" if float_dtype == "float32" else "complex128"
            else:
                target_dtype = be.config.float_dtype

        y0 = be.asarray(ic, dtype=target_dtype)

    # Broadcast IC if necessary to match n_traj
    # Expected shape: (n_traj, n_modes)
    if y0.ndim == 1:
        y0 = be.expand_dims(y0, 0)

    if y0.shape[0] != n_traj and y0.shape[0] == 1:
        # Broadcast
        y0 = be.repeat(y0, n_traj, axis=0)

    # Initialize state variables (unwrap State object for loop performance)
    # We keep 'y' (data) and 't' (time) as separate variables to avoid
    # creating State objects in the inner loop.
    y = y0
    state_norm_limit = (
        None
        if engine.config is None or engine.config.max_state_norm is None
        else float(engine.config.max_state_norm)
    )
    state_check_interval = (
        1 if engine.config is None else int(engine.config.state_check_interval_steps)
    )
    if state_norm_limit is not None:
        _check_state_norm(y, t0, state_norm_limit)
    else:
        # The initial state is the first solve input of the pass: a non-finite
        # one fails the batch before a kernel is launched, with or without a
        # configured physical bound.
        _check_state_finite(y, t0)

    # Setup RNG if not pre-configured
    if rng is None:
        try:
            if rng_group_seeds is not None:
                group_size = int(rng_group_size or 0)
                if group_size < 1 or not rng_group_seeds:
                    raise ValueError(
                        "rng_group_seeds and rng_group_size do not cover n_traj"
                    )
                if rng_group_counts is None:
                    n_groups = len(rng_group_seeds)
                    if (
                        n_groups * group_size < n_traj
                        or (n_groups - 1) * group_size >= n_traj
                    ):
                        raise ValueError(
                            "rng_group_seeds and rng_group_size do not cover n_traj"
                        )
                    counts = (group_size,) * (n_groups - 1) + (
                        n_traj - (n_groups - 1) * group_size,
                    )
                else:
                    counts = tuple(int(value) for value in rng_group_counts)
                    if (
                        len(counts) != len(rng_group_seeds)
                        or any(value < 1 for value in counts)
                        or sum(counts) != n_traj
                    ):
                        raise ValueError(
                            "rng_group_counts must match rng_group_seeds and "
                            "cover n_traj"
                        )
                handles = tuple(be.rng(int(value)) for value in rng_group_seeds)
                rng = (
                    handles[0]
                    if len(handles) == 1
                    else _GroupedRNG(
                        handles,
                        group_size,
                        counts,
                        points=max(1, int(rng_group_points)),
                    )
                )
            elif per_traj_seeds is not None and len(per_traj_seeds) == n_traj:
                rng = [be.rng(int(s)) for s in per_traj_seeds]
            elif master_seed is not None:
                if str(rng_stream) == "per_trajectory":
                    try:
                        rng = be.spawn_rngs(int(master_seed), n_traj)
                    except Exception:
                        rng = be.rng(int(master_seed))
                else:
                    rng = be.rng(int(master_seed))
            else:
                rng = be.rng(seed)
        except Exception as e:
            raise RuntimeError(f"Failed to initialize RNG: {e}") from e

    record_modes, saved_modes, output_modes = _mode_selection(engine.config, model)

    # Online observers: initialize against the run layout and check the
    # initial condition. The engine schedules observe rounds at multiples
    # of each observer's cadence; fused chunks are clamped so they always
    # end exactly on a due step (observers never sample inside a chunk).
    observer_items: list[tuple[str, Any]] = list(observers.items()) if observers else []
    observer_intervals = [
        max(1, int(observer.check_interval_steps)) for _, observer in observer_items
    ]
    next_observe_step: int | None = None
    stop_observer: str | None = None
    if observer_items:
        observer_context = ObserverContext(
            n_traj=n_traj,
            n_modes=model.n_modes,
            record_modes=record_modes,
            dt=dt,
            integration_t0=t0,
            observation_t0=observation_t0,
            total_steps=steps,
            backend=be,
        )
        for _, observer in observer_items:
            observer.initialize(observer_context)
        next_observe_step = min(observer_intervals)
        stop_observer = _handle_observer_actions(observer_items, y, t0, 0)

    # Adaptive stepping setup
    use_adaptive = False
    adaptive_noise = None
    adaptive_rng = None
    adaptive_tol = 0.0
    # The engine facade resolves the configuration before it enters the
    # runtime; a configuration-less engine is rejected there, never defaulted
    # here.
    config = engine.config
    if (
        config.adaptive
        and hasattr(integrator, "supports_adaptive_step")
        and integrator.supports_adaptive_step()
    ):  # noqa: E501
        use_adaptive = True
        # Use config tolerance if available, else fallback to integrator default
        adaptive_tol = (
            config.atol if config.atol is not None else getattr(integrator, "tol", 1e-3)
        )

        # Update integrator bounds from config
        if hasattr(integrator, "min_dt"):
            integrator.min_dt = config.min_dt
        if hasattr(integrator, "max_dt"):
            integrator.max_dt = config.max_dt

        adaptive_noise = NoiseSpec(kind="independent", dim=model.noise_dim)
        # Adaptive integrators draw noise internally; hand grouped
        # streams through a Generator-style facade so per-group
        # provenance survives without leaking the private container.
        adaptive_rng = (
            _AdaptiveNoiseRNG(be, rng) if isinstance(rng, _GroupedRNG) else rng
        )

    integrator_config = getattr(integrator, "config", None)
    requested_chunk_steps = int(getattr(integrator_config, "chunk_steps", 1))
    supports_chunk = getattr(integrator, "supports_chunk_step", None)
    chunk_step = getattr(integrator, "step_chunk", None)
    use_chunked = (
        not use_adaptive
        and requested_chunk_steps > 1
        and callable(supports_chunk)
        and callable(chunk_step)
        and bool(supports_chunk(model, be))
    )
    if chunked is not None:
        # A time-streamed run follows the plan's chunk budget even when the
        # integrator steps one fixed step at a time: the samples of a chunk
        # are then collected in a bounded buffer before they are delivered.
        use_chunked = use_chunked and chunked
    if chunk_limit is None:
        # The materialized reference has always advanced a non-fused
        # integrator one step at a time.
        chunk_limit = requested_chunk_steps if use_chunked else 1
    chunk_limit = max(1, int(chunk_limit))

    # Buffer cache for temporary arrays used inside the integration loop.
    # This reduces per-step allocation overhead, especially on GPU backends.
    buf_cache = SDEBufferCache(be, max_entries_per_key=2)

    return _RunSetup(
        be=be,
        model=model,
        integrator=integrator,
        config=config,
        dt=dt,
        t0=t0,
        observation_t0=observation_t0,
        steps=steps,
        warmup_steps=warmup_steps,
        y=y,
        record_modes=record_modes,
        saved_modes=saved_modes,
        output_modes=output_modes,
        rng=rng,
        observer_items=observer_items,
        observer_intervals=observer_intervals,
        next_observe_step=next_observe_step,
        stop_observer=stop_observer,
        state_norm_limit=state_norm_limit,
        state_check_interval=state_check_interval,
        use_adaptive=use_adaptive,
        adaptive_tol=adaptive_tol,
        adaptive_noise=adaptive_noise,
        adaptive_rng=adaptive_rng,
        current_dt=dt,
        chunk_limit=chunk_limit,
        use_chunked=use_chunked,
        buf_cache=buf_cache,
        n_traj=n_traj,
        rng_group_points=max(1, int(rng_group_points)),
    )


class _FixedStepAdvancer:
    """Advance the physical integration one call boundary at a time.

    The advancer owns the current state ``y``, the integer step counter ``k``
    and the state-norm guard. ``advance`` integrates ``n_steps`` fixed steps and
    returns the states at the requested integer offsets of that chunk — either
    the fused kernel's ``saved_states`` (a borrowed view) or, for a non-fused
    integrator, a bounded buffer it fills step by step. Neither path decides a
    sample boundary from a floating-point clock.
    """

    def __init__(self, setup: _RunSetup, *, save_capacity: int = 0) -> None:
        self.setup = setup
        self.be = setup.be
        self.model = setup.model
        self.integrator = setup.integrator
        self.rng = setup.rng
        self.dt = setup.dt
        self.t0 = setup.t0
        self.steps = setup.steps
        self.n_traj = setup.n_traj
        self.record_modes = setup.saved_modes
        self.buf_cache = setup.buf_cache
        self.use_chunked = setup.use_chunked
        self.y = setup.y
        self.k = 0
        self.t = setup.t0
        self.state_norm_limit = setup.state_norm_limit
        self.state_check_interval = setup.state_check_interval
        self.next_state_check_step = setup.state_check_interval
        #: Integration step whose solve state was last verified finite. The
        #: initial state is checked by ``_prepare_run``, so step 0 is verified.
        self._state_checked_k = 0
        self._save_capacity = max(0, int(save_capacity))
        self._save_buffer: Any | None = None
        self.rng_group_points = int(setup.rng_group_points)
        #: Physical noise layout the fused chunk entry reads, resolved once.
        self.chunk_noise_capability: tuple[str, bool] = fused_chunk_noise_capability(
            self.integrator, self.model, self.be
        )
        # Resolved on the first fused chunk: the physical noise layout actually
        # used, why it was chosen (or why it fell back) and whether the
        # ``sqrt(dt)`` scale was applied inside the entry or by the engine.
        self.noise_layout_resolved: str | None = None
        self.noise_layout_reason: str | None = None
        self.noise_scale_execution: str | None = None

    @property
    def n_columns(self) -> int:
        """Number of recorded mode columns a sample block carries."""
        return len(self.record_modes)

    def _buffer(self, n_saved: int) -> Any:
        """Return the bounded save buffer view for ``n_saved`` samples."""
        if self._save_buffer is None or self._save_capacity < n_saved:
            self._save_capacity = max(n_saved, self._save_capacity)
            self._save_buffer = self.be.empty(
                (self.n_traj, self._save_capacity, self.n_columns),
                dtype=self.y.dtype,
            )
        return self._save_buffer[:, :n_saved, :]

    def advance(
        self,
        n_steps: int,
        offsets: tuple[int, ...] | list[int],
        target: Any | None = None,
    ) -> Any:
        """Integrate ``n_steps`` steps and return the requested sample block.

        ``offsets`` are integration offsets inside the chunk, sorted ascending
        and strictly greater than zero: offset ``o`` is the state after step
        ``k0 + o``. With ``target`` the block is written into that
        preallocated array; otherwise a bounded internal buffer is used, whose
        view stays valid until the next ``advance`` call.
        """
        n_steps = int(n_steps)
        if n_steps < 1:
            raise ValueError("advance needs at least one integration step")
        n_saved = len(offsets)
        if offsets and int(offsets[-1]) > n_steps:
            raise ValueError(
                f"save offset {int(offsets[-1])} exceeds the chunk of {n_steps} steps"
            )
        if self.use_chunked:
            return self._advance_chunked(n_steps, offsets, target)
        return self._advance_stepwise(n_steps, offsets, n_saved, target)

    def _advance_chunked(
        self,
        n_steps: int,
        offsets: tuple[int, ...] | list[int],
        target: Any | None,
    ) -> Any:
        """One fused integrator call: the kernel returns the saved states.

        The noise of the chunk is drawn once per logical RNG group. A provider
        that declared the logical-group block layout lets every generator write
        its own contiguous block and apply the same ``sqrt(dt)`` scale inside
        the fused entry; every other provider, backend or stream keeps the
        historical ``(C, B, Z)`` block and the engine-side scaling, so the
        input convention of an undeclared consumer never changes.
        """
        chunk_step = self.integrator.step_chunk
        noise_dtype = self.y.real.dtype if hasattr(self.y, "real") else self.y.dtype
        layout_name, applies_scale = self.chunk_noise_capability
        if engine_noise_scale_forced():
            applies_scale = False
        layout: FusedNoiseLayout | None = None
        resolution: dict[str, Any] = {}
        if layout_name == LOGICAL_GROUP_BLOCK:
            plan = chunk_noise_layout(
                self.rng,
                n_steps=n_steps,
                n_rows=self.n_traj,
                noise_dim=int(self.model.noise_dim),
                points=self.rng_group_points,
                record=resolution,
            )
            if plan is not None:
                layout = plan
        else:
            resolution["layout"] = "step_trajectory"
            resolution["reason"] = "declared_step_trajectory"
        # What this chunk really used, kept on the advancer so the run metadata
        # can state the resolved physical layout, where the scale was applied
        # and — when the declared layout fell back — why.
        self.noise_layout_resolved = str(resolution.get("layout", "step_trajectory"))
        self.noise_layout_reason = str(resolution.get("reason", "declared"))
        self.noise_scale_execution = (
            "in_kernel" if (layout is not None and applies_scale) else "engine"
        )
        raw_noise: Any = None
        try:
            if layout is None:
                raw_noise = self.buf_cache.get(
                    (n_steps, self.n_traj, self.model.noise_dim), noise_dtype
                )
                draw_standard_normal_into(self.be, self.rng, raw_noise)
                dt_sqrt = self.be.asarray(self.dt**0.5, dtype=raw_noise.dtype)
                raw_noise *= dt_sqrt
            else:
                raw_noise = self.buf_cache.get((layout.n_elements,), noise_dtype)
                fill_logical_group_blocks(self.be, self.rng, raw_noise, layout)
                if applies_scale:
                    # Hand the fused entry the very scalar this path would
                    # have multiplied in: the entry applies it before the
                    # diffusion factor, in the same order, so every Wiener
                    # increment stays bit-identical.
                    layout = replace(layout, scale=float(self.dt**0.5))
                else:
                    dt_sqrt = self.be.asarray(self.dt**0.5, dtype=noise_dtype)
                    raw_noise *= dt_sqrt
            result = chunk_step(
                self.y,
                self.t,
                self.dt,
                self.model,
                raw_noise,
                self.be,
                n_steps=n_steps,
                save_offsets=tuple(int(offset) for offset in offsets),
                record_modes=self.record_modes,
                **({} if layout is None else {"noise_layout": layout}),
            )
        finally:
            if raw_noise is not None:
                self.buf_cache.put(raw_noise)
        self.y = result.final_state
        self.k = self.k + n_steps
        self.t = self.t0 + self.k * self.dt
        # One integration call is one boundary: the chunk's result is about to
        # be handed on, so its solve state is guarded here.  Nothing is
        # synchronized inside the chunk.
        self.guard_state(boundary=True)
        samples = result.saved_states
        if target is not None:
            if len(offsets):
                target[...] = samples
            return target
        return samples

    def _advance_stepwise(
        self,
        n_steps: int,
        offsets: tuple[int, ...] | list[int],
        n_saved: int,
        target: Any | None,
    ) -> Any:
        """Take fixed steps one at a time and fill the bounded save buffer."""
        assert self.rng is not None, "RNG not initialized"
        dest = target if target is not None else self._buffer(n_saved)
        noise_dtype = float
        if hasattr(self.y, "real") and hasattr(self.y.real, "dtype"):
            noise_dtype = self.y.real.dtype
        elif hasattr(self.y, "dtype"):
            noise_dtype = self.y.dtype
        step_noise_shape = (self.n_traj, self.model.noise_dim)
        columns = self.record_modes
        cursor = 0
        next_offset = int(offsets[0]) if n_saved else 0
        for step_index in range(1, n_steps + 1):
            raw_noise = self.buf_cache.get(step_noise_shape, noise_dtype)
            step_time = self.t0 + self.k * self.dt
            try:
                draw_standard_normal_into(self.be, self.rng, raw_noise)
                dt_sqrt = self.dt**0.5
                if hasattr(raw_noise, "dtype"):
                    dt_sqrt = self.be.asarray(dt_sqrt, dtype=raw_noise.dtype)
                raw_noise *= dt_sqrt
                dy = self.integrator.step(
                    self.y, step_time, self.dt, self.model, raw_noise, self.be
                )
            finally:
                self.buf_cache.put(raw_noise)
            self.y = self.y + dy
            self.k = self.k + 1
            # Floating time is always derived from the origin and the integer
            # step index, never accumulated, so the fused and the stepwise path
            # hand the integrator and observers bit-identical times.
            self.t = self.t0 + self.k * self.dt
            if cursor < n_saved and step_index == next_offset:
                dest[:, cursor, :] = self.y[:, list(columns)]
                cursor += 1
                next_offset = int(offsets[cursor]) if cursor < n_saved else 0
            # A chunk of fixed steps must not skip the guard steps: the state
            # guard fires at its own integer cadence, exactly as it did when
            # the loop advanced one step per iteration.  Between two cadence
            # steps the loop stays on the device.
            self.guard_state(boundary=False)
        return dest

    def guard_state(self, *, boundary: bool) -> None:
        """Guard the solve state of the batch, without a sync per step.

        The two criteria of the guard are not the same thing (see
        :class:`TrajectoryDivergenceError`):

        * a **non-finite solve state** fails the batch whether or not a
          physical bound is configured.  The device reduces the state to one
          boolean and only that scalar is read back, at a boundary that
          already consumes a result: ``boundary=True`` is one fused chunk
          (its result is about to be delivered), and a step-by-step run checks
          at the configured integer cadence and at its last step;
        * the optional physical bound ``max_state_norm`` is applied at its own
          integer cadence.  The fused chunk is clamped to that cadence by the
          caller, so the bound is never skipped either.

        ``state_check_interval_steps`` therefore also bounds how late a
        non-finite step state is caught on a step-by-step path; the fused path
        catches it at the end of the chunk that produced it.  The pass's own
        end is checked separately by :meth:`guard_termination`, because an
        online observer or an adaptive clock can end the pass between two
        cadence steps.
        """
        limit = self.state_norm_limit
        due = self.k >= self.next_state_check_step or self.k >= self.steps
        if limit is not None and due:
            _check_state_norm(self.y, self.t, limit)
        elif boundary or due:
            _check_state_finite(self.y, self.t)
        else:
            return
        self._state_checked_k = self.k
        if due:
            self.next_state_check_step = (
                self.k // self.state_check_interval + 1
            ) * self.state_check_interval

    @property
    def state_checked(self) -> bool:
        """Whether the state of the current step has been verified finite."""
        return self._state_checked_k == self.k

    def invalidate_state_check(self) -> None:
        """Require the next termination boundary to verify the state again."""
        self._state_checked_k = -1

    def guard_termination(self) -> None:
        """Verify the state that really ends the pass, whatever ends it.

        The routine cadence is coarser than the run itself can be: an online
        observer ends the batch at a step of its own cadence, and an adaptive
        pass ends on its physical clock after a number of accepted steps that
        is not its nominal step count.  The state at the *actual* termination
        boundary is the state the pass ends with, so its finiteness is
        verified here once when this step has not been verified already.  A
        fused chunk is verified at its own boundary and costs nothing here;
        the physical bound keeps its configured cadence.
        """
        if self._state_checked_k == self.k:
            return
        _check_state_finite(self.y, self.t)
        self._state_checked_k = self.k


def _grid_from_time(
    time: dict, *, t0: float, observation_t0: float, dt: float, steps: int
) -> tuple[SDETimeGrid, int]:
    """Build the integer grid of one pass from its parsed time spec."""
    del time
    observation_offset = (observation_t0 - t0) / dt
    warmup_steps = round(observation_offset)
    grid = SDETimeGrid(
        integration_t0=t0,
        observation_t0=observation_t0,
        integration_t1=t0 + steps * dt,
        dt=dt,
        total_steps=steps,
        warmup_steps=warmup_steps,
        observation_steps=steps - warmup_steps,
    )
    return grid, warmup_steps


def _select_rows(
    samples: Any, rows: tuple[int, ...] | None, start: int, stop: int
) -> Any:
    """Pick the rows of ``samples`` that belong to one logical sample grid."""
    if rows is None:
        return samples
    if not rows or stop <= start:
        return samples[:, :0, :]
    contiguous = len(rows) == stop - start and tuple(rows) == tuple(
        range(rows[0], rows[0] + len(rows))
    )
    if contiguous:
        return samples[:, rows[0] : rows[0] + len(rows), :]
    return samples[:, list(rows), :]


def _select_columns(samples: Any, columns: tuple[int, ...], width: int) -> Any:
    """Pick the saved-mode columns one record keeps out of the union block."""
    if tuple(columns) == tuple(range(int(width))):
        return samples
    return samples[:, :, list(columns)]


def _noise_layout_meta(advancer: Any) -> dict[str, Any] | None:
    """Return the physical noise layout one run really used, if it ran a chunk.

    ``declared`` is the provider's own declaration, ``resolved`` what the run
    read (a declared layout can fall back to the historical ``(C, B, Z)`` block
    when the group structure does not repeat per scan point),
    ``scale_execution`` where the ``sqrt(dt)`` scale was applied and ``reason``
    why the resolved layout was chosen.
    """
    if advancer.noise_layout_resolved is None:
        return None
    return {
        "declared": str(advancer.chunk_noise_capability[0]),
        "declared_scale_in_kernel": bool(advancer.chunk_noise_capability[1]),
        "resolved": advancer.noise_layout_resolved,
        "reason": advancer.noise_layout_reason,
        "scale_execution": advancer.noise_scale_execution,
    }


def run_sde(
    engine: Any,
    model: SDEModel,
    ic,
    time: dict,
    n_traj: int,
    solver: Integrator | None = None,
    backend: BackendBase | None = None,
    noise_spec: NoiseSpec | None = None,
    seed: int | None = None,
    master_seed: int | None = None,
    per_traj_seeds: list[int] | None = None,
    return_stride: int = 1,
    rng_stream: str = "per_trajectory",
    *,
    _progress_hook: Callable[[int, int, float, int, int], None] | None = None,
    progress_interval_seconds: float = 1.0,
    ic_index: int = 0,
    ic_total: int = 1,
    warmup_min_steps: int = 0,
    warmup_min_seconds: float = 0.0,
    rng: Any | None = None,
    rng_group_seeds: tuple[int, ...] | None = None,
    rng_group_size: int | None = None,
    rng_group_counts: tuple[int, ...] | None = None,
    rng_group_points: int = 1,
    observers: dict[str, Any] | None = None,
    output_stride: int | None = None,
    published_out: dict[str, Any] | None = None,
) -> TrajectorySet:
    """Run a multi-trajectory SDE simulation.

    This method implements the full simulation logic, including:
    - Backend and integrator resolution
    - State class resolution
    - RNG setup
    - Simulation loop with progress reporting
    - Result collection and packaging

    Note
    ----
    Backend pre-checks and RNG setup can be done by the scheduler
    before calling this method to provide better error messages.

    Parameters
    ----------
    engine : Engine
        Facade supplying the resolved configuration and plugin instances.
    model : SDEModel
        SDE model providing drift/diffusion and metadata
    ic : array-like
        Initial conditions
    time : dict
        Time spec with keys: t0 (optional integration start), dt, steps,
        and optional observation_start. Samples before observation_start
        are integrated but not retained.
    n_traj : int
        Number of trajectories
    solver : Integrator, optional
        Solver instance; overrides Engine default if provided
    backend : BackendBase, optional
        Backend instance; overrides Engine default if provided
    noise_spec : NoiseSpec, optional
        Unused; kept for signature compatibility with direct callers.
    seed : int, optional
        RNG seed
    master_seed : int, optional
        Master seed for per-trajectory streams
    per_traj_seeds : list[int], optional
        Explicit per-trajectory seeds
    return_stride : int
        Analysis sampling stride: decimation factor for returned TrajectorySet
    rng_stream : str
        RNG strategy: 'per_trajectory' or 'batched'
    progress_interval_seconds : float
        Minimum time between progress reports
    ic_index : int
        Current IC index (for progress reporting)
    ic_total : int
        Total IC count (for progress reporting)
    warmup_min_steps : int
        Minimum steps before ETA estimation
    warmup_min_seconds : float
        Minimum time before ETA estimation
    rng : any, optional
        Pre-configured RNG handle(s) (from scheduler)
    rng_group_seeds : tuple[int, ...], optional
        Stable per-group seeds covering the trajectory ensemble.
    rng_group_size : int, optional
        Number of adjacent trajectories driven by each grouped seed.
    rng_group_counts : tuple[int, ...], optional
        Explicit per-group trajectory counts when the last group is
        short; ``None`` derives uniform groups from ``rng_group_size``.
    rng_group_points : int
        Scan points whose rows the grouped seeds cover, in row order; the same
        group pattern repeats once per point. The fused chunk addressing reads
        a trajectory's logical group from it.
    observers : dict[str, Any], optional
        Online observers (SDEObserverProtocol) checked against the live
        state at their configured cadence. Observers never mutate the
        state or consume RNG; ``stop_batch`` truncates the output at the
        confirming check and ``fail_job`` raises ObserverTriggeredError.
    output_stride : int, optional
        Sampling stride of the published trajectory. It is independent of
        ``return_stride``: one integrator call returns the *union* of both
        sample grids and each grid reads its own rows.
    published_out : dict, optional
        When given and the output grid cannot be derived from the analysis
        record, the output-grid samples are written here (keys ``data``,
        ``dt``, ``modes``, ``valid_length``) instead of being resampled
        afterwards.

    Returns
    -------
    TrajectorySet
        The simulation result.

    """
    del noise_spec
    config = getattr(engine, "config", None)
    if config is not None:
        # The direct execution entry shares the planner's adaptive/output-grid
        # applicability check, so a job the planner refuses can never reach
        # the integrator by calling ``Engine.run_sde`` directly.
        integrator = solver or getattr(engine, "_default_integrator", None)
        supports_adaptive = getattr(integrator, "supports_adaptive_step", None)
        adaptive_active = bool(
            getattr(config, "adaptive", False)
            and callable(supports_adaptive)
            and supports_adaptive()
        )
        analysis_modes, _saved, output_modes = _mode_selection(config, model)
        output = getattr(config, "trajectory_output", None)
        requested_output_stride = (
            output_stride
            if output_stride is not None
            else (None if output is None else int(getattr(output, "stride", 0) or 0))
        )
        require_derivable_output_grid(
            adaptive=adaptive_active,
            analysis_stride=max(1, int(return_stride)),
            output_stride=requested_output_stride,
            analysis_modes=analysis_modes,
            output_modes=output_modes,
        )
    setup = _prepare_run(
        engine,
        model,
        ic,
        time,
        n_traj,
        solver=solver,
        backend=backend,
        seed=seed,
        master_seed=master_seed,
        per_traj_seeds=per_traj_seeds,
        rng_stream=rng_stream,
        rng=rng,
        rng_group_seeds=rng_group_seeds,
        rng_group_size=rng_group_size,
        rng_group_counts=rng_group_counts,
        observers=observers,
        rng_group_points=rng_group_points,
    )
    be = setup.be
    dt = setup.dt
    t0 = setup.t0
    observation_t0 = setup.observation_t0
    steps = setup.steps
    warmup_steps = setup.warmup_steps
    record_modes = setup.record_modes
    saved_modes = setup.saved_modes
    integrator = setup.integrator
    observer_items = setup.observer_items
    observer_intervals = setup.observer_intervals
    next_observe_step = setup.next_observe_step
    stop_observer = setup.stop_observer
    use_adaptive = setup.use_adaptive
    current_dt = setup.current_dt
    y = setup.y

    rs = max(1, int(return_stride))
    observation_steps = steps - warmup_steps
    time_grid, _ = _grid_from_time(
        time, t0=t0, observation_t0=observation_t0, dt=dt, steps=steps
    )
    schedule = SamplingSchedule(
        grid=time_grid,
        analysis_stride=rs,
        output_stride=None if output_stride is None else int(output_stride),
    )
    n_keep = schedule.analysis_count
    if n_keep != (observation_steps // rs) + 1:  # pragma: no cover - grid guard
        raise RuntimeError("analysis sample count disagrees with the integer grid")
    # The integrator returns the union of the modes analysis and the published
    # trajectory need. Each record keeps its own columns, mapped out of that
    # union; the initial state is indexed by *physical* mode.
    analysis_pick = mode_columns(saved_modes, record_modes)
    output_modes = setup.output_modes or (
        record_modes if published_out is not None else ()
    )
    output_pick = mode_columns(saved_modes, output_modes) if output_modes else ()
    out = be.empty((n_traj, n_keep, len(record_modes)), dtype=y.dtype)

    # The published trajectory keeps its own sampling grid and its own mode
    # selection. When its grid divides the analysis grid and its modes are part
    # of the analysis selection, the published product is a view of the
    # analysis record and nothing extra is kept; otherwise the same integrator
    # call serves both grids/mode sets and the output samples land in their own
    # buffer (§5.1).
    out_pub: Any | None = None
    publish_separately = False
    if schedule.output_stride is not None and published_out is not None:
        derivable = int(schedule.output_stride) % rs == 0 and set(output_modes) <= set(
            record_modes
        )
        publish_separately = not derivable
        if publish_separately:
            n_out = int(schedule.output_count or 0)
            out_pub = be.empty((n_traj, n_out, len(output_modes)), dtype=y.dtype)

    filled = 0
    published_filled = 0
    if warmup_steps == 0:
        out[:, 0, :] = y[:, list(record_modes)]
        filled = 1
        if out_pub is not None:
            out_pub[:, 0, :] = y[:, list(output_modes)]
            published_filled = 1

    # Progress tracking
    last_report_step = 0
    last_report_time = None
    start_time = _time.monotonic()
    next_report_time = start_time + max(0.1, float(progress_interval_seconds))
    s_ema = None
    alpha = 0.2
    warmup_time_thr = max(0.0, float(warmup_min_seconds))
    t_end = t0 + steps * dt

    advancer = _FixedStepAdvancer(setup)

    # A fixed-step run ends after its integer number of steps; an adaptive run
    # ends when its error-controlled clock reaches the integration end, so the
    # accepted-step counter is not its termination condition.
    while (
        advancer.t < t_end - 1e-12 if use_adaptive else advancer.k < steps
    ) and stop_observer is None:
        if use_adaptive:
            chunk = 1
        else:
            chunk = min(setup.chunk_limit, steps - advancer.k)
            if next_observe_step is not None:
                # Clamp fused chunks so they end exactly on the next due
                # observer check; cadence stays exact without sampling
                # inside a chunk.
                chunk = min(chunk, max(1, next_observe_step - advancer.k))
            if advancer.state_norm_limit is not None:
                # A fused chunk must end on the next configured norm check too,
                # so a mid-chunk escape is caught at its own integer step.
                chunk = min(chunk, max(1, advancer.next_state_check_step - advancer.k))
        k0 = advancer.k
        if use_adaptive:
            y_prev = advancer.y
            t_prev = advancer.t
            assert setup.adaptive_noise is not None
            y_next, t_next, next_dt, error = integrator.step_adaptive(
                advancer.y,
                advancer.t,
                current_dt,
                setup.adaptive_tol,
                model,
                setup.adaptive_noise,
                be,
                setup.adaptive_rng,
            )
            del error
            advancer.y = y_next
            advancer.t = float(t_next)
            current_dt = float(next_dt)
            advancer.k = k0 + 1
            # An adaptive step is one step: the guard follows its integer
            # cadence and the last step, never a synchronization per step.
            advancer.guard_state(boundary=False)
            # Under adaptive stepping the step grid is error-controlled rather
            # than integer, so a due sample is interpolated at its physical time.
            while filled < n_keep:
                target_time = observation_t0 + filled * rs * dt
                if advancer.t < target_time - 1e-12:
                    break
                y_interp = setup.buf_cache.get(
                    (n_traj, model.n_modes), advancer.y.dtype
                )
                try:
                    if advancer.t > t_prev + 1e-12:
                        frac = (target_time - t_prev) / (advancer.t - t_prev)
                        frac = max(0.0, min(1.0, frac))
                        y_interp[...] = y_prev + (advancer.y - y_prev) * frac
                    else:
                        y_interp[...] = advancer.y
                    out[:, filled, :] = y_interp[:, list(record_modes)]
                    filled += 1
                finally:
                    setup.buf_cache.put(y_interp)
        else:
            k1 = k0 + chunk
            sampling: ChunkSampling = schedule.chunk_sampling(k0, k1)
            samples = advancer.advance(chunk, sampling.offsets)
            analysis_start, analysis_stop = sampling.analysis_range
            if analysis_stop > analysis_start:
                rows = _select_rows(
                    samples, sampling.analysis_rows, analysis_start, analysis_stop
                )
                rows = _select_columns(rows, analysis_pick, len(saved_modes))
                out[:, analysis_start:analysis_stop, :] = rows
                filled = analysis_stop
            if out_pub is not None and sampling.output_range is not None:
                output_start, output_stop = sampling.output_range
                if output_stop > output_start:
                    rows = _select_rows(
                        samples, sampling.output_rows, output_start, output_stop
                    )
                    rows = _select_columns(rows, output_pick, len(saved_modes))
                    out_pub[:, output_start:output_stop, :] = rows
                    published_filled = output_stop

        y = advancer.y
        k = advancer.k
        t = advancer.t

        # Online observers run on their due steps (including chunk
        # boundaries); actions are fail_job > stop_batch > record.
        if observer_items and next_observe_step is not None and k >= next_observe_step:
            stop_observer = _handle_observer_actions(observer_items, y, t, k)
            next_observe_step = min(
                (k // interval + 1) * interval for interval in observer_intervals
            )

        # Progress reporting
        if _progress_hook is not None:
            now = _time.monotonic()
            if now >= next_report_time:
                progress = (t - t0) / (t_end - t0)
                progress = max(0.0, min(1.0, progress))

                steps_delta = k - last_report_step
                if steps_delta > 0:
                    dt_wall = now - (
                        last_report_time if last_report_time else start_time
                    )
                    s_inst = dt_wall / steps_delta
                    s_ema = (
                        s_inst
                        if s_ema is None
                        else alpha * s_inst + (1.0 - alpha) * s_ema
                    )

                last_report_step = k
                last_report_time = now
                next_report_time = now + max(0.1, float(progress_interval_seconds))

                elapsed = now - start_time
                eta = float("nan")
                # Ensure progress is float
                progress = float(progress)
                if progress > 0 and elapsed >= warmup_time_thr:
                    eta = elapsed / progress * (1 - progress)

                try:
                    _progress_hook(
                        int(progress * steps), steps, eta, ic_index, ic_total
                    )
                except Exception:
                    pass
    # The pass ends here whether its nominal step count was reached, an online
    # observer stopped the batch at its own cadence or an adaptive clock
    # reached the integration end: the state it ends with is verified before
    # anything is trimmed or returned.
    advancer.guard_termination()
    if stop_observer is None and filled != n_keep:
        raise RuntimeError(f"SDE observation saved {filled} samples, expected {n_keep}")
    if out_pub is not None and stop_observer is None:
        expected_output = int(out_pub.shape[1])
        if published_filled != expected_output:
            raise RuntimeError(
                f"SDE published trajectory saved {published_filled} samples, "
                f"expected {expected_output}"
            )
    if stop_observer is not None and filled < n_keep:
        out = out[:, :filled]
    if out_pub is not None and published_out is not None:
        # An early stop publishes exactly the prefix that was really written;
        # the expected-count assertion above guarantees the full record on a
        # normal completion.
        if stop_observer is not None and published_filled < out_pub.shape[1]:
            out_pub = out_pub[:, :published_filled]
        published_out.update(
            {
                "data": out_pub,
                "t0": observation_t0,
                "dt": dt * int(schedule.output_stride or 1),
                "mode_indices": [int(mode) for mode in output_modes],
                "valid_length": np.full(
                    (n_traj,), int(out_pub.shape[1]), dtype=np.int64
                ),
            }
        )

    meta: dict[str, Any] = {
        "mode_indices": list(record_modes),
        "analysis_stride": rs,
        "integration_t0": t0,
        "observation_t0": observation_t0,
        "integration_t1": t_end,
        "warmup_steps": warmup_steps,
    }
    if schedule.output_stride is not None and not publish_separately:
        meta["published_from_record"] = True
    if stop_observer is not None:
        meta.update(
            {
                "stopped_early": True,
                "stop_reason": f"observer:{stop_observer}",
                "effective_steps": advancer.k,
            }
        )
    if observer_items:
        observer_payloads: dict[str, Any] = {}
        for name, observer in observer_items:
            observer.note_end_of_run(float(advancer.t), advancer.k)
            observer_payloads[name] = observer.finalize()
        meta["observers"] = observer_payloads
    noise_layout = _noise_layout_meta(advancer)
    if noise_layout is not None:
        meta["noise_layout"] = noise_layout

    return TrajectorySet(
        data=out,
        t0=observation_t0,
        dt=dt * rs,
        meta=meta,
    )


@dataclass(frozen=True)
class StreamedRun:
    """Outcome of one time-streamed integration pass.

    No trajectory record comes back: the samples of every chunk went to the
    time consumers, which returned their own small products.
    """

    products: dict[str, list[dict[str, Any]]]
    observer_payloads: dict[str, Any]
    meta: dict[str, Any]
    valid_samples: int
    stopped_early: bool
    effective_steps: int


def run_sde_streamed(
    engine: Any,
    model: SDEModel,
    ic,
    time: dict,
    n_traj: int,
    *,
    schedule: SamplingSchedule,
    chunk_steps: int,
    consumers: Any,
    point_count: int = 1,
    n_traj_per_point: int | None = None,
    trajectory_start: int = 0,
    cancellation: Any | None = None,
    solver: Integrator | None = None,
    backend: BackendBase | None = None,
    seed: int | None = None,
    master_seed: int | None = None,
    per_traj_seeds: list[int] | None = None,
    rng_stream: str = "per_trajectory",
    _progress_hook: Callable[[int, int, float, int, int], None] | None = None,
    progress_interval_seconds: float = 1.0,
    ic_index: int = 0,
    ic_total: int = 1,
    warmup_min_steps: int = 0,
    warmup_min_seconds: float = 0.0,
    rng: Any | None = None,
    rng_group_seeds: tuple[int, ...] | None = None,
    rng_group_size: int | None = None,
    rng_group_counts: tuple[int, ...] | None = None,
    observers: dict[str, Any] | None = None,
    resume: dict[str, Any] | None = None,
    snapshot_sink: Any | None = None,
) -> StreamedRun:
    """Run one pass and deliver the record to time consumers chunk by chunk.

    The physical advancement, the RNG stream, the observer cadence and the
    safety guards are identical to :func:`run_sde`; only the destination of the
    samples differs. No whole-record buffer exists here: the working set is one
    chunk of samples plus the bounded cross-chunk state of every consumer.

    ``schedule`` fixes the analysis sampling grid and the chunk boundaries;
    ``chunk_steps`` is the plan's integration-call budget. A non-fused
    integrator collects the samples of a chunk in a bounded buffer before they
    are delivered, so analysis granularity never changes the integration call
    boundary and the observer cadence is not used as an analysis trigger.

    ``resume`` is the integration state of a time-level snapshot (§10): the
    physical step, the state, the RNG handles, the observers, the sample
    cursors and the stop state of an interrupted batch. The pass then continues
    at that boundary instead of integrating from step zero; the consumer states
    are restored by the caller, which owns the schedule. ``snapshot_sink`` is
    asked at every chunk boundary whether a snapshot is due and receives the
    integration state of that boundary *after* every consumer processed the
    chunk and every transform delivered its views.

    The pass is synchronous on a single stream, so a boundary snapshot observes
    a completed forward step; a backend whose device work is asynchronous
    materializes the state before it is committed.
    """
    del warmup_min_steps
    setup = _prepare_run(
        engine,
        model,
        ic,
        time,
        n_traj,
        solver=solver,
        backend=backend,
        seed=seed,
        master_seed=master_seed,
        per_traj_seeds=per_traj_seeds,
        rng_stream=rng_stream,
        rng=rng,
        rng_group_seeds=rng_group_seeds,
        rng_group_size=rng_group_size,
        rng_group_counts=rng_group_counts,
        observers=observers,
        chunk_limit=max(1, int(chunk_steps)),
        chunked=True,
        # The grouped seeds cover the tile point-major: point p owns rows
        # [p * n_traj_per_point, (p + 1) * n_traj_per_point).
        rng_group_points=max(1, int(point_count)),
    )
    be = setup.be
    dt = setup.dt
    t0 = setup.t0
    observation_t0 = setup.observation_t0
    steps = setup.steps
    warmup_steps = setup.warmup_steps
    record_modes = setup.record_modes
    saved_modes = setup.saved_modes
    analysis_pick = mode_columns(saved_modes, record_modes)
    observer_items = setup.observer_items
    observer_intervals = setup.observer_intervals
    next_observe_step = setup.next_observe_step
    stop_observer = setup.stop_observer
    config = setup.config
    analysis_stride = int(schedule.analysis_stride)
    sample_dt = dt * analysis_stride

    point_count = max(1, int(point_count))
    if n_traj_per_point is None:
        if int(n_traj) % point_count:
            raise ValueError(
                f"{n_traj} trajectories do not divide into {point_count} scan points"
            )
        n_traj_per_point = int(n_traj) // point_count
    n_traj_per_point = int(n_traj_per_point)
    if n_traj_per_point * point_count != int(n_traj):
        raise ValueError(
            f"{point_count} scan points x {n_traj_per_point} trajectories do "
            f"not match the fused ensemble of {n_traj}"
        )
    advancer = _FixedStepAdvancer(setup)
    stream_dtype = getattr(consumers, "require_stream_dtype", None)
    if callable(stream_dtype):
        # The record of this pass carries the state dtype (a real initial
        # condition stays real on a complex backend), so the prepared kernels
        # are checked against it before the first sample is delivered.
        stream_dtype(advancer.y.dtype)
    start_time = _time.monotonic()
    next_report_time = start_time + max(0.1, float(progress_interval_seconds))
    warmup_time_thr = max(0.0, float(warmup_min_seconds))
    t_end = t0 + steps * dt
    last_report_step = 0
    last_report_time = None
    s_ema = None
    alpha = 0.2

    valid_samples = 0
    sequence = 0
    initial_delivered = False
    resume_state = None
    if resume is not None:
        resume_state = _apply_resume(
            setup,
            advancer,
            resume,
            n_traj=int(n_traj),
            n_traj_per_point=int(n_traj_per_point),
            point_count=int(point_count),
            steps=int(steps),
        )
        valid_samples = resume_state["valid_samples"]
        sequence = resume_state["sequence"]
        initial_delivered = resume_state["initial_delivered"]
        next_observe_step = resume_state["next_observe_step"]
        stop_observer = resume_state["stop_observer"]

    def _deliver(
        samples: Any,
        *,
        step_range: tuple[int, int],
        sample_start: int,
        sample_stop: int,
        final: bool,
    ) -> None:
        nonlocal sequence
        if sample_stop <= sample_start:
            return
        end = TimeChunkEnd(
            final=final,
            stopped_early=final and stop_observer is not None,
            stop_reason=None if stop_observer is None else f"observer:{stop_observer}",
            steps_completed=int(advancer.k),
            total_steps=int(steps),
            valid_samples=int(sample_stop),
        )
        # The fused trajectory array is point-major: every scan point of the
        # tile owns a contiguous block of rows. One descriptor carries the
        # borrowed tile view (never a copy) to the scheduler, which maps the
        # tile-local rows to absolute scan points and delivers one batched call
        # per root plugin or the original per-point chunks for the branches
        # that cannot batch. ``point_indices`` are tile-local rows; the
        # scheduler hands the plugin absolute indices.
        if hasattr(consumers, "consume_tile"):
            tile_chunk = TimeTileChunk(
                samples=samples,
                modes=record_modes,
                columns=tuple(range(len(record_modes))),
                source_modes=record_modes,
                point_indices=tuple(range(point_count)),
                sample_start=int(sample_start),
                sample_stop=int(sample_stop),
                t0=t0 + (warmup_steps + int(sample_start) * analysis_stride) * dt,
                dt=sample_dt,
                valid_length=int(sample_stop - sample_start),
                end=end,
                sequence=sequence,
                trajectory_start=int(trajectory_start),
                step_range=step_range,
            )
            consumers.consume_tile(tile_chunk)
        else:
            for point in range(point_count):
                first = point * n_traj_per_point
                view = samples[first : first + n_traj_per_point]
                chunk = TimeChunk(
                    samples=view,
                    modes=record_modes,
                    sample_start=int(sample_start),
                    sample_stop=int(sample_stop),
                    t0=t0 + (warmup_steps + int(sample_start) * analysis_stride) * dt,
                    dt=sample_dt,
                    valid_length=int(sample_stop - sample_start),
                    end=end,
                    sequence=sequence,
                    point_index=point,
                    trajectory_start=int(trajectory_start),
                    step_range=step_range,
                )
                consumers.consume(chunk)
        sequence += 1

    # The initial state is observation sample x[0] when the run has no
    # warm-up; with a warm-up the first observation sample is reached by
    # integrating to W. A restored stream that already delivered it must not
    # deliver it twice: the consumers carry the sample in their state.
    if cancellation is not None:
        cancellation.raise_if_cancelled()
    if warmup_steps == 0 and not initial_delivered:
        initial = advancer.y[:, None, :][:, :, list(record_modes)]
        _deliver(
            initial,
            step_range=(0, 0),
            sample_start=0,
            sample_stop=1,
            final=steps == 0,
        )
        valid_samples = 1
        initial_delivered = True

    while advancer.k < steps and stop_observer is None:
        if cancellation is not None:
            # A safe boundary is every chunk, whether or not the chunk carries
            # a sample: an observer-only or warm-up-heavy stream must stay
            # cancellable where no consumer is ever called.
            cancellation.raise_if_cancelled()
        k0 = advancer.k
        chunk = min(setup.chunk_limit, steps - k0)
        if next_observe_step is not None:
            chunk = min(chunk, max(1, next_observe_step - k0))
        if advancer.state_norm_limit is not None:
            # The next configured norm check bounds the fused chunk exactly as
            # the observer cadence does, so a mid-chunk escape is never skipped.
            chunk = min(chunk, max(1, advancer.next_state_check_step - k0))
        k1 = k0 + chunk
        sampling = schedule.chunk_sampling(k0, k1)
        samples = advancer.advance(chunk, sampling.offsets)
        analysis_start, analysis_stop = sampling.analysis_range
        stopped = False
        if (
            observer_items
            and next_observe_step is not None
            and advancer.k >= next_observe_step
        ):
            stop_observer = _handle_observer_actions(
                observer_items, advancer.y, advancer.t, advancer.k
            )
            next_observe_step = min(
                (advancer.k // interval + 1) * interval
                for interval in observer_intervals
            )
            stopped = stop_observer is not None
        final = stopped or advancer.k >= steps
        if final:
            # The stream delivers its last chunk now: the state that ended the
            # pass is verified before anything reaches a consumer, whichever
            # of the nominal end, an observer or the physical clock ended it.
            advancer.guard_termination()
        rows = _select_rows(
            samples, sampling.analysis_rows, analysis_start, analysis_stop
        )
        rows = _select_columns(rows, analysis_pick, len(saved_modes))
        _deliver(
            rows,
            step_range=(k0, k1),
            sample_start=analysis_start,
            sample_stop=analysis_stop,
            final=final,
        )
        valid_samples = max(valid_samples, int(analysis_stop))
        # The block is borrowed from the fused kernel's save buffer and every
        # consumer may read it only until this delivery returns, so the call
        # boundary is where the loop stops referring to it. Dropping the two
        # names here frees the block before the next ``advance`` allocates one
        # of another shape: a warm-up remainder, a tail block or a chunk-size
        # change would otherwise hold two full sample blocks at once, because
        # the allocator keeps a block alive as long as the loop's names do.
        del samples, rows
        if (
            snapshot_sink is not None
            and not final
            and stop_observer is None
            and snapshot_sink.due(advancer.k)
        ):
            # A safe boundary (§10): the chunk has been integrated, every
            # consumer processed it in order and every transform handed its
            # views downstream; the next chunk has not started. The state is
            # materialized on the host, which on an asynchronous backend also
            # waits for the forward step to complete.
            snapshot_sink.capture(
                _integration_snapshot(
                    setup,
                    advancer,
                    valid_samples=int(valid_samples),
                    sequence=int(sequence),
                    initial_delivered=bool(initial_delivered),
                    next_observe_step=next_observe_step,
                    stop_observer=stop_observer,
                    chunk_limit=int(setup.chunk_limit),
                )
            )

        if _progress_hook is not None:
            now = _time.monotonic()
            if now >= next_report_time:
                progress = (advancer.t - t0) / (t_end - t0)
                progress = max(0.0, min(1.0, progress))
                k = advancer.k
                steps_delta = k - last_report_step
                if steps_delta > 0:
                    dt_wall = now - (
                        last_report_time if last_report_time else start_time
                    )
                    s_inst = dt_wall / steps_delta
                    s_ema = (
                        s_inst
                        if s_ema is None
                        else alpha * s_inst + (1.0 - alpha) * s_ema
                    )
                last_report_step = k
                last_report_time = now
                next_report_time = now + max(0.1, float(progress_interval_seconds))
                elapsed = now - start_time
                eta = float("nan")
                progress = float(progress)
                if progress > 0 and elapsed >= warmup_time_thr:
                    eta = elapsed / progress * (1 - progress)
                try:
                    _progress_hook(
                        int(progress * steps), steps, eta, ic_index, ic_total
                    )
                except Exception:
                    pass

    # A stream that never entered its loop (its first state already ended it)
    # ends on the same boundary: the state it finalizes with is verified
    # before the consumers finalize their products.
    advancer.guard_termination()
    end = TimeChunkEnd(
        final=True,
        stopped_early=stop_observer is not None,
        stop_reason=None if stop_observer is None else f"observer:{stop_observer}",
        steps_completed=int(advancer.k),
        total_steps=int(steps),
        valid_samples=int(valid_samples),
    )
    products = consumers.finalize(end)

    meta: dict[str, Any] = {
        "mode_indices": list(record_modes),
        "analysis_stride": analysis_stride,
        "integration_t0": t0,
        "observation_t0": observation_t0,
        "integration_t1": t_end,
        "warmup_steps": warmup_steps,
        "time_chunk_steps": int(setup.chunk_limit),
        "time_chunk_count": int(sequence),
        "sample_dt": sample_dt,
    }
    if stop_observer is not None:
        meta.update(
            {
                "stopped_early": True,
                "stop_reason": f"observer:{stop_observer}",
                "effective_steps": advancer.k,
            }
        )
    observer_payloads: dict[str, Any] = {}
    if observer_items:
        for name, observer in observer_items:
            observer.note_end_of_run(float(advancer.t), advancer.k)
            observer_payloads[name] = observer.finalize()
    noise_layout = _noise_layout_meta(advancer)
    if noise_layout is not None:
        meta["noise_layout"] = noise_layout
    del be, config
    return StreamedRun(
        products=products,
        observer_payloads=observer_payloads,
        meta=meta,
        valid_samples=int(valid_samples),
        stopped_early=stop_observer is not None,
        effective_steps=int(advancer.k),
    )


def _rng_handles(rng: Any) -> tuple[Any, ...]:
    """Return the individual generator handles behind an RNG container."""
    handles = getattr(rng, "handles", None)
    if handles is not None:
        return tuple(handles)
    if isinstance(rng, (list, tuple)):
        return tuple(rng)
    return (rng,)


def _integration_snapshot(
    setup: _RunSetup,
    advancer: _FixedStepAdvancer,
    *,
    valid_samples: int,
    sequence: int,
    initial_delivered: bool,
    next_observe_step: int | None,
    stop_observer: str | None,
    chunk_limit: int,
) -> dict[str, Any]:
    """Collect the integration state of one safe boundary (§10 point 3).

    The snapshot carries the physical step, the state, every RNG handle state,
    the observer states, both sample cursors (the analysis cursor is the valid
    sample count; the V1 streamed path publishes no trajectory record, so the
    output cursor is empty), whether the initial sample was already delivered,
    the stop state and the effective length. Every array is materialized on the
    host, so nothing device-bound reaches the checkpoint.

    A step-by-step chunk does not verify its state at its own end, so the state
    about to be committed is verified here on the host copy that the snapshot
    materializes anyway: no checkpoint is committed from a non-finite state,
    and a fused chunk, whose state was verified at its boundary, is not read
    twice for it.
    """
    backend = setup.be
    state = np.array(convert_to_numpy(advancer.y), copy=True)
    if not advancer.state_checked and not bool(np.isfinite(state).all()):
        _raise_non_finite_state(float(advancer.t))
    return {
        "step": int(advancer.k),
        "t": float(advancer.t),
        "y": state,
        "y_dtype": str(setup.y.dtype),
        "next_state_check_step": int(advancer.next_state_check_step),
        "valid_samples": int(valid_samples),
        "sequence": int(sequence),
        "initial_delivered": bool(initial_delivered),
        "next_observe_step": (
            None if next_observe_step is None else int(next_observe_step)
        ),
        "stop_observer": stop_observer,
        "steps": int(setup.steps),
        "warmup_steps": int(setup.warmup_steps),
        "chunk_limit": int(chunk_limit),
        "analysis_cursor": int(valid_samples),
        "output_cursor": None,
        "rng": {
            "handles": [
                export_rng_state(backend, handle).to_dict()
                for handle in _rng_handles(advancer.rng)
            ]
        },
        "observers": {
            name: observer.export_state() for name, observer in setup.observer_items
        },
    }


def _apply_resume(
    setup: _RunSetup,
    advancer: _FixedStepAdvancer,
    resume: dict[str, Any],
    *,
    n_traj: int,
    n_traj_per_point: int,
    point_count: int,
    steps: int,
) -> dict[str, Any]:
    """Adopt a time-level integration snapshot (§10) and return its cursors.

    The restored state is validated against the run that is about to continue:
    the state shape and dtype, the trajectory count, the RNG handle count and
    algorithm and the observer set must match the freshly prepared setup. A
    snapshot of another ensemble or another plugin set is refused instead of
    being integrated into a different stream.
    """
    if not isinstance(resume, Mapping):
        raise SdeCheckpointIncompatibleError(
            "the time snapshot carries no integration record"
        )
    backend = setup.be
    step = int(resume["step"])
    if not 0 <= step <= int(steps):
        raise SdeCheckpointIncompatibleError(
            f"the time snapshot was taken at integration step {step}, outside "
            f"the {int(steps)} step(s) of this run"
        )
    if stop_observer := resume.get("stop_observer"):
        raise SdeCheckpointIncompatibleError(
            f"the time snapshot was taken after observer {stop_observer!r} "
            "ended the batch; a finished stream has nothing left to resume"
        )
    state = _state_on_backend(backend, resume["y"], resume["y_dtype"])
    expected_shape = (int(n_traj), int(setup.model.n_modes))
    if tuple(state.shape) != expected_shape:
        raise SdeCheckpointIncompatibleError(
            f"the time snapshot holds a state of shape {tuple(state.shape)} but "
            f"this run integrates {expected_shape}"
        )
    advancer.y = state
    setup.y = state
    advancer.k = step
    advancer.t = setup.t0 + step * setup.dt
    advancer.next_state_check_step = int(resume["next_state_check_step"])
    # The restored state is a snapshot's state, not one this pass solved and
    # verified: the pass verifies it again at its termination boundary.
    advancer.invalidate_state_check()
    handles = _rng_handles(advancer.rng)
    saved_handles = list(resume["rng"]["handles"])
    if len(saved_handles) != len(handles):
        raise SdeCheckpointIncompatibleError(
            f"the time snapshot holds {len(saved_handles)} RNG handle state(s) "
            f"but this run derives {len(handles)}"
        )
    for handle, saved in zip(handles, saved_handles, strict=True):
        restore_rng_state(backend, handle, RngState.from_dict(saved))
    saved_observers = resume.get("observers") or {}
    if set(saved_observers) != {name for name, _ in setup.observer_items}:
        raise SdeCheckpointIncompatibleError(
            f"the time snapshot holds observer state for "
            f"{sorted(saved_observers)} but this run configures "
            f"{sorted(name for name, _ in setup.observer_items)}"
        )
    for name, observer in setup.observer_items:
        observer.import_state(saved_observers[name])
    valid_samples = int(resume["valid_samples"])
    if valid_samples > int(setup.steps) + 1:
        raise SdeCheckpointIncompatibleError(
            f"the time snapshot reports {valid_samples} delivered sample(s) for "
            f"a run of {int(setup.steps)} step(s)"
        )
    return {
        "valid_samples": valid_samples,
        "sequence": int(resume["sequence"]),
        "initial_delivered": bool(resume["initial_delivered"]),
        "next_observe_step": (
            None
            if resume.get("next_observe_step") is None
            else int(resume["next_observe_step"])
        ),
        "stop_observer": None,
    }


def _state_on_backend(backend: Any, value: Any, dtype: str) -> Any:
    """Place a host snapshot array onto the backend with its recorded dtype."""
    return backend.asarray(np.asarray(value), dtype=np.dtype(dtype))


def _max_state_norm(y: Any) -> float:
    """Return the largest row norm of one state as a host float.

    The reduction runs on the device; only the scalar crosses back, so the
    caller pays one synchronization at the boundary that consumes it and never
    one per integration step.  This is the *physical* criterion: it measures
    the norm the bound is stated in, and a state whose square exceeds the
    dtype range is reported as non-finite here, which fails the bound anyway.
    """
    xp = get_xp(y)
    squared_norm = xp.sum(xp.abs(y) ** 2, axis=-1)
    return float(np.asarray(convert_to_numpy(xp.sqrt(xp.max(squared_norm)))).item())


def _raise_non_finite_state(t: float) -> None:
    """Fail the batch for a non-finite solve state at time ``t``."""
    raise TrajectoryDivergenceError(
        "SDE solve produced a non-finite state at "
        f"t={t:.9g}. No downstream analysis was produced because the trajectory "
        "ensemble is not finite."
    )


def _check_state_finite(y: Any, t: float) -> None:
    """Fail when the solve state is not finite, whatever the bound is.

    A non-finite state means the solve failed (the pivoted fallback divided by
    a vanishing element, or the state overflowed).  Every later state and every
    sample of the batch inherits it, so the batch fails here instead of
    publishing products computed from it.  This criterion is independent of
    ``max_state_norm``: it holds when no physical bound is configured.  A
    ``NaN`` in a statistic is not covered by it — an undefined statistic is
    allowed to be ``NaN``.

    The criterion is finiteness only: the device reduces the state to one
    boolean (``isfinite``) and only that flag is read back, so a finite state
    whose squared norm would overflow the real dtype range is still finite
    here.  The physical magnitude is the bound's criterion, not this one.
    """
    xp = get_xp(y)
    if not bool(np.asarray(convert_to_numpy(xp.isfinite(y).all())).item()):
        _raise_non_finite_state(t)


def _check_state_norm(y: Any, t: float, limit: float) -> None:
    """Fail before downstream analysis when a trajectory has escaped."""
    max_norm = _max_state_norm(y)
    if not np.isfinite(max_norm) or max_norm > limit:
        raise TrajectoryDivergenceError(
            "SDE trajectory escaped the configured state bound at "
            f"t={t:.9g}: max ||y||={max_norm:.9g}, limit={limit:.9g}. "
            "No downstream analysis was produced because the trajectory "
            "ensemble is not stationary within the requested observation window."
        )


def _handle_observer_actions(
    observer_items: list[tuple[str, Any]],
    y: Any,
    t: float,
    step: int,
) -> str | None:
    """Run one observer round and apply whole-batch control-flow actions.

    Every observer sees the state even when another one requests an
    action. ``fail_job`` raises ObserverTriggeredError; the first
    ``stop_batch`` requester is returned so the caller can stop the loop.
    """
    decisions = [
        (name, observer.observe(y, t, step)) for name, observer in observer_items
    ]
    failures = [
        (name, decision)
        for name, decision in decisions
        if decision is not None and decision.action == "fail_job"
    ]
    if failures:
        raise _observer_fail_job_error(failures, t, step)
    stops = [
        name
        for name, decision in decisions
        if decision is not None and decision.action == "stop_batch"
    ]
    return stops[0] if stops else None


def _observer_fail_job_error(
    failures: list[tuple[str, ObserverDecision]],
    t: float,
    step: int,
) -> ObserverTriggeredError:
    """Build a generic error from plugin-owned failure details."""
    details: dict[str, Any] = {}
    parts: list[str] = []
    for name, decision in failures:
        details[name] = dict(decision.details)
        parts.append(f"observer {name!r}: {decision.message}")
    message = (
        f"SDE observer fail_job action triggered at t={float(t):.9g} "
        f"(step {int(step)}): " + "; ".join(parts)
    )
    return ObserverTriggeredError(
        message, {"time": float(t), "step": int(step), "observers": details}
    )


@dataclass(frozen=True)
class SimulatedRun:
    """In-memory outcome of one integration pass, before typed products.

    Analysers never run inside the integration pass: the trajectory feeds
    the typed product graph as the ``trajectories`` product, and observer
    payloads ride along separately so they survive trajectory retention
    choices. This is engine-internal — it is never persisted or returned
    from the plugin boundary.
    """

    trajectory: TrajectorySet
    meta: dict[str, Any]
    observer_payloads: dict[str, Any]
    #: Output-grid trajectory, present only when the published trajectory
    #: samples a grid the analysis record cannot be resampled onto.
    published: TrajectorySet | None = None


def run_simulate(
    engine: Any,
    data: Any | None,
    *,
    reporter: Any | None = None,
    context: Any | None = None,
    scan_tile: Any | None = None,
    rng_group_seeds: tuple[int, ...] | None = None,
    rng_group_size: int | None = None,
    rng_group_counts: tuple[int, ...] | None = None,
    observers: dict[str, Any] | None = None,
    progress_offset: int = 0,
    progress_scale: int | None = None,
    progress_total: int | None = None,
    progress_label: str | None = None,
) -> SimulatedRun:
    """Execute one SDE integration pass; analysers never run here.

    The trajectory always comes back retained: whether it is published
    as a product is decided by the typed graph/merge layer above, never
    inside the integration pass.
    """
    assert engine.config is not None

    if observers is None:
        observers = engine._normalised_observers()

    model = engine._required_model()

    time_grid = resolve_time_grid(
        t0=engine.config.t0,
        t1=engine.config.t1,
        dt=engine.config.dt,
    )
    time_cfg = {
        "t0": time_grid.integration_t0,
        "observation_start": time_grid.observation_t0,
        "dt": engine.config.dt,
        "steps": time_grid.total_steps,
    }
    if progress_scale is None:
        progress_scale = int(engine.config.n_traj)
    effective_progress_total = (
        progress_total
        if progress_total is not None
        else progress_offset + progress_scale * time_cfg["steps"]
    )

    ic = engine.config.ic
    if ic is None:
        if hasattr(model, "default_ic"):
            ic = model.default_ic
        elif data is not None:
            ic = data
        else:
            raise RuntimeError("No IC provided.")

    # Adapt the integration loop's counters to structured, monotonic work.
    progress_hook = None
    if reporter is not None:

        def _sde_cb(
            k: int, steps: int, eta: float, ic_index: int, ic_total: int
        ) -> None:
            del eta
            prefix = f"{progress_label} | " if progress_label else ""
            msg = f"{prefix}Traj {ic_index + 1}/{ic_total} | Step {k}/{steps}"
            stage = "warmup" if k < time_grid.warmup_steps else "sampling"
            metadata: dict[str, Any] = {
                "ic_index": ic_index,
                "ic_total": ic_total,
            }
            if context is not None:
                context_metadata = getattr(context, "metadata", {})
                scan_summary = context_metadata.get("scan_summary")
                if scan_summary is not None:
                    metadata["scan_summary"] = scan_summary
            reporter.update(
                completed=progress_offset + progress_scale * k,
                total=effective_progress_total,
                unit="trajectory-step",
                stage=stage,
                message=msg,
                metadata=metadata,
            )

        progress_hook = _sde_cb

    output = getattr(engine.config, "trajectory_output", None)
    published_out: dict[str, Any] | None = {} if output is not None else None
    traj_set: TrajectorySet = run_sde(
        engine,
        model=model,
        ic=ic,
        time=time_cfg,
        n_traj=engine.config.n_traj,
        seed=engine.config.seed,
        return_stride=engine.config.analysis_stride,
        _progress_hook=progress_hook,
        rng_group_seeds=rng_group_seeds,
        rng_group_size=rng_group_size,
        rng_group_counts=rng_group_counts,
        observers=observers,
        output_stride=None if output is None else int(output.stride),
        published_out=published_out,
        rng_group_points=max(
            1,
            1 if scan_tile is None else int(getattr(scan_tile, "count", 1)),
        ),
    )
    published: TrajectorySet | None = None
    if published_out:
        published = TrajectorySet(
            data=published_out["data"],
            t0=float(published_out["t0"]),
            dt=float(published_out["dt"]),
            meta={
                "mode_indices": list(published_out["mode_indices"]),
                "valid_length": published_out["valid_length"],
            },
        )
    # Lift observer payloads out of the trajectory metadata immediately so
    # they ride along independently of trajectory retention choices in the
    # typed product layer. They intentionally do not participate in the
    # keep/drop decision: a record-only observer must not change retention.
    observer_results: dict[str, Any] = dict(traj_set.meta.pop("observers", {}))
    n_scan = 1 if scan_tile is None else int(scan_tile.count)
    if n_scan < 1:
        n_scan = 1
    if n_scan > 1 and observer_results:
        if int(engine.config.n_traj) % n_scan:
            raise ValueError(
                f"Observer ensemble has {engine.config.n_traj} trajectories, "
                f"not divisible by scan count {n_scan}"
            )
        group_size = int(engine.config.n_traj) // n_scan
        observer_instances = observers or engine._normalised_observers()
        observer_results = {
            name: observer_instances[name].split_payload(payload, [group_size] * n_scan)
            for name, payload in observer_results.items()
        }
    if reporter is not None:
        reporter.update(
            completed=(progress_offset + progress_scale * time_cfg["steps"]),
            total=effective_progress_total,
            unit="trajectory-step",
            stage="sampling",
            message=(
                f"{progress_label} complete" if progress_label else "Sampling complete"
            ),
        )

    # Ensure model parameters are in metadata. The model's params mapping is
    # live: scan adapters mutate it in place and restore it on exit, so
    # snapshot it here instead of keeping a reference that would revert.
    meta: dict[str, Any] = {}
    if hasattr(model, "config") and hasattr(model.config, "model_dump"):
        meta["params"] = model.config.model_dump()
    elif hasattr(model, "parameters"):
        meta["params"] = model.parameters
    elif hasattr(model, "params"):
        meta["params"] = dict(model.params)
    # The physical noise layout this run really read, where the scale was
    # applied and — for a fallback — why, carried up from the trajectory set
    # so a run can be reproduced from its own metadata next to the plan's
    # declared capability.
    if traj_set.meta.get("noise_layout") is not None:
        meta["noise_layout"] = dict(traj_set.meta["noise_layout"])

    return SimulatedRun(
        trajectory=traj_set,
        meta=meta,
        observer_payloads=observer_results,
        published=published,
    )

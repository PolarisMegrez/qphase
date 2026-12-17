"""qphase_sde: SDE Engine
---------------------------------------------------------
The SDE engine integrates trajectories and executes the compiler-frozen
ProductGraph over typed data products. Simulate jobs always produce a
``trajectories`` time-series product; analyser outputs are typed Datasets
assembled into an :class:`~qphase_sde.result.SDEDataBundle`.

Public API
----------
``Engine`` : Main simulation engine class.
``EngineConfig`` : Configuration model for the engine.
"""

import logging
from collections.abc import Mapping
from contextlib import contextmanager
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from qphase.backend.base import BackendBase
from qphase.backend.xputil import convert_to_numpy
from qphase.core.dataset import DatasetResultProtocol
from qphase.core.protocols import EngineBase, EngineManifest, ResultProtocol

from qphase_sde.contracts.bundle import SDEProvenance
from qphase_sde.integrator.base import Integrator
from qphase_sde.model import model_params
from qphase_sde.planning import (
    CheckpointRequest,
    SDEExecutionPlan,
    SDEMemoryPlanningError,
    build_execution_plan,
    resolve_time_grid,
)
from qphase_sde.products import add_scan_parameter_coordinates
from qphase_sde.result import (
    SDEDataBundle,
    fingerprint_text,
    trajectory_output_product,
    trajectory_product,
)
from qphase_sde.runtime import simulation_loop
from qphase_sde.runtime.rng import _fused_rng_groups
from qphase_sde.runtime.typed_execution import (
    _merge_simulation_trajectory,
    _run_scan_tiled_typed,
    _run_trajectory_batched_typed,
    _run_typed_analyze,
)
from qphase_sde.state import TrajectorySet

__all__ = ["Engine", "EngineConfig", "TrajectoryOutputConfig"]

log = logging.getLogger(__name__)

#: Keys the job runner injects when it constructs the engine: the engine
#: identity, the job output directory and the resolved plugin instances.
#: They are wiring, never user configuration, so the schema accepts and
#: drops them instead of reporting them as unknown fields.
_FRAMEWORK_INJECTED_KEYS = frozenset({"name", "output_dir", "plugins", "product_graph"})


def _positive_step_count(value: Any, field: str) -> int:
    """Validate a sampling stride counted in integration steps."""
    if isinstance(value, bool):
        raise ValueError(
            f"{field} must be a positive integer number of integration steps, "
            f"got the boolean {value!r}"
        )
    if isinstance(value, float):
        raise ValueError(
            f"{field} must be a positive integer number of integration steps, "
            f"got the float {value!r}"
        )
    if not isinstance(value, int):
        raise ValueError(
            f"{field} must be a positive integer number of integration steps, "
            f"got {value!r}"
        )
    if value < 1:
        raise ValueError(
            f"{field} must be a positive integer number of integration steps, "
            f"got {value}"
        )
    return value


class TrajectoryOutputConfig(BaseModel):
    """Request for a published trajectory product.

    Its presence is what publishes ``trajectories``; ``null`` publishes
    none. ``stride`` is required and counted in integration steps; ``modes``
    selects physical channels independently of the analysis modes and
    defaults to them.
    """

    model_config = ConfigDict(extra="forbid")

    stride: int = Field(
        ...,
        description="Keep every N-th integration step in the published trajectory",
    )
    modes: list[int] | None = Field(
        None,
        min_length=1,
        description="Physical mode indices to publish; None publishes every "
        "recorded mode",
    )

    @field_validator("stride", mode="before")
    @classmethod
    def _check_stride(cls, value: Any) -> int:
        return _positive_step_count(value, "trajectory_output.stride")

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_syntax(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and "save_stride" in data:
            raise ValueError(
                "trajectory_output.save_stride was removed; write "
                "trajectory_output: {stride: <integration steps>}"
            )
        return data

    @field_validator("modes", mode="before")
    @classmethod
    def _check_modes(cls, value: Any) -> Any:
        if value is None:
            return None
        modes = list(value) if isinstance(value, (list, tuple)) else value
        if isinstance(modes, list) and any(
            isinstance(mode, bool) or not isinstance(mode, int) for mode in modes
        ):
            raise ValueError(
                f"trajectory_output.modes must be physical mode indices, got {modes}"
            )
        if isinstance(modes, list) and len(set(modes)) != len(modes):
            raise ValueError(
                f"trajectory_output.modes must not contain duplicates: {modes}"
            )
        return modes


class CheckpointPolicyConfig(BaseModel):
    """Resume granularity of one SDE job (§10).

    ``level`` names what the runtime commits:

    ``off``
        no job checkpoint is written; a failure redoes the whole job,
    ``batch``
        one work unit — a complete trajectory batch of one scan tile, already
        folded into its reducers — is committed after it finishes,
    ``time``
        additionally a snapshot is taken inside a batch at a safe integration
        boundary, with every consumer, the integration state, the RNG and the
        observers included. That level needs an exact RNG state export and
        plugins that declare an exact state snapshot, so the planner refuses it
        for backends that can only replay (CuPy).

    ``time_interval_steps`` is the requested spacing of those safe boundaries,
    counted in *integration steps* (``None``: every safe chunk boundary). It is
    a work-unit setting of the SDE runtime, never the progress-report interval.
    Whether a checkpoint is written and how many generations are retained is the
    shared ``system.scan_runtime.checkpoint`` policy; this block only states
    what the SDE job requires of the resume machinery.
    """

    model_config = ConfigDict(extra="forbid")

    level: Literal["off", "batch", "time"] = Field(
        "off",
        description=(
            "Resume level: 'off' writes no checkpoint, 'batch' commits every "
            "completed trajectory batch, 'time' also snapshots at safe "
            "integration boundaries inside a batch"
        ),
    )
    time_interval_steps: int | None = Field(
        None,
        ge=1,
        description=(
            "Requested spacing of time-level snapshots in integration steps; "
            "None snapshots at every safe chunk boundary"
        ),
    )

    @model_validator(mode="after")
    def _check_interval_level(self) -> "CheckpointPolicyConfig":
        if self.time_interval_steps is not None and self.level != "time":
            raise ValueError(
                "engine.sde.checkpoint.time_interval_steps only applies to "
                f"checkpoint.level='time', not {self.level!r}"
            )
        return self


class EngineConfig(BaseModel):
    """Configuration for the SDE Engine.

    Organized into logical groups:
    1. Time Domain: t0, t1, dt
    2. Ensemble: n_traj, seed, ic
    3. Adaptive Stepping: adaptive, atol, rtol, min_dt, max_dt
    4. Sampling: analysis_stride
    5. Execution Policy: time_streaming
    6. Output Control: trajectory_output, record_modes
    """

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_fields(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        removed = sorted(key for key in ("keep_traj", "save_stride") if key in data)
        if removed:
            hints = []
            if "keep_traj" in removed:
                hints.append(
                    "replace keep_traj: true with trajectory_output: "
                    "{stride: <integration steps>} and keep_traj: false/null "
                    "with trajectory_output: null"
                )
            if "save_stride" in removed:
                hints.append(
                    "replace save_stride: N with analysis_stride: N for the "
                    "analysis sampling and trajectory_output: {stride: N} for "
                    "a published trajectory"
                )
            raise ValueError(
                f"engine.sde fields {removed} were removed; " + "; ".join(hints)
            )
        unknown = sorted(set(data) - set(cls.model_fields) - _FRAMEWORK_INJECTED_KEYS)
        if unknown:
            raise ValueError(
                f"unknown engine.sde field(s) {unknown}; known fields are "
                f"{sorted(cls.model_fields)}"
            )
        if "name" in data and data["name"] != "sde":
            raise ValueError(f"engine.sde accepts no name field, got {data['name']!r}")
        return {
            key: value
            for key, value in data.items()
            if key not in _FRAMEWORK_INJECTED_KEYS
        }

    # --- Time Domain ---
    t0: float = Field(
        0.0,
        ge=0.0,
        description=(
            "Observation start time. Integration always starts at physical time 0; "
            "samples before t0 are warm-up and are not retained."
        ),
        json_schema_extra={"scanable": False},
    )
    t1: float = Field(
        10.0,
        description="End time",
        json_schema_extra={"scanable": False},
    )
    dt: float = Field(
        1e-3,
        description="Time step size (initial step for adaptive)",
        json_schema_extra={"scanable": False},
    )

    # --- Ensemble ---
    n_traj: int = Field(
        1,
        description="Number of trajectories",
        json_schema_extra={"scanable": False},
    )
    trajectory_batching: Literal["auto", "off", "required"] = Field(
        "auto",
        description="Memory-aware batching across independent trajectories",
        json_schema_extra={"scanable": False},
    )
    trajectory_batch_size: int | None = Field(
        None,
        ge=1,
        description="Optional physical trajectory batch-size override",
        json_schema_extra={"scanable": False},
    )
    rng_group_size: int = Field(
        64,
        ge=1,
        description=(
            "Logical RNG group size: one random stream serves this many "
            "consecutive trajectories per scan point. Numerical provenance — "
            "physical trajectory batches must be whole multiples of it, so "
            "results are independent of the physical batch size. Different "
            "group sizes draw different but distribution-equivalent "
            "realizations."
        ),
        json_schema_extra={"scanable": False},
    )
    seed: int | None = Field(
        None,
        description="Random seed",
        json_schema_extra={"scanable": True},
    )
    ic: Any | None = Field(
        None,
        description="Initial conditions (list or array)",
        json_schema_extra={"scanable": True},
    )

    # --- Adaptive Stepping ---
    adaptive: bool = Field(
        False,
        description="Enable adaptive stepping (if supported by integrator)",
        json_schema_extra={"scanable": False},
    )
    atol: float = Field(
        1e-6,
        description="Absolute tolerance for adaptive stepping",
        json_schema_extra={"scanable": False},
    )
    rtol: float = Field(
        1e-3,
        description="Relative tolerance for adaptive stepping",
        json_schema_extra={"scanable": False},
    )
    min_dt: float = Field(
        1e-9,
        description="Minimum time step for adaptive stepping",
        json_schema_extra={"scanable": False},
    )
    max_dt: float = Field(
        10.0,
        description="Maximum time step for adaptive stepping",
        json_schema_extra={"scanable": False},
    )

    # --- Sampling ---
    analysis_stride: int = Field(
        1,
        description=(
            "Keep every N-th integration step of the root analysis signal. "
            "Counted in integration steps; it does not control trajectory output."
        ),
        json_schema_extra={"scanable": False},
    )

    # --- Execution Policy ---
    time_streaming: Literal["off", "auto", "required"] = Field(
        "auto",
        description=(
            "Time-streaming policy. 'off' runs the materialized reference "
            "path; 'required' only accepts a time-bounded streaming plan; "
            "'auto' prefers streaming and may fall back within budget. Quote "
            "the value in YAML: a bare off is parsed as boolean False."
        ),
        json_schema_extra={"scanable": False},
    )

    # --- Resume ---
    checkpoint: CheckpointPolicyConfig = Field(
        default_factory=CheckpointPolicyConfig,
        description=(
            "Resume level and time-snapshot interval of this job; the shared "
            "system.scan_runtime.checkpoint policy decides whether a "
            "checkpoint is written and how long generations are retained"
        ),
        json_schema_extra={"scanable": False},
    )

    # --- Output Control ---
    trajectory_output: TrajectoryOutputConfig | None = Field(
        None,
        description=(
            "Published trajectory product: null publishes none, "
            "{stride: N, modes: [...]} publishes every N-th integration step "
            "of the selected physical modes (default: the recorded modes)"
        ),
        json_schema_extra={"scanable": False},
    )

    record_modes: list[int] | None = Field(
        None,
        min_length=1,
        description="Physical mode indices to retain; None records every mode",
        json_schema_extra={"scanable": False},
    )

    max_state_norm: float | None = Field(
        None,
        gt=0.0,
        description=(
            "Optional Euclidean-norm guard across all modes. The simulation "
            "fails before analysis when any trajectory exceeds this value."
        ),
        json_schema_extra={"scanable": False},
    )

    state_check_interval_steps: int = Field(
        1024,
        ge=1,
        description=(
            "Integration-step interval for max_state_norm checks. Smaller "
            "values detect escape sooner but synchronize accelerators more often."
        ),
        json_schema_extra={"scanable": False},
    )

    mode: Literal["simulate", "analyze"] = Field(
        "simulate",
        description=(
            "Engine execution mode. 'simulate' runs the SDE; "
            "'analyze' runs analysers on upstream input data."
        ),
        json_schema_extra={"scanable": False},
    )

    @field_validator("analysis_stride", mode="before")
    @classmethod
    def _check_analysis_stride(cls, value: Any) -> int:
        return _positive_step_count(value, "analysis_stride")

    @field_validator("time_streaming", mode="before")
    @classmethod
    def _check_time_streaming(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError(
                "time_streaming must be 'off', 'auto' or 'required'; PyYAML "
                "parses a bare off/on as a boolean, so quote it: "
                'time_streaming: "off"'
            )
        if value not in ("off", "auto", "required"):
            raise ValueError(
                f"time_streaming must be 'off', 'auto' or 'required', got {value!r}"
            )
        return value

    @field_validator("record_modes", mode="before")
    @classmethod
    def _check_record_modes(cls, value: Any) -> Any:
        if value is None:
            return None
        modes = list(value) if isinstance(value, (list, tuple)) else value
        if isinstance(modes, list):
            if not modes:
                raise ValueError(
                    "record_modes must not be empty; omit it to record every mode"
                )
            if any(
                isinstance(mode, bool) or not isinstance(mode, int) for mode in modes
            ):
                raise ValueError(
                    f"record_modes must be physical mode indices, got {modes}"
                )
            if len(set(modes)) != len(modes):
                raise ValueError(f"record_modes must not contain duplicates: {modes}")
        return modes

    @model_validator(mode="after")
    def _check_output_against_analysis(self) -> "EngineConfig":
        if self.mode == "analyze" and self.trajectory_output is not None:
            raise ValueError(
                "trajectory_output is a simulate-only field: an analyze job "
                "consumes the upstream coordinates and integrates nothing"
            )
        output = self.trajectory_output
        if output is None:
            return self
        # The two sampling grids and the two mode selections are independent:
        # one integrator call returns the union of every mode analysis and
        # output need, and each consumer reads its own columns (§5.1). Whether
        # the output modes fit the model is checked by the planner, which knows
        # the model dimension.
        return self


# -----------------------------------------------------------------------------
# Engine Class
# -----------------------------------------------------------------------------


class Engine(EngineBase):
    """SDE simulation engine with dependency injection support.

    The Engine class is a thin facade: it assembles the resolved
    configuration and plugin instances, builds the execution plan and
    delegates the integration pass to ``runtime.simulation_loop``.

    Parameters
    ----------
    config : EngineConfig, optional
        Configuration object.
    plugins : dict, optional
        Plugin dictionary.

    """

    name: ClassVar[str] = "SDE"
    description: ClassVar[str] = "Stochastic Differential Equation Simulation Engine"
    config_schema: ClassVar[type[EngineConfig]] = EngineConfig
    # Conditional task profiles are the single asset-requirement declaration:
    # the compiler selects simulate/analyze/simulate_analyze from the job
    # config instead of consulting legacy required/input plugin sets.
    manifest: ClassVar[EngineManifest] = EngineManifest(
        defaults={"integrator": "euler_maruyama"},
        task_profiles="qphase_sde.contracts.tasks:SDE_TASK_PROFILES",
        profile_selector="qphase_sde.contracts.tasks:select_sde_task_profile",
        product_graph_builder="qphase_sde.graph:compile_product_graph",
        analyser_config_expander="qphase_sde.analyser_config:expand_analyser_config",
    )

    def __init__(
        self,
        config: EngineConfig | None = None,
        plugins: dict[str, Any] | None = None,
        *,
        product_graph: Any | None = None,
    ):
        """Initialize Engine with scheduler-resolved plugin instances.

        Parameters
        ----------
        config : EngineConfig, optional
            Configuration object (injected by Registry)
        plugins : dict, optional
            Plugin instances keyed by plugin class (injected by Registry).
            ``backend`` and ``integrator`` must each resolve to a single
            instance; ``analyser``/``observer`` may be name→instance dicts.
        product_graph : ProductGraph, optional
            Compiler-frozen analyser product graph of this job.

        """
        self.config = config
        self.plugins = plugins or {}
        self._product_graph = product_graph

        # The scheduler resolves the task profile's required backend and
        # integrator to exactly one instance each; an ambiguous mapping is a
        # wiring error, not something to resolve by preference.
        backend = self.plugins.get("backend")
        if isinstance(backend, dict):
            raise RuntimeError(
                "SDE engine requires exactly one backend plugin instance, got "
                f"a mapping with {sorted(backend)}"
            )
        self._default_backend = backend

        integrator = self.plugins.get("integrator")
        if isinstance(integrator, dict):
            raise RuntimeError(
                "SDE engine requires exactly one integrator plugin instance, "
                f"got a mapping with {sorted(integrator)}"
            )
        self._default_integrator = integrator

    def run(
        self, data: Any | None = None, *, context: Any | None = None
    ) -> ResultProtocol:
        """Execute the engine (Plugin Protocol)."""
        if not self.config:
            raise RuntimeError("Engine not configured.")

        reporter = context.progress if context is not None else None
        graph = getattr(context, "product_graph", None) if context is not None else None
        if graph is None:
            graph = self._product_graph
        analysers = self._normalised_analysers()
        if graph is None and analysers:
            raise RuntimeError(
                "SDE job configures analysers but has no compiler-frozen "
                "ProductGraph; run the job through the qphase compiler/"
                "scheduler so the analyser graph is validated up front"
            )

        if getattr(self.config, "mode", "simulate") == "analyze":
            if str(getattr(self.config, "time_streaming", "auto")) == "required":
                # An analyze job consumes a record that already exists; V1 has
                # no bounded chunk path over file input, so the required policy
                # cannot be honoured. Refuse before any input is touched.
                raise SDEMemoryPlanningError(
                    "time_streaming='required' cannot be satisfied for an "
                    "analyze job: it consumes an upstream product whose whole "
                    "record already exists, and V1 implements no time-chunked "
                    "path over file input. Use time_streaming: 'off' (or "
                    "'auto') for analyze jobs; the input product's own dt is "
                    "used as-is and no sample is resampled."
                )
            if self.config.checkpoint.level != "off":
                raise SDEMemoryPlanningError(
                    "engine.sde.checkpoint.level="
                    f"{self.config.checkpoint.level!r} cannot be honoured by an "
                    "analyze job: it consumes a record that already exists and "
                    "integrates no work unit to resume. Set checkpoint.level: "
                    "'off' (or drop the checkpoint block) for analyze jobs."
                )
            if not isinstance(data, DatasetResultProtocol):
                raise TypeError(
                    "analyze mode requires a typed DatasetResultProtocol input"
                )
            return _run_typed_analyze(self, data, context=context, graph=graph)

        grid = context.parameter_grid if context is not None else None
        model = self._required_model()
        observers = self._normalised_observers()
        backend = self._required_backend()
        integrator = self._required_integrator()
        plan = build_execution_plan(
            config=self.config,
            grid=grid,
            model=model,
            backend=backend,
            integrator=integrator,
            analysers=analysers,
            observers=observers,
            resources=getattr(context, "resources", None),
            product_graph=graph,
            job=(
                None
                if context is None
                else getattr(context, "metadata", {}).get("job_name")
            ),
            checkpoint=self._checkpoint_request(context),
        )
        plan_payload = plan.to_dict()
        log.info("SDE execution plan: %s", plan_payload)
        if context is not None and isinstance(getattr(context, "metadata", None), dict):
            context.metadata["execution_plan"] = plan_payload
        if reporter is not None and (
            plan.tile_count > 1 or plan.trajectory_batch_count > 1
        ):
            reporter.status(
                self._execution_plan_summary(plan),
                stage="planning",
                metadata={"execution_plan": plan_payload},
                importance="normal",
            )
        if plan.time_plan is not None and plan.time_plan.streaming:
            # The planner resolves a time-streamed strategy only when every
            # time-phase declaration and observer boundedness fact allows it.
            # The chunked runtime executes that plan; a graph whose time phases
            # this runtime cannot wire yet is refused with a located error
            # rather than silently run on the materialized path.
            from qphase_sde.runtime.streaming import run_streamed_job

            return run_streamed_job(
                self,
                data,
                plan=plan,
                reporter=reporter,
                context=context,
                graph=graph,
                observers=observers,
            )
        if grid is not None:
            from qphase_sde.runtime.scan import SDEParameterGridAdapter

            adapter = SDEParameterGridAdapter(self, grid)
            if plan.analysis_scope == "per_tile":
                return _run_scan_tiled_typed(
                    self,
                    data,
                    adapter=adapter,
                    plan=plan,
                    reporter=reporter,
                    context=context,
                )
            group_seeds, group_counts = _fused_rng_groups(
                adapter.master_seed,
                0,
                adapter.grid.size,
                plan.logical_rng_group_size,
                adapter.base_n_traj,
            )
            with adapter:
                outcome = self._run_simulate(
                    data,
                    reporter=reporter,
                    context=context,
                    scan_tile=adapter.scan_tile,
                    rng_group_seeds=group_seeds,
                    rng_group_size=plan.logical_rng_group_size,
                    rng_group_counts=group_counts,
                )
            meta = dict(outcome.meta)
            meta.update(
                {
                    "scan_shape": grid.shape,
                    "scan_combine": grid.combine,
                    "execution_plan": plan_payload,
                }
            )
            if outcome.observer_payloads:
                meta["observer_payloads"] = outcome.observer_payloads
            scan_coordinates = grid.parameter_arrays(flatten=True)
            published = self._trajectory_output_product(
                outcome.trajectory,
                scan_size=grid.size,
                n_traj_per_point=adapter.base_n_traj,
                scan_coordinates=scan_coordinates,
                published=outcome.published,
            )
            if graph is None:
                return self._observation_only_bundle(
                    published,
                    provenance=self._job_provenance(grid=grid),
                    scan_axes=dict(grid.axes),
                    scan_shape=grid.shape,
                    meta=meta,
                    n_traj_per_point=adapter.base_n_traj,
                )
            source = SDEDataBundle(
                {
                    "trajectories": add_scan_parameter_coordinates(
                        trajectory_product(
                            outcome.trajectory,
                            scan_size=grid.size,
                            n_traj_per_point=adapter.base_n_traj,
                        ),
                        scan_coordinates,
                    )
                },
                self._job_provenance(grid=grid),
                scan_axes=dict(grid.axes),
                scan_shape=grid.shape,
                meta=meta,
                n_traj_per_point=adapter.base_n_traj,
            )
            typed = _run_typed_analyze(self, source, context=context, graph=graph)
            return _merge_simulation_trajectory(source, typed, published)
        if plan.trajectory_batch_count > 1:
            return _run_trajectory_batched_typed(
                self,
                data,
                plan=plan,
                reporter=reporter,
                context=context,
                master_seed=self.config.seed,
                observers=observers,
                graph=graph,
            )
        master_seed = self.config.seed
        if master_seed is None:
            master_seed = int(
                np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0]
            )
        group_seeds, group_counts = _fused_rng_groups(
            int(master_seed) % (1 << 64),
            0,
            1,
            plan.logical_rng_group_size,
            plan.n_traj_per_point,
        )
        outcome = self._run_simulate(
            data,
            reporter=reporter,
            context=context,
            rng_group_seeds=group_seeds,
            rng_group_size=plan.logical_rng_group_size,
            rng_group_counts=group_counts,
            observers=observers,
        )
        meta = dict(outcome.meta)
        meta.setdefault("execution_plan", plan_payload)
        if outcome.observer_payloads:
            meta["observer_payloads"] = outcome.observer_payloads
        published = self._trajectory_output_product(
            outcome.trajectory,
            scan_size=None,
            n_traj_per_point=plan.n_traj_per_point,
            published=outcome.published,
        )
        if graph is None:
            return self._observation_only_bundle(
                published,
                provenance=self._job_provenance(),
                scan_axes={},
                scan_shape=(),
                meta=meta,
            )
        source = SDEDataBundle(
            {
                "trajectories": trajectory_product(
                    outcome.trajectory,
                    scan_size=None,
                    n_traj_per_point=plan.n_traj_per_point,
                )
            },
            self._job_provenance(),
            meta=meta,
        )
        typed = _run_typed_analyze(self, source, context=context, graph=graph)
        return _merge_simulation_trajectory(source, typed, published)

    def _checkpoint_request(self, context: Any | None) -> CheckpointRequest:
        """Resolve the resume request of this job from config and services.

        The SDE block states the level the job requires; the shared
        ``system.scan_runtime.checkpoint`` service decides whether anything is
        written at all. Both facts reach the planner, which refuses a level the
        service would silently drop.
        """
        assert self.config is not None
        policy = self.config.checkpoint
        store = getattr(context, "checkpoints", None)
        enabled = None if store is None else bool(getattr(store, "enabled", False))
        job = (
            None
            if context is None
            else getattr(context, "metadata", {}).get("job_name")
        )
        return CheckpointRequest(
            level=policy.level,
            time_interval_steps=policy.time_interval_steps,
            store_enabled=enabled,
            job=None if job is None else str(job),
        )

    def _trajectory_output_product(
        self,
        trajectory: Any,
        *,
        scan_size: int | None,
        n_traj_per_point: int | None,
        scan_coordinates: Any | None = None,
        published: TrajectorySet | None = None,
    ) -> Any | None:
        """Return the published trajectory product, or ``None`` when disabled."""
        assert self.config is not None
        output = self.config.trajectory_output
        if output is None:
            return None
        product: Any = trajectory_output_product(
            trajectory,
            stride=int(output.stride),
            modes=output.modes,
            analysis_stride=int(self.config.analysis_stride),
            scan_size=scan_size,
            n_traj_per_point=n_traj_per_point,
            output_record=published,
        )
        if scan_coordinates is not None:
            product = add_scan_parameter_coordinates(product, scan_coordinates)
        return product

    def _observation_only_bundle(
        self,
        published: Any | None,
        *,
        provenance: Any,
        scan_axes: dict[str, Any],
        scan_shape: tuple[int, ...],
        meta: dict[str, Any],
        n_traj_per_point: int | None = None,
    ) -> Any:
        """Publish the products of a job without analysers.

        A job that configures no analyser publishes its retained trajectory
        only when ``trajectory_output`` asks for one and its observer payloads
        whenever an observer produced them. ``trajectory_output: null`` never
        publishes a trajectory product, however the run was executed.
        """
        products: dict[str, Any] = {}
        if published is not None:
            products["trajectories"] = published
        if not products and not meta.get("observer_payloads"):
            raise RuntimeError(
                "the SDE job publishes no product: it configures no analyser, "
                "no observer and trajectory_output: null"
            )
        return SDEDataBundle(
            products,
            provenance,
            scan_axes=scan_axes,
            scan_shape=scan_shape,
            meta=meta,
            n_traj_per_point=n_traj_per_point,
        )

    def _job_provenance(self, *, grid: Any | None = None) -> SDEProvenance:
        """Build the job-level provenance record from config and plugins."""
        config = self.config
        scan_grid: dict[str, list[float]] = {}
        if grid is not None:
            for name, values in grid.axes.items():
                try:
                    scan_grid[str(name)] = [float(value) for value in values]
                except (TypeError, ValueError):
                    continue
        warmup_samples = 0
        if config is not None:
            try:
                time_grid = resolve_time_grid(t0=config.t0, t1=config.t1, dt=config.dt)
                warmup_samples = int(time_grid.warmup_steps)
            except Exception:  # noqa: BLE001 - provenance must not break runs
                warmup_samples = 0
        return SDEProvenance(
            t0=float(getattr(config, "t0", 0.0)),
            dt=getattr(config, "dt", None),
            warmup_samples=warmup_samples,
            master_seed=getattr(config, "seed", None),
            model_fingerprint=fingerprint_text(self.plugins.get("model")),
            integrator_fingerprint=fingerprint_text(self._default_integrator),
            scan_grid=scan_grid,
        )

    @staticmethod
    def _execution_plan_summary(plan: SDEExecutionPlan) -> str:
        parts = [
            f"SDE plan: {plan.tile_count} scan tile(s)",
            f"{plan.trajectory_batch_size} trajectories/batch",
        ]
        if plan.trajectory_batch_count > 1:
            parts.append(f"{plan.trajectory_batch_count} batches/point")
        if plan.deferred_analysers:
            parts.append(
                "deferred to post-merge execution: "
                + ", ".join(plan.deferred_analysers)
            )
        if plan.budget_bytes is not None:
            parts.append(f"{plan.budget_bytes / (1024**3):.2f} GiB budget")
        return "; ".join(parts)

    def _required_model(self) -> Any:
        model = self.plugins.get("model")
        if model is None or isinstance(model, dict):
            raise RuntimeError("SDE engine requires exactly one model plugin")
        return model

    def _required_backend(self) -> BackendBase:
        if self._default_backend is None:
            raise RuntimeError("SDE engine requires a backend plugin")
        return self._default_backend

    def _required_integrator(self) -> Integrator:
        if self._default_integrator is None:
            raise RuntimeError("SDE engine requires an integrator plugin")
        return self._default_integrator

    def _normalised_analysers(self) -> dict[str, Any]:
        analysers = self.plugins.get("analyser")
        if not analysers:
            return {}
        if isinstance(analysers, dict):
            return dict(analysers)
        return {getattr(analysers, "name", "analyser"): analysers}

    def _normalised_observers(self) -> dict[str, Any]:
        observers = self.plugins.get("observer")
        if not observers:
            return {}
        if isinstance(observers, dict):
            return dict(observers)
        return {getattr(observers, "name", "observer"): observers}

    def _release_backend_pool(self) -> None:
        backend = self._default_backend
        release = getattr(backend, "free_all_blocks", None)
        if callable(release):
            release()

    @classmethod
    def _analysis_to_host(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: cls._analysis_to_host(item) for key, item in value.items()}
        if isinstance(value, list):
            return [cls._analysis_to_host(item) for item in value]
        if isinstance(value, tuple):
            return tuple(cls._analysis_to_host(item) for item in value)
        if hasattr(value, "shape") and hasattr(value, "dtype"):
            return convert_to_numpy(value)
        return value

    @contextmanager
    def _trajectory_batch_scope(self, start: int, stop: int, total_trajectories: int):
        """Temporarily slice trajectory-shaped configuration and model values."""
        assert self.config is not None
        model = self._required_model()
        original_n_traj = int(self.config.n_traj)
        original_ic = self.config.ic
        original_params = dict(model.params)
        sliced_params = {
            name: self._slice_trajectory_value(value, start, stop, total_trajectories)
            for name, value in original_params.items()
        }
        self.config.n_traj = stop - start
        self.config.ic = self._slice_trajectory_value(
            original_ic, start, stop, total_trajectories
        )
        try:
            with model_params(model, sliced_params):
                yield
        finally:
            self.config.n_traj = original_n_traj
            self.config.ic = original_ic

    @staticmethod
    def _slice_trajectory_value(
        value: Any, start: int, stop: int, total_trajectories: int
    ) -> Any:
        if value is None:
            return None
        try:
            array = np.asarray(value)
        except Exception:
            return value
        if array.ndim > 0 and array.shape[0] == total_trajectories:
            return value[start:stop]
        return value

    def _run_simulate(self, *args: Any, **kwargs: Any) -> simulation_loop.SimulatedRun:
        """Run one integration pass; see runtime.simulation_loop."""
        return simulation_loop.run_simulate(self, *args, **kwargs)

    def run_sde(self, *args: Any, **kwargs: Any) -> TrajectorySet:
        """Run one integration pass; see runtime.simulation_loop."""
        return simulation_loop.run_sde(self, *args, **kwargs)

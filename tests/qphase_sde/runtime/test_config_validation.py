"""T02: the SDE configuration boundary rejects invalid sampling requests.

Every case here must fail as a validation error, not as a numerical
surprise: the removed fields name their replacement, strides and modes are
type- and range-checked, and the failures that need the model (mode bounds,
an empty job, a streaming request this build cannot honour) happen before
the first RNG draw or integrator step.
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from qphase.backend.numpy_backend import NumpyBackend
from qphase_sde.engine import Engine, EngineConfig
from qphase_sde.integrator.euler_maruyama import EulerMaruyama
from qphase_sde.planning import SDEMemoryPlanningError, build_execution_plan


class OneModeModel:
    name = "config_one_mode"
    n_modes = 1
    noise_basis = "real"
    noise_dim = 1
    params: dict[str, np.ndarray] = {}

    def drift(self, y, t, p):
        return np.zeros_like(y)

    def diffusion(self, y, t, p):
        return np.zeros(y.shape[:-1] + (1, 1), dtype=y.dtype)


class TwoModeModel(OneModeModel):
    name = "config_two_mode"
    n_modes = 2
    noise_dim = 2

    def diffusion(self, y, t, p):
        return np.zeros(y.shape[:-1] + (2, 2), dtype=y.dtype)


class CountingBackend(NumpyBackend):
    """NumPy backend that records every RNG and integration entry point."""

    def __init__(self):
        super().__init__()
        self.rng_calls = 0
        self.draws = 0

    def rng(self, seed):
        self.rng_calls += 1
        return super().rng(seed)

    def randn_into(self, rng, out):
        self.draws += 1
        return super().randn_into(rng, out)


class CountingIntegrator(EulerMaruyama):
    """Euler integrator that counts kernel entry points."""

    def __init__(self):
        super().__init__()
        self.steps = 0

    def step(self, y, t, dt, model, noise, be, **kwargs):
        self.steps += 1
        return super().step(y, t, dt, model, noise, be, **kwargs)


def _backend():
    return CountingBackend()


def _integrator():
    return CountingIntegrator()


def _engine(config, *, model=None, analysis=False):
    analysers = {}
    if analysis:
        from qphase_sde.analyser.psd import PsdAnalyser

        analysers = {
            "psd": PsdAnalyser(
                measurement={
                    "complex_field": {"channels": [0], "representation": "complex"}
                }
            )
        }
    return Engine(
        config=config,
        plugins={
            "backend": _backend(),
            "integrator": _integrator(),
            "model": model or OneModeModel(),
            "analyser": analysers,
        },
    )


# ---------------------------------------------------------------------------
# removed fields
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("keep_traj", False),
        ("keep_traj", True),
        ("keep_traj", None),
        ("save_stride", 1),
        ("save_stride", 20),
    ],
)
def test_removed_fields_name_their_replacement(field, value):
    with pytest.raises(ValidationError) as excinfo:
        EngineConfig(t0=0.0, t1=1.0, dt=0.01, n_traj=2, **{field: value})
    message = str(excinfo.value)
    assert field in message
    assert "trajectory_output" in message
    if field == "save_stride":
        assert "analysis_stride" in message


def test_removed_save_stride_inside_trajectory_output_is_rejected():
    with pytest.raises(ValidationError, match="trajectory_output.save_stride"):
        EngineConfig(trajectory_output={"save_stride": 4})


def test_unknown_engine_field_is_rejected():
    with pytest.raises(ValidationError, match="unknown engine.sde field"):
        EngineConfig(t0=0.0, t1=1.0, dt=0.01, keep_everything=True)


# ---------------------------------------------------------------------------
# strides
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [0, -1, 1.5, 2.0, True, False, "4", None])
def test_invalid_analysis_stride(value):
    with pytest.raises(ValidationError, match="analysis_stride"):
        EngineConfig(analysis_stride=value)


@pytest.mark.parametrize("value", [0, -3, 2.5, 1.0, True, "8", None])
def test_invalid_trajectory_output_stride(value):
    with pytest.raises(ValidationError, match="trajectory_output.stride"):
        EngineConfig(trajectory_output={"stride": value})


@pytest.mark.parametrize("payload", [{}, {"modes": [0]}, True, False, 4, "32"])
def test_trajectory_output_requires_a_stride_object(payload):
    with pytest.raises(ValidationError):
        EngineConfig(trajectory_output=payload)


@pytest.mark.parametrize(
    ("analysis_stride", "output_stride"),
    [(4, 6), (4, 12), (3, 2), (1, 4), (2, 2)],
)
def test_analysis_and_trajectory_strides_are_independent(
    analysis_stride, output_stride
):
    """Two sampling grids are legal together; V1 returns their union (§5.1)."""
    config = EngineConfig(
        analysis_stride=analysis_stride,
        trajectory_output={"stride": output_stride},
    )
    assert config.analysis_stride == analysis_stride
    assert config.trajectory_output.stride == output_stride


# ---------------------------------------------------------------------------
# record_modes and trajectory_output.modes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [[], [1, 1], [True], [0.5], [1, 1, 0]])
def test_invalid_record_modes(value):
    with pytest.raises(ValidationError, match="record_modes"):
        EngineConfig(record_modes=value)


@pytest.mark.parametrize("value", [[], [1, 1], [True], [1.0]])
def test_invalid_trajectory_output_modes(value):
    with pytest.raises(ValidationError, match="trajectory_output.modes"):
        EngineConfig(trajectory_output={"stride": 1, "modes": value})


def test_trajectory_modes_are_independent_of_record_modes():
    # A3: analysis and output select physical modes independently. The
    # integrator saves the union; the model range is checked by the planner.
    independent = EngineConfig(
        record_modes=[0], trajectory_output={"stride": 1, "modes": [1]}
    )
    assert independent.trajectory_output.modes == [1]
    accepted = EngineConfig(
        record_modes=[2, 0, 1], trajectory_output={"stride": 1, "modes": [1, 2]}
    )
    assert accepted.trajectory_output.modes == [1, 2]


def test_out_of_range_record_modes_fail_before_any_step():
    config = EngineConfig(
        t0=0.0,
        t1=0.1,
        dt=0.01,
        n_traj=2,
        seed=5,
        ic=[[0.0]],
        record_modes=[1],
        trajectory_output={"stride": 1},
    )
    engine = _engine(config)
    backend = engine.plugins["backend"]
    integrator = engine.plugins["integrator"]

    with pytest.raises(ValueError, match="record_modes must be within 0..0"):
        engine.run()

    assert backend.rng_calls == 0
    assert backend.draws == 0
    assert integrator.steps == 0


def test_out_of_range_trajectory_modes_fail_before_any_step():
    config = EngineConfig(
        t0=0.0,
        t1=0.1,
        dt=0.01,
        n_traj=2,
        seed=5,
        ic=[[0.0]],
        trajectory_output={"stride": 1, "modes": [4]},
    )
    engine = _engine(config)
    backend = engine.plugins["backend"]
    integrator = engine.plugins["integrator"]

    with pytest.raises(
        ValueError, match=r"trajectory_output\.modes must be within 0\.\.0"
    ):
        engine.run()

    assert backend.rng_calls == 0
    assert backend.draws == 0
    assert integrator.steps == 0


# ---------------------------------------------------------------------------
# time_streaming
# ---------------------------------------------------------------------------


def test_time_streaming_accepts_only_the_three_policy_names():
    for value in ("off", "auto", "required"):
        assert EngineConfig(time_streaming=value).time_streaming == value
    with pytest.raises(ValidationError, match="time_streaming"):
        EngineConfig(time_streaming="streaming")


def test_bare_yaml_off_is_rejected_with_a_quoting_hint():
    """PyYAML parses a bare ``off`` as False; the schema rejects the bool."""
    parsed = yaml.safe_load("time_streaming: off\n")
    assert parsed["time_streaming"] is False
    with pytest.raises(ValidationError) as excinfo:
        EngineConfig(**parsed)
    message = str(excinfo.value)
    assert "time_streaming" in message
    assert 'time_streaming: "off"' in message

    quoted = yaml.safe_load('time_streaming: "off"\n')
    assert EngineConfig(**quoted).time_streaming == "off"


def test_time_streaming_required_fails_before_any_step():
    config = EngineConfig(
        t0=0.0,
        t1=0.1,
        dt=0.01,
        n_traj=2,
        seed=5,
        ic=[[0.0]],
        time_streaming="required",
        trajectory_output={"stride": 1},
    )
    engine = _engine(config)
    backend = engine.plugins["backend"]
    integrator = engine.plugins["integrator"]

    with pytest.raises(SDEMemoryPlanningError, match="time_streaming='required'"):
        engine.run()

    assert backend.rng_calls == 0
    assert backend.draws == 0
    assert integrator.steps == 0


def test_auto_records_its_fallback_reason_in_the_plan():
    config = EngineConfig(
        t0=0.0,
        t1=0.1,
        dt=0.01,
        n_traj=2,
        trajectory_output={"stride": 1},
    )
    plan = build_execution_plan(
        config=config,
        grid=None,
        model=OneModeModel(),
        backend=_backend(),
        integrator=_integrator(),
        analysers={},
        resources=None,
    )
    payload = plan.to_dict()
    assert payload["time_streaming_requested"] == "auto"
    assert payload["time_streaming_resolved"] == "materialized"
    assert payload["streaming_blockers"]

    off = EngineConfig(
        t0=0.0,
        t1=0.1,
        dt=0.01,
        n_traj=2,
        trajectory_output={"stride": 1},
        time_streaming="off",
    )
    off_payload = build_execution_plan(
        config=off,
        grid=None,
        model=OneModeModel(),
        backend=_backend(),
        integrator=_integrator(),
        analysers={},
        resources=None,
    ).to_dict()
    assert off_payload["time_streaming_requested"] == "off"
    assert "streaming_blockers" not in off_payload


# ---------------------------------------------------------------------------
# job shape
# ---------------------------------------------------------------------------


def test_empty_job_is_rejected_before_any_step():
    config = EngineConfig(
        t0=0.0,
        t1=0.1,
        dt=0.01,
        n_traj=2,
        seed=5,
        ic=[[0.0]],
    )
    engine = _engine(config)
    backend = engine.plugins["backend"]
    integrator = engine.plugins["integrator"]

    with pytest.raises(ValueError, match="produces nothing"):
        engine.run()

    assert backend.rng_calls == 0
    assert backend.draws == 0
    assert integrator.steps == 0


def test_analyze_mode_rejects_trajectory_output():
    with pytest.raises(ValidationError, match="simulate-only"):
        EngineConfig(mode="analyze", trajectory_output={"stride": 1})


def test_plan_reports_the_sampling_split():
    config = EngineConfig(
        t0=0.3,
        t1=1.3,
        dt=0.1,
        n_traj=2,
        analysis_stride=2,
        trajectory_output={"stride": 6, "modes": [0]},
    )
    payload = build_execution_plan(
        config=config,
        grid=None,
        model=TwoModeModel(),
        backend=_backend(),
        integrator=_integrator(),
        analysers={},
        resources=None,
    ).to_dict()
    # W=3, N=10 observation steps: stride 2 keeps 6 samples, stride 6 keeps 2.
    assert payload["saved_samples"] == 6
    assert payload["analysis_stride"] == 2
    assert payload["trajectory_stride"] == 6
    assert payload["trajectory_samples"] == 2

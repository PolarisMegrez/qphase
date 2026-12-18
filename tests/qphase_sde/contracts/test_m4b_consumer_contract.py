"""M4b: the two declaration layers of the four new time consumers.

Every new analyser declares its bounded state twice: once from the
configuration alone and once against the input stream schema the planner
resolved (M3c). Both layers must pass the contract check — a declaration that
disagrees with its implementation is refused at either layer — and the final
layer must size the ``O(A^2)`` state from the stream the node really reads.
"""

from __future__ import annotations

import numpy as np
import pytest
from qphase_sde.analyser.coherence_carrier import CoherenceCarrierAnalyser
from qphase_sde.analyser.coherence_matrix import CoherenceMatrixAnalyser
from qphase_sde.analyser.observable_transform import ObservableTransformAnalyser
from qphase_sde.analyser.quadratic_moments import QuadraticMomentAnalyser
from qphase_sde.contracts.streaming import (
    TimeConsumerContractError,
    TimeStreamingInputSchema,
    time_consumer_support,
)

QUADRATIC_OBSERVABLES = {
    "energy": {"matrix": [[1.0, 0.0], [0.0, 1.0]]},
    "cross": {"matrix": [[0.0, 0.5j], [-0.5j, 0.0]], "center": 0.2},
}


def _analysers():
    return {
        "coherence_matrix": CoherenceMatrixAnalyser(
            time_blocks=4, min_block_samples=32
        ),
        "quadratic_moments": QuadraticMomentAnalyser(
            observables={
                "energy": {
                    "matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                }
            },
            time_blocks=4,
            min_block_samples=32,
            max_order=3,
        ),
        "coherence_carrier": CoherenceCarrierAnalyser(
            modes=[0],
            include_trace=True,
            maximum_lag_points=6,
            minimum_lag_points=3,
        ),
        "observable_transform": ObservableTransformAnalyser(
            units="1",
            modes=[0, 1, 2],
            observables=QUADRATIC_OBSERVABLES,
        ),
    }


def _schema(label: str, *, channels: int = 3, dtype: str = "complex128"):
    return TimeStreamingInputSchema(
        label=label,
        modes=tuple(range(channels)),
        channels=channels,
        dtype=dtype,
        n_traj=4,
        dt=0.01,
        t0=0.0,
        planned_samples=64,
        record_modes=tuple(range(channels)),
        record_channels=channels,
    )


@pytest.mark.parametrize("label", sorted(_analysers()))
def test_both_declaration_layers_agree_with_the_implementation(label):
    analyser = _analysers()[label]
    config_layer = time_consumer_support(analyser, label=label)
    assert config_layer is not None
    assert config_layer.capabilities.bounded_state is True
    final_layer = time_consumer_support(
        analyser, label=label, schema=_schema(label)
    )
    assert final_layer is not None
    declaration = final_layer.declaration
    assert declaration.real_channels == final_layer.capabilities.real_channels
    # The final layer resolves the channel count the configuration cannot know.
    if label == "observable_transform":
        assert declaration.real_channels == len(QUADRATIC_OBSERVABLES)
        assert declaration.channel_names == tuple(QUADRATIC_OBSERVABLES)
        assert declaration.emits_no_output() if hasattr(
            declaration, "emits_no_output"
        ) else True
    else:
        assert declaration.real_channels == 3
    assert final_layer.capabilities.kind == (
        "transform" if label == "observable_transform" else "time_reduction"
    )


def test_the_unresolved_layer_refuses_to_guess_the_channel_count():
    """``modes=None`` has no channel count before the input schema is known."""
    for analyser in (
        CoherenceMatrixAnalyser(),
        QuadraticMomentAnalyser(observables={"energy": {"matrix": [[1.0]]}}),
    ):
        support = time_consumer_support(analyser, label="analysis")
        assert support is not None
        assert support.declaration.real_channels == 0
        assert support.capabilities.channels_resolved_at_runtime is True
        resolved = time_consumer_support(
            analyser, label="analysis", schema=_schema("analysis", channels=3)
        )
        assert resolved is not None
        assert resolved.declaration.real_channels == 3
        assert resolved.capabilities.channels_resolved_at_runtime is False


def test_the_carrier_resolves_its_recorded_mode_count_from_the_stream():
    analyser = _analysers()["coherence_carrier"]
    support = time_consumer_support(
        analyser, label="carrier", schema=_schema("carrier", channels=5)
    )
    assert support is not None
    assert support.declaration.real_channels == 5
    assert support.declaration.max_lookahead_samples == 6
    assert support.capabilities.retains_history is True
    # The state is a fixed per-trajectory table of the lag grid, not `O(N)`:
    # the correlation sums and their compensation partners on the backend, the
    # sample count, the pair counts and the readout-matrix copy on the host.
    assert support.declaration.state_bytes_per_trajectory == 2 * 2 * 7 * 16
    assert support.declaration.state_bytes_per_point == 2 * 5 * 5 * 16
    assert support.declaration.host_state_bytes_per_trajectory == 8
    assert support.declaration.host_state_bytes_per_point == 7 * 8 + 2 * 5 * 5 * 16


def test_the_declared_state_bytes_match_the_allocated_accumulators():
    """The declaration the planner bills is the state ``prepare`` really makes."""
    from qphase.backend.numpy_backend import NumpyBackend
    from qphase_sde.contracts.streaming import TimeConsumerSchema

    n_traj = 4
    cases = {
        "coherence_matrix": (
            CoherenceMatrixAnalyser(
                modes=[0, 1, 2], time_blocks=4, min_block_samples=8
            )
        ),
        "quadratic_moments": (
            QuadraticMomentAnalyser(
                modes=[0, 1, 2],
                observables={"energy": {"matrix": np.eye(3).tolist()}},
                time_blocks=4,
                min_block_samples=8,
                max_order=3,
            )
        ),
        "coherence_carrier": (
            CoherenceCarrierAnalyser(
                modes=[0],
                include_trace=True,
                maximum_lag_points=6,
                minimum_lag_points=3,
            )
        ),
    }
    for label, analyser in cases.items():
        consumer = analyser.time_consumer()
        schema = TimeConsumerSchema(
            label=label,
            modes=(0, 1, 2),
            dtype="complex128",
            n_traj=n_traj,
            dt=0.01,
            t0=0.0,
            planned_samples=64,
            statistical_blocks=4,
        )
        state = consumer.prepare(schema, None, NumpyBackend())
        # The final declaration is the one the planner bills the state from.
        declaration = analyser.resolve_time_streaming(_schema(label))
        assert declaration is not None
        total = 0
        for name in state.__slots__:
            value = getattr(state, name)
            shape = getattr(value, "shape", None)
            itemsize = getattr(getattr(value, "dtype", None), "itemsize", None)
            if shape is None or itemsize is None:
                continue
            total += int(np.prod(shape)) * itemsize
        declared = (
            n_traj
            * (
                declaration.state_bytes_per_trajectory
                + declaration.host_state_bytes_per_trajectory
            )
            + declaration.state_bytes_per_point
            + declaration.host_state_bytes_per_point
        )
        # The declared bound covers every accumulator with its compensation
        # term and every counter, and it is not a padded guess: the real state
        # is the declared number (byte for byte; the device/host split is
        # checked in tests/qphase_sde/analysers/test_state_declaration_accounting.py).
        assert total == declared, label


def test_an_output_precision_the_declaration_cannot_state_is_resolved_from_the_stream():
    analyser = _analysers()["observable_transform"]
    config_layer = time_consumer_support(analyser, label="observable_transform")
    assert config_layer is not None
    assert config_layer.declaration.output_dtype is None
    final_layer = time_consumer_support(
        analyser,
        label="observable_transform",
        schema=_schema("observable_transform", dtype="complex64"),
    )
    assert final_layer is not None
    assert final_layer.declaration.output_dtype == "float32"
    assert final_layer.capabilities.output_dtype == "float32"


def test_the_two_reducers_refuse_an_early_stop_while_the_carrier_accepts_one():
    analysers = _analysers()
    for label in ("coherence_matrix", "quadratic_moments"):
        declaration = analysers[label].execution_capabilities().time_streaming
        assert declaration is not None
        assert declaration.requires_known_length is True
        assert declaration.supports_early_termination is False
        assert declaration.statistical_blocks == 4
    carrier = analysers["coherence_carrier"].execution_capabilities().time_streaming
    assert carrier is not None
    assert carrier.requires_known_length is False
    assert carrier.supports_early_termination is True
    transform = (
        analysers["observable_transform"].execution_capabilities().time_streaming
    )
    assert transform is not None
    assert transform.anchor_lag_samples == 0
    assert transform.max_lookahead_samples == 0
    assert transform.real_channels == len(QUADRATIC_OBSERVABLES)


def test_a_real_input_stream_is_refused_by_the_transform_declaration():
    analyser = _analysers()["observable_transform"]
    with pytest.raises(TimeConsumerContractError, match="complex field amplitudes"):
        time_consumer_support(
            analyser,
            label="observable_transform",
            schema=_schema("observable_transform", dtype="float64"),
        )

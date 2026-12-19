"""T07: the streamed observable transform against an independent quadratic form.

The transform is block-local: every chunk of complex amplitudes must produce
the real observables ``Re(alpha^dagger Q alpha) - c`` of exactly those samples,
in order, keeping the source sample range so that a downstream anchor grid is
numbered by physical sample index.
"""

from __future__ import annotations

import numpy as np
import pytest
from qphase.backend.numpy_backend import NumpyBackend
from qphase_sde.analyser.observable_transform import ObservableTransformAnalyser
from qphase_sde.contracts.streaming import (
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerContext,
    TimeConsumerSchema,
    TimeStreamingInputSchema,
    time_consumer_support,
)

from .streaming_harness import chunks

OBSERVABLES = {
    "total": {"matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
    "cross": {
        "matrix": [[0.0, 0.5j, 0.0], [-0.5j, 0.0, 0.0], [0.0, 0.0, 0.0]],
        "center": 0.25,
    },
}


def _record(n_traj: int = 4, n_time: int = 33, n_modes: int = 3, seed: int = 3):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n_traj, n_time, n_modes)) + 1j * rng.normal(
        size=(n_traj, n_time, n_modes)
    )


def _reference(data: np.ndarray) -> np.ndarray:
    """Independent ``Re(alpha^dagger Q alpha) - c`` with explicit loops."""
    n_traj, n_time, n_modes = data.shape
    result = np.zeros((n_traj, n_time, len(OBSERVABLES)))
    for index, spec in enumerate(OBSERVABLES.values()):
        matrix = np.asarray(spec["matrix"], dtype=complex)
        matrix = (matrix + matrix.conj().T) / 2.0
        center = float(spec.get("center", 0.0))
        for trajectory in range(n_traj):
            for time in range(n_time):
                row = data[trajectory, time]
                total = 0.0 + 0.0j
                for i in range(n_modes):
                    for j in range(n_modes):
                        total += np.conj(row[i]) * matrix[i, j] * row[j]
                result[trajectory, time, index] = float(np.real(total)) - center
    return result


def _transform(analyser, data, chunking, *, modes=(0, 1, 2), dt=0.25, t0=1.5):
    consumer = analyser.time_consumer()
    backend = NumpyBackend()
    schema = TimeConsumerSchema(
        label="observable_transform",
        modes=tuple(modes),
        dtype=str(data.dtype),
        n_traj=int(data.shape[0]),
        dt=dt,
        t0=t0,
        planned_samples=int(data.shape[1]),
    )
    state = consumer.prepare(schema, None, backend)
    context = TimeConsumerContext(backend=backend, label="observable_transform")
    views = []
    for start, stop in chunking:
        chunk = TimeChunk(
            samples=data[:, start:stop, :],
            modes=tuple(modes),
            sample_start=start,
            sample_stop=stop,
            t0=t0 + start * dt,
            dt=dt,
            valid_length=stop - start,
            end=TimeChunkEnd(final=stop >= data.shape[1], valid_samples=stop),
            step_range=(start, stop),
        )
        view = consumer.consume(chunk, state, context)
        if view is not None:
            views.append(view)
    end = TimeChunkEnd(final=True, valid_samples=data.shape[1])
    assert consumer.finalize(state, end) is None
    return views, state


@pytest.mark.parametrize(
    "sizes",
    [[33], [1], [7], [5, 1, 9], [25, 8]],
    ids=["one-chunk", "single-sample", "prime-7", "mixed", "long"],
)
def test_every_chunking_matches_the_independent_quadratic_form(sizes):
    data = _record()
    analyser = ObservableTransformAnalyser(
        units="occupation", modes=[0, 1, 2], observables=OBSERVABLES
    )
    views, _ = _transform(analyser, data, chunks(33, sizes))
    samples = np.concatenate([view.samples for view in views], axis=1)
    reference = _reference(data)
    assert samples.dtype == np.float64
    np.testing.assert_allclose(samples, reference, rtol=1e-10, atol=1e-12)
    # The views tile the record in order, without a gap or a repeat.
    ranges = [(view.sample_start, view.sample_stop) for view in views]
    assert ranges[0][0] == 0
    assert ranges[-1][1] == 33
    for (_, previous_stop), (next_start, _) in zip(ranges, ranges[1:], strict=False):
        assert previous_stop == next_start
    for view in views:
        assert view.modes == (0, 1)
        assert view.channel_names == ("total", "cross")
        assert view.units == ("occupation", "occupation")
        assert view.dt == pytest.approx(0.25)


def test_the_sample_range_and_physical_time_are_preserved():
    data = _record(n_traj=2, n_time=20, n_modes=3, seed=5)
    analyser = ObservableTransformAnalyser(
        units="occupation", modes=[0, 1, 2], observables=OBSERVABLES
    )
    views, _ = _transform(
        analyser, data, chunks(20, [4, 1, 6]), dt=0.5, t0=2.0
    )
    for view in views:
        # The time of the first emitted sample is the physical time of the
        # first delivered sample, never the completion time of the chunk.
        assert view.t0 == pytest.approx(2.0 + 0.5 * view.sample_start)
        assert view.n_new == view.sample_stop - view.sample_start
        assert view.valid_length == view.n_new


def test_an_empty_chunk_emits_nothing_and_keeps_the_counters():
    data = _record(n_traj=2, n_time=12, n_modes=3, seed=6)
    analyser = ObservableTransformAnalyser(
        units="occupation", modes=[0, 1, 2], observables=OBSERVABLES
    )
    views, state = _transform(analyser, data, [(0, 5), (5, 5), (5, 12)])
    assert [view.sample_start for view in views] == [0, 5]
    assert state.samples_seen == 12
    assert state.emitted == 12


def test_the_transform_keeps_no_sample_of_the_record():
    data = _record(n_traj=2, n_time=8, n_modes=3, seed=7)
    analyser = ObservableTransformAnalyser(
        units="occupation", modes=[0, 1, 2], observables=OBSERVABLES
    )
    _views, state = _transform(analyser, data, [(0, 4), (4, 8)])
    for name in state.__slots__:
        value = getattr(state, name)
        shape = getattr(value, "shape", None)
        if shape is not None and name not in {"matrices", "centers"}:
            assert 8 not in shape, name


def test_a_real_input_stream_is_refused_by_the_declaration():
    from qphase_sde.contracts.streaming import TimeConsumerContractError

    analyser = ObservableTransformAnalyser(
        units="occupation", modes=[0, 1, 2], observables=OBSERVABLES
    )
    schema = TimeStreamingInputSchema(
        label="observable_transform",
        modes=(0, 1, 2),
        channels=3,
        dtype="float64",
        n_traj=2,
        dt=0.5,
        t0=0.0,
        planned_samples=16,
    )
    with pytest.raises(TimeConsumerContractError, match="complex field amplitudes"):
        time_consumer_support(analyser, label="observable_transform", schema=schema)


def test_the_final_declaration_follows_the_input_precision():
    analyser = ObservableTransformAnalyser(
        units="occupation", modes=[0, 1, 2], observables=OBSERVABLES
    )
    support = time_consumer_support(
        analyser,
        label="observable_transform",
        schema=TimeStreamingInputSchema(
            label="observable_transform",
            modes=(0, 1, 2),
            channels=3,
            dtype="complex64",
            n_traj=2,
            dt=0.5,
            t0=0.0,
            planned_samples=16,
        ),
    )
    assert support.capabilities.kind == "transform"
    assert support.declaration.output_dtype == "float32"
    assert support.declaration.anchor_lag_samples == 0
    assert support.declaration.channel_names == ("total", "cross")
    assert support.declaration.units == ("occupation", "occupation")
    assert support.capabilities.max_lookahead_samples == 0
    assert support.capabilities.retains_history is False


def test_a_complex64_record_emits_float32_observables():
    data = _record(n_traj=2, n_time=10, n_modes=3, seed=8).astype(np.complex64)
    analyser = ObservableTransformAnalyser(
        units="occupation", modes=[0, 1, 2], observables=OBSERVABLES
    )
    views, _ = _transform(analyser, data, chunks(10, [4]))
    assert views[0].samples.dtype == np.float32


def test_checkpoint_roundtrip_restores_the_counters_and_the_dtype():
    data = _record(n_traj=2, n_time=10, n_modes=3, seed=9)
    analyser = ObservableTransformAnalyser(
        units="occupation", modes=[0, 1, 2], observables=OBSERVABLES
    )
    consumer = analyser.time_consumer()
    backend = NumpyBackend()
    schema = TimeConsumerSchema(
        label="observable_transform",
        modes=(0, 1, 2),
        dtype="complex128",
        n_traj=2,
        dt=0.5,
        t0=0.0,
        planned_samples=10,
    )
    state = consumer.prepare(schema, None, backend)
    context = TimeConsumerContext(backend=backend, label="observable_transform")
    first = TimeChunk(
        samples=data[:, :4, :],
        modes=(0, 1, 2),
        sample_start=0,
        sample_stop=4,
        t0=0.0,
        dt=0.5,
        valid_length=4,
        end=TimeChunkEnd(valid_samples=4),
    )
    consumer.consume(first, state, context)
    restored = consumer.restore(consumer.checkpoint(state), None, backend)
    assert restored.samples_seen == state.samples_seen == 4
    assert restored.emitted == state.emitted == 4
    assert restored.input_dtype == "complex128"
    second = TimeChunk(
        samples=data[:, 4:, :],
        modes=(0, 1, 2),
        sample_start=4,
        sample_stop=10,
        t0=2.0,
        dt=0.5,
        valid_length=6,
        end=TimeChunkEnd(final=True, valid_samples=10),
    )
    view = consumer.consume(second, restored, context)
    np.testing.assert_allclose(
        view.samples,
        _reference(data)[:, 4:, :],
        rtol=1e-10,
        atol=1e-12,
    )
    assert view.sample_start == 4

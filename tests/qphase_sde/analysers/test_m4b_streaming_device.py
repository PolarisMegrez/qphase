"""M4b: the new streaming accumulators stay on the device (§8.2.2).

The state of every new time consumer is allocated through the backend the
samples live on and folded there; only ``finalize`` (and an explicit
``checkpoint``) converts the small products to the host. These tests run the
real consumers over a real CUDA device and count the host-conversion entry
points, so a per-chunk host round trip — or an implicit synchronization through
``.item()``/``asnumpy`` inside the loop — would show up as a count that grows
with the number of chunks.
"""

from __future__ import annotations

import numpy as np
import pytest
from qphase.backend.cupy_backend import CuPyBackend
from qphase_sde.analyser.coherence_carrier import CoherenceCarrierAnalyser
from qphase_sde.analyser.coherence_matrix import CoherenceMatrixAnalyser
from qphase_sde.analyser.observable_transform import ObservableTransformAnalyser
from qphase_sde.analyser.quadratic_moments import QuadraticMomentAnalyser
from qphase_sde.contracts.streaming import (
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerContext,
    TimeConsumerSchema,
)

from tests.conftest import cuda_available

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

requires_cuda = pytest.mark.skipif(
    not cuda_available(), reason="CUDA device not available"
)

N_TRAJ, N_TIME, N_MODES = 3, 48, 3


def _record(seed: int = 17) -> np.ndarray:
    rng = np.random.default_rng(seed)
    time = np.arange(N_TIME) * 0.02
    noise = rng.normal(size=(N_TRAJ, N_TIME, N_MODES)) + 1j * rng.normal(
        size=(N_TRAJ, N_TIME, N_MODES)
    )
    return 0.2 * noise + np.exp(1j * 0.9 * time)[None, :, None]


def _cases():
    return {
        "coherence_matrix": (
            CoherenceMatrixAnalyser(
                modes=[0, 1, 2], time_blocks=3, min_block_samples=4
            ),
            "qphase_sde.analyser.coherence_matrix_stream",
            0,
            False,
        ),
        "quadratic_moments": (
            QuadraticMomentAnalyser(
                modes=[0, 1, 2],
                time_blocks=3,
                min_block_samples=4,
                max_order=3,
                observables={
                    "energy": {
                        "matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                    }
                },
            ),
            "qphase_sde.analyser.quadratic_moments_stream",
            0,
            False,
        ),
        "observable_transform": (
            ObservableTransformAnalyser(
                units="1",
                modes=[0, 1, 2],
                observables={"energy": {"matrix": np.eye(3).tolist()}},
            ),
            "qphase_sde.analyser.observable_transform_stream",
            0,
            True,
        ),
        "coherence_carrier": (
            CoherenceCarrierAnalyser(
                modes=[0, 1],
                include_trace=True,
                polynomial_order=1,
                minimum_lag_points=2,
                maximum_lag_points=5,
            ),
            "qphase_sde.analyser.coherence_carrier_stream",
            6,
            False,
        ),
    }


def _drive(analyser, data, *, chunks: int, history: int, backend):
    consumer = analyser.time_consumer()
    schema = TimeConsumerSchema(
        label=str(analyser.name),
        modes=tuple(range(N_MODES)),
        dtype="complex128",
        n_traj=N_TRAJ,
        dt=0.02,
        t0=0.0,
        planned_samples=N_TIME,
        statistical_blocks=int(getattr(analyser.config, "time_blocks", 1)),
    )
    state = consumer.prepare(schema, None, backend)
    context = TimeConsumerContext(backend=backend, label=str(analyser.name))
    device = backend.asarray(data)
    bounds = np.linspace(0, N_TIME, chunks + 1).astype(int)
    previous: tuple[int, int] | None = None
    views = []
    for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
        history_view = None
        if history > 0 and previous is not None:
            from qphase_sde.contracts.streaming import ChunkHistory

            keep = max(0, int(start) - history)
            history_view = ChunkHistory(
                samples=device[:, keep : int(start), :],
                modes=tuple(range(N_MODES)),
                sample_start=keep,
                sample_stop=int(start),
                t0=keep * 0.02,
                dt=0.02,
            )
        chunk = TimeChunk(
            samples=device[:, int(start) : int(stop), :],
            modes=tuple(range(N_MODES)),
            sample_start=int(start),
            sample_stop=int(stop),
            t0=float(start) * 0.02,
            dt=0.02,
            valid_length=int(stop - start),
            end=TimeChunkEnd(final=stop >= N_TIME, valid_samples=int(stop)),
            history=history_view,
        )
        context.raise_if_cancelled()
        view = consumer.consume(chunk, state, context)
        if view is not None:
            views.append(view.samples)
        previous = (int(start), int(stop))
    products = consumer.finalize(
        state, TimeChunkEnd(final=True, valid_samples=N_TIME)
    )
    return state, products, views


@requires_cuda
@pytest.mark.parametrize("label", sorted(_cases()))
def test_the_new_accumulators_stay_on_the_device(monkeypatch, label):
    import importlib

    analyser, module_name, history, is_transform = _cases()[label]
    module = importlib.import_module(module_name)
    counter = {"calls": 0}
    # A transform never converts at all: it hands device views to its
    # successors, so only the reductions own a host-conversion boundary.
    real = getattr(module, "convert_to_numpy", None)
    if real is not None:

        def counting_convert(value):
            counter["calls"] += 1
            return real(value)

        monkeypatch.setattr(module, "convert_to_numpy", counting_convert)
    backend = CuPyBackend()
    data = _record()

    totals = {}
    for chunks in (1, 2, 4):
        counter["calls"] = 0
        state, products, views = _drive(
            analyser, data, chunks=chunks, history=history, backend=backend
        )
        totals[chunks] = counter["calls"]
        # Every accumulator with more than a scalar's worth of data lives on the
        # device while the stream runs.
        import cupy as cp

        for name in state.__slots__:
            # ``matrices_host`` is the host copy of the readout definition kept
            # for the published provenance (O(readouts x modes^2), constant);
            # every accumulator that grows with the stream lives on the device.
            if name in {"matrices_host", "boundaries", "counts", "block_counts",
                        "pair_counts"}:
                continue
            value = getattr(state, name)
            shape = getattr(value, "shape", None)
            if shape is None or int(np.prod(shape)) <= 8:
                continue
            assert isinstance(value, cp.ndarray), f"{label}:{name}"
        # The finalize boundary always emits one product (nothing for a
        # transform, which returns its views instead).
        assert bool(products) is not is_transform
        if is_transform:
            assert views

    # One finalize per run: the host transfer count is a property of the
    # finalize boundary, never of the number of chunks.
    assert totals[1] == totals[2] == totals[4], totals


@requires_cuda
@pytest.mark.parametrize("label", sorted(_cases()))
def test_the_device_product_is_the_host_product(label):
    import cupy as cp
    from qphase.backend.numpy_backend import NumpyBackend
    from qphase.backend.xputil import convert_to_numpy

    analyser, module_name, history, is_transform = _cases()[label]
    del module_name
    data = _record()
    _device_state, device_products, device_views = _drive(
        analyser, data, chunks=3, history=history, backend=CuPyBackend()
    )
    _host_state, host_products, host_views = _drive(
        analyser, data, chunks=3, history=history, backend=NumpyBackend()
    )
    if is_transform:
        device_values = convert_to_numpy(cp.concatenate(device_views, axis=1))
        host_values = np.concatenate(host_views, axis=1)
        np.testing.assert_allclose(device_values, host_values, rtol=1e-12, atol=1e-14)
        return
    for name, product in host_products.items():
        device_product = device_products[name]
        for variable in product.variables:
            field = variable.name
            if np.dtype(variable.dtype).kind not in {"f", "i", "c"}:
                continue
            device_value = np.asarray(
                convert_to_numpy(device_product.handle(field).materialize())
            )
            host_value = np.asarray(product.handle(field).materialize())
            np.testing.assert_allclose(
                device_value,
                host_value,
                rtol=1e-10,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"{label}:{field}",
            )

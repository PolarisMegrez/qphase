"""Tests of the backend-neutral RNG capability and state contract.

The NumPy half runs everywhere and proves the exact arbitrary-time-point round
trip, including when the shape sequence changes. The CuPy half runs only with a
CUDA device and pins down *why* the GPU backend declares ``replay_only`` instead
of claiming an exact state it does not have.
"""

from __future__ import annotations

import json
import pickle

import numpy as np
import pytest
from qphase.backend import rng_state as rng_state_module
from qphase.backend.numpy_backend import NumpyBackend
from qphase.backend.rng_state import (
    RNG_STATE_FORMAT,
    RNG_STATE_VERSION,
    RngRecoverability,
    RngState,
    RngStateIncompatibleError,
    RngStateUnavailableError,
    export_rng_state,
    require_exact_rng_state,
    restore_rng_state,
    rng_capabilities,
)

from tests.conftest import cuda_available

SHAPES = ((3, 4), (7,), (2, 5, 3), (), (6,))


def _draw(handle, shapes):
    return [handle.standard_normal(size=shape) for shape in shapes]


def _equal(left, right) -> bool:
    return all(np.array_equal(a, b) for a, b in zip(left, right, strict=True))


# -- NumPy: capabilities and exact round trip ---------------------------------


def test_numpy_reports_exact_rng_state_capability():
    backend = NumpyBackend()
    capabilities = rng_capabilities(backend)

    assert capabilities.backend == "numpy"
    assert capabilities.algorithm == "numpy.pcg64"
    assert capabilities.recoverability is RngRecoverability.EXACT
    assert capabilities.exports_state is True
    assert capabilities.state_format == RNG_STATE_FORMAT
    assert capabilities.state_version == RNG_STATE_VERSION
    assert capabilities.device is None
    assert capabilities.device_bound is False
    assert require_exact_rng_state(backend) == capabilities


def test_exported_state_is_a_portable_versioned_envelope():
    backend = NumpyBackend()
    handle = backend.rng(2024)
    _draw(handle, SHAPES[:2])

    state = export_rng_state(backend, handle)
    assert isinstance(state, RngState)
    assert state.format == RNG_STATE_FORMAT
    assert state.version == RNG_STATE_VERSION
    assert state.backend == "numpy"
    assert state.algorithm == "numpy.pcg64"
    assert state.recoverability is RngRecoverability.EXACT
    assert state.device is None

    # No opaque objects: the payload is plain JSON and survives a byte round trip.
    decoded = json.loads(state.to_bytes().decode("utf-8"))
    assert decoded["payload"]["bit_generator"] == "PCG64"
    assert isinstance(decoded["payload"]["state"]["state"], int)
    assert RngState.from_bytes(state.to_bytes()).to_dict() == state.to_dict()


@pytest.mark.parametrize(
    ("generator_type", "algorithm"),
    [
        (np.random.PCG64, "numpy.pcg64"),
        (np.random.MT19937, "numpy.mt19937"),
        (np.random.Philox, "numpy.philox"),
        (np.random.SFC64, "numpy.sfc64"),
    ],
)
def test_numpy_state_round_trip_reproduces_the_exact_sequence(
    generator_type, algorithm: str
):
    """Export → keep drawing → restore → redraw gives value-identical draws."""
    backend = NumpyBackend()
    handle = np.random.Generator(generator_type(987654321))
    _draw(handle, SHAPES[:2])

    state = export_rng_state(backend, handle)
    assert state.algorithm == algorithm
    reference = _draw(handle, SHAPES)
    assert state.payload != export_rng_state(backend, handle).payload

    restored = restore_rng_state(backend, np.random.Generator(generator_type(1)), state)
    assert _equal(_draw(restored, SHAPES), reference)
    # The restored handle continues the very same stream, not a fresh one.
    assert _equal(_draw(restored, SHAPES), _draw(handle, SHAPES))


def test_restore_reproduces_the_position_for_any_following_shape_sequence():
    """Restoring is a position, not a seed: another shape sequence still matches."""
    backend = NumpyBackend()
    handle = backend.rng(31337)
    _draw(handle, SHAPES[:3])
    state = export_rng_state(backend, handle)

    # The original continues with one shape sequence...
    original_tail = _draw(handle, [(2, 2), (9,)])
    # ... the restored handle is free to ask for a different one.
    restored = restore_rng_state(backend, backend.rng(31337), state)
    assert _equal(_draw(restored, [(2, 2), (9,)]), original_tail)

    reseeded = restore_rng_state(backend, backend.rng(999), state)
    assert _equal(_draw(reseeded, [(2, 2), (9,)]), original_tail)

    # ... and a different draw order from the same position is a different stream.
    reordered = restore_rng_state(backend, backend.rng(0), state)
    swapped = _draw(reordered, [(9,), (2, 2)])
    assert not _equal(swapped, original_tail)


def test_state_survives_the_byte_envelope_before_restoring():
    backend = NumpyBackend()
    handle = backend.rng(555)
    _draw(handle, SHAPES[:4])
    state = export_rng_state(backend, handle)
    reference = _draw(handle, SHAPES)

    envelope = RngState.from_bytes(state.to_bytes())
    assert envelope.to_dict() == state.to_dict()

    restored = restore_rng_state(backend, backend.rng(0), envelope)
    assert _equal(_draw(restored, SHAPES), reference)


def test_spawned_handles_expose_independent_exact_states():
    backend = NumpyBackend()
    first, second = backend.spawn_rngs(4242, 2)
    _draw(first, SHAPES[:2])
    _draw(second, SHAPES[:2])

    first_state = export_rng_state(backend, first)
    second_state = export_rng_state(backend, second)
    assert first_state.payload != second_state.payload

    first_tail = _draw(first, SHAPES)
    restore_rng_state(backend, first, first_state)
    assert _equal(_draw(first, SHAPES), first_tail)
    second_tail = _draw(second, SHAPES)
    restore_rng_state(backend, second, second_state)
    assert _equal(_draw(second, SHAPES), second_tail)


def test_randn_into_matches_numpy_normal_byte_for_byte():
    backend = NumpyBackend()
    plain = backend.rng(77)
    buffered = backend.rng(77)
    out = np.empty((5, 3), dtype=np.float64)
    expected = _draw(plain, [(5, 3)])[0]
    state_before = export_rng_state(backend, buffered)
    backend.randn_into(buffered, out)
    restore_rng_state(backend, buffered, state_before)
    np.testing.assert_array_equal(out, expected)


def test_float32_draws_keep_exact_positions():
    """A float32 draw consumes the same stream, so its position is exact too."""
    backend = NumpyBackend()
    handle = backend.rng(88)
    backend.randn(handle, (4, 4), np.float32)
    state = export_rng_state(backend, handle)
    reference = handle.standard_normal(size=(3,))
    restored = restore_rng_state(backend, backend.rng(0), state)
    np.testing.assert_array_equal(restored.standard_normal(size=(3,)), reference)


# -- NumPy: rejection paths -----------------------------------------------------


def test_export_rejects_non_generator_handles():
    backend = NumpyBackend()
    with pytest.raises(RngStateIncompatibleError, match="Generator"):
        backend.export_rng_state(np.random.RandomState(3))  # legacy handle
    with pytest.raises(RngStateIncompatibleError, match="Generator"):
        backend.restore_rng_state(object(), export_rng_state(backend, backend.rng(1)))


def test_incompatible_envelopes_are_rejected():
    backend = NumpyBackend()
    handle = backend.rng(4)
    state = export_rng_state(backend, handle)
    decoded = state.to_dict()

    with pytest.raises(RngStateIncompatibleError, match="unknown RNG state format"):
        RngState.from_dict({**decoded, "format": "qphase.rng_state/0"})
    with pytest.raises(RngStateIncompatibleError, match="version 2 is not supported"):
        RngState.from_dict({**decoded, "version": RNG_STATE_VERSION + 1})
    with pytest.raises(RngStateIncompatibleError, match="fields mismatch"):
        RngState.from_dict({**decoded, "extra": 1})
    with pytest.raises(RngStateIncompatibleError, match="fields mismatch"):
        RngState.from_dict(
            {key: value for key, value in decoded.items() if key != "payload"}
        )
    with pytest.raises(RngStateIncompatibleError, match="not valid UTF-8 JSON"):
        RngState.from_bytes(b"{not json")


def test_state_from_another_backend_or_algorithm_is_rejected():
    backend = NumpyBackend()
    handle = backend.rng(5)
    state = export_rng_state(backend, handle)
    decoded = state.to_dict()

    foreign_backend = RngState.from_dict({**decoded, "backend": "cupy"})
    with pytest.raises(RngStateIncompatibleError, match="exported by backend"):
        restore_rng_state(backend, backend.rng(0), foreign_backend)

    foreign_algorithm = RngState.from_dict({**decoded, "algorithm": "numpy.mt19937"})
    with pytest.raises(RngStateIncompatibleError, match="does not match the generator"):
        restore_rng_state(backend, backend.rng(0), foreign_algorithm)

    mt_state = export_rng_state(backend, np.random.Generator(np.random.MT19937(11)))
    with pytest.raises(RngStateIncompatibleError, match="does not match the generator"):
        backend.restore_rng_state(backend.rng(0), mt_state)

    # A tampered payload naming another bit generator is refused as well.
    payload = dict(state.payload)
    payload["bit_generator"] = "MT19937"
    tampered = RngState.from_dict({**decoded, "payload": payload})
    with pytest.raises(RngStateIncompatibleError, match="bit generator"):
        backend.restore_rng_state(backend.rng(0), tampered)


def test_backend_without_a_declaration_reports_unsupported():
    class SilentBackend:
        def backend_name(self) -> str:
            return "silent"

    capabilities = rng_capabilities(SilentBackend())
    assert capabilities.recoverability is RngRecoverability.UNSUPPORTED
    assert capabilities.exports_state is False
    assert "does not declare" in capabilities.notes

    with pytest.raises(RngStateUnavailableError, match="silent"):
        require_exact_rng_state(SilentBackend())
    with pytest.raises(RngStateUnavailableError, match="not available"):
        export_rng_state(SilentBackend(), object())


def test_non_portable_payloads_are_rejected():
    class Opaque:
        pass

    with pytest.raises(RngStateIncompatibleError, match="non-portable"):
        rng_state_module.encode_state_payload({"handle": Opaque()})
    with pytest.raises(RngStateIncompatibleError, match="keys must be strings"):
        rng_state_module.encode_state_payload({1: "one"})
    with pytest.raises(RngStateIncompatibleError, match="malformed array record"):
        rng_state_module.decode_state_payload({"__ndarray__": {"dtype": "unparseable"}})


def test_payload_array_encoding_round_trips():
    array = np.arange(12, dtype=np.uint64).reshape(3, 4)
    payload = {"key": array, "pos": 5, "nested": {"flags": [True, False]}}
    encoded = rng_state_module.encode_state_payload(payload)
    assert json.loads(json.dumps(encoded)) == encoded
    decoded = rng_state_module.decode_state_payload(encoded)
    assert decoded["pos"] == 5
    assert decoded["nested"] == {"flags": [True, False]}
    assert decoded["key"].dtype == array.dtype
    np.testing.assert_array_equal(decoded["key"], array)


# -- CuPy: verified replay-only declaration ------------------------------------


def _cupy_backend():
    pytest.importorskip("cupy")
    if not cuda_available():
        pytest.skip("CUDA device not available")
    from qphase.backend.cupy_backend import CuPyBackend

    return CuPyBackend()


def test_cupy_declares_replay_only_and_refuses_exact_state():
    backend = _cupy_backend()
    capabilities = rng_capabilities(backend)

    assert capabilities.backend == "cupy"
    assert capabilities.algorithm == "cupy.xorwow"
    assert capabilities.recoverability is RngRecoverability.REPLAY_ONLY
    assert capabilities.exports_state is False
    assert capabilities.device_bound is True
    assert capabilities.device is not None
    assert "no documented serializable state" in capabilities.notes
    assert "replays from the last committed batch boundary" in capabilities.notes

    handle = backend.rng(1234)
    with pytest.raises(RngStateUnavailableError, match="replay_only") as export_info:
        export_rng_state(backend, handle)
    assert export_info.value.hint is not None
    assert "replay" in export_info.value.hint.lower()

    state = RngState(
        format=RNG_STATE_FORMAT,
        version=RNG_STATE_VERSION,
        backend="cupy",
        algorithm="cupy.xorwow",
        recoverability=RngRecoverability.REPLAY_ONLY,
        device=capabilities.device,
        payload={},
    )
    with pytest.raises(RngStateUnavailableError, match="replay_only"):
        restore_rng_state(backend, handle, state)
    with pytest.raises(RngStateUnavailableError, match="cannot export an exact RNG"):
        backend.export_rng_state(handle)
    with pytest.raises(RngStateUnavailableError, match="cannot restore an exact RNG"):
        backend.restore_rng_state(handle, state)


def test_cupy_generator_has_no_supported_state_api():
    """Pin the evidence behind the replay-only declaration to the real library."""
    cupy = pytest.importorskip("cupy")
    if not cuda_available():
        pytest.skip("CUDA device not available")

    generator = cupy.random.default_rng(14)
    bit_generator = generator.bit_generator
    # ``state`` is a method returning an opaque cuRAND handle, not a state dict.
    assert callable(bit_generator.state)
    assert not isinstance(getattr(bit_generator, "state", None), dict)
    assert isinstance(bit_generator.state(), int)

    legacy = cupy.random.RandomState(3)
    assert not hasattr(legacy, "get_state")
    with pytest.raises(TypeError, match="cannot pickle"):
        pickle.dumps(generator)

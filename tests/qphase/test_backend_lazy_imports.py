"""T01: importing the core never loads an optional backend library.

``import qphase.backend`` used to import ``cupy_backend`` eagerly, so every
process that touched ``qphase.data`` (and every core test) initialized CuPy on a
machine where it happens to be installed. The optional backend classes are now
resolved on first attribute access; the library itself stays absent until the
class is really requested.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

#: Libraries an optional backend needs. None of them may be loaded by simply
#: importing the core packages.
_OPTIONAL_LIBRARIES = ("cupy", "numba", "torch")


def _probe(imports: str) -> str:
    code = (
        "import sys\n" + imports + "\n"
        "loaded = [name for name in sys.modules if name.split('.')[0] in "
        f"{_OPTIONAL_LIBRARIES!r}]\n"
        "assert not loaded, loaded\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_importing_qphase_data_does_not_load_an_optional_backend_library():
    """A clean interpreter keeps CuPy (and Numba/PyTorch) out of ``sys.modules``."""
    assert _probe("import qphase").strip() == "ok"


def test_importing_the_backend_package_does_not_load_cupy():
    """``qphase.backend`` itself imports only NumPy and the RNG contract."""
    assert _probe("import qphase.backend").strip() == "ok"


def test_importing_the_data_layer_does_not_load_cupy():
    """The data layer pulls the backend package; it must not pull CuPy."""
    assert _probe("import qphase, qphase.backend, qphase.data").strip() == "ok"


def test_the_eager_names_are_still_attributes_of_the_package():
    from qphase import backend

    assert backend.NumpyBackend is not None
    assert backend.BackendBase is not None
    assert "CuPyBackend" in dir(backend)


@pytest.mark.gpu
def test_the_lazy_cupy_backend_is_importable_and_instantiates():
    """The lazy path is a deferral, not a removal: explicit access still works."""
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDevice()
    except Exception:  # pragma: no cover - no CUDA device
        pytest.skip("CUDA device unavailable")

    from qphase.backend import CuPyBackend

    backend = CuPyBackend()
    value = backend.asarray([1.0, 2.0])
    assert backend.backend_name() == "cupy"
    assert value.shape == (2,)

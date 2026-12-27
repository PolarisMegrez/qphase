"""Exercise installed release wheels from an isolated Python environment.

Run with python -I tools/verify_release.py in an environment containing only
the three public QPhase packages and their dependencies. The model directory
comes from the example project, independently of package installation.
"""

from __future__ import annotations

import importlib.metadata as metadata
import importlib.util
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

_WORKFLOW = """\
schema: qphase.workflow/2
id: release_smoke
title: CPU installation check
collection: examples
jobs:
- name: simulate
  save: true
  engine:
    sde:
      t0: 0.0
      t1: 0.32
      dt: 0.01
      n_traj: 2
      seed: 21817
      trajectory_output: {stride: 1}
      ic: [["1.0+0.0j", "0.0+0.0j"]]
  backend:
    numpy: {float_dtype: float64}
  integrator:
    euler_maruyama: {}
  model:
    vdp_2mode:
      omega_a: 1.0
      omega_b: 1.0
      gamma_a: 0.1
      gamma_b: 0.1
      Gamma: 1.0
      g: 0.5
"""


def _check_installation() -> None:
    if importlib.util.find_spec("qphase_cam") is not None:
        raise RuntimeError("use an environment without the workspace-only CAM package")
    versions = set()
    for name in ("qphase", "qphase-sde", "qphase-viz"):
        package = metadata.distribution(name)
        versions.add(package.version)
        entries = {e.name: e for e in package.entry_points if e.group == "qphase"}
        print(name, package.version, len(entries), "plugin entries")
        for entry in entries.values():
            if not entry.name.startswith("backend.") or entry.name == "backend.numpy":
                entry.load()
        required = {
            "qphase": "backend.numpy",
            "qphase-sde": "engine.sde",
            "qphase-viz": "engine.viz",
        }
        if required[name] not in entries:
            raise RuntimeError(f"missing {required[name]}")
    if len(versions) != 1:
        raise RuntimeError("release versions disagree")


def _read_and_plot(directory: Path) -> None:
    import numpy as np
    from qphase.data import load_bundle, load_products
    from qphase_viz.plotters.evolution import TimeSeriesPlotter

    (manifest,) = (directory / "runs").rglob("artifact_manifest.json")
    products = load_products(manifest.parent)
    signal = products["trajectories"]
    values = np.asarray(signal.handle("alpha").materialize())
    if values.size != 2 * 33 * 2 or not np.isfinite(values).all():
        raise ValueError(f"unexpected trajectory payload {values.shape}")
    (image,) = TimeSeriesPlotter(plots=[{"channels": [0]}]).plot(
        load_bundle(manifest.parent), directory, "png"
    )
    if not image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
        raise RuntimeError("missing PNG output")
    print("Cross-process read and Viz rendering succeeded", values.shape)


def main() -> None:
    """Initialize an isolated project, run once and reopen in another process."""
    if not sys.flags.isolated:
        raise RuntimeError("use python -I to exclude local imports")
    if len(sys.argv) == 2 and sys.argv[1] == "--read":
        _read_and_plot(Path.cwd())
        return
    _check_installation()
    executable = Path(sysconfig.get_path("scripts")) / (
        "qphase.exe" if os.name == "nt" else "qphase"
    )
    with tempfile.TemporaryDirectory(prefix="qphase-release-") as tmp:
        root = Path(tmp)
        env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(root / "mpl"))
        for key in list(env):
            if key.startswith(("QPHASE_", "PYTHONPATH")):
                del env[key]
        env["HOME"] = env["USERPROFILE"] = str(root)
        subprocess.run(
            [executable, "project", "init", "example"], cwd=root, check=True, env=env
        )
        project = root / "example"
        shutil.copytree(
            Path(__file__).resolve().parents[1] / "models",
            project / "models",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            dirs_exist_ok=True,
        )
        target = project / "configs/workflows/examples/release_smoke.yaml"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_WORKFLOW, encoding="utf-8")
        for command in (
            [executable, "run", "release_smoke", "--plan"],
            [executable, "run", "release_smoke"],
            [sys.executable, "-I", Path(__file__).resolve(), "--read"],
        ):
            subprocess.run(command, cwd=project, check=True, env=env)


if __name__ == "__main__":
    main()

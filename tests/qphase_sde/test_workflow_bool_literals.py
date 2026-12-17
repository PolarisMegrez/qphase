"""Workflow YAMLs must quote enum literals that PyYAML would parse as booleans.

A bare ``off`` in a workflow is parsed as ``False`` and rejected by the schema,
so a job written that way never validated. These five workflows carry such a
literal in ``engine.sde.trajectory_batching``; the files must validate both as
workflows and, job by job, as SDE engine configurations.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from qphase.core.config import WorkflowSpec
from qphase_sde.engine import EngineConfig

_REPO_ROOT = Path(__file__).resolve().parents[2]

#: Workflows whose SDE jobs keep ``trajectory_batching: "off"``.
_BATCHING_OFF_WORKFLOWS = [
    "configs/workflows/kerr_full_3mode/kerr_full_3mode_kf3f_004_fig1_trajectory_gpu.yaml",
    "configs/workflows/kerr_full_3mode/kerr_full_3mode_kf3f_004_publication_response_stencil_a5000.yaml",
    "configs/workflows/kerr_full_3mode/kerr_full_3mode_kf3f_004_publication_response_stencil_a5000_seed_c.yaml",
    "configs/workflows/kerr_full_3mode/kerr_full_3mode_kf3f_004_publication_response_stencil_a5000_seed_d.yaml",
    "configs/workflows/kerr_full_3mode/kerr_full_3mode_kf3f_004_publication_response_stencil_a5000_seed_e.yaml",
    "configs/workflows/kerr_full_3mode/kerr_full_3mode_kf3f_004_publication_response_stencil_a5000_seed_f.yaml",
]


@pytest.mark.parametrize(
    "workflow_path",
    _BATCHING_OFF_WORKFLOWS,
    ids=[Path(path).stem for path in _BATCHING_OFF_WORKFLOWS],
)
def test_workflow_validates_and_every_sde_job_builds_its_config(workflow_path):
    document = yaml.safe_load((_REPO_ROOT / workflow_path).read_text(encoding="utf-8"))
    workflow = WorkflowSpec.model_validate(document)
    assert workflow.jobs

    sde_jobs = [
        job
        for job in document["jobs"]
        if isinstance(job.get("engine"), dict) and "sde" in job["engine"]
    ]
    assert sde_jobs
    for job in sde_jobs:
        config = EngineConfig(**job["engine"]["sde"])
        assert config.trajectory_batching == "off"
        # The quoted literal survives the round trip as a string, never a bool.
        assert not isinstance(config.trajectory_batching, bool)


def test_no_workflow_contains_an_unquoted_off_literal_for_trajectory_batching():
    offenders = []
    for path in sorted((_REPO_ROOT / "configs/workflows").rglob("*.yaml")):
        for number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            stripped = line.strip()
            if not stripped.startswith("trajectory_batching:"):
                continue
            value = stripped.split(":", 1)[1].strip()
            if value in {"off", "on", "yes", "no"}:
                offenders.append(f"{path.relative_to(_REPO_ROOT)}:{number}")
    assert offenders == []

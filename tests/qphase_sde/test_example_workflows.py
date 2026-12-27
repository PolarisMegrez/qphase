"""Compile the public project examples without creating a simulation or backend."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from qphase.core.compiler import CompiledWorkflow
from qphase.core.workflow import load_workflow
from qphase.service.scheduler import SchedulerService

_ROOT = Path(__file__).resolve().parents[2] / "configs" / "workflows"


@pytest.mark.integration
def test_example_workflows_compile_and_preserve_signal_bindings():
    """Exercise plugin schemas, typed inputs and the queued request round trip."""
    service = SchedulerService()
    workflows = sorted(_ROOT.rglob("*.yaml"))
    assert workflows
    for path in workflows:
        try:
            compiled = service.compile_workflow(load_workflow(path))
            payload = json.loads(json.dumps(compiled.to_payload()))
            restored = CompiledWorkflow.from_payload(payload)
            assert restored.to_payload() == payload
            for job in restored.jobs:
                if job.engine_name != "sde" or job.product_graph is None:
                    continue
                if job.engine_config.get("mode") == "analyze":
                    continue
                for binding in job.product_graph.external_inputs:
                    if binding.requirement == "signal":
                        # Name inference would request a nonexistent input.signal.
                        assert binding.product == "trajectories", job.name
        except Exception as exc:
            raise AssertionError(f"invalid example {path.relative_to(_ROOT)}") from exc

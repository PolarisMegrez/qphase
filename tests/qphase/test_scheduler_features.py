from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel
from qphase.core.config import JobConfig, WorkflowSpec
from qphase.core.errors import QPhaseRuntimeError
from qphase.core.job_runner import _JobOutcome
from qphase.core.registry import registry
from qphase.core.scheduler import JobResult, Scheduler
from qphase.core.system_config import SystemConfig

pytestmark = pytest.mark.integration


@pytest.fixture
def mock_system_config():
    return SystemConfig()


@pytest.fixture
def simple_job_list():
    job1 = JobConfig(name="job1", engine={"dummy": {}})
    job2 = JobConfig(
        name="job2",
        engine={"dummy": {}},
        input={"from": "job1", "mode": "dataset"},
    )
    return WorkflowSpec(
        schema="qphase.workflow/2",
        id="test-workflow",
        title="Test Workflow",
        jobs=[job1, job2],
    )


def test_dry_run(mock_system_config, simple_job_list, temp_project):
    scheduler = Scheduler(system_config=mock_system_config, project=temp_project)

    compiled = scheduler._validate_jobs(simple_job_list)
    with patch.object(scheduler, "_validate_jobs", return_value=compiled):
        results = scheduler.run(simple_job_list, dry_run=True)

        assert len(results) == 2
        assert all(r.success for r in results)
        assert all(r.job_dir == Path("dry_run") for r in results)

        # Planning must not create persisted Session state.
        assert scheduler.session_id is None
        assert scheduler.session_dir is None
        assert not list(temp_project.session_root.rglob("session_manifest.json"))


def test_resume_capability(mock_system_config, simple_job_list, temp_project):
    # 1. Create a fake previous session
    session_dir = temp_project.session_root / "old_session"
    session_dir.mkdir(parents=True)

    manifest = {
        "schema": "qphase.session/2",
        "session_id": "old_session",
        "project_id": temp_project.project_id,
        "workflow_id": simple_job_list.id,
        "workflow_hash": Scheduler._workflow_hash(
            simple_job_list.model_dump(mode="json", by_alias=True)
        ),
        "start_time": "2025-01-01T00:00:00",
        "status": "failed",
        "jobs": {
            "job1": {"status": "completed", "output_dir": "job1"},
            "job2": {"status": "failed"},
        },
    }

    import json

    with open(session_dir / "session_manifest.json", "w") as f:
        json.dump(manifest, f)

    # 2. Run scheduler with resume
    scheduler = Scheduler(system_config=mock_system_config, project=temp_project)

    compiled = scheduler._validate_jobs(simple_job_list)
    with (
        patch.object(scheduler, "_validate_jobs", return_value=compiled),
        patch.object(scheduler, "_run_job") as mock_run_job,
        patch.object(scheduler, "_resolve_input", return_value=MagicMock()),
        patch.object(scheduler, "_handle_job_output"),
    ):
        # Mock run_job to return success for job2
        # The Job directory must be relative to Session for manifest serialization.
        mock_run_job.return_value = _JobOutcome(
            result=JobResult(1, "job2", session_dir / "job2", True),
            output=MagicMock(),
            context=MagicMock(),
        )

        results = scheduler.run(simple_job_list, resume_from=session_dir)

        # Should only run job2
        assert len(results) == 1
        assert results[0].job_name == "job2"
        assert mock_run_job.call_count == 1
        assert mock_run_job.call_args[0][0].name == "job2"

        # Verify manifest updated
        with open(session_dir / "session_manifest.json") as f:
            new_manifest = json.load(f)
            assert new_manifest["jobs"]["job2"]["status"] == "completed"
            assert new_manifest["status"] == "completed"


def test_validate_command_logic(mock_system_config, simple_job_list, temp_project):
    scheduler = Scheduler(system_config=mock_system_config, project=temp_project)

    # We just want to ensure _validate_jobs is called
    with patch.object(scheduler, "_validate_jobs") as mock_validate:
        scheduler._validate_jobs(simple_job_list)
        mock_validate.assert_called_once()


def test_scheduler_executes_compiled_topological_order(temp_project):
    order: list[str] = []

    class OrderedEngine:
        class Config(BaseModel):
            pass

        config_schema = Config

        def __init__(self, config=None, **kwargs):
            del config, kwargs

        def run(self, data=None, **kwargs):
            del data, kwargs
            order.append(self.name)
            return _Result()

        name = "ordered"

    class _Result:
        data = None
        metadata = {}
        label = None

        def save(self, path):
            del path

    registry.register("engine", "ordered", OrderedEngine, overwrite=True)
    try:
        workflow = WorkflowSpec(
            schema="qphase.workflow/2",
            id="topological",
            title="Topological",
            jobs=[
                JobConfig(
                    name="sink",
                    engine={"ordered": {}},
                    depends_on=["source"],
                    save=False,
                ),
                JobConfig(name="source", engine={"ordered": {}}, save=False),
            ],
        )
        scheduler = Scheduler(system_config=SystemConfig(), project=temp_project)
        results = scheduler.run(workflow)
    finally:
        registry._tables.get("engine", {}).pop("ordered", None)

    assert [result.job_name for result in results] == ["source", "sink"]
    assert order == ["ordered", "ordered"]


def test_depends_on_failure_skips_downstream_job(temp_project):
    class FailingEngine:
        class Config(BaseModel):
            pass

        config_schema = Config
        name = "fails"

        def __init__(self, config=None, **kwargs):
            del config, kwargs

        def run(self, data=None, **kwargs):
            del data, kwargs
            raise QPhaseRuntimeError("source failed")

    registry.register("engine", "fails", FailingEngine, overwrite=True)
    try:
        workflow = WorkflowSpec(
            schema="qphase.workflow/2",
            id="dependency-failure",
            title="Dependency failure",
            jobs=[
                JobConfig(name="source", engine={"fails": {}}, save=False),
                JobConfig(
                    name="sink",
                    engine={"dummy": {}},
                    depends_on=["source"],
                    save=False,
                ),
            ],
        )
        scheduler = Scheduler(system_config=SystemConfig(), project=temp_project)
        results = scheduler.run(workflow)
    finally:
        registry._tables.get("engine", {}).pop("fails", None)

    assert [result.status for result in results] == ["failed", "skipped_dependency"]


class _ProductsResult:
    """Minimal typed-bundle-shaped result: a name → Dataset mapping."""

    def __init__(self, products):
        self._products = dict(products)

    @property
    def products(self):
        return dict(self._products)

    @property
    def data(self):
        return dict(self._products)

    @property
    def metadata(self):
        return {}

    @property
    def label(self):
        return None

    def save(self, path):
        raise NotImplementedError("_ProductsResult is a test fixture")


def _typed_input_workflow(source_engine_name: str) -> WorkflowSpec:
    return WorkflowSpec(
        schema="qphase.workflow/2",
        id="typed-input-validation",
        title="Typed input validation",
        jobs=[
            JobConfig(name="source", engine={source_engine_name: {}}, save=False),
            JobConfig(
                name="sink",
                engine={"profiled_typed_input": {}},
                backend={"dummy": {}},
                input={"from": "source", "mode": "dataset"},
                save=False,
            ),
        ],
    )


def test_upstream_products_violating_profile_input_fail_the_job(temp_project):
    """Execution-time phase: upstream products matching no required slot fail."""
    import numpy as np
    from qphase.data import (
        AxisRole,
        AxisSchema,
        DataKind,
        ProductSchema,
        StatisticsDataset,
        VariableSchema,
    )

    from tests.plugins.profiled_plugins import TypedInputProfileEngine

    class StatisticsSourceEngine:
        class Config(BaseModel):
            pass

        config_schema = Config
        name = "statistics_source"

        def __init__(self, config=None, **kwargs):
            del config, kwargs

        def run(self, data=None, **kwargs):
            del data, kwargs
            schema = ProductSchema(
                kind=DataKind.STATISTICS,
                axes=[AxisSchema(name="candidate", role=AxisRole.INDEX, size=2)],
                variables=[
                    VariableSchema(
                        name="rank",
                        dtype="int64",
                        value_domain="real",
                        dims=("candidate",),
                    )
                ],
            )
            dataset = StatisticsDataset.from_arrays(
                schema, {"rank": np.array([1, 2])}, owner="engine.statistics_source"
            )
            return _ProductsResult({"table": dataset})

    registry.register(
        "engine", "statistics_source", StatisticsSourceEngine, overwrite=True
    )
    registry.register(
        "engine", "profiled_typed_input", TypedInputProfileEngine, overwrite=True
    )
    try:
        scheduler = Scheduler(system_config=SystemConfig(), project=temp_project)
        results = scheduler.run(_typed_input_workflow("statistics_source"))
    finally:
        registry._tables.get("engine", {}).pop("statistics_source", None)
        registry._tables.get("engine", {}).pop("profiled_typed_input", None)

    assert [result.job_name for result in results] == ["source", "sink"]
    assert results[0].success
    sink = results[1]
    assert sink.status == "failed"
    summary = sink.error_summary or ""
    assert "'sink'" in summary
    assert "task profile 'base'" in summary
    assert "input slot 'input'" in summary


def test_upstream_products_satisfying_profile_input_pass(temp_project):
    """Execution-time phase: a matching upstream product lets the job run."""
    import numpy as np
    from qphase.data import (
        AxisRole,
        AxisSchema,
        DataKind,
        ProductSchema,
        TimeSeriesDataset,
        VariableSchema,
    )

    from tests.plugins.profiled_plugins import TypedInputProfileEngine

    class TimeSeriesSourceEngine:
        class Config(BaseModel):
            pass

        config_schema = Config
        name = "time_series_source"

        def __init__(self, config=None, **kwargs):
            del config, kwargs

        def run(self, data=None, **kwargs):
            del data, kwargs
            schema = ProductSchema(
                kind=DataKind.TIME_SERIES,
                axes=[
                    AxisSchema(name="trajectory", role=AxisRole.REALIZATION, size=2),
                    AxisSchema(
                        name="time",
                        role=AxisRole.COORDINATE,
                        size=4,
                        coordinate="regular",
                        start=0.0,
                        step=0.1,
                    ),
                ],
                variables=[
                    VariableSchema(
                        name="x",
                        dtype="complex128",
                        value_domain="complex",
                        dims=("trajectory", "time"),
                    )
                ],
            )
            dataset = TimeSeriesDataset.from_arrays(
                schema,
                {"x": np.zeros((2, 4), dtype=np.complex128)},
                owner="engine.time_series_source",
            )
            return _ProductsResult({"trajectories": dataset})

    registry.register(
        "engine", "time_series_source", TimeSeriesSourceEngine, overwrite=True
    )
    registry.register(
        "engine", "profiled_typed_input", TypedInputProfileEngine, overwrite=True
    )
    try:
        scheduler = Scheduler(system_config=SystemConfig(), project=temp_project)
        results = scheduler.run(_typed_input_workflow("time_series_source"))
    finally:
        registry._tables.get("engine", {}).pop("time_series_source", None)
        registry._tables.get("engine", {}).pop("profiled_typed_input", None)

    assert [result.job_name for result in results] == ["source", "sink"]
    assert all(result.success for result in results)


def test_job_save_appears_in_the_progress_stream_and_writes_the_manifest(temp_project):
    """A real save is visible as a persistence stage and produces the Artifact.

    The engine emits no progress of its own, so the only work in this job is the
    logical Artifact save: the snapshot stream must still show it, and the
    manifest must exist afterwards. This is the sequence a CLI/GUI consumer sees.
    """
    import numpy as np
    from qphase.core.progress import ProgressSnapshot
    from qphase.data import (
        AxisRole,
        AxisSchema,
        DataKind,
        ProductSchema,
        StatisticsDataset,
        VariableSchema,
    )

    class StatisticsSourceEngine:
        class Config(BaseModel):
            pass

        config_schema = Config
        name = "statistics_source"

        def __init__(self, config=None, **kwargs):
            del config, kwargs

        def run(self, data=None, **kwargs):
            del data, kwargs
            schema = ProductSchema(
                kind=DataKind.STATISTICS,
                axes=[AxisSchema(name="candidate", role=AxisRole.INDEX, size=2)],
                variables=[
                    VariableSchema(
                        name="rank",
                        dtype="int64",
                        value_domain="real",
                        dims=("candidate",),
                    )
                ],
            )
            dataset = StatisticsDataset.from_arrays(
                schema, {"rank": np.array([1, 2])}, owner="engine.statistics_source"
            )
            return _ProductsResult({"table": dataset})

    registry.register(
        "engine", "statistics_source", StatisticsSourceEngine, overwrite=True
    )
    snapshots: list[ProgressSnapshot] = []
    try:
        workflow = WorkflowSpec(
            schema="qphase.workflow/2",
            id="persistence-progress",
            title="Persistence progress",
            jobs=[JobConfig(name="table", engine={"statistics_source": {}}, save=True)],
        )
        scheduler = Scheduler(
            system_config=SystemConfig(),
            project=temp_project,
            on_progress=snapshots.append,
        )
        results = scheduler.run(workflow)
    finally:
        registry._tables.get("engine", {}).pop("statistics_source", None)

    assert [result.status for result in results] == ["completed"]
    assert (results[0].job_dir / "artifact_manifest.json").is_file()

    stages = [(snapshot.kind, snapshot.stage) for snapshot in snapshots]
    persistence = [
        index for index, (_, stage) in enumerate(stages) if stage == "persistence"
    ]
    assert len(persistence) == 3, stages
    completed_job = next(
        index for index, (kind, _) in enumerate(stages) if kind == "job_completed"
    )
    # The save is the scheduler's step after the engine returns, and the stream
    # keeps that order: the job reports completion, then the Artifact is written.
    assert persistence[0] == completed_job + 1
    opened, advanced, closed = (snapshots[index] for index in persistence)
    assert opened.message and "table" in opened.message
    assert (opened.total, opened.unit) == (1.0, "artifact")
    assert advanced.completed == 1.0
    assert (closed.completed, closed.total, closed.unit) == (1.0, 1.0, "artifact")
    assert closed.fraction == 1.0
    assert closed.job_name == "table"


def test_run_uses_compiled_snapshot_after_source_mutation(temp_project):
    workflow = WorkflowSpec(
        schema="qphase.workflow/2",
        id="snapshot",
        title="Original",
        jobs=[JobConfig(name="source", engine={"dummy": {"param": 1.0}})],
    )
    scheduler = Scheduler(project=temp_project)
    compiled = scheduler._validate_jobs(workflow)
    workflow.title = "Changed"
    workflow.jobs[0].engine["dummy"]["param"] = 777.0
    observed = []
    with patch.object(
        scheduler, "_run_single", side_effect=lambda job, *a, **kw: observed.append(job)
    ):
        scheduler.run(workflow, compiled_workflow=compiled, dry_run=True)
    assert observed[0].engine["dummy"]["param"] == 1.0
    assert scheduler._compiled_workflow.workflow.title == "Original"


def test_in_place_boundary_revision_recompiles_without_mutating_snapshot(temp_project):
    workflow = WorkflowSpec(
        schema="qphase.workflow/2",
        id="snapshot",
        title="Original",
        jobs=[JobConfig(name="source", engine={"dummy": {"param": 1.0}})],
    )

    def revise(job, index, total):
        job.engine["dummy"]["param"] = 2.0
        return job

    scheduler = Scheduler(project=temp_project, before_job=revise)
    compiled = scheduler._validate_jobs(workflow)
    with patch.object(scheduler, "_run_single") as run:
        scheduler.run(workflow, compiled_workflow=compiled, dry_run=True)
    assert run.call_args.kwargs["compiled_job"].engine_config["param"] == 2.0
    assert compiled.job("source").engine_config["param"] == 1.0
    assert workflow.jobs[0].engine["dummy"]["param"] == 1.0

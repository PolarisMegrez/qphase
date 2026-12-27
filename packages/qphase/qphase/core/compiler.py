"""Compile a logical workflow before any engine or worker starts.

The compiler is deliberately limited to control-plane work: it resolves the
project defaults, engine declarations, plugin configuration and logical data
flow. It never instantiates an engine or backend and never opens a product
payload; for external job inputs that already exist as artifact directories
it reads only the artifact manifest (product schemas), never payloads.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .config import JobConfig, WorkflowSpec
from .config_loader import (
    get_config_for_job,
    load_project_defaults,
    merge_plugin_config_sections,
)
from .errors import ErrorCode, QPhaseConfigError, QPhasePluginError
from .plugin_graph import merge_plugin_config
from .project import ProjectContext
from .protocols import EngineManifest
from .registry import RegistryView, registry
from .scan import ParameterGrid
from .system_config import SystemConfig
from .tags import (
    freeze_namespace_rule,
    job_tag_assignment_id,
    load_tag_policy,
    validate_declared_tags,
    workflow_tag_assignment_id,
)
from .utils import canonical_json, deep_copy, deep_merge_dicts
from .workflow import workflow_revision

if TYPE_CHECKING:
    # task_profile imports qphase.data at module level; importing it lazily
    # keeps ``qphase.data`` -> ``qphase.core`` import orders cycle-free.
    from ..data.schema import ProductSchema
    from .task_profile import ResolvedTaskProfile

__all__ = ["CompiledJob", "CompiledWorkflow", "WorkflowCompiler"]


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    """Own an independent mapping snapshot and protect its top level."""
    return MappingProxyType(deep_copy(dict(value)))


def _compiled_snapshot_revision(payload: Mapping[str, Any]) -> str:
    """Identify every persisted field without workflow-specific normalization."""
    return hashlib.sha256(canonical_json(dict(payload)).encode("utf-8")).hexdigest()


def _load_dotted_path(dotted_path: str) -> Any:
    """Import a 'module:attr' dotted path."""
    module_name, _, attr = dotted_path.partition(":")
    target: Any = import_module(module_name)
    for part in attr.split("."):
        target = getattr(target, part)
    return target


@dataclass(frozen=True)
class CompiledJob:
    """Immutable control-plane description of one logical job."""

    job: JobConfig
    engine_name: str
    engine_config: Mapping[str, Any]
    merged_config: Mapping[str, Any]
    plugin_config: Mapping[str, Any]
    required_plugins: tuple[str, ...]
    optional_plugins: tuple[str, ...]
    explicit_plugins: tuple[str, ...]
    inherited_plugins: Mapping[str, tuple[str, ...]]
    input_source: str | None
    input_mode: str | None
    output: str | None
    save: bool | str | None
    depends_on: tuple[str, ...]
    parameter_grid: ParameterGrid | None
    product_graph: Any | None = None
    # Snapshot of the resolved conditional task profile; ``None`` for
    # legacy-manifest engines that declare no task profiles.
    task_profile: ResolvedTaskProfile | None = None

    @property
    def name(self) -> str:
        """Logical job name."""
        return self.job.name

    def to_payload(self) -> dict[str, Any]:
        """Serialize the resolved job request without runtime objects."""
        return {
            "job": self.job.model_dump(mode="json", by_alias=True),
            "engine_name": self.engine_name,
            "engine_config": deep_copy(dict(self.engine_config)),
            "merged_config": deep_copy(dict(self.merged_config)),
            "plugin_config": deep_copy(dict(self.plugin_config)),
            "required_plugins": list(self.required_plugins),
            "optional_plugins": list(self.optional_plugins),
            "explicit_plugins": list(self.explicit_plugins),
            "inherited_plugins": {
                namespace: list(names)
                for namespace, names in self.inherited_plugins.items()
            },
            "input_source": self.input_source,
            "input_mode": self.input_mode,
            "output": self.output,
            "save": self.save,
            "depends_on": list(self.depends_on),
            "task_profile": (
                self.task_profile.model_dump(mode="json")
                if self.task_profile is not None
                else None
            ),
            "product_graph": (
                self.product_graph.model_dump(mode="json")
                if self.product_graph is not None
                else None
            ),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> CompiledJob:
        """Restore a resolved job request without registry access."""
        # Imported lazily: restoration is plain model validation and must not
        # touch the plugin registry or dotted-path imports.
        from ..data import ProductGraph
        from .task_profile import ResolvedTaskProfile

        payload = deep_copy(dict(payload))
        job = JobConfig.model_validate(payload["job"])
        parameter_grid = job.scan.compile() if job.scan is not None else None
        raw_profile = payload.get("task_profile")
        return cls(
            job=job,
            engine_name=str(payload["engine_name"]),
            engine_config=_freeze_mapping(payload["engine_config"]),
            merged_config=_freeze_mapping(payload["merged_config"]),
            plugin_config=_freeze_mapping(payload["plugin_config"]),
            required_plugins=tuple(payload["required_plugins"]),
            optional_plugins=tuple(payload["optional_plugins"]),
            explicit_plugins=tuple(payload["explicit_plugins"]),
            inherited_plugins={
                str(namespace): tuple(names)
                for namespace, names in dict(payload["inherited_plugins"]).items()
            },
            input_source=payload.get("input_source"),
            input_mode=payload.get("input_mode"),
            output=payload.get("output"),
            save=payload.get("save"),
            depends_on=tuple(payload["depends_on"]),
            parameter_grid=parameter_grid,
            product_graph=(
                ProductGraph.model_validate(payload["product_graph"])
                if payload.get("product_graph") is not None
                else None
            ),
            task_profile=(
                ResolvedTaskProfile.model_validate(raw_profile)
                if raw_profile is not None
                else None
            ),
        )


@dataclass(frozen=True)
class CompiledWorkflow:
    """Resolved workflow representation shared by planning and execution."""

    workflow: WorkflowSpec
    project_id: str
    jobs: tuple[CompiledJob, ...]
    topological_order: tuple[str, ...]
    revision: str | None = None
    tag_snapshot: Mapping[str, Any] | None = None

    _snapshot_revision: str | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Seal the complete resolved request at construction."""
        # Keep the public models usable, but reject mutation of a resolved
        # request before it can be submitted, persisted, or executed.
        payload = self.to_payload()
        object.__setattr__(self, "_snapshot_revision", payload["snapshot_revision"])

    def job(self, name: str) -> CompiledJob:
        """Return one compiled job by logical name."""
        for item in self.jobs:
            if item.name == name:
                return item
        raise KeyError(f"unknown compiled job {name!r}")

    @property
    def logical_jobs(self) -> tuple[JobConfig, ...]:
        """Return jobs in declared workflow order for execution/reporting."""
        return tuple(item.job for item in self.jobs)

    def to_payload(self) -> dict[str, Any]:
        """Serialize the resolved workflow request for execution recovery."""
        payload = {
            "schema": "qphase.compiled_workflow/1",
            "project_id": self.project_id,
            "workflow": self.workflow.model_dump(mode="json", by_alias=True),
            "jobs": [job.to_payload() for job in self.jobs],
            "topological_order": list(self.topological_order),
            "revision": self.revision,
            "tag_snapshot": (
                deep_copy(dict(self.tag_snapshot))
                if self.tag_snapshot is not None
                else None
            ),
        }

        revision = _compiled_snapshot_revision(payload)
        if self._snapshot_revision is not None and revision != self._snapshot_revision:
            raise ValueError(
                "compiled workflow snapshot was modified after compilation"
            )
        payload["snapshot_revision"] = revision
        return payload

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> CompiledWorkflow:
        """Restore a resolved workflow request without registry access."""
        if payload.get("schema") != "qphase.compiled_workflow/1":
            raise ValueError("unsupported compiled workflow schema")
        snapshot = dict(payload)
        expected_revision = snapshot.pop("snapshot_revision", None)
        payload = deep_copy(snapshot)
        if (
            expected_revision is not None
            and _compiled_snapshot_revision(payload) != expected_revision
        ):
            raise ValueError(
                "compiled workflow snapshot revision does not match payload"
            )
        workflow = WorkflowSpec.model_validate(payload["workflow"])
        jobs = tuple(CompiledJob.from_payload(item) for item in payload["jobs"])
        if tuple(job.job for job in jobs) != tuple(workflow.jobs):
            raise ValueError("compiled jobs do not match the workflow snapshot")
        names = tuple(job.name for job in jobs)
        order = tuple(payload["topological_order"])
        if (
            len(set(names)) != len(names)
            or len(order) != len(names)
            or set(order) != set(names)
        ):
            raise ValueError("compiled job order does not match the workflow snapshot")
        tag_snapshot = payload.get("tag_snapshot")
        return cls(
            workflow=workflow,
            project_id=str(payload["project_id"]),
            jobs=jobs,
            topological_order=tuple(payload["topological_order"]),
            revision=payload.get("revision"),
            tag_snapshot=(
                _freeze_mapping(tag_snapshot) if tag_snapshot is not None else None
            ),
        )


class WorkflowCompiler:
    """Compile workflows against one project, system config and registry view."""

    def __init__(
        self,
        project: ProjectContext,
        system_config: SystemConfig,
        registry_view: RegistryView | None = None,
    ) -> None:
        self.project = project
        self.system_config = system_config
        self.registry = registry_view or registry.view()

    def compile(
        self,
        workflow: WorkflowSpec,
        *,
        revision: str | None = None,
    ) -> CompiledWorkflow:
        """Resolve and validate a workflow without instantiating plugins."""
        workflow = workflow.model_copy(deep=True)
        self._validate_unique_names(workflow)
        tag_snapshot = self._freeze_tags(workflow)
        compiled = tuple(self._compile_job(job, workflow) for job in workflow.jobs)
        order = self._topological_order(compiled)
        return CompiledWorkflow(
            workflow=workflow,
            project_id=self.project.project_id,
            jobs=compiled,
            topological_order=order,
            revision=revision,
            tag_snapshot=tag_snapshot,
        )

    def _freeze_tags(self, workflow: WorkflowSpec) -> Mapping[str, Any]:
        """Validate declared tags against the project policy and freeze them.

        The snapshot carries canonical workflow/job tags, the policy revision
        that validated them, and deterministic assignment ids so every
        declared tag can cite a stable provenance anchor without an
        annotation document. Assignment ids embed the workflow revision
        (derived with the scanner-shared :func:`workflow_revision`), and each
        assignment freezes the minimal namespace rule (inherit/cardinality/
        objects) that governs its effective-tag resolution.
        """
        policy = load_tag_policy(self.project)
        canonical_tags = validate_declared_tags(list(workflow.tags), "workflow", policy)
        job_tags = {
            job.name: validate_declared_tags(list(job.tags), "job", policy)
            for job in workflow.jobs
        }
        revision = workflow_revision(workflow.model_dump(mode="json", by_alias=True))

        def _entry(scope_id: str, tag: str, job_name: str | None) -> dict[str, Any]:
            rule = freeze_namespace_rule(policy, tag)
            if job_name is None:
                assignment_id = workflow_tag_assignment_id(scope_id, revision, tag)
            else:
                assignment_id = job_tag_assignment_id(scope_id, revision, job_name, tag)
            return {
                "tag": tag,
                "assignment_id": assignment_id,
                "inherit": rule.inherit,
                "cardinality": rule.cardinality,
                "objects": list(rule.objects),
            }

        snapshot = {
            "raw_tags": list(workflow.tags),
            "canonical_tags": canonical_tags,
            "job_tags": job_tags,
            "policy_revision": policy.revision if policy is not None else None,
            "workflow_revision": revision,
            "assignments": {
                "workflow": [_entry(workflow.id, tag, None) for tag in canonical_tags],
                "jobs": {
                    job.name: [
                        _entry(workflow.id, tag, job.name) for tag in job_tags[job.name]
                    ]
                    for job in workflow.jobs
                },
            },
        }
        return _freeze_mapping(snapshot)

    def _compile_job(self, job: JobConfig, workflow: WorkflowSpec) -> CompiledJob:
        engine_name = job.get_engine_name()
        if not engine_name:
            raise QPhaseConfigError(
                f"Job {job.name!r} is missing required 'engine' field",
                code=ErrorCode.CONFIG,
            )
        try:
            self.registry.get_plugin_class("engine", engine_name)
        except QPhasePluginError:
            raise
        except Exception as exc:
            raise QPhasePluginError(
                f"failed to resolve engine {engine_name!r}: {exc}",
                code=ErrorCode.PLUGIN_DISCOVERY,
                context={"engine": engine_name},
            ) from exc
        manifest = self.registry.get_plugin_manifest("engine", engine_name)
        if self.registry.is_local_plugin("engine", engine_name) and not isinstance(
            manifest, EngineManifest
        ):
            raise QPhasePluginError(
                f"local engine {engine_name!r} must declare an EngineManifest",
                code=ErrorCode.PLUGIN_DISCOVERY,
                context={"engine": engine_name},
            )
        namespaces = set(self.registry.list(namespace=None))
        merged = get_config_for_job(
            self.project,
            job_config_dict=self._job_override(job, namespaces),
        )
        plugin_sections = merge_plugin_config_sections(merged, namespaces=namespaces)
        explicit = self._explicit_namespaces(job, namespaces)
        input_source = self._validate_input(job, workflow)
        input_plugins: set[str] = set()
        profile_id: str | None = None
        resolved_profile: ResolvedTaskProfile | None = None
        forbidden: set[str] = set()
        input_schemas: dict[str, ProductSchema] = {}
        if getattr(manifest, "task_profiles", None):
            # Conditional task profiles replace the legacy required/input
            # plugin sets: the selected profile is the only requirement
            # declaration for this engine. Profile *selection* sees only
            # job-explicit plugin presence, so optional plugins living solely
            # in project defaults cannot switch the selected profile.
            input_schemas = self._input_product_schemas(job, input_source, workflow)
            resolved_profile = self._resolve_task_profile(
                job,
                engine_name,
                manifest,
                merged,
                selector_config=self._explicit_selector_config(job, merged, namespaces),
                input_schemas=input_schemas,
            )
            profile_id = resolved_profile.profile_id
            required = set(resolved_profile.requirements.required)
            optional = set(resolved_profile.requirements.optional)
            forbidden = set(resolved_profile.requirements.forbidden)
        else:
            input_plugins = set(getattr(manifest, "input_plugins", set()))
            required_plugins = set(getattr(manifest, "required_plugins", set()))
            required = (
                input_plugins
                if job.input is not None and input_plugins
                else required_plugins
            )
            optional = set(getattr(manifest, "optional_plugins", set()))
        selected: dict[str, Any] = {}
        for namespace, config in plugin_sections.items():
            if namespace == "analyser":
                continue
            if namespace in explicit or namespace in required:
                if namespace in explicit and isinstance(config, Mapping):
                    extra = job.model_extra or {}
                    allowed = set(job.plugins.get(namespace, {}))
                    override = extra.get(namespace)
                    if isinstance(override, Mapping):
                        allowed.update(override)
                    selected[namespace] = {
                        name: values
                        for name, values in config.items()
                        if name in allowed
                    }
                else:
                    selected[namespace] = config

        analyser_defaults = self._analyser_implementation_defaults()
        if "analyser" in explicit:
            configured_analysers = self._job_analyser_instances(job)
        else:
            configured_analysers = analyser_defaults
        if configured_analysers and (
            "analyser" in explicit or "analyser" in required
        ):
            selected["analyser"] = self._normalize_analyser_instances(
                configured_analysers, analyser_defaults
            )
        selected = self._expand_analyser_config(manifest, selected)

        missing = sorted(
            namespace for namespace in required if not selected.get(namespace)
        )
        if missing:
            if profile_id is not None:
                raise QPhaseConfigError(
                    f"Job {job.name!r} uses engine {engine_name!r} with task "
                    f"profile {profile_id!r} but is missing required plugins: "
                    f"{missing}",
                    code=ErrorCode.CONFIG,
                )
            mode = " for input/analyze mode" if job.input and input_plugins else ""
            raise QPhaseConfigError(
                f"Job {job.name!r} uses engine {engine_name!r} but is missing "
                f"required plugins{mode}: {missing}",
                code=ErrorCode.CONFIG,
            )
        inherited = {
            namespace: tuple(sorted(config))
            for namespace, config in selected.items()
            if namespace in required
            and namespace not in explicit
            and isinstance(config, Mapping)
        }
        if "analyser" in selected:
            merged["analyser"] = deep_copy(selected["analyser"])
            merged_plugins = merged.get("plugins")
            if isinstance(merged_plugins, dict) and "analyser" in merged_plugins:
                merged_plugins["analyser"] = deep_copy(selected["analyser"])
        if profile_id is not None:
            # Only job-explicit plugin config can trip a forbidden namespace;
            # a forbidden namespace injected solely by project defaults is
            # not configured by the job and is simply not selected.
            forbidden_configured = sorted(
                namespace
                for namespace in forbidden
                if namespace in explicit and plugin_sections.get(namespace)
            )
            if forbidden_configured:
                raise QPhaseConfigError(
                    f"Job {job.name!r} uses engine {engine_name!r} with task "
                    f"profile {profile_id!r} but configures forbidden plugins: "
                    f"{forbidden_configured}",
                    code=ErrorCode.CONFIG,
                )
        else:
            forbidden_explicit = sorted(
                namespace
                for namespace in explicit
                if namespace in getattr(manifest, "forbidden_plugins", set())
            )
            if forbidden_explicit:
                raise QPhaseConfigError(
                    f"Job {job.name!r} configures forbidden plugins: "
                    f"{forbidden_explicit}",
                    code=ErrorCode.CONFIG,
                )

        if resolved_profile is not None:
            self._validate_profile_inputs(job, engine_name, resolved_profile)
            self._validate_profile_input_products(
                job, engine_name, resolved_profile, input_source, input_schemas
            )
        engine_config = self._engine_config(merged, engine_name)
        self._validate_plugin_sections(selected)
        parameter_grid = job.scan.compile() if job.scan is not None else None
        product_graph = self._compile_product_graph(manifest, selected, job)
        return CompiledJob(
            job=job,
            engine_name=engine_name,
            engine_config=_freeze_mapping(engine_config),
            merged_config=_freeze_mapping(merged),
            plugin_config=_freeze_mapping(selected),
            required_plugins=tuple(sorted(required)),
            optional_plugins=tuple(sorted(optional)),
            explicit_plugins=tuple(sorted(explicit)),
            inherited_plugins=inherited,
            input_source=input_source,
            input_mode=job.input.mode if job.input else None,
            output=job.output,
            save=job.save,
            depends_on=tuple(job.depends_on),
            parameter_grid=parameter_grid,
            product_graph=product_graph,
            task_profile=resolved_profile,
        )

    def _expand_analyser_config(
        self, manifest: Any, selected: dict[str, Any]
    ) -> dict[str, Any]:
        """Apply the engine's analyser-config expander before validation.

        The expander rewrites the merged analyser section (for example by
        promoting a nested analyser configuration into a sibling analyser).
        It runs once, on a deep copy, before ``_validate_plugin_sections``,
        graph compilation and the config snapshot, so validation, execution
        and the recorded configuration all see the expanded form. Callables
        must be deterministic and idempotent; a second expansion of an
        already expanded section is a no-op.
        """
        expander_path = getattr(manifest, "analyser_config_expander", None)
        analysers = selected.get("analyser")
        if not expander_path or not isinstance(analysers, Mapping):
            return selected
        try:
            expander = _load_dotted_path(str(expander_path))
        except Exception as exc:
            raise QPhasePluginError(
                f"cannot load analyser config expander {expander_path!r}",
                code=ErrorCode.PLUGIN_DISCOVERY,
                context={"expander": str(expander_path)},
            ) from exc
        try:
            expanded = expander(deep_copy(dict(analysers)))
        except QPhaseConfigError:
            raise
        except Exception as exc:
            raise QPhasePluginError(
                f"analyser config expander {expander_path!r} failed",
                code=ErrorCode.CONFIG,
                context={"expander": str(expander_path)},
            ) from exc
        if not isinstance(expanded, Mapping):
            raise QPhasePluginError(
                f"analyser config expander {expander_path!r} must return a "
                f"mapping, got {type(expanded).__name__}",
                code=ErrorCode.CONFIG,
                context={"expander": str(expander_path)},
            )
        if dict(expanded) == dict(analysers):
            return selected
        expanded_selected = dict(selected)
        expanded_selected["analyser"] = dict(expanded)
        return expanded_selected

    def _compile_product_graph(
        self,
        manifest: Any,
        selected: Mapping[str, Any],
        job: JobConfig,
    ) -> Any | None:
        builder_path = getattr(manifest, "product_graph_builder", None)
        if not builder_path:
            return None
        try:
            builder = _load_dotted_path(str(builder_path))
            return builder(
                plugin_config=dict(selected),
                registry=self.registry,
                publish_outputs=dict(job.publish_outputs),
                input_bindings=dict(job.input_bindings),
            )
        except QPhaseConfigError:
            raise
        except Exception as exc:
            raise QPhasePluginError(
                f"failed to compile product graph for job {job.name!r}: {exc}",
                code=ErrorCode.PLUGIN_DISCOVERY,
                context={"job": job.name, "builder": str(builder_path)},
            ) from exc

    def _resolve_task_profile(
        self,
        job: JobConfig,
        engine_name: str,
        manifest: Any,
        merged: Mapping[str, Any],
        *,
        selector_config: Mapping[str, Any],
        input_schemas: Mapping[str, ProductSchema],
    ) -> ResolvedTaskProfile:
        """Select and resolve the engine's task profile for one job.

        The profile selector reads the job-explicit config view (plugin
        presence restricted to what the job itself configures); the profile's
        requirements — possibly refined by its resolver, which sees the
        normalized merged config plus any compile-time-knowable input product
        schemas — replace the legacy manifest plugin sets for this job. The
        returned snapshot freezes the selection so the compiled payload
        preserves the resolved profile identity and its typed inputs/outputs.
        """
        from .task_profile import (
            EngineTaskProfile,
            ResolvedTaskProfile,
            TaskProfileResolutionContext,
            resolve_plugin_requirements,
        )

        selector_ref = getattr(manifest, "profile_selector", None)
        profiles_ref = getattr(manifest, "task_profiles", None)
        if not profiles_ref or not selector_ref:
            raise QPhasePluginError(
                f"engine {engine_name!r} must declare both 'task_profiles' and "
                "'profile_selector' to use conditional task profiles",
                code=ErrorCode.PLUGIN_DISCOVERY,
                context={"engine": engine_name},
            )
        try:
            raw_profiles = _load_dotted_path(str(profiles_ref))
            selector = _load_dotted_path(str(selector_ref))
        except Exception as exc:
            raise QPhasePluginError(
                f"failed to load the task profile declaration of engine "
                f"{engine_name!r}: {exc}",
                code=ErrorCode.PLUGIN_DISCOVERY,
                context={"engine": engine_name},
            ) from exc
        candidates = (
            list(raw_profiles.values())
            if isinstance(raw_profiles, Mapping)
            else list(raw_profiles)
        )
        profiles: dict[str, EngineTaskProfile] = {}
        for profile in candidates:
            if not isinstance(profile, EngineTaskProfile):
                raise QPhasePluginError(
                    f"engine {engine_name!r} task profile collection must "
                    "contain EngineTaskProfile entries, got "
                    f"{type(profile).__name__}",
                    code=ErrorCode.PLUGIN_DISCOVERY,
                    context={"engine": engine_name},
                )
            if profile.id in profiles:
                raise QPhasePluginError(
                    f"engine {engine_name!r} declares duplicate task profile "
                    f"id {profile.id!r}",
                    code=ErrorCode.PLUGIN_DISCOVERY,
                    context={"engine": engine_name, "profile": profile.id},
                )
            profiles[profile.id] = profile
        profile_id = selector(dict(selector_config))
        if profile_id not in profiles:
            raise QPhaseConfigError(
                f"Job {job.name!r} uses engine {engine_name!r} whose profile "
                f"selector returned unknown task profile {profile_id!r} "
                f"(declared: {sorted(profiles)})",
                code=ErrorCode.CONFIG,
            )
        selected = profiles[profile_id]
        context = TaskProfileResolutionContext(
            normalized_job_config=dict(merged),
            named_input_product_schemas=dict(input_schemas),
        )
        return ResolvedTaskProfile(
            profile_id=profile_id,
            requirements=resolve_plugin_requirements(selected, context),
            inputs=list(selected.inputs),
            outputs=list(selected.outputs),
        )

    @staticmethod
    def _explicit_selector_config(
        job: JobConfig, merged: Mapping[str, Any], namespaces: set[str]
    ) -> dict[str, Any]:
        """Build the job-explicit config view that drives profile selection.

        The engine and params sections stay the effective merged ones
        (project defaults may fill them), but plugin namespaces and the
        ``plugins`` block reflect only what the job itself configures, so an
        optional plugin present solely in project defaults cannot change the
        selected task profile.
        """
        view = dict(merged)
        view["plugins"] = deep_copy(job.plugins)
        extra = job.model_extra or {}
        # ``engine``/``params`` are reserved job sections, not plugin-class
        # namespaces; the engine section stays the effective merged one.
        for namespace in namespaces - {"engine", "params"}:
            if namespace in extra:
                view[namespace] = deep_copy(extra[namespace])
            else:
                view.pop(namespace, None)
        return view

    @staticmethod
    def _input_product_schemas(
        job: JobConfig, input_source: str | None, workflow: WorkflowSpec
    ) -> dict[str, ProductSchema]:
        """Read compile-time input product schemas, metadata-only.

        Only an external input that already exists as a current-format
        artifact directory exposes product schemas at compile time: its
        manifest is read, payloads are never opened. Upstream-job inputs have
        no products yet and legacy or plain-path inputs carry no typed
        manifest, so both yield an empty mapping by design. A manifest that
        exists but is corrupt or has an unsupported schema version is a
        fail-fast configuration error, never a silent "no schemas".
        """
        if input_source is None:
            return {}
        if input_source in {item.name for item in workflow.jobs}:
            return {}
        path = Path(input_source).expanduser()
        if not path.is_dir():
            return {}
        # Imported lazily: core must not depend on the data layer at module
        # import time (the data layer already depends on core.utils).
        from ..data.errors import (
            ArtifactCorruptError,
            ArtifactNotFoundError,
            ArtifactUnsupportedError,
        )
        from ..data.store import ArtifactManifest

        try:
            manifest = ArtifactManifest.read(path)
        except ArtifactNotFoundError:
            # Plain path without a typed manifest: no schemas by design.
            return {}
        except (ArtifactCorruptError, ArtifactUnsupportedError) as exc:
            raise QPhaseConfigError(
                f"Job {job.name!r} input {input_source} holds an unreadable "
                f"artifact manifest: {exc}",
                code=ErrorCode.INPUT,
            ) from exc
        return {entry.name: entry.product_schema for entry in manifest.products}

    @staticmethod
    def _validate_profile_input_products(
        job: JobConfig,
        engine_name: str,
        profile: ResolvedTaskProfile,
        input_source: str | None,
        input_schemas: Mapping[str, ProductSchema],
    ) -> None:
        """Match required profile input slots against known product schemas.

        When the job input exposes compile-time product schemas (an existing
        current-format artifact directory), every required input slot of the
        selected profile must be satisfied by at least one product schema.
        When no schemas are knowable — upstream-job or legacy plain-path
        inputs — validation is deferred to the scheduler's execution-time
        phase by the two-phase design.
        """
        if not input_schemas:
            return
        # Imported lazily like every other task-profile touchpoint here.
        from .task_profile import unmatched_required_slots

        unmatched = unmatched_required_slots(profile.inputs, input_schemas)
        if unmatched:
            slot = unmatched[0]
            raise QPhaseConfigError(
                f"Job {job.name!r} uses engine {engine_name!r} with task "
                f"profile {profile.profile_id!r} whose required input slot "
                f"{slot.name!r} is satisfied by no product of input "
                f"{input_source} (available: {sorted(input_schemas)})",
                code=ErrorCode.INPUT,
            )

    @staticmethod
    def _validate_profile_inputs(
        job: JobConfig, engine_name: str, profile: ResolvedTaskProfile
    ) -> None:
        """Validate the selected profile's typed input contract against the job.

        A job input expresses exactly one external input slot, so a profile
        whose required input slots need more than that is rejected explicitly
        instead of pretending support.
        """
        required_slots = [
            slot for slot in profile.inputs if not slot.requirement.optional
        ]
        if len(required_slots) > 1:
            names = sorted(slot.name for slot in required_slots)
            raise QPhasePluginError(
                f"engine {engine_name!r} task profile {profile.profile_id!r} "
                f"declares {len(required_slots)} required input slots {names}, "
                "but the job input contract expresses at most one",
                code=ErrorCode.PLUGIN_DISCOVERY,
                context={"engine": engine_name, "profile": profile.profile_id},
            )
        if required_slots and job.input is None:
            raise QPhaseConfigError(
                f"Job {job.name!r} uses engine {engine_name!r} with task "
                f"profile {profile.profile_id!r} which requires input slot "
                f"{required_slots[0].name!r}, but the job declares no input",
                code=ErrorCode.INPUT,
            )

    @staticmethod
    def _job_override(job: JobConfig, namespaces: set[str]) -> dict[str, Any]:
        override: dict[str, Any] = {
            "plugins": job.plugins,
            "engine": job.engine,
            "params": job.params,
        }
        for namespace in namespaces:
            if namespace in (job.model_extra or {}):
                override[namespace] = (job.model_extra or {})[namespace]
        return override

    @staticmethod
    def _explicit_namespaces(job: JobConfig, namespaces: set[str]) -> set[str]:
        explicit = set(job.plugins)
        extra = job.model_extra or {}
        explicit.update(key for key in namespaces if key in extra)
        return explicit

    def _engine_config(
        self, merged: Mapping[str, Any], engine_name: str
    ) -> dict[str, Any]:
        engines = merged.get("engine", {})
        if not isinstance(engines, Mapping) or engine_name not in engines:
            raise QPhaseConfigError(
                f"compiled config has no engine section for {engine_name!r}",
                code=ErrorCode.CONFIG,
            )
        config = engines[engine_name]
        if not isinstance(config, Mapping):
            raise QPhaseConfigError(
                f"engine config for {engine_name!r} must be a mapping",
                code=ErrorCode.CONFIG,
            )
        schema = self.registry.get_plugin_schema("engine", engine_name)
        if schema is not None:
            schema.model_validate({"name": engine_name, **dict(config)})
        return dict(config)

    def _validate_plugin_sections(self, selected: Mapping[str, Any]) -> None:
        for namespace, config in selected.items():
            if not isinstance(config, Mapping):
                raise QPhaseConfigError(
                    f"plugin section {namespace!r} must be a mapping",
                    code=ErrorCode.CONFIG,
                )
            for name, values in config.items():
                if not isinstance(values, Mapping):
                    raise QPhaseConfigError(
                        f"plugin config for {namespace}:{name} must be a mapping",
                        code=ErrorCode.CONFIG,
                    )
                plugin_name = str(name)
                plugin_values = values
                if namespace == "analyser":
                    plugin_name = str(values.get("plugin", ""))
                    plugin_values = values.get("config", {})
                    if not plugin_name or not isinstance(plugin_values, Mapping):
                        raise QPhaseConfigError(
                            f"normalized analyser instance {name!r} is invalid",
                            code=ErrorCode.CONFIG,
                        )
                if namespace == "model":
                    self._reject_implicit_model_scan(str(name), values)
                self.registry.validate_plugin_config(
                    namespace,
                    {"name": plugin_name, **dict(plugin_values)},
                )

    def _normalize_analyser_instances(
        self,
        configured: Any,
        defaults: Any,
    ) -> dict[str, dict[str, Any]]:
        """Freeze analyser instance labels separately from implementations."""
        if not isinstance(configured, Mapping):
            raise QPhaseConfigError(
                "plugin section 'analyser' must be a mapping",
                code=ErrorCode.CONFIG,
            )
        default_map = defaults if isinstance(defaults, Mapping) else {}
        normalized: dict[str, dict[str, Any]] = {}
        for raw_label, raw in configured.items():
            if not isinstance(raw_label, str):
                raise QPhaseConfigError(
                    "analyser instance labels must be strings",
                    code=ErrorCode.CONFIG,
                )
            label = raw_label
            if not label or "." in label or label == "input":
                raise QPhaseConfigError(
                    f"analyser instance label {label!r} must be non-empty, "
                    "must not contain '.', and must not be 'input'",
                    code=ErrorCode.CONFIG,
                )
            if not isinstance(raw, Mapping):
                raise QPhaseConfigError(
                    f"analyser instance {label!r} must be a non-empty mapping",
                    code=ErrorCode.CONFIG,
                )
            if "plugin" in raw or "config" in raw:
                if set(raw) != {"plugin", "config"}:
                    raise QPhaseConfigError(
                        f"analyser instance {label!r} must contain exactly "
                        "'plugin' and 'config'",
                        code=ErrorCode.CONFIG,
                    )
                implementation = raw["plugin"]
                override = raw["config"]
                if not isinstance(implementation, str) or not implementation:
                    raise QPhaseConfigError(
                        f"analyser instance {label!r} has an invalid plugin name",
                        code=ErrorCode.CONFIG,
                    )
                if not isinstance(override, Mapping):
                    raise QPhaseConfigError(
                        f"analyser instance {label!r} config must be a mapping",
                        code=ErrorCode.CONFIG,
                    )
            else:
                implementation = label
                override = raw
            inherited = default_map.get(implementation, {})
            if not isinstance(inherited, Mapping) or (
                "plugin" in inherited or "config" in inherited
            ):
                inherited = {}
            try:
                self.registry.get_plugin_class("analyser", implementation)
                merged = merge_plugin_config(
                    self.registry,
                    "analyser",
                    implementation,
                    inherited,
                    override,
                )
            except QPhaseConfigError:
                raise
            except Exception as exc:
                raise QPhasePluginError(
                    f"failed to resolve analyser instance {label!r} using "
                    f"implementation {implementation!r}: {exc}",
                    code=ErrorCode.PLUGIN_DISCOVERY,
                    context={"label": label, "plugin": implementation},
                ) from exc
            normalized[label] = {
                "plugin": implementation,
                "config": merged,
            }
        return normalized

    def _analyser_implementation_defaults(self) -> dict[str, Any]:
        """Read analyser defaults keyed only by registry implementation name."""
        defaults = load_project_defaults(self.project.defaults_path)
        top_level = defaults.get("analyser", {})
        plugins = defaults.get("plugins", {})
        nested = plugins.get("analyser", {}) if isinstance(plugins, Mapping) else {}
        return deep_merge_dicts(
            dict(top_level) if isinstance(top_level, Mapping) else {},
            dict(nested) if isinstance(nested, Mapping) else {},
        )

    @staticmethod
    def _job_analyser_instances(job: JobConfig) -> dict[Any, Any]:
        """Read Job analyser instances keyed by local instance label."""
        extra = job.model_extra or {}
        top_level = extra.get("analyser", {})
        nested = job.plugins.get("analyser", {})
        return deep_merge_dicts(
            dict(top_level) if isinstance(top_level, Mapping) else {},
            dict(nested) if isinstance(nested, Mapping) else {},
        )

    def _reject_implicit_model_scan(
        self, plugin_name: str, plugin_config: Mapping[str, Any]
    ) -> None:
        """Reject model-field lists that previously implied a scan."""
        schema = self.registry.get_plugin_schema("model", plugin_name)
        if schema is None:
            return
        for name, value in plugin_config.items():
            field = schema.model_fields.get(name)
            extra = field.json_schema_extra if field is not None else None
            if (
                isinstance(value, list)
                and isinstance(extra, dict)
                and extra.get("scanable")
            ):
                raise QPhaseConfigError(
                    f"model parameter {plugin_name}.{name} uses the removed "
                    "list-as-scan syntax; define a job scan axis targeting "
                    f"model.{plugin_name}.{name}"
                )

    def _validate_input(self, job: JobConfig, workflow: WorkflowSpec) -> str | None:
        if job.input is None:
            return None
        source = job.input.from_
        names = {item.name for item in workflow.jobs}
        if source in names:
            if source == job.name:
                raise QPhaseConfigError(
                    f"Job {job.name!r} cannot consume its own output",
                    code=ErrorCode.INPUT,
                )
            return source
        same_engine = [
            item.name for item in workflow.jobs if item.get_engine_name() == source
        ]
        if len(same_engine) > 1:
            raise QPhaseConfigError(
                f"Job {job.name!r} input {source!r} is ambiguous: {same_engine}",
                code=ErrorCode.INPUT,
            )
        if same_engine:
            return same_engine[0]
        path = Path(source).expanduser()
        if not path.exists():
            raise QPhaseConfigError(
                f"Job {job.name!r} input {source!r} is neither a workflow job "
                "nor an existing external path",
                code=ErrorCode.INPUT,
            )
        return source

    @staticmethod
    def _validate_unique_names(workflow: WorkflowSpec) -> None:
        names = [job.name for job in workflow.jobs]
        if len(set(names)) != len(names):
            duplicates = sorted({name for name in names if names.count(name) > 1})
            raise QPhaseConfigError(
                f"workflow {workflow.id!r} has duplicate job names: {duplicates}",
                code=ErrorCode.CONFIG,
            )

    @staticmethod
    def _topological_order(jobs: tuple[CompiledJob, ...]) -> tuple[str, ...]:
        names = {job.name for job in jobs}
        dependencies = {job.name: set(job.depends_on) for job in jobs}
        for job in jobs:
            if job.input_source is not None and job.input_source in names:
                dependencies[job.name].add(job.input_source)
            unknown = dependencies[job.name] - names
            if unknown:
                raise QPhaseConfigError(
                    f"Job {job.name!r} depends on unknown jobs: {sorted(unknown)}",
                    code=ErrorCode.INPUT,
                )
            if job.name in dependencies[job.name]:
                raise QPhaseConfigError(
                    f"Job {job.name!r} depends on itself",
                    code=ErrorCode.INPUT,
                )
        order: list[str] = []
        pending = {name: set(values) for name, values in dependencies.items()}
        while pending:
            ready = [name for name, values in pending.items() if not values]
            if not ready:
                raise QPhaseConfigError(
                    "workflow job dependencies contain a cycle",
                    code=ErrorCode.INPUT,
                )
            for name in ready:
                order.append(name)
                pending.pop(name)
            for values in pending.values():
                values.difference_update(ready)
        return tuple(order)

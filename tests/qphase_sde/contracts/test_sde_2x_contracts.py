"""Contract tests for the qphase_sde 2.0 contract package.

These tests freeze the Phase 0 contract surface: the contracts package must
stay declaration-only (no concrete plugin/model/CAM imports).
"""

import ast
import json
import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError
from qphase.data import AxisRole, ProductSchema
from qphase_sde.contracts import (
    analyser,
    bundle,
    coherence,
    peaks,
    quantities,
    tasks,
)

SDE_ROOT = Path(__file__).resolve().parents[3] / "packages" / "qphase_sde"
CONTRACTS_DIR = SDE_ROOT / "qphase_sde" / "contracts"
MANIFEST_FIXTURE = (
    Path(__file__).resolve().parents[2] / "fixtures" / "resource_manifests" / "sde.json"
)

#: Top-level packages the contracts package may import.
_ALLOWED_IMPORT_ROOTS = {
    "qphase",
    "qphase_sde",
    "pydantic",
    "numpy",
    "typing",
    "typing_extensions",
    "dataclasses",
    "enum",
    "collections",
    "__future__",
}


def test_package_dependency_matches_resource_core_compatibility():
    pyproject = tomllib.loads((SDE_ROOT / "pyproject.toml").read_text("utf-8"))
    dependencies = pyproject["project"]["dependencies"]
    assert "qphase>=2.0.0,<3.0" in dependencies
    requirements = (SDE_ROOT / "requirements.txt").read_text("utf-8").splitlines()
    assert "qphase>=2.0.0,<3.0" in requirements
    assert MANIFEST_FIXTURE.exists()
    fixture = json.loads(MANIFEST_FIXTURE.read_text("utf-8"))
    assert fixture["compatibility"]["qphase_core"] == ">=2.0.0,<3.0"


def test_version_and_core_range_agree_across_declarations():
    """pyproject, ``__version__``, the manifest and metadata agree."""
    from importlib.metadata import version as installed_version

    import qphase_sde
    from qphase_sde.manifest import MANIFEST

    pyproject = tomllib.loads((SDE_ROOT / "pyproject.toml").read_text("utf-8"))
    version = pyproject["project"]["version"]
    assert version == "2.0.0"
    assert qphase_sde.__version__ == version
    assert MANIFEST.package_version == version
    assert MANIFEST.compatibility.qphase_core == ">=2.0.0,<3.0"
    # The installed metadata must agree too, or entry-point discovery is stale.
    assert installed_version("qphase-sde") == version


def test_sde_provenance_is_resource_versioned():
    from qphase_sde.contracts.bundle import SDEProvenance

    provenance = SDEProvenance(dt=0.05)
    assert provenance.schema_version == "qphase_sde.provenance/1"
    assert provenance.dt == 0.05


def _imported_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_contracts_do_not_import_cam_or_concrete_plugins():
    """Contracts import only core schema packages — never CAM or models."""
    for module in CONTRACTS_DIR.glob("*.py"):
        roots = _imported_roots(module)
        assert roots <= _ALLOWED_IMPORT_ROOTS, (
            f"{module.name} imports disallowed packages: "
            f"{sorted(roots - _ALLOWED_IMPORT_ROOTS)}"
        )
        assert "qphase_cam" not in roots
        assert "models" not in roots


def test_contracts_never_reference_concrete_sde_plugins():
    """Contract modules must not import concrete SDE plugin modules."""
    forbidden_prefixes = (
        "qphase_sde.analyser.psd",
        "qphase_sde.analyser.spectral_ridge",
        "qphase_sde.integrator.",
        "qphase_sde.engine",
        "qphase_sde.runtime",
    )
    for module in CONTRACTS_DIR.glob("*.py"):
        tree = ast.parse(module.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), (
                    f"{module.name} imports {node.module}"
                )


def test_frequency_orientation_single_canonical_source():
    """The canonical orientation and its sign helper live in the contracts."""
    from qphase_sde.analyser import frequency_orientation as runtime

    assert quantities.DEFAULT_FREQUENCY_ORIENTATION == "phase_decreasing"
    assert quantities.orientation_sign.__module__ == "qphase_sde.contracts.quantities"
    # The runtime module consumes the canonical names without re-exporting
    # them, so there is exactly one place to change the convention.
    assert not hasattr(runtime, "DEFAULT_FREQUENCY_ORIENTATION")
    assert not hasattr(runtime, "orientation_sign")


def test_manifest_schema_refs_resolve():
    """Every data-product schema_ref of the SDE manifest fixture resolves."""
    import importlib

    manifest = json.loads(MANIFEST_FIXTURE.read_text(encoding="utf-8"))
    for product in manifest["data_products"]:
        module_name, _, attr = product["schema_ref"].partition(":")
        module = importlib.import_module(module_name)
        schema = getattr(module, attr)
        assert isinstance(schema, ProductSchema), product["name"]
        assert schema.kind.value == product["kind"]


def test_product_templates_are_open_and_typed():
    """Product templates are plan-time-open with the declared data kind."""
    assert not quantities.SPECTRUM_PRODUCT.is_closed
    assert quantities.SPECTRUM_PRODUCT.kind.value == "spectral"
    assert bundle.TRAJECTORY_PRODUCT.kind.value == "time_series"
    assert not quantities.SAMPLED_OBSERVABLE_PRODUCT.is_closed
    assert quantities.SAMPLED_OBSERVABLE_PRODUCT.kind.value == "time_series"
    assert peaks.PEAK_PRODUCT.kind.value == "statistics"
    assert coherence.COHERENCE_FREQUENCY_PRODUCT.kind.value == "statistics"


def test_peak_candidate_and_path_roundtrip():
    """Peak candidates carry explicit uncertainty scope and no path data."""
    candidate = peaks.PeakCandidate(
        location=1.25,
        intensity=42.0,
        conditional_location_std=0.01,
        sampling_location_std=0.02,
        confidence_lower=1.2,
        confidence_upper=1.3,
        width=0.05,
        prominence=0.9,
        curvature=-3.0,
        support=16.0,
        quality=0.98,
    )
    dumped = candidate.model_dump()
    assert "path" not in dumped
    assert "fit_payload" not in dumped  # fit payloads are not frozen
    # The default candidate status asserts computation only; center
    # identifiability is opt-in and PATH_UNIQUE belongs to path products.
    assert candidate.status is peaks.PeakStatus.COMPUTED
    payload = json.loads(json.dumps(candidate.model_dump(mode="json")))
    assert payload["status"] == int(peaks.PeakStatus.COMPUTED)
    assert peaks.PeakCandidate.model_validate(payload) == candidate

    path = peaks.PeakPathResult(
        path_id="p0",
        candidate_rows=[0, 3, 7],
        scan_positions=[0, 1, 2],
        uncertainty_scope=peaks.UncertaintyScope.PATH_MODEL_SELECTION,
    )
    assert path.uncertainty_scope.value == "path_model_selection"
    assert path.status is peaks.PeakStatus.COMPUTED

    with pytest.raises(ValidationError):
        peaks.PeakCandidate(location=1.0, intensity=2.0, bogus_field=True)
    with pytest.raises(ValidationError):
        peaks.PeakCandidate(
            location=1.0,
            intensity=2.0,
            fit_payload={"model": "lorentz"},
        )


def test_coherence_frequency_estimate_roundtrip():
    """Coherence estimates carry lag/bandwidth/status explicitly."""
    estimate = coherence.CoherenceFrequencyEstimate(
        frequency=-0.42,
        bandwidth=0.05,
        lag=12.0,
        estimator="band_limited",
        conditional_std=0.02,
        frequency_sem=0.01,
        confidence_lower=-0.45,
        confidence_upper=-0.39,
        independent_count=64,
        status=(
            coherence.CoherenceFrequencyStatus.COMPUTED
            | coherence.CoherenceFrequencyStatus.UNIQUE
        ),
        diagnostics={"platform": "flat", "rayleigh": 0.001},
    )
    payload = json.loads(json.dumps(estimate.model_dump(mode="json")))
    assert coherence.CoherenceFrequencyEstimate.model_validate(payload) == (estimate)

    # The default status asserts computation only; uniqueness and window
    # selection are asserted explicitly once established.
    default = coherence.CoherenceFrequencyEstimate(
        frequency=0.0, estimator="short_delay"
    )
    assert default.status is coherence.CoherenceFrequencyStatus.COMPUTED
    with pytest.raises(ValidationError, match="CoherenceFrequencyStatus mask"):
        coherence.CoherenceFrequencyEstimate(
            frequency=0.0, estimator="short_delay", status=8
        )


def test_coherence_frequency_status_coerces_integer_protocol():
    """NumPy integers are valid statuses; booleans are rejected first."""
    import numpy as np

    estimate = coherence.CoherenceFrequencyEstimate(
        frequency=0.0,
        estimator="short_delay",
        status=np.int64(
            coherence.CoherenceFrequencyStatus.COMPUTED
            | coherence.CoherenceFrequencyStatus.INTERIOR_WINDOW
        ),
    )
    assert int(estimate.status) == 5
    assert isinstance(estimate.status, coherence.CoherenceFrequencyStatus)
    with pytest.raises(ValidationError, match="CoherenceFrequencyStatus mask"):
        coherence.CoherenceFrequencyEstimate(
            frequency=0.0,
            estimator="short_delay",
            status=np.int64(8),
        )
    # Booleans are integers but never a status code; floats carry no
    # integer protocol.
    for bad_status in (True, np.bool_(True), False, np.bool_(False)):
        with pytest.raises(ValidationError, match="not a boolean"):
            coherence.CoherenceFrequencyEstimate(
                frequency=0.0, estimator="short_delay", status=bad_status
            )
    with pytest.raises(ValidationError, match="integer"):
        coherence.CoherenceFrequencyEstimate(
            frequency=0.0, estimator="short_delay", status=1.0
        )


def test_coherence_frequency_product_declares_explicit_estimate_fields():
    """Frequency + uncertainty payload, lag, bandwidth and status_code are
    explicit schema variables, grounded in what the coherence estimators
    produce; the conditional uncertainty closes on ``conditional_std`` and
    the sampling uncertainty on ``frequency_sem``.
    """
    import numpy as np

    schema = coherence.COHERENCE_FREQUENCY_PRODUCT
    variables = {variable.name: variable for variable in schema.variables}
    assert set(variables) == {
        "frequency",
        "conditional_std",
        "confidence_lower",
        "confidence_upper",
        "frequency_sem",
        "independent_count",
        "lag",
        "bandwidth",
        "status_code",
    }
    for name, variable in variables.items():
        assert variable.dims == ("scan", "channel"), name
    assert np.dtype(variables["status_code"].dtype).kind == "i"
    assert variables["frequency"].quantity == "coherence_frequency"

    uncertainties = {u.scope: u for u in schema.uncertainties}
    assert set(uncertainties) == {"conditional", "sampling"}
    conditional = uncertainties["conditional"]
    assert conditional.target == "frequency"
    assert conditional.data_variable == "conditional_std"
    sampling = uncertainties["sampling"]
    assert sampling.target == "frequency"
    assert sampling.data_variable == "frequency_sem"
    assert sampling.sampling_basis == "trajectory"

    # status_bits decodes codes without importing this module.
    assert schema.attributes["status_bits"] == {
        "computed": 1,
        "unique": 2,
        "interior_window": 4,
    }
    # The template stays closed under core validation and JSON roundtrip.
    payload = json.loads(json.dumps(schema.model_dump(mode="json")))
    assert ProductSchema.model_validate(payload) == schema


def test_coherence_frequency_table_validation():
    """The table validator checks required columns, cells and status mask."""
    import numpy as np

    columns = {
        "frequency": np.zeros((2, 2)),
        "conditional_std": np.full((2, 2), 0.02),
        "confidence_lower": np.full((2, 2), -0.05),
        "confidence_upper": np.full((2, 2), 0.05),
        "frequency_sem": np.full((2, 2), 0.01),
        "independent_count": np.full((2, 2), 64, dtype=np.int64),
        "lag": np.full((2, 2), 12.0),
        "bandwidth": np.full((2, 2), 0.5),
        "status_code": np.array([[7, 5], [1, 0]], dtype=np.int64),
    }
    coherence.validate_coherence_frequency_table(columns, scan_count=2, channel_count=2)

    # NaN marks a value the estimator does not produce.
    coherence.validate_coherence_frequency_table(
        {**columns, "conditional_std": np.full((2, 2), np.nan)},
        scan_count=2,
        channel_count=2,
    )
    for missing in (
        "conditional_std",
        "confidence_lower",
        "confidence_upper",
        "independent_count",
    ):
        with pytest.raises(ValueError, match="required column"):
            coherence.validate_coherence_frequency_table(
                {k: v for k, v in columns.items() if k != missing},
                scan_count=2,
                channel_count=2,
            )
    with pytest.raises(ValueError, match="required column"):
        coherence.validate_coherence_frequency_table(
            {k: v for k, v in columns.items() if k != "lag"},
            scan_count=2,
            channel_count=2,
        )
    with pytest.raises(ValueError, match=r"per \(scan, channel\) cell"):
        coherence.validate_coherence_frequency_table(
            {**columns, "frequency": np.zeros(4)},
            scan_count=2,
            channel_count=2,
        )
    with pytest.raises(ValueError, match="CoherenceFrequencyStatus mask"):
        coherence.validate_coherence_frequency_table(
            {**columns, "status_code": np.full((2, 2), 8, dtype=np.int64)},
            scan_count=2,
            channel_count=2,
        )
    with pytest.raises(ValueError, match="integer dtype"):
        coherence.validate_coherence_frequency_table(
            {**columns, "status_code": np.zeros((2, 2))},
            scan_count=2,
            channel_count=2,
        )
    with pytest.raises(ValueError, match="independent_count.*integer"):
        coherence.validate_coherence_frequency_table(
            {**columns, "independent_count": np.zeros((2, 2))},
            scan_count=2,
            channel_count=2,
        )
    with pytest.raises(ValueError, match="independent_count.*nonnegative"):
        coherence.validate_coherence_frequency_table(
            {**columns, "independent_count": np.full((2, 2), -1, dtype=np.int64)},
            scan_count=2,
            channel_count=2,
        )
    with pytest.raises(ValueError, match="nonnegative"):
        coherence.validate_coherence_frequency_table(
            {**columns, "bandwidth": np.full((2, 2), -0.5)},
            scan_count=2,
            channel_count=2,
        )
    with pytest.raises(ValueError, match="nonnegative"):
        coherence.validate_coherence_frequency_table(
            {**columns, "conditional_std": np.full((2, 2), -0.5)},
            scan_count=2,
            channel_count=2,
        )
    with pytest.raises(ValueError, match="nonnegative"):
        coherence.validate_coherence_frequency_table(
            {**columns, "frequency_sem": np.full((2, 2), -0.5)},
            scan_count=2,
            channel_count=2,
        )
    with pytest.raises(ValueError, match="lower bound exceeds upper"):
        coherence.validate_coherence_frequency_table(
            {**columns, "confidence_lower": np.full((2, 2), 0.1)},
            scan_count=2,
            channel_count=2,
        )


def test_analyser_contract_is_structural():
    """A minimal structural implementation satisfies the declaration contract."""

    class FakeAnalyser:
        def input_requirements(self):
            return []

        def output_specs(self, *, label):
            return None

        def execution_capabilities(self):
            return analyser.AnalyserExecutionCapabilities(
                preferred_location="backend",
                supports_trajectory_batching=True,
                deterministic_merge=True,
            )

        def workspace(self, request):
            return analyser.AnalyserWorkspaceEstimate(device_bytes=1024)

        def work_estimate(self, request):
            return analyser.WorkEstimate(unit="transform", total=None)

        def reducer(self):
            return None

    instance = FakeAnalyser()
    assert isinstance(instance, analyser.AnalyserDeclarationContract)
    estimate = instance.work_estimate(None)
    assert estimate.total is None  # heartbeat-only stage, no fake ETA


def test_confidence_bounds_ordering():
    """Confidence lower bounds must never exceed upper bounds."""
    import numpy as np

    peaks.validate_confidence_bounds([1.0, 2.0], [1.5, 2.5])
    with pytest.raises(ValueError, match="lower bound exceeds upper"):
        peaks.validate_confidence_bounds([1.0, 3.0], [1.5, 2.5])
    # Masked-out entries are not checked.
    peaks.validate_confidence_bounds(
        np.array([1.0, 3.0]),
        np.array([1.5, 2.5]),
        valid_mask=np.array([1, 0], dtype=np.int8),
    )


def test_fit_parameter_table_has_no_object_payload():
    """Fit parameters are typed numeric rows; names live in attributes."""
    import numpy as np

    fit = peaks.PEAK_FIT_PRODUCT
    for variable in fit.variables:
        dtype = np.dtype(variable.dtype)
        assert dtype != np.dtype(object)
        assert dtype.kind in "if", variable.name
    # code → name mapping is an attribute list, not a string column.
    assert "parameter_names" in fit.attributes
    assert fit.attributes["foreign_key"] == "candidate_row"


def test_uncertainty_scopes_are_typed_and_roundtrip():
    """conditional/sampling/path_model_selection scopes are typed entries."""
    peak_scopes = {u.scope for u in peaks.PEAK_PRODUCT.uncertainties}
    assert peak_scopes == {"conditional", "sampling"}
    # Scope references resolve to typed variables, not metadata dicts.
    data_vars = {u.data_variable for u in peaks.PEAK_PRODUCT.uncertainties}
    variable_names = {v.name for v in peaks.PEAK_PRODUCT.variables}
    assert data_vars <= variable_names

    for scope in peaks.UncertaintyScope:
        assert scope.value in {
            "conditional",
            "sampling",
            "path_model_selection",
        }
    assert peaks.PEAK_PATH_PRODUCT.attributes["uncertainty_scope"] == (
        "path_model_selection"
    )

    payload = json.loads(json.dumps(peaks.PEAK_PRODUCT.model_dump(mode="json")))
    assert ProductSchema.model_validate(payload) == peaks.PEAK_PRODUCT


def test_moment_family_descriptor_is_sde_private_and_explicit():
    """Moment descriptors are SDE-private with explicit positive orders."""
    descriptor = quantities.SDEMomentFamilySchema(
        family_id="f", moment_kind="central", ordering="normal", orders=[2, 1]
    )
    assert descriptor.orders == [1, 2]  # stored deterministically
    assert descriptor.order_axis == "order"
    with pytest.raises(ValidationError, match="positive"):
        quantities.SDEMomentFamilySchema(
            family_id="f", moment_kind="raw", ordering="c_number", orders=[0]
        )
    with pytest.raises(ValidationError, match="unique"):
        quantities.SDEMomentFamilySchema(
            family_id="f",
            moment_kind="raw",
            ordering="c_number",
            orders=[1, 1],
        )

    # The core schema has no moment_family field; the descriptor is embedded
    # as JSON attributes of the SDE product.
    assert "moment_family" not in ProductSchema.model_fields
    embedded = quantities.MOMENT_FAMILY_PRODUCT.attributes["moment_family"]
    reparsed = quantities.SDEMomentFamilySchema.model_validate(embedded)
    assert reparsed == quantities.DEFAULT_MOMENT_FAMILY

    # Only a single explicit 'order' index axis is frozen — no mixed-rank
    # tensors disguised as one dense variable.
    moment = quantities.MOMENT_FAMILY_PRODUCT.variable("moment")
    assert moment.dims == ("scan", "order", "channel")
    order_axis = quantities.MOMENT_FAMILY_PRODUCT.axis("order")
    assert order_axis.role is AxisRole.INDEX


def test_uncertainties_use_reduced_sampling_bases_not_scan_axes():
    """Aggregated products retain scan but describe trajectories as a basis."""
    for schema in (
        quantities.SPECTRUM_PRODUCT,
        quantities.ALLAN_PRODUCT,
        quantities.MOMENT_FAMILY_PRODUCT,
        coherence.COHERENCE_FREQUENCY_PRODUCT,
    ):
        scan_axis = schema.axis("scan")
        assert scan_axis.role is AxisRole.PARAMETER
        assert "trajectory" not in {axis.name for axis in schema.axes}
        assert {basis.name for basis in schema.sampling_bases} == {"trajectory"}
        for uncertainty in schema.uncertainties:
            if uncertainty.scope == "sampling":
                assert uncertainty.sampling_basis == "trajectory"


def test_sde_task_profiles_are_frozen():
    """The three SDE task profiles match the frozen design."""
    assert {p.id for p in tasks.SDE_TASK_PROFILES} == {
        "simulate",
        "analyze",
        "simulate_analyze",
    }

    simulate = tasks.sde_task_profile("simulate")
    assert simulate.requirements.required == ["backend", "integrator", "model"]
    assert simulate.requirements.optional == ["analyser", "observer"]

    analyze = tasks.sde_task_profile("analyze")
    assert analyze.requirements.required == ["analyser"]
    assert analyze.requirements.optional == ["backend"]
    assert analyze.requirements.forbidden == [
        "integrator",
        "model",
        "observer",
    ]

    both = tasks.sde_task_profile("simulate_analyze")
    assert both.requirements.required == [
        "analyser",
        "backend",
        "integrator",
        "model",
    ]
    assert both.requirements.optional == ["observer"]

    with pytest.raises(KeyError):
        tasks.sde_task_profile("unknown-task")

    # Profiles stay JSON-serializable and round-trip losslessly.
    payload = json.loads(json.dumps(analyze.model_dump(mode="json")))
    from qphase.core.task_profile import EngineTaskProfile

    assert EngineTaskProfile.model_validate(payload) == analyze


def test_select_sde_task_profile_mapping():
    """User-facing ``mode`` plus analyser presence select the task profile."""
    # simulate (default mode) without analysers.
    assert tasks.select_sde_task_profile({"engine": {"sde": {}}}) == "simulate"
    assert tasks.select_sde_task_profile({}) == "simulate"
    # Empty analyser sections do not count as configured.
    assert (
        tasks.select_sde_task_profile({"engine": {"sde": {}}, "analyser": {}})
        == "simulate"
    )
    # simulate with at least one analyser upgrades to simulate_analyze.
    assert (
        tasks.select_sde_task_profile(
            {"engine": {"sde": {"mode": "simulate"}}, "analyser": {"psd": {}}}
        )
        == "simulate_analyze"
    )
    # The plugins-block spelling of the analyser section counts as well.
    assert (
        tasks.select_sde_task_profile(
            {"engine": {"sde": {}}, "plugins": {"analyser": {"psd": {}}}}
        )
        == "simulate_analyze"
    )
    # analyze mode maps to analyze; profile validation enforces the required
    # analyser afterwards, so selection does not depend on its presence.
    assert (
        tasks.select_sde_task_profile({"engine": {"sde": {"mode": "analyze"}}})
        == "analyze"
    )
    assert (
        tasks.select_sde_task_profile(
            {
                "engine": {"sde": {"mode": "analyze"}},
                "analyser": {"allan_scaling": {}},
            }
        )
        == "analyze"
    )


# ---------------------------------------------------------------------------
# Wave 6B: sampled-observable schema and spectral orientation contracts
# ---------------------------------------------------------------------------


def test_sde_quantity_declares_sampled_observable():
    assert quantities.SDEQuantity.SAMPLED_OBSERVABLE.value == "sampled_observable"


def test_allan_template_tau_axis_is_a_time_coordinate():
    """Tau is an averaging time; the template once misdeclared inverse_time."""
    tau = quantities.ALLAN_PRODUCT.axis("tau")
    assert tau.role is AxisRole.COORDINATE
    assert tau.units == "time"


def test_sampled_observable_product_template_is_frozen():
    """The open sampled-observable template mirrors the trajectory grid."""
    schema = quantities.SAMPLED_OBSERVABLE_PRODUCT
    assert schema.kind.value == "time_series"
    assert not schema.is_closed

    axes = {axis.name: axis for axis in schema.axes}
    assert list(axes) == ["scan", "trajectory", "time", "channel"]
    assert axes["scan"].role is AxisRole.PARAMETER
    assert axes["trajectory"].role is AxisRole.REALIZATION
    assert axes["time"].role is AxisRole.COORDINATE
    assert axes["time"].units == "time"
    assert axes["time"].coordinate == "regular"
    assert axes["channel"].role is AxisRole.COMPONENT

    value = schema.variable("value")
    assert value.dims == ("scan", "trajectory", "time", "channel")
    assert value.value_domain == "real"
    assert value.quantity == "sampled_observable"
    # Units stay open: each transform instance declares them at close time.
    assert value.units == ""
    valid_length = schema.variable("valid_length")
    assert valid_length.dims == ("scan", "trajectory")
    assert valid_length.dtype == "<i8"

    # Only invariant attribute values live in the open template; channel
    # names, matrices and residuals close with the producing transform.
    assert schema.attributes["measurement_kind"] == "hermitian_quadratic"
    assert schema.attributes["representation"] == "c_number"
    assert schema.attributes["channel_definition"] == "observable"
    assert schema.attributes["independent_realizations"] == "trajectory"
    # The trajectory axis is retained, not reduced: no sampling bases.
    assert schema.sampling_bases == []

    payload = json.loads(json.dumps(schema.model_dump(mode="json")))
    assert ProductSchema.model_validate(payload) == schema


def test_spectral_product_orientation_admits_unsigned():
    """``unsigned`` is a spectral-product orientation, never a phase sign."""
    import numpy as np
    from qphase_sde.analyser.frequency_orientation import (
        orient_spectrum,
        orientation_metadata,
        resolve_frequency_orientation,
        resolve_spectral_orientation,
    )
    from qphase_sde.contracts.quantities import orientation_sign

    for value in ("phase_decreasing", "phase_increasing", "unsigned"):
        assert resolve_spectral_orientation({"orientation": value}) == value
    with pytest.raises(ValueError, match="does not record"):
        resolve_spectral_orientation(None)
    with pytest.raises(ValueError, match="Unsupported spectral orientation"):
        resolve_spectral_orientation({"orientation": "bogus"})

    # Phase-specific consumers keep the phase-only resolver: one-sided real
    # spectra carry no phase sign and must be rejected, not defaulted.
    with pytest.raises(ValueError, match="Unsupported frequency orientation"):
        resolve_frequency_orientation({"orientation": "unsigned"})
    for helper in (orientation_sign, orientation_metadata):
        with pytest.raises(ValueError, match="unsigned"):
            helper("unsigned")
    with pytest.raises(ValueError, match="unsigned"):
        orient_spectrum(np.array([0.0]), np.array([1.0]), orientation="unsigned")


def _closed_observable_schema() -> ProductSchema:
    """Close the open observable template for a concrete 2-point scan run."""
    payload = quantities.SAMPLED_OBSERVABLE_PRODUCT.model_dump(mode="json")
    sizes = {"scan": 2, "trajectory": 3, "time": 5, "channel": 2}
    for axis in payload["axes"]:
        axis["size"] = sizes[axis["name"]]
        if axis["name"] == "time":
            axis["start"] = 0.2
            axis["step"] = 0.1
    for variable in payload["variables"]:
        if variable["name"] == "value":
            variable["units"] = "occupation"
    payload["attributes"]["channel_names"] = ["soft_coordinate", "quadrature"]
    return ProductSchema.model_validate(payload)


_OBSERVABLE_PROBE = """
import json
import sys

from qphase.data import load_bundle

bundle = load_bundle(sys.argv[1])
product = bundle.products["observable"]
schema = product.schema
print(
    json.dumps(
        {
            "kind": schema.kind.value,
            "axes": {
                axis.name: [axis.role.value, axis.size, axis.units]
                for axis in schema.axes
            },
            "value_dims": list(schema.variable("value").dims),
            "value_quantity": schema.variable("value").quantity,
            "value_units": schema.variable("value").units,
            "value_sum": float(product.handle("value").materialize().sum()),
            "valid_length": product.handle("valid_length").materialize().tolist(),
            "measurement_kind": schema.attributes["measurement_kind"],
            "representation": schema.attributes["representation"],
            "channel_definition": schema.attributes["channel_definition"],
            "channel_names": schema.attributes["channel_names"],
        }
    )
)
"""


@pytest.mark.parametrize(
    "first_import",
    ["import qphase.data", "import qphase_sde.contracts.quantities"],
    ids=["qphase-data-first", "quantities-first"],
)
def test_sampled_observable_clean_process_roundtrip(tmp_path, first_import):
    """A materialized observable product roundtrips through a clean process."""
    import subprocess
    import sys

    import numpy as np
    from qphase.data import TimeSeriesDataset, save_products

    rng = np.random.default_rng(20261014)
    schema = _closed_observable_schema()
    value = rng.standard_normal((2, 3, 5, 2))
    valid_length = np.full((2, 3), 5, dtype=np.int64)
    dataset = TimeSeriesDataset.from_arrays(
        schema, {"value": value, "valid_length": valid_length}, owner="test"
    )
    save_products(tmp_path, {"observable": dataset})

    probe = tmp_path / "probe.py"
    probe.write_text(
        f"{first_import}  # noqa: F401\n" + _OBSERVABLE_PROBE, encoding="utf-8"
    )
    completed = subprocess.run(
        [sys.executable, str(probe), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout.strip()) == {
        "kind": "time_series",
        "axes": {
            "scan": ["parameter", 2, ""],
            "trajectory": ["realization", 3, ""],
            "time": ["coordinate", 5, "time"],
            "channel": ["component", 2, ""],
        },
        "value_dims": ["scan", "trajectory", "time", "channel"],
        "value_quantity": "sampled_observable",
        "value_units": "occupation",
        "value_sum": float(value.sum()),
        "valid_length": valid_length.tolist(),
        "measurement_kind": "hermitian_quadratic",
        "representation": "c_number",
        "channel_definition": "observable",
        "channel_names": ["soft_coordinate", "quadrature"],
    }


_TRAJECTORY_UNITS_PROBE = """
import json
import sys

from qphase.data import load_bundle

schema = load_bundle(sys.argv[1]).products["trajectories"].schema
time_axis = [axis for axis in schema.axes if axis.name == "time"][0]
payload = {"units": time_axis.units, "start": time_axis.start, "step": time_axis.step}
print(json.dumps(payload))
"""


def test_trajectory_and_observable_share_time_axis_units(tmp_path):
    """Source trajectory and observable products share one time-axis unit.

    The observable mirrors the source time grid, so both products declare
    the single canonical ``time`` unit token — core has no unit aliases.
    The concrete trajectory product is persisted and reloaded in a clean
    process to prove the agreement survives the Artifact boundary.
    """
    import subprocess
    import sys

    import numpy as np
    from qphase.data import save_products
    from qphase_sde.result import trajectory_product
    from qphase_sde.state import TrajectorySet

    trajectory_time = next(
        axis for axis in bundle.TRAJECTORY_PRODUCT.axes if axis.name == "time"
    )
    observable_time = next(
        axis
        for axis in quantities.SAMPLED_OBSERVABLE_PRODUCT.axes
        if axis.name == "time"
    )
    assert trajectory_time.units == observable_time.units == "time"

    rng = np.random.default_rng(20261015)
    values = rng.standard_normal((6, 5, 2)) + 1j * rng.standard_normal((6, 5, 2))
    trajectory_dataset = trajectory_product(
        TrajectorySet(values, t0=0.2, dt=0.1),
        scan_size=2,
        n_traj_per_point=3,
    )
    save_products(tmp_path, {"trajectories": trajectory_dataset})

    probe = tmp_path / "probe_units.py"
    probe.write_text(_TRAJECTORY_UNITS_PROBE, encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(probe), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout.strip()) == {
        "units": "time",
        "start": 0.2,
        "step": 0.1,
    }

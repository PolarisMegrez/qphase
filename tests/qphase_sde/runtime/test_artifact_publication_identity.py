"""Artifact publication identity must agree with the payload a reference opens."""

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from pydantic import ValidationError
from qphase.data import (
    ArtifactCorruptError,
    ArtifactError,
    ArtifactManifest,
    ArtifactNotFoundError,
    BundleDescriptor,
    DirectoryArtifactResolver,
    GenericDataBundle,
    TimeSeriesDataset,
    concat_datasets,
    load_bundle,
    load_products,
    save_products,
)
from qphase.data.npz import NpzStorageAdapter
from qphase.data.resolver import default_artifact_resolver
from qphase_sde.contracts.bundle import SDEProvenance
from qphase_sde.result import SDEDataBundle

from tests.qphase.test_data_bundle import _generic_descriptor, _scan_dataset
from tests.qphase.test_data_datasets import _distinct_provenance_datasets


def _bundle(kind):
    product = _scan_dataset()
    if kind == "sde":
        return SDEDataBundle(
            {"scan": product},
            SDEProvenance(),
            scan_axes={"omega_b": [1.0, 2.0, 3.0]},
            scan_shape=(3,),
            n_traj_per_point=4,
        )
    descriptor = _generic_descriptor()
    if kind == "fallback":
        descriptor = BundleDescriptor(
            type_id="private.bundle/1",
            adapter_id="private/1",
            descriptor_schema="private.bundle/1",
            descriptor={},
            product_roles={},
        )
    return GenericDataBundle({"scan": product}, descriptor)


def _save(bundle, path, method, layout):
    if method == "save":
        bundle.save(path)
    else:
        bundle.save_dataset(path, layout=layout, shard_target_bytes=64)
    return ArtifactManifest.read(path)


def _read_ref(ref, resolver=None):
    return TimeSeriesDataset(ref.product_schema, ref).materialize(
        resolver=resolver or default_artifact_resolver()
    )


@pytest.mark.parametrize("kind", ["generic", "sde", "fallback"])
@pytest.mark.parametrize("layout", ["single", "sharded"])
@pytest.mark.parametrize("method", ["save", "save_dataset"])
def test_copy_and_point_publication_keep_payload_identity(
    tmp_path, kind, layout, method
):
    default_artifact_resolver().clear()
    original = _bundle(kind)
    source = _save(original, tmp_path / "source", "save_dataset", layout)
    restored = load_bundle(tmp_path / "source")
    copy = _save(restored, tmp_path / "copy", method, layout)
    assert copy.artifact_id == source.artifact_id
    assert copy.parents == source.parents
    assert copy.provenance.get("product_sources") == source.provenance.get(
        "product_sources"
    )

    point0 = restored.point_view((0,))
    assert point0.declared_artifact_id() is None
    first = _save(point0, tmp_path / "first", method, layout)
    ref = first.product_ref("scan")
    expected = _read_ref(ref)
    point1 = restored.point_view((1,))
    second = _save(point1, tmp_path / "second", method, layout)
    assert len({source.artifact_id, first.artifact_id, second.artifact_id}) == 3
    assert first.parents == second.parents == [source.artifact_id]
    assert float(_read_ref(ref).coordinate("omega_b")) == 1.0
    np.testing.assert_array_equal(
        _read_ref(ref).handle("x").materialize(), expected.handle("x").materialize()
    )
    assert (
        float(load_products(tmp_path / "second")["scan"].coordinate("omega_b")) == 2.0
    )
    inputs = first.provenance["product_sources"]["scan"]
    assert inputs == {"artifact_id": source.artifact_id, "product": "scan"}
    selection = first.provenance.get(
        "selection", first.provenance.get("meta", {}).get("selection")
    )
    assert selection["indices"] == {"scan": 0}
    # The source itself is unchanged.
    np.testing.assert_array_equal(
        load_products(tmp_path / "source")["scan"].coordinate("omega_b"),
        [1.0, 2.0, 3.0],
    )

    # Reopen the first child's serialized ref in a clean interpreter after both saves.
    ref_path = tmp_path / "ref.json"
    ref_path.write_text(ref.model_dump_json(), encoding="utf8")
    script = """
import json, sys
from qphase.data import (
    ArtifactRef, DirectoryArtifactResolver, TimeSeriesDataset, load_bundle,
)
ref = ArtifactRef.model_validate_json(open(sys.argv[1], encoding='utf8').read())
bundle = load_bundle(sys.argv[2])
r = DirectoryArtifactResolver(); r.register(ref.artifact_id, sys.argv[2])
d = TimeSeriesDataset(ref.product_schema, ref).materialize(resolver=r)
print(json.dumps({
    'coordinate': float(d.coordinate('omega_b')),
    'x': d.handle('x').materialize().tolist(),
    'id': bundle.declared_artifact_id(),
}))
"""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(ref_path), str(tmp_path / "first")],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    actual = json.loads(result.stdout)
    assert actual["id"] == first.artifact_id
    assert actual["coordinate"] == 1.0
    np.testing.assert_array_equal(actual["x"], expected.handle("x").materialize())


@pytest.mark.parametrize("layout", ["single", "sharded"])
def test_replaced_path_rejects_stale_ref_and_preserves_other_copy(tmp_path, layout):
    default_artifact_resolver().clear()
    original = _scan_dataset().point_view(scan=0)
    published = save_products(tmp_path / "original", {"scan": original}, layout=layout)
    ref = published.product_ref("scan")
    # A valid second copy is still available after replacing the bound original.
    shutil.copytree(tmp_path / "original", tmp_path / "copy")
    explicit_copy = DirectoryArtifactResolver()
    explicit_copy.register(ref.artifact_id, tmp_path / "copy")
    load_products(tmp_path / "copy")
    save_products(
        tmp_path / "original",
        {"scan": _scan_dataset().point_view(scan=1)},
        replace=True,
        layout=layout,
    )
    assert float(_read_ref(ref).coordinate("omega_b")) == 1.0

    class WrongResolver:
        def resolve(self, unused):
            return tmp_path / "original"

    with pytest.raises(ArtifactNotFoundError, match="different artifact"):
        _read_ref(ref, WrongResolver())
    assert float(_read_ref(ref, explicit_copy).coordinate("omega_b")) == 1.0
    load_products(tmp_path / "copy")
    assert float(_read_ref(ref).coordinate("omega_b")) == 1.0


@pytest.mark.parametrize("layout", ["single", "sharded"])
def test_failed_replace_keeps_reference_readable(tmp_path, monkeypatch, layout):
    first = save_products(
        tmp_path, {"scan": _scan_dataset().point_view(scan=0)}, layout=layout
    )
    ref = first.product_ref("scan")

    def fail(*args, **kwargs):
        raise RuntimeError("injected")

    monkeypatch.setattr(NpzStorageAdapter, "write_product", fail)
    with pytest.raises(RuntimeError, match="injected"):
        save_products(
            tmp_path,
            {"scan": _scan_dataset().point_view(scan=1)},
            replace=True,
            layout=layout,
        )
    assert float(_read_ref(ref).coordinate("omega_b")) == 1.0


@pytest.mark.parametrize("layout", ["single", "sharded"])
def test_default_publication_preserves_nested_composition_sources(tmp_path, layout):
    inputs = _distinct_provenance_datasets()
    left = concat_datasets(inputs[:2], axis="scan")
    combined = concat_datasets([left, inputs[2]], axis="scan")
    manifest = save_products(tmp_path, {"combined": combined}, layout=layout)
    expected = combined.provenance["composition"]
    restored = load_products(tmp_path)["combined"]
    assert manifest.parents == ["art-a", "art-b"]
    assert restored.provenance["product_sources"]["combined"]["composition"] == expected
    assert "owner" in expected["inputs"][1]
    np.testing.assert_array_equal(
        restored.handle("x").materialize()[:, 0], [1.0, 2.0, 3.0]
    )


def test_manifest_identity_is_authoritative_and_conflicts_fail(tmp_path):
    manifest = save_products(
        tmp_path / "source", {"scan": _scan_dataset()}, artifact_id="source"
    )
    assert load_bundle(tmp_path / "source").declared_artifact_id() == "source"
    # Stale source provenance must never choose the id of a new publication.
    with pytest.raises(ValidationError, match="conflicts"):
        save_products(
            tmp_path / "bad",
            {"scan": _scan_dataset().point_view(scan=0)},
            provenance={"artifact_id": "source"},
        )
    raw = manifest.model_dump(mode="json")
    raw["provenance"]["artifact_id"] = "different"
    (tmp_path / "source" / "artifact_manifest.json").write_text(
        json.dumps(raw), encoding="utf8"
    )
    with pytest.raises(ArtifactCorruptError, match="conflicts"):
        load_bundle(tmp_path / "source")


@pytest.mark.parametrize("kind", ["generic", "sde"])
def test_unpublished_selection_has_runtime_source_without_fake_parent(tmp_path, kind):
    source = _bundle(kind)
    first = source.point_view((0,))
    assert first.declared_artifact_id() is None
    assert first.point_view(()) is first
    manifest = _save(first, tmp_path, "save_dataset", "single")
    assert manifest.parents == []
    assert first.declared_artifact_id() is None
    another = _save(first, tmp_path / "another", "save", "single")
    assert another.artifact_id != manifest.artifact_id
    selection = manifest.provenance.get(
        "selection", manifest.provenance.get("meta", {}).get("selection")
    )
    assert selection["source"] == "runtime"
    assert selection["source_artifact_id"] is None


def test_bundle_common_grid_checks_all_coordinates_and_units():
    a = _scan_dataset()
    reverse = a.slice_view(scan=slice(None, None, -1))
    bundle = GenericDataBundle({"a": a, "reverse": reverse}, _generic_descriptor())
    with pytest.raises(ValueError, match="parameter grid"):
        bundle.point_view((0,))
    schema = a.schema.model_dump(mode="python")
    schema["coordinates"][0]["units"] = "Hz"
    schema["variables"][1]["units"] = "Hz"
    b = TimeSeriesDataset.from_arrays(
        type(a.schema).model_validate(schema),
        {v.name: a.handle(v.name).materialize() for v in a.variables},
        owner="fixture",
    )
    with pytest.raises(ValueError, match="parameter grid"):
        GenericDataBundle({"a": a, "b": b}, _generic_descriptor()).point_view((0,))
    # Products with no parameter axes remain available in the point bundle.
    shared = a.point_view(scan=0)
    assert (
        GenericDataBundle({"a": a, "shared": shared}, _generic_descriptor())
        .point_view((1,))
        .require("shared")
        is shared
    )


def test_opaque_descriptor_allows_copy_but_rejects_derived_publication(tmp_path):
    descriptor = BundleDescriptor(
        type_id="private.bundle/1",
        adapter_id="private/1",
        descriptor_schema="private.bundle/1",
        descriptor={"shape": [3]},
        product_roles={},
    )
    bundle = GenericDataBundle({"scan": _scan_dataset()}, descriptor)
    bundle.save(tmp_path / "source")
    restored = load_bundle(tmp_path / "source")
    restored.save(tmp_path / "copy")
    point = restored.point_view((0,))
    with pytest.raises(ValueError, match="opaque bundle descriptor"):
        point.save(tmp_path / "point")
    with pytest.raises(ValueError, match="opaque bundle descriptor"):
        point.save_dataset(tmp_path / "point2", layout="single", shard_target_bytes=64)


@pytest.mark.parametrize("layout", ["single", "sharded"])
def test_real_sde_trajectory_points_keep_independent_payloads(tmp_path, layout):
    from tests.qphase_sde.runtime.test_bundle_restore import _scan_bundle

    bundle = _scan_bundle()
    source = _save(bundle, tmp_path / "source", "save_dataset", layout)
    restored = load_bundle(tmp_path / "source")
    first = _save(restored.point_view((0,)), tmp_path / "first", "save_dataset", layout)
    ref = first.product_ref("trajectories")
    expected = _read_ref(ref).handle("alpha").materialize().copy()
    second = _save(
        restored.point_view((1,)), tmp_path / "second", "save_dataset", layout
    )
    assert len({source.artifact_id, first.artifact_id, second.artifact_id}) == 3
    assert first.parents == second.parents == [source.artifact_id]
    np.testing.assert_array_equal(
        _read_ref(ref).handle("alpha").materialize(), expected
    )
    assert float(_read_ref(ref).coordinate("rate")) == 1.0
    other = load_products(tmp_path / "second")["trajectories"]
    assert float(other.coordinate("rate")) == 2.0
    assert not np.array_equal(other.handle("alpha").materialize(), expected)


def test_published_composition_is_direct_parent_without_promoting_ancestors(tmp_path):
    inputs = _distinct_provenance_datasets()
    combined = concat_datasets(inputs[:2], axis="scan")
    # A domain product can carry both its published identity and its history.
    product = TimeSeriesDataset.from_arrays(
        combined.schema,
        {v.name: combined.handle(v.name).materialize() for v in combined.variables},
        owner="fixture",
        provenance={
            **combined.provenance,
            "artifact_id": "published-composition",
            "product": "combined",
        },
    )
    result = save_products(tmp_path, {"derived": product})
    assert result.parents == ["published-composition"]
    assert result.provenance["product_sources"]["derived"]["composition"]


def test_replace_cannot_overwrite_the_identity_of_a_live_reference(tmp_path):
    published = save_products(tmp_path, {"scan": _scan_dataset().point_view(scan=0)})
    ref = published.product_ref("scan")
    with pytest.raises(ArtifactError, match="new artifact id"):
        save_products(
            tmp_path,
            {"scan": _scan_dataset().point_view(scan=1)},
            artifact_id=published.artifact_id,
            replace=True,
        )
    assert float(_read_ref(ref).coordinate("omega_b")) == 1.0


def test_selection_after_reopen_names_its_direct_product_source(tmp_path):
    first = save_products(tmp_path / "a", {"scan": _scan_dataset()})
    products = load_products(tmp_path / "a")
    second = save_products(tmp_path / "b", products)
    assert second.parents == [first.artifact_id]
    load_bundle(tmp_path / "b").point_view((0,)).save(tmp_path / "c")
    third = ArtifactManifest.read(tmp_path / "c")
    assert third.parents == [second.artifact_id]
    assert third.provenance["product_sources"]["scan"] == {
        "product": "scan",
        "artifact_id": second.artifact_id,
    }

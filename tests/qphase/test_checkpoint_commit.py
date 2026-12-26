"""Tests of the consistent checkpoint commit contract (core).

Covered: commit/abort/restore/cleanup, fault injection around the single atomic
manifest switch (before the reduction completes, after the reduction and before
the commit, after writing data and before the switch, after the switch),
truncation and tampering rejection, generation fallback, and restorability of
older generations. The scenarios follow the plan's T11 obligations.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import pytest
from qphase.core.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointCorruptError,
    CheckpointError,
    CheckpointIncompatibleError,
    CheckpointStore,
)
from qphase.core.errors import QPhaseConfigError
from qphase.core.system_config import CheckpointConfig

FINGERPRINT = {"config_sha256": "unit", "backend": "numpy", "dtype": "float64"}


def _store(root: Path, **overrides) -> CheckpointStore:
    config = CheckpointConfig(
        enabled=overrides.pop("enabled", True),
        interval_chunks=overrides.pop("interval_chunks", 1),
        keep_on_success=overrides.pop("keep_on_success", True),
        retain_generations=overrides.pop("retain_generations", 2),
    )
    return CheckpointStore(root, config, dict(FINGERPRINT))


def _work_unit(step: int) -> dict[str, object]:
    return {
        "cursor": {"step": step, "t": step * 0.5},
        "arrays": {"alpha": np.full((2, 3), step, dtype=np.float64)},
        "reducer": {"rows": [step], "total": float(step)},
        "observer": {"crossings": 2 * step},
        "rng": {"algorithm": "numpy.pcg64", "state": [step, step + 1]},
    }


def _commit_unit(store: CheckpointStore, step: int):
    with store.transaction() as transaction:
        for key, payload in _work_unit(step).items():
            transaction.put(key, payload)
    return store.load_latest()


# -- commit / abort / restore ---------------------------------------------------


def test_transaction_commits_multiple_states_as_one_generation(tmp_path: Path):
    store = _store(tmp_path)
    assert store.latest_generation is None
    assert store.load_latest() is None

    transaction = store.transaction()
    for key, payload in _work_unit(7).items():
        transaction.put(key, payload)
    assert transaction.keys == (
        "arrays",
        "cursor",
        "observer",
        "reducer",
        "rng",
    )
    assert transaction.nbytes > 0
    commit = transaction.commit()

    assert commit is not None
    assert commit.generation == 1
    assert commit.reclaimed_generations == ()
    assert set(commit.keys()) == set(_work_unit(7))
    assert transaction.state == "committed"

    snapshot = store.load_latest()
    assert snapshot is not None
    assert snapshot.generation == 1
    assert snapshot.fallback_from is None
    assert snapshot.keys() == commit.keys()
    assert snapshot.require("cursor") == {"step": 7, "t": 3.5}
    np.testing.assert_array_equal(snapshot["arrays"]["alpha"], np.full((2, 3), 7.0))
    assert snapshot.manifest.latest_generation == 1
    assert snapshot.manifest.fingerprint == FINGERPRINT


def test_a_second_commit_carries_forward_unchanged_keys(tmp_path: Path):
    store = _store(tmp_path)
    _commit_unit(store, 1)

    transaction = store.transaction()
    transaction.put("cursor", {"step": 2, "t": 1.0})
    commit = transaction.commit()

    assert commit is not None
    assert commit.generation == 2
    assert commit.keys() == ("arrays", "cursor", "observer", "reducer", "rng")
    snapshot = store.load_latest()
    assert snapshot["cursor"] == {"step": 2, "t": 1.0}
    # Carried-forward keys keep their committed values.
    np.testing.assert_array_equal(snapshot["arrays"]["alpha"], np.full((2, 3), 1.0))


def test_abort_and_raised_blocks_publish_nothing(tmp_path: Path):
    store = _store(tmp_path)
    _commit_unit(store, 1)

    transaction = store.transaction()
    transaction.put("cursor", {"step": 99})
    transaction.abort()
    transaction.abort()  # idempotent
    assert transaction.state == "aborted"
    with pytest.raises(CheckpointError, match="aborted"):
        transaction.put("cursor", {"step": 1})
    with pytest.raises(CheckpointError, match="aborted"):
        transaction.commit()
    assert store.latest_generation == 1

    with pytest.raises(RuntimeError, match="reduction failed"):
        with store.transaction() as failed:
            failed.put("cursor", {"step": 100})
            failed.put("reducer", {"rows": []})
            raise RuntimeError("reduction failed")
    assert failed.state == "aborted"
    assert store.latest_generation == 1
    assert store.load_latest()["cursor"] == {"step": 1, "t": 0.5}


def test_put_validates_keys_and_portability(tmp_path: Path):
    store = _store(tmp_path)
    transaction = store.transaction()
    transaction.put("cursor", {"step": 1})
    with pytest.raises(CheckpointError, match="already staged"):
        transaction.put("cursor", {"step": 2})
    with pytest.raises(CheckpointError, match="non-empty strings"):
        transaction.put("", {"step": 2})
    with pytest.raises(CheckpointError, match="not portable"):
        transaction.put("opaque", lambda: None)
    assert transaction.keys == ("cursor",)


def test_staged_state_is_an_immutable_snapshot(tmp_path: Path):
    """An accumulator mutated after ``put`` cannot change the committed value."""
    store = _store(tmp_path)
    accumulator = {"alpha": np.zeros(4, dtype=np.float64), "count": 0}
    transaction = store.transaction()
    transaction.put("accumulator", accumulator)
    staged_bytes = transaction.nbytes

    # The accumulator keeps changing in place before the commit happens.
    accumulator["alpha"][:] = 5.0
    accumulator["count"] = 12
    assert transaction.nbytes == staged_bytes
    transaction.commit()

    snapshot = store.load_latest()
    np.testing.assert_array_equal(snapshot["accumulator"]["alpha"], np.zeros(4))
    assert snapshot["accumulator"]["count"] == 0

    # Restored payloads are fresh decodes: mutating one load leaves the store alone.
    snapshot["accumulator"]["alpha"][:] = -1.0
    again = store.load_latest()
    np.testing.assert_array_equal(again["accumulator"]["alpha"], np.zeros(4))


def test_disabled_store_is_a_no_op(tmp_path: Path):
    store = _store(tmp_path, enabled=False)
    transaction = store.transaction()
    transaction.put("cursor", {"step": 1})
    assert transaction.commit() is None
    assert store.load_latest() is None
    assert store.latest_generation is None
    store.save_chunk("chunk-0", {"value": 0})
    assert store.load_chunk("chunk-0") is None
    store.complete()
    assert not store.root.exists()


def test_transaction_and_chunk_cache_share_one_generation_chain(tmp_path: Path):
    store = _store(tmp_path, interval_chunks=2)
    with store.transaction() as transaction:
        transaction.put("cursor", {"step": 4})
    store.save_chunk("chunk-0", {"value": 0})
    assert store.latest_generation == 1  # chunk still buffered
    store.save_chunk("chunk-1", {"value": 1})
    assert store.latest_generation == 2

    snapshot = store.load_latest()
    assert snapshot.keys() == ("chunk-0", "chunk-1", "cursor")
    assert snapshot["cursor"] == {"step": 4}
    assert store.load_chunk("chunk-0") == {"value": 0}
    assert store.load_chunk("chunk-1") == {"value": 1}
    assert store.load_chunk("absent") is None


# -- generations, retention and fallback ---------------------------------------


def test_old_generations_stay_restorable_while_retained(tmp_path: Path):
    store = _store(tmp_path, retain_generations=3)
    for step in (1, 2, 3):
        _commit_unit(store, step)
    assert store.latest_generation == 3

    latest = store.load_latest()
    assert latest.generation == 3
    assert latest["cursor"]["step"] == 3

    first = store.load_generation(1)
    assert first.generation == 1
    assert first["cursor"]["step"] == 1
    second = store.load_generation(2)
    assert second["cursor"]["step"] == 2
    with pytest.raises(CheckpointError, match="not retained"):
        store.load_generation(4)


def test_retention_bounds_generations_and_reclaims_blobs(tmp_path: Path):
    store = _store(tmp_path, retain_generations=2)
    for step in (1, 2, 3):
        commit = None
        with store.transaction() as transaction:
            transaction.put("cursor", {"step": step, "padding": "x" * 64})
            transaction.put("arrays", {"alpha": np.full((4,), float(step))})
            commit = transaction.commit()
        assert commit is not None

    manifest = store.manifest()
    assert manifest is not None
    assert [g.generation for g in manifest.generations] == [2, 3]
    assert store.latest_generation == 3
    with pytest.raises(CheckpointError, match="not retained"):
        store.load_generation(1)
    # Blob files are bounded by the retained generations instead of growing with
    # the whole commit history, and the byte accounting matches the files.
    blobs = [path for path in (store.root / "blobs").rglob("*") if path.is_file()]
    retained_entries = sum(len(g.entries) for g in manifest.generations)
    assert len(blobs) <= retained_entries
    assert store.retained_bytes() == sum(path.stat().st_size for path in blobs)
    assert store.load_generation(2)["cursor"]["step"] == 2
    assert store.load_latest()["cursor"]["step"] == 3


def test_damaged_newest_generation_falls_back_to_the_previous_one(tmp_path: Path):
    store = _store(tmp_path, retain_generations=2)
    _commit_unit(store, 1)
    _commit_unit(store, 2)

    manifest = store.manifest()
    assert manifest is not None
    newest = manifest.generations[-1]
    entry = newest.entry("cursor")
    assert entry is not None
    blob = store.root / "blobs" / entry.sha256[:2] / entry.sha256
    blob.write_bytes(blob.read_bytes() + b"tampered")

    with pytest.raises(CheckpointCorruptError, match="bytes, the manifest records"):
        store.load_latest(fallback=False)

    fallen_back = store.load_latest()
    assert fallen_back is not None
    assert fallen_back.generation == 1
    assert fallen_back.fallback_from == 2
    assert fallen_back["cursor"]["step"] == 1


def test_missing_or_tampered_content_is_rejected(tmp_path: Path):
    store = _store(tmp_path, retain_generations=3)
    _commit_unit(store, 1)
    _commit_unit(store, 2)

    manifest = store.manifest()
    assert manifest is not None
    newest = manifest.generations[-1]
    entry = newest.entry("arrays")
    assert entry is not None
    blob = store.root / "blobs" / entry.sha256[:2] / entry.sha256
    original = blob.read_bytes()

    # Same length, different content: the digest check catches the tampering.
    tampered = bytearray(original)
    tampered[-1] ^= 0xFF
    blob.write_bytes(bytes(tampered))
    with pytest.raises(CheckpointCorruptError, match="content digest"):
        store.load_generation(2)

    # Truncated file: the recorded byte size check catches it first.
    blob.write_bytes(original[: len(original) // 2])
    with pytest.raises(CheckpointCorruptError, match="bytes, the manifest records"):
        store.load_generation(2)

    # Missing blob altogether.
    blob.unlink()
    with pytest.raises(CheckpointCorruptError, match="misses the blob"):
        store.load_generation(2)

    # The untouched older generation still restores.
    assert store.load_generation(1)["arrays"]["alpha"][0, 0] == 1.0


def test_wrong_shapes_with_a_valid_digest_are_rejected(tmp_path: Path):
    """Shape/dtype records catch a payload whose arrays changed shape."""
    store = _store(tmp_path)
    _commit_unit(store, 1)

    # A payload with the same key but a different array shape, stored properly
    # (valid digest and size) and referenced while the recorded shapes stay old.
    replacement = _work_unit(1)
    replacement["arrays"] = {"alpha": np.full((3, 2), 1.0)}
    data = pickle.dumps(replacement, protocol=pickle.HIGHEST_PROTOCOL)
    digest = hashlib.sha256(data).hexdigest()
    target = store.root / "blobs" / digest[:2] / digest
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)

    payload = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    entries = payload["generations"][-1]["entries"]
    for entry in entries:
        if entry["key"] == "cursor":
            entry["sha256"] = digest
            entry["nbytes"] = len(data)
    store.manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(CheckpointCorruptError, match="holds arrays"):
        store.load_latest(fallback=False)


def test_manifest_and_fingerprint_mismatches_are_rejected(tmp_path: Path):
    store = _store(tmp_path)
    _commit_unit(store, 1)

    # A different fingerprint is incompatible: rejected when the store opens.
    with pytest.raises(CheckpointIncompatibleError, match="incompatible"):
        CheckpointStore(
            tmp_path, CheckpointConfig(enabled=True), {"config_sha256": "other"}
        )
    assert issubclass(CheckpointIncompatibleError, QPhaseConfigError)

    payload = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    payload["schema_version"] = "qphase.checkpoint/99"
    store.manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CheckpointIncompatibleError, match="schema"):
        _store(tmp_path)

    store.manifest_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(CheckpointCorruptError, match="unreadable"):
        _store(tmp_path)

    payload = json.loads(
        json.dumps(
            {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "fingerprint": FINGERPRINT,
                "latest_generation": 1,
                "generations": [{"generation": 1}],
            }
        )
    )
    store.manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CheckpointCorruptError, match="malformed checkpoint generation"):
        _store(tmp_path)


# -- fault injection ------------------------------------------------------------


def test_fault_before_the_reduction_completes_keeps_the_last_commit(tmp_path: Path):
    store = _store(tmp_path)

    class ReductionError(RuntimeError):
        pass

    def run_work_unit(step: int, *, fail: bool) -> None:
        with store.transaction() as transaction:
            transaction.put("cursor", {"step": step})
            if fail:
                raise ReductionError("reduction failed before any state existed")
            transaction.put("reducer", {"rows": [step]})

    run_work_unit(1, fail=False)
    assert store.latest_generation == 1

    with pytest.raises(ReductionError):
        run_work_unit(2, fail=True)
    assert store.latest_generation == 1
    # A fresh store over the same directory (restart) still sees generation 1.
    restarted = _store(tmp_path)
    snapshot = restarted.load_latest()
    assert snapshot is not None
    assert snapshot.generation == 1
    assert snapshot.keys() == ("cursor", "reducer")
    assert snapshot["cursor"] == {"step": 1}


def test_fault_after_the_reduction_before_the_commit_keeps_the_last_commit(
    tmp_path: Path,
):
    store = _store(tmp_path)
    _commit_unit(store, 1)

    transaction = store.transaction()
    transaction.put("cursor", {"step": 2})
    transaction.put("reducer", {"rows": [2]})
    # Failure happens after the reduction finished and staged, before commit().
    transaction.abort()
    assert store.latest_generation == 1
    assert store.load_latest()["cursor"]["step"] == 1
    with pytest.raises(CheckpointError, match="aborted"):
        transaction.commit()


def test_fault_after_writing_data_before_the_manifest_switch(tmp_path: Path):
    """The atomic manifest swap is the publication point: a crash before it
    leaves the previous generation restorable, even from a copied crash image.
    """
    crashes: list[Path] = []

    class CrashBeforeSwitch(CheckpointStore):
        def _publish_manifest(self, manifest) -> None:
            if crashes == [] and manifest.latest_generation == 2:
                image = self.root.parent / "crash-before-switch" / ".checkpoints"
                shutil.copytree(self.root, image)
                crashes.append(image)
                raise RuntimeError("power loss before the manifest swap")
            super()._publish_manifest(manifest)

    store = CrashBeforeSwitch(
        tmp_path,
        CheckpointConfig(enabled=True, keep_on_success=True),
        dict(FINGERPRINT),
    )
    _commit_unit(store, 1)

    transaction = store.transaction()
    transaction.put("cursor", {"step": 2})
    with pytest.raises(RuntimeError, match="power loss"):
        transaction.commit()
    assert store.latest_generation == 1
    assert store.load_latest()["cursor"]["step"] == 1

    # The crash image holds generation 1 intact plus the orphaned new blobs.
    assert crashes
    image_root = crashes[0].parent
    recovered = CheckpointStore(
        image_root,
        CheckpointConfig(enabled=True, keep_on_success=True),
        dict(FINGERPRINT),
    )
    snapshot = recovered.load_latest()
    assert snapshot is not None
    assert snapshot.generation == 1
    assert snapshot["cursor"]["step"] == 1
    orphaned = [path for path in (crashes[0] / "blobs").rglob("*") if path.is_file()]
    assert len(orphaned) > 1  # the staged blob was written before the crash

    # The crashed transaction never published; the next successful commit
    # publishes generation 2 and sweeps the blobs no generation references, so
    # the orphan staged by the crashed attempt is reclaimed.
    transaction.abort()
    follow_up = store.transaction()
    follow_up.put("cursor", {"step": 3})
    commit = follow_up.commit()
    assert commit is not None
    assert commit.generation == 2
    assert commit.reclaimed_blobs
    assert store.load_latest()["cursor"]["step"] == 3
    live_blobs = [path for path in (store.root / "blobs").rglob("*") if path.is_file()]
    manifest = store.manifest()
    assert manifest is not None
    referenced = {
        entry.sha256
        for generation in manifest.generations
        for entry in generation.entries
    }
    assert {path.name for path in live_blobs} == referenced


def test_fault_after_the_manifest_switch_keeps_the_complete_new_state(tmp_path: Path):
    """A crash right after the swap still leaves the new generation complete."""
    images: list[Path] = []

    class ImageAfterSwitch(CheckpointStore):
        def _reclaim_blobs(self, manifest):
            target = self.root.parent / "crash-after-switch" / ".checkpoints"
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(self.root, target)
            images.append(target)
            return super()._reclaim_blobs(manifest)

    store = ImageAfterSwitch(
        tmp_path,
        CheckpointConfig(enabled=True, keep_on_success=True, retain_generations=3),
        dict(FINGERPRINT),
    )
    _commit_unit(store, 1)
    assert store.latest_generation == 1
    assert images
    _commit_unit(store, 2)
    assert store.latest_generation == 2

    image_root = images[-1].parent
    recovered = CheckpointStore(
        image_root,
        CheckpointConfig(enabled=True, keep_on_success=True),
        dict(FINGERPRINT),
    )
    snapshot = recovered.load_latest()
    assert snapshot is not None
    assert snapshot.generation == 2
    assert snapshot["cursor"]["step"] == 2
    np.testing.assert_array_equal(snapshot["arrays"]["alpha"], np.full((2, 3), 2.0))
    # Both generations stay restorable after the mid-cleanup crash.
    assert recovered.load_generation(1)["cursor"]["step"] == 1


# -- cleanup semantics ----------------------------------------------------------


def test_complete_honors_keep_on_success(tmp_path: Path):
    keeping = _store(tmp_path / "keep", keep_on_success=True, interval_chunks=2)
    _commit_unit(keeping, 1)
    keeping.save_chunk("chunk-0", {"value": 0})
    keeping.save_chunk("chunk-1", {"value": 1})
    keeping.complete()
    assert keeping.root.is_dir()
    assert keeping.load_latest()["chunk-1"] == {"value": 1}

    removing = _store(tmp_path / "drop", keep_on_success=False)
    _commit_unit(removing, 1)
    removing.save_chunk("chunk-0", {"value": 0})
    assert removing.load_latest()["cursor"]["step"] == 1
    removing.complete()
    assert not removing.root.exists()
    assert removing.load_latest() is None


def test_cancelled_job_retains_the_last_valid_generation(tmp_path: Path):
    """Without ``complete()`` (cancel/failure) the last commit stays restorable."""
    store = _store(tmp_path, keep_on_success=False)
    _commit_unit(store, 1)
    # The job is cancelled: the scheduler never calls complete().
    restarted = _store(tmp_path, keep_on_success=False)
    snapshot = restarted.load_latest()
    assert snapshot is not None
    assert snapshot.generation == 1
    assert snapshot["cursor"]["step"] == 1


# -- A1: commit after a rollback must build on the last valid generation --------


def _commit_keys(
    store: CheckpointStore, step: int, keys: tuple[str, ...] | None = None
):
    """Commit the whole work unit, or only the named keys of it."""
    payload = _work_unit(step)
    with store.transaction() as transaction:
        for key in keys or tuple(payload):
            transaction.put(key, payload[key])
    return store.manifest()


def _damage_blob(store: CheckpointStore, generation: int, key: str) -> str:
    """Corrupt the blob of one key of one generation; return its digest."""
    manifest = store.manifest()
    assert manifest is not None
    entry = manifest.generation(generation).entry(key)
    assert entry is not None
    blob = store.root / "blobs" / entry.sha256[:2] / entry.sha256
    data = blob.read_bytes()
    blob.write_bytes(data[:-4] + b"XXXX")
    return entry.sha256


def test_commit_after_rollback_carries_over_the_verified_generation(tmp_path: Path):
    """A1: after falling back to G1, a commit publishes G3 built on G1."""
    store = _store(tmp_path, retain_generations=2)
    _commit_keys(store, 1)
    _commit_keys(store, 2)
    _damage_blob(store, 2, "cursor")

    # The rollback the operator sees: the newest generation is unusable.
    with pytest.raises(CheckpointCorruptError, match="content digest"):
        store.load_latest(fallback=False)
    fallen_back = store.load_latest()
    assert fallen_back is not None
    assert (fallen_back.generation, fallen_back.fallback_from) == (1, 2)

    # A commit that only touches an unrelated key.
    transaction = store.transaction()
    transaction.put("reducer", {"rows": [30], "total": 30.0})
    commit = transaction.commit()
    assert commit is not None
    assert commit.generation == 3
    assert commit.base_generation == 1
    assert commit.discarded_generations == (2,)
    assert commit.repaired_blobs == ()
    # The damaged record did not keep the retention slot of the valid base.
    manifest = store.manifest()
    assert manifest is not None
    assert [g.generation for g in manifest.generations] == [1, 3]

    for reopened in (store, _store(tmp_path, retain_generations=2)):
        snapshot = reopened.load_latest()
        assert snapshot is not None
        assert snapshot.generation == 3
        assert snapshot.fallback_from is None
        # Every carried key comes from G1 - one complete generation - and the
        # new key from this transaction; nothing of the damaged G2 leaks in.
        assert snapshot["cursor"] == {"step": 1, "t": 0.5}
        np.testing.assert_array_equal(snapshot["arrays"]["alpha"], np.full((2, 3), 1.0))
        assert snapshot["observer"] == {"crossings": 2}
        assert snapshot["reducer"] == {"rows": [30], "total": 30.0}
        assert snapshot.keys() == ("arrays", "cursor", "observer", "reducer", "rng")


def test_replaying_a_damaged_payload_repairs_its_blob(tmp_path: Path):
    """A1: replaying the payload whose blob was damaged repairs the blob."""
    store = _store(tmp_path, retain_generations=2)
    _commit_keys(store, 1)
    _commit_keys(store, 2)
    digest = _damage_blob(store, 2, "arrays")

    # The very same payload the damaged blob was written from is committed
    # again: reusing the file because its name matches would publish the damage,
    # so the blob is verified and repaired instead.
    transaction = store.transaction()
    transaction.put("arrays", _work_unit(2)["arrays"])
    commit = transaction.commit()
    assert commit is not None
    assert commit.generation == 3
    assert commit.repaired_blobs == (digest,)
    blob = store.root / "blobs" / digest[:2] / digest
    assert not blob.read_bytes().endswith(b"XXXX")

    for reopened in (store, _store(tmp_path, retain_generations=2)):
        snapshot = reopened.load_latest()
        assert snapshot is not None
        assert snapshot.generation == 3
        assert snapshot.fallback_from is None
        np.testing.assert_array_equal(snapshot["arrays"]["alpha"], np.full((2, 3), 2.0))
        # The other keys still come from the verified base.
        assert snapshot["cursor"] == {"step": 1, "t": 0.5}
        assert snapshot["observer"] == {"crossings": 2}


def test_interrupted_repair_keeps_the_last_valid_generation(tmp_path: Path):
    """A1: a repair that cannot be written publishes nothing and keeps G1."""

    class _InterruptedRepair(CheckpointStore):
        def _write_blob_file(self, target, data) -> None:
            if target.exists():
                raise OSError("disk full while repairing a damaged blob")
            super()._write_blob_file(target, data)

    store = _InterruptedRepair(
        tmp_path,
        CheckpointConfig(enabled=True, keep_on_success=True, retain_generations=2),
        dict(FINGERPRINT),
    )
    _commit_keys(store, 1)
    _commit_keys(store, 2)
    digest = _damage_blob(store, 2, "arrays")
    before = store.manifest_path.read_text(encoding="utf-8")

    transaction = store.transaction()
    transaction.put("arrays", _work_unit(2)["arrays"])
    with pytest.raises(OSError, match="disk full"):
        transaction.commit()
    transaction.abort()

    # Nothing was published: the manifest is untouched and the last valid
    # generation still restores, in this process and in a fresh one.
    assert store.manifest_path.read_text(encoding="utf-8") == before
    assert store.latest_generation == 2
    for reopened in (store, _store(tmp_path, retain_generations=2)):
        snapshot = reopened.load_latest()
        assert snapshot is not None
        assert (snapshot.generation, snapshot.fallback_from) == (1, 2)
        assert snapshot["cursor"] == {"step": 1, "t": 0.5}
        np.testing.assert_array_equal(snapshot["arrays"]["alpha"], np.full((2, 3), 1.0))
    assert (store.root / "blobs" / digest[:2] / digest).read_bytes().endswith(b"XXXX")

    # A later commit - from a fresh store over the same directory - repairs the
    # blob and publishes a complete generation on top of the verified base.
    reopened = _store(tmp_path, retain_generations=2)
    follow_up = reopened.transaction()
    follow_up.put("arrays", _work_unit(2)["arrays"])
    commit = follow_up.commit()
    assert commit is not None
    assert (commit.generation, commit.base_generation) == (3, 1)
    assert commit.repaired_blobs == (digest,)
    final = _store(tmp_path, retain_generations=2).load_latest()
    assert final is not None
    assert final.generation == 3
    assert final.fallback_from is None
    np.testing.assert_array_equal(final["arrays"]["alpha"], np.full((2, 3), 2.0))
    assert final["cursor"] == {"step": 1, "t": 0.5}


def test_rollback_chain_survives_repeated_damage(tmp_path: Path):
    """A1: two damaged records in a row still leave one complete generation."""
    store = _store(tmp_path, retain_generations=3)
    _commit_keys(store, 1)
    _commit_keys(store, 2)
    _damage_blob(store, 2, "cursor")
    _commit_keys(store, 3)
    _damage_blob(store, 3, "reducer")

    # Both newer generations are unusable now.
    snapshot = store.load_latest()
    assert snapshot is not None
    assert (snapshot.generation, snapshot.fallback_from) == (1, 3)

    transaction = store.transaction()
    transaction.put("reducer", {"rows": [99], "total": 99.0})
    commit = transaction.commit()
    assert commit is not None
    assert commit.generation == 4
    assert commit.base_generation == 1
    assert commit.discarded_generations == (3,)
    final = _store(tmp_path, retain_generations=3).load_latest()
    assert final is not None
    assert final.generation == 4
    assert final.fallback_from is None
    assert final["reducer"] == {"rows": [99], "total": 99.0}
    assert final["cursor"] == {"step": 1, "t": 0.5}


def test_an_incremental_commit_refuses_when_every_base_generation_is_damaged(
    tmp_path: Path,
):
    """A1: no verified base means no partial incremental commit.

    Carrying nothing over would publish a generation holding only the keys of
    the transaction (e.g. only ``cursor``) that passes storage verification yet
    silently lost the rest of the run state. The commit fails and leaves every
    old file untouched; recovery needs the explicit reinitialize operation.
    """
    store = _store(tmp_path, retain_generations=2)
    _commit_keys(store, 1)
    _commit_keys(store, 2)
    _damage_blob(store, 1, "cursor")
    _damage_blob(store, 2, "cursor")
    with pytest.raises(CheckpointCorruptError, match="no complete checkpoint"):
        store.load_latest()
    before = {
        path.relative_to(store.root): path.read_bytes()
        for path in store.root.rglob("*")
        if path.is_file()
    }

    transaction = store.transaction()
    transaction.put("cursor", {"step": 9, "t": 4.5})
    with pytest.raises(CheckpointCorruptError, match="reinitialize"):
        transaction.commit()
    transaction.abort()

    after = {
        path.relative_to(store.root): path.read_bytes()
        for path in store.root.rglob("*")
        if path.is_file()
    }
    # Nothing was published and no old data was silently deleted or rewritten.
    assert after == before
    assert store.latest_generation == 2

    # The explicit reinitialize operation starts a completely new chain.
    commit = store.reinitialize(_work_unit(9))
    assert commit is not None
    assert commit.generation == 3
    assert commit.base_generation is None
    assert commit.reclaimed_generations == (1, 2)
    assert commit.reclaimed_blobs == ()
    assert commit.keys() == tuple(sorted(_work_unit(9)))
    snapshot = store.load_latest()
    assert snapshot is not None
    assert snapshot.generation == 3
    assert snapshot.fallback_from is None
    assert snapshot["cursor"] == {"step": 9, "t": 4.5}
    assert snapshot.keys() == tuple(sorted(_work_unit(9)))
    # The old blobs and the archived manifest are preserved, not deleted.
    assert (store.root / "checkpoint_manifest.json.2.archive").is_file()
    retained_paths = {path.relative_to(store.root) for path in store.root.rglob("*")}
    assert {key for key in before if str(key).startswith("blobs")} <= retained_paths
    # A later ordinary commit builds on the reinitialized generation.
    with store.transaction() as transaction:
        transaction.put("cursor", {"step": 10, "t": 5.0})
    follow_up = store.manifest()
    assert follow_up is not None
    assert follow_up.latest_generation == 4
    restored = store.load_latest()
    assert restored is not None
    assert restored.generation == 4
    assert restored["cursor"] == {"step": 10, "t": 5.0}
    np.testing.assert_array_equal(restored["arrays"]["alpha"], np.full((2, 3), 9.0))


# -- C3: a payload must be portable, not merely picklable ----------------------


def test_device_buffers_and_code_objects_are_rejected(tmp_path: Path):
    """C3: pickling succeeding is not enough; device handles are refused."""
    store = _store(tmp_path)
    transaction = store.transaction()

    class _DeviceBuffer:
        """Duck-typed stand-in for a cupy/torch device array."""

        __cuda_array_interface__: dict[str, object] = {}

        def __reduce__(self):  # a device buffer that would pickle fine
            return (_DeviceBuffer, ())

    with pytest.raises(CheckpointError, match="device buffer"):
        transaction.put("state", {"accumulator": _DeviceBuffer()})
    with pytest.raises(CheckpointError, match="object-dtype array"):
        transaction.put("state", {"mask": np.array([{"a": 1}], dtype=object)})
    with pytest.raises(CheckpointError, match="names code"):
        transaction.put("state", {"hook": lambda: None})
    with pytest.raises(CheckpointError, match="names code"):
        transaction.put("state", {"module": json})
    with pytest.raises(CheckpointError, match="stream or iterator"):
        transaction.put("state", {"cursor": iter([1, 2])})
    # The path of the offending value is part of the message.
    with pytest.raises(CheckpointError, match=r"\$\.sim\.state\[0\]"):
        transaction.put("state", {"sim": {"state": [_DeviceBuffer()]}})
    # Nothing was staged by a refused put.
    assert transaction.keys == ()
    assert store.latest_generation is None

    # The plain-Python/NumPy payload of the same shape is accepted.
    transaction.put("state", {"sim": {"state": [np.zeros(3)]}})
    assert transaction.keys == ("state",)
    transaction.commit()
    snapshot = store.load_latest()
    assert snapshot is not None
    np.testing.assert_array_equal(snapshot["state"]["sim"]["state"][0], np.zeros(3))


@pytest.mark.gpu
def test_a_real_cupy_array_cannot_be_committed(tmp_path: Path):
    """C3: the GPU array itself, not only the stand-in, is refused."""
    cp = pytest.importorskip("cupy")
    store = _store(tmp_path)
    transaction = store.transaction()
    with pytest.raises(CheckpointError, match="device buffer"):
        transaction.put("state", {"accumulator": cp.zeros(4)})
    assert store.latest_generation is None

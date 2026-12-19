"""Ephemeral scratch trees must never be checkpointed as projects.

The estate-host failure (Dec 12–13) was the scratch tree checkpointed as a
first-class project: its full-tree ``git add -A`` blew the 60s staging budget
and left stale index locks.  The guard in ``ensure_checkpoint`` stops scratch
registration at the source; existing registrations/refs/ledgers expire via
retention.  These tests pin the predicate (ancestor walk over resolved paths,
both scratch shapes, negatives that must NOT be blocked) and prove the
``ensure_checkpoint``-level behavior under a redirected HERMES_HOME: scratch
does not register, a normal directory does.
"""

import os
from pathlib import Path

import pytest

from agent.checkpoints.manager import (
    CheckpointManager,
    _is_ephemeral_scratch,
    _project_hash,
    _project_meta_path,
    _store_path,
)


@pytest.fixture()
def hermes_root(tmp_path, monkeypatch):
    """Redirect HERMES_HOME to a tmp tree; return its root."""
    root = tmp_path / "hermes"
    root.mkdir()
    (root / "config.yaml").write_text("checkpoints:\n  enabled: true\n")
    monkeypatch.setenv("HERMES_HOME", str(root))
    return root


class TestPredicatePositives:
    def test_shared_scratch_root(self, hermes_root):
        scratch = hermes_root / "cache" / "scratch"
        scratch.mkdir(parents=True)
        assert _is_ephemeral_scratch(str(scratch)) is True

    def test_shared_scratch_descendant(self, hermes_root):
        deep = hermes_root / "cache" / "scratch" / "session-1" / "nested"
        deep.mkdir(parents=True)
        assert _is_ephemeral_scratch(str(deep)) is True

    def test_profile_scratch_root(self, hermes_root):
        scratch = hermes_root / "profiles" / "worker" / "cache" / "scratch"
        scratch.mkdir(parents=True)
        assert _is_ephemeral_scratch(str(scratch)) is True

    def test_profile_scratch_descendant(self, hermes_root):
        deep = hermes_root / "profiles" / "worker" / "cache" / "scratch" / "task-x"
        deep.mkdir(parents=True)
        assert _is_ephemeral_scratch(str(deep)) is True

    def test_default_dot_hermes_root_scratch(self, tmp_path, monkeypatch):
        """The ``~/.hermes`` fallback root counts even when HERMES_HOME points elsewhere."""
        fake_home = tmp_path / "fakehome"
        scratch = fake_home / ".hermes" / "cache" / "scratch"
        scratch.mkdir(parents=True)
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "elsewhere"))
        monkeypatch.setenv("HOME", str(fake_home))
        assert _is_ephemeral_scratch(str(scratch)) is True


class TestPredicateNegatives:
    def test_checkpoints_store_dir(self, hermes_root):
        d = hermes_root / "checkpoints"
        d.mkdir()
        assert _is_ephemeral_scratch(str(d)) is False

    def test_hermes_home_itself(self, hermes_root):
        """Not scratch by shape (``_too_broad`` covers home separately)."""
        assert _is_ephemeral_scratch(str(hermes_root)) is False

    def test_dot_hermes_root_itself(self):
        assert _is_ephemeral_scratch(str(Path.home() / ".hermes")) is False

    def test_non_hermes_cache_scratch(self, tmp_path, hermes_root):
        d = tmp_path / "somewhere" / "cache" / "scratch"
        d.mkdir(parents=True)
        assert _is_ephemeral_scratch(str(d)) is False

    def test_near_miss_scratchx(self, hermes_root):
        d = hermes_root / "cache" / "scratchx"
        d.mkdir(parents=True)
        assert _is_ephemeral_scratch(str(d)) is False

    def test_cache_outside_profiles_shape(self, hermes_root):
        """The profile shape requires the literal ``profiles`` segment."""
        d = hermes_root / "profile" / "cache" / "scratch"
        d.mkdir(parents=True)
        assert _is_ephemeral_scratch(str(d)) is False

    def test_profile_scratch_under_non_hermes_root(self, tmp_path, hermes_root):
        d = tmp_path / "proj" / "profiles" / "p" / "cache" / "scratch"
        d.mkdir(parents=True)
        assert _is_ephemeral_scratch(str(d)) is False


@pytest.fixture()
def redirected_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME for ``ensure_checkpoint`` probes (system git, no bootstrap)."""
    home = tmp_path / "hermes-home"
    home.mkdir()
    (home / "config.yaml").write_text("checkpoints:\n  enabled: true\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    # Use the system git so PM's lazy acquisition does not bootstrap a runtime under HOME.
    monkeypatch.setattr(
        "agent.checkpoints.manager.selected_git_env",
        lambda base=None: dict(base if base is not None else os.environ),
    )
    return home


class TestEnsureCheckpointProbe:
    def test_scratch_dir_is_skipped_and_never_registered(self, redirected_home):
        scratch = redirected_home / "cache" / "scratch"
        scratch.mkdir(parents=True)
        (scratch / "blob.txt").write_text("x\n")
        mgr = CheckpointManager(enabled=True, max_snapshots=5)
        store = _store_path()
        assert store == redirected_home / "checkpoints" / "store"  # redirect is live

        assert mgr.ensure_checkpoint(str(scratch), "auto") is False

        # No registration for the scratch tree — guard stops it at the source.
        assert not _project_meta_path(store, _project_hash(str(scratch))).exists()
        projects = store / "projects"
        assert not projects.exists() or not list(projects.glob("*.json"))

    def test_normal_dir_still_registers(self, redirected_home, tmp_path):
        normal = tmp_path / "normaldir"
        normal.mkdir()
        (normal / "a.py").write_text("x = 1\n")
        mgr = CheckpointManager(enabled=True, max_snapshots=5)

        assert mgr.ensure_checkpoint(str(normal), "auto") is True

        store = _store_path()
        meta = _project_meta_path(store, _project_hash(str(normal)))
        assert meta.exists(), "guard must not over-block a normal directory"

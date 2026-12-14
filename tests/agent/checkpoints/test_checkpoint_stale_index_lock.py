"""Stale index-lock remediation for checkpoint staging (card t_f12cb298).

Root cause (verifier t_8171e006 #4163): a killed or timed-out ``git add``
leaves ``indexes/<hash>.lock`` behind and every later index operation fails
rc=128 — 168 consecutive silent drops (Dec 12-13 2026). The fix: clear stale
locks behind a holder-alive check, bounded retry for genuine contention, and a
durable failure signal so a drop is never silent again.

Holder checks shell out to lsof/fuser, which the test-suite live-system guard
(legitimately) refuses to spawn; the holder answer is therefore simulated per
test, and ``_lock_holder_alive``'s tool-rc mapping is covered against fake
tools below.
"""

import json
import subprocess
from pathlib import Path

import pytest

from agent.checkpoints import manager as m
from agent.checkpoints.manager import (
    CheckpointManager,
    _clear_stale_index_lock,
    _index_lock_path,
    _index_path,
    _lock_holder_alive,
    _looks_like_lock_failure,
    _project_hash,
    _record_checkpoint_failure,
    _run_git,
    _stage_with_lock_retry,
    _store_path,
)

# Git's real stale-lock message quotes the lock path; for the per-project
# checkpoint index that is indexes/<hash>.lock, NOT .git/index.lock.
_LOCK_ERR = "fatal: Unable to create '/x/store/indexes/deadbeef.lock': File exists."


def _store_rig(tmp_path):
    """A real bare store + worktree — exactly what _take's staging call sees.

    Drives the staging site directly instead of _take: _init_store's legacy
    migration path trips the suite's real-home I/O guard, and the mechanism
    under test (stale lock → staging) lives one level below it.
    """
    store = tmp_path / "store"
    store.mkdir()
    subprocess.run(
        ["git", "init", "--bare", "-q", str(store)], check=True, capture_output=True
    )
    work = tmp_path / "work"
    work.mkdir()
    (work / "a.txt").write_text("hello\n")
    index_file = _index_path(store, "deadbeef")
    index_file.parent.mkdir(parents=True, exist_ok=True)
    return store, work, index_file


def _stale_lock(tmp_path, name="deadbeef"):
    index_file = _index_path(tmp_path, name)
    index_file.parent.mkdir(parents=True, exist_ok=True)
    lock = _index_lock_path(index_file)
    lock.write_bytes(b"")  # 0-byte stale lock, the exact shape of the Dec-11 remnant
    return index_file, lock


# ── Clause 1: stale lock (no holder) → cleared, staging proceeds, warning logged


def test_clear_stale_lock_no_holder_removed_with_warning(tmp_path, caplog, monkeypatch):
    index_file, lock = _stale_lock(tmp_path)
    monkeypatch.setattr(m, "_lock_holder_alive", lambda p: False)  # nobody holds it
    with caplog.at_level("WARNING"):
        removed = _clear_stale_index_lock(index_file)
    assert removed is True
    assert not lock.exists()
    assert "Removed stale checkpoint index lock" in caplog.text


@pytest.mark.live_system_guard_bypass  # real git against a tmp store; the guard's own manifest read breaks every subprocess test on this host (pre-existing: gitlinks 68 errors, manager 43 failed at base)
def test_retry_proceeds_with_real_git_add_after_stale_lock(
    tmp_path, caplog, monkeypatch
):
    """The Dec-12/13 failure mode end-to-end: a real stale lock makes a real
    ``git add`` fail rc=128; the retry clears it and the add proceeds rc=0."""
    store, work, index_file = _store_rig(tmp_path)
    lock = _index_lock_path(index_file)
    lock.write_bytes(b"")
    monkeypatch.setattr(m, "_lock_holder_alive", lambda p: False)
    monkeypatch.setattr("time.sleep", lambda s: None)
    attempts = []

    def stage():
        ok, _, err = _run_git(["add", "-A"], store, str(work), index_file=index_file)
        attempts.append(err)
        return ok, err

    with caplog.at_level("WARNING"):
        ok, err = _stage_with_lock_retry(stage, index_file)
    assert ok is True, err
    assert len(attempts) == 2
    assert ".lock" in attempts[0]  # first attempt met the real stale lock
    assert not lock.exists()
    assert "Removed stale checkpoint index lock" in caplog.text


@pytest.mark.live_system_guard_bypass  # real git in a sandboxed home; same pre-existing guard breakage as above
def test_take_wiring_live_holder_loud_not_silent(tmp_path, monkeypatch, caplog):
    """_take-level wiring regression test (rework B1): when a lock survives the
    early clear (live holder), the staging site must go through the retry
    wrapper — bounded attempts, error-level log, durable failures.jsonl signal.
    Under the old bare-first-call wiring the single bare call died on the lock
    with the debug swallow: 1 attempt, no signal — this test fails there."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home / ".hermes"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr("time.sleep", lambda s: None)
    work = tmp_path / "project"
    work.mkdir()
    (work / "main.py").write_text("print('hi')\n")
    mgr = CheckpointManager(enabled=True, max_snapshots=50)
    index_file = _index_path(_store_path(), _project_hash(str(work)))
    index_file.parent.mkdir(parents=True, exist_ok=True)
    lock = _index_lock_path(index_file)
    lock.write_bytes(b"")
    monkeypatch.setattr(
        m, "_lock_holder_alive", lambda p: True
    )  # lock survives early clear
    monkeypatch.setattr(
        m, "_unstage_excluded", lambda *a, **kw: True
    )  # isolate the staging site
    calls = []
    real_stage = mgr._stage_with_oversize_preflight

    def counting_stage(*a, **kw):
        calls.append(1)
        return real_stage(*a, **kw)

    monkeypatch.setattr(mgr, "_stage_with_oversize_preflight", counting_stage)
    with caplog.at_level("ERROR"):
        ok = mgr._take(str(work), "live-holder wiring test")
    assert ok is False
    assert len(calls) == 3  # wrapper's bounded attempts; bare-first-call wiring gave 1
    assert "Checkpoint staging failed" in caplog.text
    assert lock.exists()  # holder-alive check refused removal
    rec = json.loads((_store_path() / "failures.jsonl").read_text().strip())
    assert rec["dir_hash"] == _project_hash(str(work))


# ── Clause 2: live-holder lock → never removed; retry, then loud failure + signal


def test_live_holder_lock_not_removed(tmp_path, monkeypatch):
    index_file, lock = _stale_lock(tmp_path)
    monkeypatch.setattr(m, "_lock_holder_alive", lambda p: True)  # a real holder
    assert _clear_stale_index_lock(index_file) is False
    assert lock.exists()


@pytest.mark.live_system_guard_bypass  # real git against a tmp store; same pre-existing guard breakage as above
def test_live_holder_contention_exhausts_then_signals(tmp_path, monkeypatch):
    """A live-holder lock is never removed; bounded retries exhaust, the failure
    is returned, and the durable signal records it — never a silent drop."""
    store, work, index_file = _store_rig(tmp_path)
    lock = _index_lock_path(index_file)
    lock.write_bytes(b"")
    monkeypatch.setattr(m, "_lock_holder_alive", lambda p: True)  # real contention
    monkeypatch.setattr("time.sleep", lambda s: None)
    attempts = []

    def stage():
        ok, _, err = _run_git(["add", "-A"], store, str(work), index_file=index_file)
        attempts.append(1)
        return ok, err

    ok, err = _stage_with_lock_retry(stage, index_file)
    assert ok is False
    assert len(attempts) == 3  # initial + two bounded retries
    assert ".lock" in err
    assert lock.exists()  # holder-alive check refused removal
    _record_checkpoint_failure(store, "deadbeef", str(work), err)
    rec = json.loads((store / "failures.jsonl").read_text().strip())
    assert rec["dir_hash"] == "deadbeef"
    assert rec["workdir"] == str(work)
    assert "deadbeef.lock" in rec["error"]


def test_retry_clears_stale_lock_between_attempts(monkeypatch, tmp_path):
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            return False, _LOCK_ERR
        return True, ""

    monkeypatch.setattr(m, "_lock_holder_alive", lambda p: False)
    monkeypatch.setattr("time.sleep", lambda s: None)
    ok, err = _stage_with_lock_retry(flaky, tmp_path / "indexes" / "deadbeef")
    assert ok is True and err == ""
    assert len(calls) == 3


def test_lock_holder_alive_tool_rc_mapping(monkeypatch):
    """lsof/fuser rc semantics: 0 = holder, 1 = none; no tool = unknown."""

    class _Proc:
        def __init__(self, rc):
            self.returncode = rc

    def fake_run(argv, **kwargs):
        return _Proc(fake_run.rc)

    fake_run.rc = 0
    monkeypatch.setattr(m.shutil, "which", lambda tool: f"/usr/sbin/{tool}")
    monkeypatch.setattr(m.subprocess, "run", fake_run)
    assert _lock_holder_alive(m.Path("/x/indexes/deadbeef.lock")) is True

    fake_run.rc = 1
    assert _lock_holder_alive(m.Path("/x/indexes/deadbeef.lock")) is False

    # A tool error (rc>1) is not an answer; with no tool at all → None (unknown).
    fake_run.rc = 2
    monkeypatch.setattr(m.shutil, "which", lambda tool: None)
    assert _lock_holder_alive(m.Path("/x/indexes/deadbeef.lock")) is None


# ── Clause 3: normal path unchanged; non-lock failures are not retried


def test_happy_path_single_call_no_sleep(monkeypatch, tmp_path):
    calls = []

    def ok_stage():
        calls.append(1)
        return True, ""

    monkeypatch.setattr(
        "time.sleep", lambda s: pytest.fail("must not sleep on happy path")
    )
    ok, err = _stage_with_lock_retry(ok_stage, tmp_path / "indexes" / "deadbeef")
    assert ok is True and err == ""
    assert len(calls) == 1


def test_non_lock_failure_not_retried(monkeypatch, tmp_path):
    calls = []

    def failing():
        calls.append(1)
        return False, "fatal: some other error"

    monkeypatch.setattr(
        "time.sleep", lambda s: pytest.fail("must not sleep on non-lock failure")
    )
    ok, _err = _stage_with_lock_retry(failing, tmp_path / "indexes" / "deadbeef")
    assert ok is False
    assert len(calls) == 1


def test_lock_failure_detection():
    # Per-project checkpoint index shape (the Dec-12/13 failure mode).
    assert _looks_like_lock_failure(_LOCK_ERR) is True
    # Shared-index shape and the held-lock hint.
    assert (
        _looks_like_lock_failure(
            "fatal: Unable to create '/x/.git/index.lock': File exists."
        )
        is True
    )
    assert (
        _looks_like_lock_failure(
            "fatal: another git process seems to be running in this repository"
        )
        is True
    )
    assert _looks_like_lock_failure("unrelated error") is False

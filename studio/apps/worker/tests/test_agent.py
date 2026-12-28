from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import pytest
import worker.agent as agent_module
from worker.agent import AgentError, VibeRunner


def assert_not_running(pid_file: Path) -> None:
    pid = int(pid_file.read_text())
    stat = Path(f'/proc/{pid}/stat')
    deadline = time.monotonic() + 2
    while True:
        try:
            contents = stat.read_text()
        except FileNotFoundError:
            return
        # A killed child can remain as a zombie until its parent/init reaps it.
        if contents.split()[2] == 'Z':
            return
        assert time.monotonic() < deadline, contents
        time.sleep(0.01)


def test_run_kills_the_process_group_on_timeout(tmp_path: Path) -> None:
    runner = VibeRunner('not-a-real-key', agent_uid=0)
    with pytest.raises(AgentError, match='timed out'):
        runner._run(
            ['/bin/sh', '-c', 'sleep 30 & echo $! > child.pid; wait'],
            cwd=tmp_path,
            env={'PATH': '/usr/bin:/bin'},
            timeout=0.1,
        )
    assert_not_running(tmp_path / 'child.pid')


def test_run_cleans_up_a_background_child_after_normal_exit(tmp_path: Path) -> None:
    runner = VibeRunner('not-a-real-key', agent_uid=0)
    result = runner._run(
        ['/bin/sh', '-c', 'sleep 30 >/dev/null 2>&1 & echo $! > child.pid; exit 0'],
        cwd=tmp_path,
        env={'PATH': '/usr/bin:/bin'},
        timeout=2,
    )
    assert result.returncode == 0
    assert_not_running(tmp_path / 'child.pid')


def test_run_kills_a_process_that_exceeds_the_live_output_limit(tmp_path: Path) -> None:
    runner = VibeRunner('not-a-real-key', agent_uid=0, max_output_bytes=1024)
    with pytest.raises(AgentError, match='output limit exceeded'):
        runner._run(
            [
                sys.executable,
                '-c',
                'import os\n'
                'open("child.pid", "w").write(str(os.getpid()))\n'
                'while True:\n'
                '    os.write(1, b"x" * 65536)\n',
            ],
            cwd=tmp_path,
            env={'PATH': '/usr/bin:/bin'},
            timeout=5,
        )
    assert_not_running(tmp_path / 'child.pid')


def test_uid_disk_accounting_and_cleanup_cover_files_outside_the_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(agent_module, '_UID_DATA_ROOTS', (tmp_path,))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    preserved = workspace / 'keep.txt'
    preserved.write_text('keep')
    outside = tmp_path / 'outside.txt'
    outside.write_text('outside')
    runner = VibeRunner('not-a-real-key', agent_uid=0, max_workspace_bytes=1)
    uid = os.geteuid()

    assert runner._uid_bytes(uid) > 0
    with tempfile.TemporaryFile() as output:
        assert (
            runner._limit_error(output, output, uid) == 'Sandbox workspace disk limit exceeded'
        )
    runner._clean_uid_files(uid, preserve_root=workspace)
    assert preserved.read_text() == 'keep'
    assert not outside.exists()


def test_per_process_memory_limits_cannot_exceed_the_aggregate_cap() -> None:
    with pytest.raises(ValueError, match='aggregate memory cap'):
        VibeRunner(
            'not-a-real-key',
            max_memory_bytes=2,
            max_processes=2,
            max_aggregate_memory_bytes=3,
        )


@pytest.mark.skipif(os.geteuid() != 0, reason='requires root-owned UID lock files')
def test_single_tenant_acknowledgement_and_quarantine_are_enforced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('VIBE_HOST_COORDINATOR_DIR', raising=False)
    monkeypatch.delenv('VIBE_SINGLE_TENANT_UID_RANGE', raising=False)
    runner = VibeRunner(
        'not-a-real-key',
        agent_uid_min=20000,
        agent_uid_max=20000,
    )
    with pytest.raises(AgentError, match='dedicated single-tenant host'):
        with runner._sandbox_uid():
            pass

    monkeypatch.setenv('VIBE_SINGLE_TENANT_UID_RANGE', '20000-20000')
    with pytest.raises(AgentError, match='VIBE_HOST_COORDINATOR_DIR'):
        with runner._sandbox_uid():
            pass
    monkeypatch.setenv('VIBE_HOST_COORDINATOR_DIR', str(tmp_path / 'coordinator'))
    with runner._sandbox_uid() as uid:
        assert uid == 20000
    runner._quarantine_uid(20000)
    with pytest.raises(AgentError, match='No sandbox UIDs'):
        with runner._sandbox_uid():
            pass


def test_uid_isolation_fails_closed_for_a_non_root_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, 'geteuid', lambda: 1000)
    runner = VibeRunner('not-a-real-key', agent_uid=1002)
    with pytest.raises(AgentError, match='requires a root parent'):
        runner._run(
            ['/usr/bin/id'],
            cwd=tmp_path,
            env={'PATH': '/usr/bin:/bin'},
            timeout=1,
            uid=1002,
        )

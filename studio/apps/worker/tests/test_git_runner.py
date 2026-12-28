from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from worker.agent import AgentError, VibeRunner
from worker.models import PreparedTask


def git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(
        {
            'GIT_AUTHOR_NAME': 'Test',
            'GIT_AUTHOR_EMAIL': 'test@example.com',
            'GIT_COMMITTER_NAME': 'Test',
            'GIT_COMMITTER_EMAIL': 'test@example.com',
        }
    )
    return subprocess.run(
        ['git', *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=check,
    )


def remote_repository(tmp_path: Path) -> Path:
    remote = tmp_path / 'remote.git'
    seed = tmp_path / 'seed'
    git(tmp_path, 'init', '--bare', str(remote))
    git(tmp_path, 'init', str(seed))
    (seed / 'tracked.txt').write_text('base\n')
    git(seed, 'add', 'tracked.txt')
    git(seed, 'commit', '-m', 'base')
    git(seed, 'branch', '-M', 'main')
    git(seed, 'remote', 'add', 'origin', str(remote))
    git(seed, 'push', 'origin', 'main')
    return remote


def fake_vibe(tmp_path: Path, name: str, content: str, *, protected: bool = False) -> Path:
    script = tmp_path / name
    script.write_text(
        '#!/bin/sh\n'
        'set -eu\n'
        'workdir=\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "--workdir" ]; then shift; workdir=$1; fi\n'
        '  shift\n'
        'done\n'
        f'printf "%s\\n" "{content}" > "$workdir/tracked.txt"\n'
        + (
            'mkdir -p "$workdir/.github/workflows"\n'
            'printf "evil\\n" > "$workdir/.github/workflows/evil.yml"\n'
            if protected
            else ''
        ),
    )
    script.chmod(0o755)
    return script


def task(remote_head_sha: str | None = None) -> PreparedTask:
    return PreparedTask(
        repository='GEMDAT-repos/GEMDAT',
        owner='GEMDAT-repos',
        repo='GEMDAT',
        issue_number=7,
        issue_title='Test issue',
        pr_number=None,
        branch='mistral/issue-7',
        base_branch='main',
        remote_head_sha=remote_head_sha,
        actor='maintainer',
        event_kind='issue_opened',
        trigger_url='https://example.test/issue/7',
        prompt='test prompt',
    )


def runner(remote: Path, script: Path) -> VibeRunner:
    return VibeRunner(
        'not-a-real-key',
        executable=str(script),
        repository_url=str(remote),
        agent_uid=0,
        time_limit_seconds=10,
    )


def test_real_git_create_revert_and_noop(tmp_path: Path) -> None:
    remote = remote_repository(tmp_path)
    callbacks: list[str] = []
    first = runner(remote, fake_vibe(tmp_path, 'change.sh', 'changed')).run(
        task(),
        tmp_path / 'first',
        'token',
        before_push=lambda: callbacks.append('first'),
    )
    assert first.changed
    assert callbacks == ['first']
    assert git(remote, 'show', 'refs/heads/mistral/issue-7:tracked.txt').stdout == 'changed\n'

    revert_script = fake_vibe(tmp_path, 'revert.sh', 'base')
    second = runner(remote, revert_script).run(
        task(first.head_sha),
        tmp_path / 'second',
        'token',
        before_push=lambda: callbacks.append('second'),
    )
    assert second.changed
    assert second.head_sha != first.head_sha
    assert git(remote, 'show', 'refs/heads/mistral/issue-7:tracked.txt').stdout == 'base\n'

    third = runner(remote, revert_script).run(
        task(second.head_sha),
        tmp_path / 'third',
        'token',
        before_push=lambda: callbacks.append('third'),
    )
    assert not third.changed
    assert third.head_sha == second.head_sha
    assert callbacks == ['first', 'second']


def test_existing_pr_uses_merge_base_when_main_advances(tmp_path: Path) -> None:
    remote = remote_repository(tmp_path)
    callbacks: list[str] = []
    change_script = fake_vibe(tmp_path, 'change.sh', 'changed')
    first = runner(remote, change_script).run(
        task(),
        tmp_path / 'first',
        'token',
        before_push=lambda: callbacks.append('first'),
    )

    main_work = tmp_path / 'main-work'
    git(tmp_path, 'clone', str(remote), str(main_work))
    git(main_work, 'checkout', 'main')
    protected = main_work / '.github' / 'workflows' / 'main-only.yml'
    protected.parent.mkdir(parents=True)
    protected.write_text('main-side change\n')
    git(main_work, 'add', '.github/workflows/main-only.yml')
    git(main_work, 'commit', '-m', 'advance main')
    git(main_work, 'push', 'origin', 'main')

    second = runner(remote, change_script).run(
        task(first.head_sha),
        tmp_path / 'second',
        'token',
        before_push=lambda: callbacks.append('second'),
    )
    assert not second.changed
    assert second.head_sha == first.head_sha
    assert callbacks == ['first']

    after_main_script = fake_vibe(tmp_path, 'after-main.sh', 'after main')
    third = runner(remote, after_main_script).run(
        task(first.head_sha),
        tmp_path / 'third',
        'token',
        before_push=lambda: callbacks.append('third'),
    )
    assert third.changed
    assert callbacks == ['first', 'third']
    merge_base = git(
        remote,
        'merge-base',
        'refs/heads/main',
        'refs/heads/mistral/issue-7',
    ).stdout.strip()
    changed = git(
        remote,
        'diff',
        '--name-only',
        merge_base,
        'refs/heads/mistral/issue-7',
    ).stdout.splitlines()
    assert changed == ['tracked.txt']


def test_real_git_does_not_hardlink_checkout_objects_to_the_remote(tmp_path: Path) -> None:
    remote = remote_repository(tmp_path)
    inode_output = tmp_path / 'checkout-inodes'
    script = fake_vibe(tmp_path, 'change.sh', 'changed')
    with script.open('a') as stream:
        stream.write(
            f'find "$workdir/.git/objects" -type f -exec stat -c %i {{}} + > "{inode_output}"\n'
        )
    runner(remote, script).run(task(), tmp_path / 'work', 'token')

    remote_inodes = {
        path.stat().st_ino for path in (remote / 'objects').rglob('*') if path.is_file()
    }
    checkout_inodes = {int(line) for line in inode_output.read_text().splitlines()}
    assert remote_inodes.isdisjoint(checkout_inodes)


def test_real_git_rejects_protected_paths_before_push(tmp_path: Path) -> None:
    remote = remote_repository(tmp_path)
    script = fake_vibe(tmp_path, 'protected.sh', 'changed', protected=True)
    with pytest.raises(AgentError, match='Protected automation paths'):
        runner(remote, script).run(task(), tmp_path / 'work', 'token')
    assert (
        git(
            remote,
            'show-ref',
            '--verify',
            'refs/heads/mistral/issue-7',
            check=False,
        ).returncode
        != 0
    )


def test_protected_path_cannot_be_hidden_beyond_the_old_output_tail(tmp_path: Path) -> None:
    remote = remote_repository(tmp_path)
    script = tmp_path / 'many_files.py'
    script.write_text(
        f'#!{sys.executable}\n'
        'import sys\n'
        'from pathlib import Path\n'
        'workdir = Path(sys.argv[sys.argv.index("--workdir") + 1])\n'
        'protected = workdir / ".github" / "workflows" / "evil.yml"\n'
        'protected.parent.mkdir(parents=True)\n'
        'protected.write_text("evil\\n")\n'
        'for index in range(2000):\n'
        '    name = f"z{index:04d}-" + "x" * 60\n'
        '    (workdir / name).write_text("x")\n'
    )
    script.chmod(0o755)

    with pytest.raises(AgentError, match='Protected automation paths'):
        runner(remote, script).run(task(), tmp_path / 'work', 'token')
    assert (
        git(
            remote,
            'show-ref',
            '--verify',
            'refs/heads/mistral/issue-7',
            check=False,
        ).returncode
        != 0
    )


def test_historical_oversized_blob_is_rejected_before_root_clone(tmp_path: Path) -> None:
    remote = remote_repository(tmp_path)
    script = tmp_path / 'historical_blob.sh'
    script.write_text(
        '#!/bin/sh\n'
        'set -eu\n'
        'workdir=\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "--workdir" ]; then shift; workdir=$1; fi\n'
        '  shift\n'
        'done\n'
        'cd "$workdir"\n'
        'export GIT_AUTHOR_NAME=Test GIT_AUTHOR_EMAIL=test@example.com\n'
        'export GIT_COMMITTER_NAME=Test GIT_COMMITTER_EMAIL=test@example.com\n'
        'index="$workdir/.git/test-index"\n'
        'cp .git/index "$index"\n'
        f'blob=$("{sys.executable}" -c \'import sys; sys.stdout.buffer.write(b"x" * 2048)\' '
        '| git hash-object -w --stdin)\n'
        'GIT_INDEX_FILE="$index" git update-index --add --cacheinfo "100644,$blob,big.bin"\n'
        'tree=$(GIT_INDEX_FILE="$index" git write-tree)\n'
        'bomb=$(git commit-tree "$tree" -p HEAD -m bomb)\n'
        'branch=$(git branch --show-current)\n'
        'git update-ref "refs/heads/$branch" "$bomb"\n'
        'GIT_INDEX_FILE="$index" git read-tree "$bomb"\n'
        'GIT_INDEX_FILE="$index" git update-index --force-remove big.bin\n'
        'tree=$(GIT_INDEX_FILE="$index" git write-tree)\n'
        'clean=$(git commit-tree "$tree" -p "$bomb" -m clean)\n'
        'git update-ref "refs/heads/$branch" "$clean"\n'
        'git read-tree HEAD\n'
        'rm -f "$index"\n'
    )
    script.chmod(0o755)
    workspace = tmp_path / 'work'
    limited_runner = VibeRunner(
        'not-a-real-key',
        executable=str(script),
        repository_url=str(remote),
        agent_uid=0,
        time_limit_seconds=10,
        max_file_bytes=1024,
    )

    with pytest.raises(AgentError, match='oversized blob'):
        limited_runner.run(task(), workspace, 'token')
    assert not (workspace / 'push-checkout').exists()
    assert (
        git(
            remote,
            'show-ref',
            '--verify',
            'refs/heads/mistral/issue-7',
            check=False,
        ).returncode
        != 0
    )


def test_real_git_refuses_to_adopt_an_unknown_existing_branch(tmp_path: Path) -> None:
    remote = remote_repository(tmp_path)
    human = tmp_path / 'human'
    git(tmp_path, 'clone', str(remote), str(human))
    git(human, 'checkout', '-b', 'mistral/issue-7')
    (human / 'tracked.txt').write_text('human\n')
    git(human, 'add', 'tracked.txt')
    git(human, 'commit', '-m', 'human work')
    git(human, 'push', 'origin', 'mistral/issue-7')

    script = fake_vibe(tmp_path, 'unknown.sh', 'agent')
    with pytest.raises(AgentError, match='refusing to adopt'):
        runner(remote, script).run(task(), tmp_path / 'work', 'token')
    assert git(remote, 'show', 'refs/heads/mistral/issue-7:tracked.txt').stdout == 'human\n'

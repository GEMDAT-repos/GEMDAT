from __future__ import annotations

import fcntl
import os
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Mapping, NoReturn

from worker.events import protected_paths
from worker.models import PreparedTask

_OUTPUT_LIMIT = 64 * 1024
_DEFAULT_MAX_OUTPUT_BYTES = 8 * 1024**2
_DEFAULT_MAX_WORKSPACE_BYTES = 256 * 1024**2
_DEFAULT_MAX_FILE_BYTES = 64 * 1024**2
_DEFAULT_MAX_MEMORY_BYTES = 128 * 1024**2
_DEFAULT_MAX_AGGREGATE_MEMORY_BYTES = 1024**3
_DEFAULT_MAX_PROCESSES = 8
_RUN_DISK_SLOTS = 1
_POLL_INTERVAL_SECONDS = 0.05
_UID_DATA_ROOTS = (Path('/tmp'), Path('/var/tmp'), Path('/dev/shm'))
_EMERGENCY_STOP_FILE = 'EMERGENCY_STOP'


class AgentError(RuntimeError):
    """A safe-to-report coding runner failure."""


@dataclass(frozen=True)
class AgentOutcome:
    changed: bool
    head_sha: str


class VibeRunner:
    """Run Vibe in a disposable clone; the parent alone performs the push."""

    def __init__(
        self,
        api_key: str,
        *,
        executable: str | None = None,
        repository_url: str | None = None,
        agent_uid: int | None = None,
        agent_uid_min: int | None = None,
        agent_uid_max: int | None = None,
        max_turns: int = 40,
        time_limit_seconds: int = 5400,
        max_price: float = 25,
        max_output_bytes: int = _DEFAULT_MAX_OUTPUT_BYTES,
        max_workspace_bytes: int = _DEFAULT_MAX_WORKSPACE_BYTES,
        max_file_bytes: int = _DEFAULT_MAX_FILE_BYTES,
        max_memory_bytes: int = _DEFAULT_MAX_MEMORY_BYTES,
        max_aggregate_memory_bytes: int = _DEFAULT_MAX_AGGREGATE_MEMORY_BYTES,
        max_processes: int = _DEFAULT_MAX_PROCESSES,
    ) -> None:
        self.api_key = api_key
        self.executable = executable or os.environ.get('VIBE_EXECUTABLE', 'vibe')
        self.repository_url = repository_url
        self.agent_uid = agent_uid
        configured_min = (
            agent_uid_min if agent_uid_min is not None else os.environ.get('VIBE_AGENT_UID_MIN')
        )
        configured_max = (
            agent_uid_max
            if agent_uid_max is not None
            else os.environ.get('VIBE_AGENT_UID_MAX', '60000')
        )
        self.agent_uid_min = int(configured_min) if configured_min else None
        self.agent_uid_max = int(configured_max)
        if self.agent_uid_min is not None and not (
            1000 <= self.agent_uid_min <= self.agent_uid_max <= 2**31 - 2
        ):
            raise ValueError('The sandbox UID range must be between 1000 and 2**31 - 2')
        if (
            self.agent_uid is not None
            and self.agent_uid != 0
            and not 1000 <= self.agent_uid <= 2**31 - 2
        ):
            raise ValueError('The fixed sandbox UID must be between 1000 and 2**31 - 2')
        if (
            min(
                max_output_bytes,
                max_workspace_bytes,
                max_file_bytes,
                max_memory_bytes,
                max_aggregate_memory_bytes,
            )
            <= 0
            or max_processes <= 0
        ):
            raise ValueError('Sandbox byte and process limits must be positive')
        if max_memory_bytes * max_processes > max_aggregate_memory_bytes:
            raise ValueError('Per-process memory limits exceed the aggregate memory cap')
        self.max_turns = max_turns
        self.time_limit_seconds = time_limit_seconds
        self.max_price = max_price
        self.max_output_bytes = max_output_bytes
        self.max_workspace_bytes = max_workspace_bytes
        self.max_file_bytes = max_file_bytes
        self.max_memory_bytes = max_memory_bytes
        self.max_aggregate_memory_bytes = max_aggregate_memory_bytes
        self.max_processes = max_processes

    @staticmethod
    def _redact(value: str, secrets: tuple[str, ...]) -> str:
        for secret in secrets:
            if secret:
                value = value.replace(secret, '<redacted>')
        return value[-4000:]

    @staticmethod
    def _read_tail(stream: BinaryIO) -> str:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, size - _OUTPUT_LIMIT))
        return stream.read().decode(errors='replace')

    @staticmethod
    def _read_full(stream: BinaryIO, limit: int) -> str:
        size = stream.seek(0, os.SEEK_END)
        if size > limit:
            raise AgentError('Command output exceeded the safe reading limit')
        stream.seek(0)
        return stream.read().decode(errors='replace')

    def _uid_bytes(self, uid: int) -> int:
        """Count disk blocks owned by this run, including writes outside its workspace."""

        total = 0
        for root in _UID_DATA_ROOTS:
            for directory, directories, files in os.walk(
                root,
                followlinks=False,
                onerror=self._walk_error,
            ):
                for name in [*directories, *files]:
                    try:
                        metadata = (Path(directory) / name).lstat()
                    except FileNotFoundError:
                        continue
                    except OSError as error:
                        self._fail_closed(f'Sandbox disk accounting failed: {error}')
                    if metadata.st_uid == uid:
                        total += metadata.st_blocks * 512
        return total

    def _clean_uid_files(self, uid: int, preserve_root: Path | None) -> None:
        failures = 0
        for root in _UID_DATA_ROOTS:
            for directory, directories, files in os.walk(
                root,
                topdown=False,
                followlinks=False,
                onerror=self._walk_error,
            ):
                for name in [*directories, *files]:
                    path = Path(directory) / name
                    try:
                        metadata = path.lstat()
                    except FileNotFoundError:
                        continue
                    except OSError as error:
                        self._fail_closed(f'Sandbox artifact inspection failed: {error}')
                    if metadata.st_uid != uid:
                        continue
                    if preserve_root is not None:
                        try:
                            path.relative_to(preserve_root)
                            continue
                        except ValueError:
                            pass
                    try:
                        if stat.S_ISDIR(metadata.st_mode):
                            path.rmdir()
                        else:
                            path.unlink()
                    except FileNotFoundError:
                        pass
                    except OSError:
                        failures += 1
        if failures:
            self._fail_closed(f'Could not clean {failures} sandbox file artifacts')

    def _limit_error(
        self,
        stdout: BinaryIO,
        stderr: BinaryIO,
        monitor_uid: int | None,
    ) -> str | None:
        output_bytes = os.fstat(stdout.fileno()).st_size + os.fstat(stderr.fileno()).st_size
        if output_bytes > self.max_output_bytes:
            return 'Sandbox output limit exceeded'
        if monitor_uid is not None:
            if output_bytes + self._uid_bytes(monitor_uid) > self.max_workspace_bytes:
                return 'Sandbox workspace disk limit exceeded'
            if len(self._uid_processes(monitor_uid)) > self.max_processes:
                return 'Sandbox process limit exceeded'
            if self._uid_memory_bytes(monitor_uid) > self.max_aggregate_memory_bytes:
                return 'Sandbox memory limit exceeded'
        return None

    @staticmethod
    def _kill_process_group(process: subprocess.Popen[bytes]) -> None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def _proc_entries(self) -> list[Path]:
        try:
            return list(Path('/proc').iterdir())
        except OSError as error:
            self._fail_closed(f'Process directory inspection failed: {error}')

    def _proc_status(self, entry: Path) -> list[str] | None:
        try:
            return (entry / 'status').read_text(encoding='utf-8').splitlines()
        except FileNotFoundError:
            return None
        except OSError as error:
            self._fail_closed(f'Process status inspection failed: {error}')

    def _uid_processes(self, uid: int, *, include_zombies: bool = False) -> list[int]:
        processes: list[int] = []
        for entry in self._proc_entries():
            if not entry.name.isdigit():
                continue
            lines = self._proc_status(entry)
            if lines is None:
                continue
            state = next(
                (line.split()[1] for line in lines if line.startswith('State:')),
                '',
            )
            uid_line = next((line for line in lines if line.startswith('Uid:')), '')
            uids = uid_line.split()[1:]
            if (include_zombies or state != 'Z') and str(uid) in uids:
                processes.append(int(entry.name))
        return processes

    def _uid_memory_bytes(self, uid: int) -> int:
        total = 0
        for entry in self._proc_entries():
            if not entry.name.isdigit():
                continue
            lines = self._proc_status(entry)
            if lines is None:
                continue
            uid_line = next((line for line in lines if line.startswith('Uid:')), '')
            if str(uid) not in uid_line.split()[1:]:
                continue
            rss_line = next((line for line in lines if line.startswith('VmRSS:')), '')
            if rss_line:
                total += int(rss_line.split()[1]) * 1024
        return total

    @staticmethod
    def _coordinator_root() -> Path:
        configured = os.environ.get('VIBE_HOST_COORDINATOR_DIR')
        if not configured or not Path(configured).is_absolute():
            raise AgentError(
                'Set VIBE_HOST_COORDINATOR_DIR to an absolute root-owned directory '
                'shared through the host filesystem'
            )
        return Path(configured)

    def _fail_closed(self, reason: str) -> NoReturn:
        """Stop this container and prevent other replicas from allocating new runs."""

        try:
            root = self._coordinator_root()
            fd = os.open(
                root / _EMERGENCY_STOP_FILE,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
            )
            try:
                os.write(fd, reason.encode(errors='replace')[:500])
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            # Exiting still lets the container runtime kill every remaining process.
            pass
        os._exit(1)

    def _raise_if_emergency_stop(self) -> None:
        if not os.environ.get('VIBE_HOST_COORDINATOR_DIR'):
            return
        try:
            root = self._coordinator_root()
            root.lstat()
        except OSError as error:
            self._fail_closed(f'Coordinator check failed: {error}')
        try:
            (root / _EMERGENCY_STOP_FILE).lstat()
        except FileNotFoundError:
            return
        except OSError as error:
            self._fail_closed(f'Emergency-stop check failed: {error}')
        self._fail_closed('Shared emergency stop is active')

    def _walk_error(self, error: OSError) -> NoReturn:
        self._fail_closed(f'Sandbox artifact walk failed: {error}')

    def _remove_tree(self, path: Path) -> None:
        try:
            shutil.rmtree(path)
        except FileNotFoundError:
            pass
        except OSError as error:
            self._fail_closed(f'Could not remove sandbox directory {path}: {error}')

    def _remove_file(self, path: Path) -> None:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as error:
            self._fail_closed(f'Could not remove sandbox file {path}: {error}')

    @staticmethod
    def _quarantine_uid(uid: int) -> None:
        path = VibeRunner._coordinator_root() / f'quarantine-{uid}'
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        except FileExistsError:
            return
        except OSError as error:
            raise AgentError(f'Could not quarantine sandbox UID {uid}') from error
        else:
            os.close(fd)

    def _kill_uid_processes(self, uid: int) -> None:
        """Kill and reap every process in a per-run UID, or quarantine that UID."""

        deadline = time.monotonic() + 5
        while True:
            processes = self._uid_processes(uid, include_zombies=True)
            if not processes:
                return
            for pid in processes:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if time.monotonic() >= deadline:
                try:
                    self._quarantine_uid(uid)
                except (AgentError, OSError):
                    pass
                self._fail_closed(f'Could not clean up sandbox UID {uid}')
            time.sleep(0.05)

    def _cleanup_process(self, process: subprocess.Popen[bytes], uid: int | None) -> None:
        self._kill_process_group(process)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            process.wait(timeout=5)
        if uid is not None:
            self._kill_uid_processes(uid)

    def _run(
        self,
        command: list[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        timeout: float,
        secrets: tuple[str, ...] = (),
        check: bool = True,
        uid: int | None = None,
        monitor_uid: int | None = None,
        full_output: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        if uid is not None:
            if os.geteuid() != 0:
                raise AgentError('Sandbox UID isolation requires a root parent')
            command = [
                'prlimit',
                f'--as={self.max_memory_bytes}:{self.max_memory_bytes}',
                f'--nproc={self.max_processes}:{self.max_processes}',
                f'--fsize={self.max_file_bytes}:{self.max_file_bytes}',
                '--',
                'setpriv',
                f'--reuid={uid}',
                f'--regid={uid}',
                '--clear-groups',
                '--no-new-privs',
                '--inh-caps=-all',
                '--ambient-caps=-all',
                '--bounding-set=-all',
                *command,
            ]
        self._raise_if_emergency_stop()
        # Files, unlike pipes, cannot keep wait()/communicate() blocked by a daemon.
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            try:
                process = subprocess.Popen(
                    command,
                    cwd=cwd,
                    env=dict(env),
                    stdin=subprocess.DEVNULL,
                    stdout=stdout,
                    stderr=stderr,
                    start_new_session=True,
                )
            except OSError as error:
                raise AgentError(f'Could not start {command[0]}: {error}') from error
            try:
                deadline = time.monotonic() + timeout
                while True:
                    self._raise_if_emergency_stop()
                    returncode = process.poll()
                    limit_error = self._limit_error(stdout, stderr, monitor_uid)
                    if limit_error is not None:
                        raise AgentError(limit_error)
                    if returncode is not None:
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise AgentError(f'Command timed out: {command[0]}')
                    time.sleep(min(_POLL_INTERVAL_SECONDS, remaining))
            except BaseException:
                self._cleanup_process(process, uid)
                raise
            self._cleanup_process(process, uid)
            assert returncode is not None
            if full_output:
                stdout_text = self._read_full(stdout, self.max_output_bytes)
                stderr_text = self._read_full(stderr, self.max_output_bytes)
            else:
                stdout_text = self._read_tail(stdout)
                stderr_text = self._read_tail(stderr)
            result = subprocess.CompletedProcess(
                command,
                returncode,
                stdout_text,
                stderr_text,
            )
        if check and result.returncode != 0:
            detail = self._redact(result.stderr or result.stdout, secrets)
            raise AgentError(f'Command failed ({result.returncode}): {command[0]}: {detail}')
        return result

    @staticmethod
    def _open_lock(path: Path) -> int:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            lock_stat = os.fstat(fd)
            if not stat.S_ISREG(lock_stat.st_mode) or lock_stat.st_uid != 0:
                raise AgentError('A sandbox lock file has unsafe ownership')
            return fd
        except BaseException:
            os.close(fd)
            raise

    @contextmanager
    def _run_disk_slot(self, lock_root: Path) -> Iterator[None]:
        """Serialize runs so the per-run resource cap is also the worker-wide cap."""

        for slot in range(_RUN_DISK_SLOTS):
            fd = self._open_lock(lock_root / f'run-slot-{slot}')
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                try:
                    yield
                finally:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                return
            finally:
                os.close(fd)
        raise AgentError('No run disk slots are available; retry after another run finishes')

    @contextmanager
    def _sandbox_uid(self) -> Iterator[int | None]:
        if self.agent_uid == 0 or (self.agent_uid is None and self.agent_uid_min is None):
            yield None
            return
        if os.geteuid() != 0:
            raise AgentError('Sandbox UID isolation requires a root parent')
        expected_range = (
            str(self.agent_uid)
            if self.agent_uid is not None
            else f'{self.agent_uid_min}-{self.agent_uid_max}'
        )
        if os.environ.get('VIBE_SINGLE_TENANT_UID_RANGE') != expected_range:
            raise AgentError(
                f'Set VIBE_SINGLE_TENANT_UID_RANGE={expected_range} only after reserving '
                'this entire UID range on a dedicated single-tenant host'
            )
        candidates = (
            [self.agent_uid]
            if self.agent_uid is not None
            else range(self.agent_uid_min or 0, self.agent_uid_max + 1)
        )
        lock_root = self._coordinator_root()
        lock_root.mkdir(mode=0o700, exist_ok=True)
        root_stat = lock_root.lstat()
        if (
            not stat.S_ISDIR(root_stat.st_mode)
            or root_stat.st_uid != 0
            or stat.S_IMODE(root_stat.st_mode) != 0o700
        ):
            raise AgentError('The sandbox UID lock directory has unsafe ownership or mode')
        self._raise_if_emergency_stop()
        with self._run_disk_slot(lock_root):
            for uid in candidates:
                if uid is None:
                    continue
                if os.path.lexists(lock_root / f'quarantine-{uid}'):
                    continue
                fd = self._open_lock(lock_root / str(uid))
                try:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    try:
                        yield uid
                    finally:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    return
                finally:
                    os.close(fd)
            raise AgentError('No sandbox UIDs are available')

    @staticmethod
    def _chown_tree(path: Path, uid: int) -> None:
        for root, directories, files in os.walk(path, followlinks=False):
            for name in [*directories, *files]:
                os.chown(Path(root) / name, uid, uid, follow_symlinks=False)
        os.chown(path, uid, uid, follow_symlinks=False)

    @staticmethod
    def _restrict_tree(path: Path) -> None:
        for root, directories, files in os.walk(path, followlinks=False):
            for name in [*directories, *files]:
                item = Path(root) / name
                if not item.is_symlink():
                    item.chmod(stat.S_IMODE(item.stat().st_mode) & ~0o077)
        if not path.is_symlink():
            path.chmod(stat.S_IMODE(path.stat().st_mode) & ~0o077)

    def _prepare_agent_permissions(
        self,
        workspace: Path,
        checkout: Path,
        audit_dir: Path,
        uid: int | None,
    ) -> None:
        if uid is None:
            return
        if os.geteuid() != 0:
            raise AgentError('Sandbox UID isolation requires a root parent')
        # Traverse-only workspace plus per-run ownership prevents cross-run access.
        workspace.chmod(0o711)
        (workspace / 'parent-home').chmod(0o700)
        (workspace / 'empty-hooks').chmod(0o700)
        prompt = workspace / 'prompt.md'
        os.chown(prompt, uid, uid)
        prompt.chmod(0o600)
        audit_dir.mkdir(parents=True, exist_ok=True)
        for path in (checkout, workspace / 'vibe-home', audit_dir):
            self._chown_tree(path, uid)
            self._restrict_tree(path)

    def _environment(self, workspace: Path, uid: int | None = None) -> dict[str, str]:
        gitconfig = workspace / 'parent-gitconfig'
        if not gitconfig.exists():
            gitconfig.write_text('[safe]\n\tdirectory = *\n', encoding='utf-8')
            gitconfig.chmod(0o600)
        env = {
            'PATH': os.environ.get('PATH', '/usr/local/bin:/usr/bin:/bin'),
            'HOME': str(workspace / 'parent-home'),
            'LANG': 'C.UTF-8',
            'GIT_CONFIG_NOSYSTEM': '1',
            'GIT_CONFIG_GLOBAL': str(gitconfig),
            'GIT_CONFIG_SYSTEM': '/dev/null',
            'GIT_TERMINAL_PROMPT': '0',
        }
        if uid is not None:
            env['HOME'] = str(workspace / 'vibe-home')
            env['GIT_CONFIG_GLOBAL'] = '/dev/null'
        for name in ('SSL_CERT_FILE', 'SSL_CERT_DIR', 'REQUESTS_CA_BUNDLE'):
            if name in os.environ:
                env[name] = os.environ[name]
        (workspace / 'parent-home').mkdir(parents=True, exist_ok=True)
        return env

    def _git(
        self,
        cwd: Path,
        args: list[str],
        *,
        workspace: Path,
        token: str | None = None,
        check: bool = True,
        isolate: bool = False,
        uid: int | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = self._environment(workspace, uid)
        if token is not None:
            # Use the environment rather than command-line arguments for the credential.
            env.update(
                {
                    'GIT_CONFIG_COUNT': '1',
                    'GIT_CONFIG_KEY_0': 'http.extraHeader',
                    'GIT_CONFIG_VALUE_0': f'Authorization: Bearer {token}',
                }
            )
        hooks = workspace / 'empty-hooks'
        if uid is None:
            hooks.mkdir(exist_ok=True)
        else:
            hooks = Path('/dev/null')
        command = ['git', '-c', f'core.hooksPath={hooks}', '-c', 'safe.directory=*']
        if isolate:
            # Override agent-writable local config before inspecting or committing its tree.
            command.extend(
                [
                    '-c',
                    f'core.worktree={cwd}',
                    '-c',
                    'core.bare=false',
                    '-c',
                    'core.fsmonitor=false',
                    '-c',
                    'core.untrackedCache=false',
                ]
            )
        result = self._run(
            [*command, *args],
            cwd=cwd,
            env=env,
            timeout=180,
            secrets=(token or '',),
            check=check,
            uid=uid,
            monitor_uid=uid,
            full_output=True,
        )
        if uid is not None:
            self._clean_uid_files(uid, preserve_root=workspace)
        return result

    def _vibe_environment(self, workspace: Path, checkout: Path) -> dict[str, str]:
        # In particular, do not inherit GITHUB_TOKEN, GH_TOKEN, or git credential helpers.
        home = workspace / 'vibe-home'
        home.mkdir(parents=True, exist_ok=True)
        return {
            'PATH': os.environ.get('PATH', '/usr/local/bin:/usr/bin:/bin'),
            'HOME': str(home),
            'LANG': 'C.UTF-8',
            'MISTRAL_API_KEY': self.api_key,
            'VIBE_AUTH_MECHANISM': 'api_key',
            'VIBE_CWD': str(checkout),
            'GIT_CONFIG_NOSYSTEM': '1',
            'GIT_CONFIG_GLOBAL': '/dev/null',
            'GIT_CONFIG_SYSTEM': '/dev/null',
            'GIT_TERMINAL_PROMPT': '0',
            'NO_COLOR': '1',
        }

    @staticmethod
    def _remote_sha(output: str) -> str | None:
        return output.split()[0] if output.strip() else None

    @staticmethod
    def _check_branch(checkout: Path, task: PreparedTask) -> None:
        head = (checkout / '.git' / 'HEAD').read_text(encoding='utf-8').strip()
        if head != f'ref: refs/heads/{task.branch}':
            raise AgentError('Vibe changed or detached the managed branch')

    def _copy_bundle(self, source: Path, destination: Path, uid: int | None) -> None:
        """Copy a data-only handoff without following an agent-created symlink."""

        source_fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            source_stat = os.fstat(source_fd)
            expected_uid = uid if uid is not None else os.geteuid()
            if (
                not stat.S_ISREG(source_stat.st_mode)
                or source_stat.st_uid != expected_uid
                or source_stat.st_nlink != 1
                or source_stat.st_size > self.max_workspace_bytes
            ):
                raise AgentError('The agent bundle has unsafe file metadata')
            destination_fd = os.open(
                destination,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
            )
            try:
                with os.fdopen(source_fd, 'rb', closefd=False) as reader:
                    with os.fdopen(destination_fd, 'wb', closefd=False) as writer:
                        remaining = source_stat.st_size
                        while remaining:
                            chunk = reader.read(min(1024 * 1024, remaining))
                            if not chunk:
                                raise AgentError('The agent bundle changed during handoff')
                            writer.write(chunk)
                            remaining -= len(chunk)
                        if reader.read(1):
                            raise AgentError('The agent bundle grew during handoff')
            finally:
                os.close(destination_fd)
        finally:
            os.close(source_fd)

    def _check_all_objects(
        self,
        checkout: Path,
        workspace: Path,
        uid: int | None,
    ) -> None:
        """Enumerate and size every untrusted object before root unpacks the bundle."""

        result = self._git(
            checkout,
            [
                'cat-file',
                '--batch-all-objects',
                '--batch-check=%(objectname) %(objecttype) %(objectsize)',
            ],
            workspace=workspace,
            isolate=True,
            uid=uid,
        )
        total = 0
        count = 0
        for line in result.stdout.splitlines():
            metadata = line.split()
            if len(metadata) != 3:
                raise AgentError('Could not parse the complete bundle object inventory')
            _, kind, size_text = metadata
            try:
                size = int(size_text)
            except ValueError as error:
                raise AgentError('Invalid object size in the bundle inventory') from error
            if size < 0:
                raise AgentError('Invalid negative object size in the bundle inventory')
            if size > self.max_file_bytes:
                raise AgentError(f'The agent bundle contains an oversized {kind} object')
            total += size
            if total > self.max_workspace_bytes:
                raise AgentError('The agent bundle object store exceeds the byte limit')
            count += 1
        if count == 0:
            raise AgentError('The agent bundle object inventory is empty')

    def _run_checkout(
        self,
        task: PreparedTask,
        workspace: Path,
        github_token: str,
        before_push: Callable[[], None] | None,
        uid: int | None,
    ) -> AgentOutcome:
        checkout = workspace / 'checkout'
        url = self.repository_url or f'https://github.com/{task.repository}.git'
        self._git(
            workspace,
            ['clone', '--quiet', '--no-hardlinks', url, str(checkout)],
            workspace=workspace,
            token=github_token,
        )
        self._git(checkout, ['remote', 'set-url', 'origin', url], workspace=workspace)
        self._git(
            checkout,
            ['fetch', '--quiet', 'origin', task.base_branch],
            workspace=workspace,
            token=github_token,
        )
        branch_base_sha = self._git(
            checkout,
            ['rev-parse', 'FETCH_HEAD'],
            workspace=workspace,
        ).stdout.strip()
        remote_branch = self._git(
            checkout,
            ['ls-remote', '--heads', 'origin', f'refs/heads/{task.branch}'],
            workspace=workspace,
            token=github_token,
        ).stdout
        remote_head_sha = self._remote_sha(remote_branch)
        if task.remote_head_sha is None:
            if remote_head_sha is not None:
                raise AgentError(
                    'The managed branch already exists without a verified managed PR; '
                    'refusing to adopt it'
                )
            self._git(
                checkout,
                ['checkout', '--quiet', '-B', task.branch, branch_base_sha],
                workspace=workspace,
            )
        else:
            if remote_head_sha != task.remote_head_sha:
                raise AgentError('The managed branch changed since event preparation')
            self._git(
                checkout,
                ['fetch', '--quiet', 'origin', task.branch],
                workspace=workspace,
                token=github_token,
            )
            self._git(
                checkout,
                ['checkout', '--quiet', '-B', task.branch, 'FETCH_HEAD'],
                workspace=workspace,
            )

        prompt_file = workspace / 'prompt.md'
        prompt_file.write_text(task.prompt, encoding='utf-8')
        audit_dir = workspace / 'vibe-audit'
        command = [
            self.executable,
            '--workdir',
            str(checkout),
            '--prompt-file',
            str(prompt_file),
            '--output',
            'json',
            '--output-dir',
            str(audit_dir),
            '--auto-approve',
            '--max-turns',
            str(self.max_turns),
            '--time-limit',
            str(self.time_limit_seconds),
            '--max-price',
            str(self.max_price),
            '--trust',
        ]
        vibe_environment = self._vibe_environment(workspace, checkout)
        self._prepare_agent_permissions(workspace, checkout, audit_dir, uid)
        result = self._run(
            command,
            cwd=checkout,
            env=vibe_environment,
            timeout=self.time_limit_seconds + 120,
            secrets=(self.api_key, github_token),
            check=False,
            uid=uid,
            monitor_uid=uid,
        )
        if uid is not None:
            self._clean_uid_files(uid, preserve_root=workspace)
        if result.returncode != 0:
            detail = self._redact(result.stderr or result.stdout, (self.api_key, github_token))
            raise AgentError(f'Vibe exited with status {result.returncode}: {detail}')

        # Every operation on the tainted checkout is confined to the sandbox UID.
        status = self._git(
            checkout,
            ['status', '--porcelain'],
            workspace=workspace,
            isolate=True,
            uid=uid,
        ).stdout
        if status.strip():
            self._git(checkout, ['add', '-A'], workspace=workspace, isolate=True, uid=uid)
            self._git(
                checkout,
                [
                    '-c',
                    'user.name=Mistral Studio',
                    '-c',
                    'user.email=mistral-studio@users.noreply.github.com',
                    '-c',
                    'commit.gpgSign=false',
                    'commit',
                    '--quiet',
                    '-m',
                    f'Update issue #{task.issue_number}',
                ],
                workspace=workspace,
                isolate=True,
                uid=uid,
            )
        remaining = self._git(
            checkout,
            ['status', '--porcelain'],
            workspace=workspace,
            isolate=True,
            uid=uid,
        ).stdout
        if remaining.strip():
            raise AgentError('The agent left uncommitted changes after the sandboxed commit')
        agent_bundle = workspace / 'vibe-home' / 'result.bundle'
        self._git(
            checkout,
            ['bundle', 'create', str(agent_bundle), f'refs/heads/{task.branch}'],
            workspace=workspace,
            isolate=True,
            uid=uid,
        )

        # A bundle carries objects and refs, not the tainted repository's config or hooks.
        root_bundle = workspace / 'root-result.bundle'
        self._copy_bundle(agent_bundle, root_bundle, uid)
        if uid is not None:
            os.chown(root_bundle, 0, uid)
            root_bundle.chmod(0o440)
        bundle_stat = root_bundle.lstat()
        bundle_signature = (
            bundle_stat.st_dev,
            bundle_stat.st_ino,
            bundle_stat.st_size,
            bundle_stat.st_mtime_ns,
            bundle_stat.st_uid,
            bundle_stat.st_gid,
            stat.S_IMODE(bundle_stat.st_mode),
            bundle_stat.st_nlink,
        )
        # Free the tainted checkout before the resource-limited verification unpack.
        self._remove_tree(checkout)
        self._remove_file(agent_bundle)
        verification_checkout = workspace / 'vibe-home' / 'verification-checkout'
        self._git(
            workspace / 'vibe-home',
            [
                'clone',
                '--quiet',
                '--no-hardlinks',
                '--no-checkout',
                '--branch',
                task.branch,
                str(root_bundle),
                str(verification_checkout),
            ],
            workspace=workspace,
            uid=uid,
        )
        self._check_all_objects(verification_checkout, workspace, uid)
        verified_stat = root_bundle.lstat()
        if bundle_signature != (
            verified_stat.st_dev,
            verified_stat.st_ino,
            verified_stat.st_size,
            verified_stat.st_mtime_ns,
            verified_stat.st_uid,
            verified_stat.st_gid,
            stat.S_IMODE(verified_stat.st_mode),
            verified_stat.st_nlink,
        ):
            raise AgentError('The verified bundle changed before the root handoff')
        if uid is not None:
            os.chown(root_bundle, 0, 0)
        root_bundle.chmod(0o600)
        self._remove_tree(verification_checkout)

        # Only the completely inventoried and size-checked bundle reaches root Git.
        push_checkout = workspace / 'push-checkout'
        push_checkout.mkdir(mode=0o700)
        push_checkout.chmod(0o700)
        self._git(
            workspace,
            [
                'clone',
                '--quiet',
                '--no-hardlinks',
                '--no-checkout',
                '--branch',
                task.branch,
                str(root_bundle),
                str(push_checkout),
            ],
            workspace=workspace,
        )
        push_checkout.chmod(0o700)
        self._check_branch(push_checkout, task)
        # Fetch the trusted base into the object store; it need not be in the PR history.
        self._git(
            push_checkout,
            ['fetch', '--quiet', url, task.base_branch],
            workspace=workspace,
            token=github_token,
            isolate=True,
        )
        trusted_base_sha = self._git(
            push_checkout,
            ['rev-parse', 'FETCH_HEAD'],
            workspace=workspace,
            isolate=True,
        ).stdout.strip()
        head_sha = self._git(
            push_checkout,
            ['rev-parse', 'HEAD'],
            workspace=workspace,
            isolate=True,
        ).stdout.strip()
        ancestors = (
            [('remote', remote_head_sha)]
            if remote_head_sha is not None
            else [('base', branch_base_sha)]
        )
        for label, ancestor in ancestors:
            result = self._git(
                push_checkout,
                ['merge-base', '--is-ancestor', ancestor, 'HEAD'],
                workspace=workspace,
                check=False,
                isolate=True,
            )
            if result.returncode != 0:
                raise AgentError(f'The agent branch is not descended from its {label} commit')

        merge_base_result = self._git(
            push_checkout,
            ['merge-base', trusted_base_sha, 'HEAD'],
            workspace=workspace,
            check=False,
            isolate=True,
        )
        if merge_base_result.returncode != 0:
            raise AgentError('The agent branch and trusted base have no common ancestor')
        merge_base = merge_base_result.stdout.strip()
        changed = self._git(
            push_checkout,
            ['diff', '--name-only', merge_base, 'HEAD'],
            workspace=workspace,
            isolate=True,
        ).stdout.splitlines()
        protected = protected_paths(changed)
        if protected:
            raise AgentError(f'Protected automation paths changed: {", ".join(protected)}')
        difference = self._git(
            push_checkout,
            ['diff', '--quiet', merge_base, 'HEAD'],
            workspace=workspace,
            check=False,
            isolate=True,
        )
        if difference.returncode not in {0, 1}:
            raise AgentError('Could not compare the clean object store with its merge base')
        unchanged_remote = remote_head_sha is not None and head_sha == remote_head_sha
        unchanged_new_branch = remote_head_sha is None and difference.returncode == 0

        def verify_remote() -> None:
            current_remote = self._git(
                push_checkout,
                ['ls-remote', '--heads', url, f'refs/heads/{task.branch}'],
                workspace=workspace,
                token=github_token,
                isolate=True,
            ).stdout
            if self._remote_sha(current_remote) != remote_head_sha:
                raise AgentError('The remote branch changed during the agent run')

        verify_remote()
        if unchanged_remote or unchanged_new_branch:
            return AgentOutcome(changed=False, head_sha=head_sha)

        if before_push is not None:
            before_push()
        verify_remote()
        # Re-verify the root-owned clone immediately before the only side effect.
        self._check_branch(push_checkout, task)
        final_head = self._git(
            push_checkout,
            ['rev-parse', 'HEAD'],
            workspace=workspace,
            isolate=True,
        ).stdout.strip()
        if final_head != head_sha:
            raise AgentError('The clean handoff changed before push')
        self._git(
            push_checkout,
            ['push', '--quiet', url, f'HEAD:refs/heads/{task.branch}'],
            workspace=workspace,
            token=github_token,
            isolate=True,
        )
        return AgentOutcome(changed=True, head_sha=head_sha)

    def run(
        self,
        task: PreparedTask,
        workspace: Path,
        github_token: str,
        *,
        before_push: Callable[[], None] | None = None,
    ) -> AgentOutcome:
        workspace.mkdir(parents=True, exist_ok=True)
        with self._sandbox_uid() as uid:
            try:
                return self._run_checkout(
                    task,
                    workspace,
                    github_token,
                    before_push,
                    uid,
                )
            finally:
                if uid is not None:
                    try:
                        self._kill_uid_processes(uid)
                        self._clean_uid_files(uid, preserve_root=None)
                    finally:
                        # Keep the UID locked until another run cannot inherit this workspace.
                        self._remove_tree(workspace)

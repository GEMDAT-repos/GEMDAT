from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
from types import FrameType


async def main() -> int:
    """Run the worker as a child and reap orphaned grandchildren as container PID 1."""

    command = sys.argv[1:] or [sys.executable, '-m', 'worker.entrypoints.worker']
    process = subprocess.Popen(command)

    def forward(signum: int, _frame: FrameType | None) -> None:
        try:
            process.send_signal(signum)
        except ProcessLookupError:
            pass

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    while True:
        try:
            pid, status = await asyncio.to_thread(os.waitpid, -1, 0)
        except InterruptedError:
            continue
        except ChildProcessError:
            return await asyncio.to_thread(process.wait)
        if pid != process.pid:
            # Orphaned sandbox grandchildren are reaped here, not by the worker.
            continue
        if os.WIFEXITED(status):
            return os.WEXITSTATUS(status)
        if os.WIFSIGNALED(status):
            return 128 + os.WTERMSIG(status)
        return 1


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))

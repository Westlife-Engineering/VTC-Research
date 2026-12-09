"""Stop the worker's own session when its scheduler disappears."""
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys


def signal_session(sig):
    # The guard is its own session leader and only launches our experiment.
    assert os.getpid() == os.getpgid(0) == os.getsid(0)
    os.killpg(os.getpid(), sig)


def stop(_sig, _frame):
    raise SystemExit(143)


def main():
    parent, script, method, index = sys.argv[1:]
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    libc = ctypes.CDLL(None, use_errno=True)
    # Linux PR_SET_PDEATHSIG. Check the parent again to close the setup race.
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0):
        raise OSError(ctypes.get_errno(), 'PR_SET_PDEATHSIG')
    if os.getppid() != int(parent):
        return 143
    child = None
    try:
        child = subprocess.Popen(['bash', str(Path(script)), method, index],
                                 pass_fds=(int(os.environ['VTC_SLOT_LOCK_FD']),))
        return child.wait()
    finally:
        if child is not None and child.poll() is None:
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(sig, signal.SIG_IGN)
            signal_session(signal.SIGTERM)
            try:
                child.wait(timeout=4)
            except subprocess.TimeoutExpired:
                signal_session(signal.SIGKILL)


if __name__ == '__main__':
    raise SystemExit(main())

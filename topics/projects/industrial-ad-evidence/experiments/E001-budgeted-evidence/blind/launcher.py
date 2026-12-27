"""Trusted pipe adapter. The child gets neither this module nor the custodian environment."""
from contextlib import contextmanager
from pathlib import Path
import json
import subprocess
import sys
from blind.guard import require

PROGRAM = Path(__file__).with_name("worker.py")
ENV = {"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","LC_ALL":"C"}


def answer(proc):
    data = proc.stdout.readline(8192)
    require(data.endswith(b"\n"),"missing/overlong worker response")
    return json.loads(data)


@contextmanager
def launch(mode):
    require(mode in ("fixed","adaptive","oracle"),"schedule")
    # The dispatched supervisor retains stderr solely for startup/traceback diagnostics.
    with subprocess.Popen([sys.executable,"-I","-B","-u",str(PROGRAM),mode],
             cwd="/",env=ENV,stdin=subprocess.PIPE,stdout=subprocess.PIPE,close_fds=True) as proc:
        try:
            require(answer(proc)==dict(open_denied=True,socket_denied=True),"access self-check")
            yield proc
            proc.stdin.close()
            require(proc.wait(timeout=15)==0 and proc.stdout.read(1)==b"","worker status/extra output")
        finally:
            if proc.poll() is None:
                proc.kill()

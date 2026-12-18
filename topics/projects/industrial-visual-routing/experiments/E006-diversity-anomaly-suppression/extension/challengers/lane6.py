"""Run immutable GPU work from the E006 challenger scheduler. No idle CUDA allocations."""
import contextlib
import fcntl
import os
from pathlib import Path
import sys
import threading
import time
import traceback

from common6 import R, hashfile, load, put, require
from fleet6 import WALL, devices, is_free
from challenger_fleet import fleet, main as main_queue
CONTROL, SLOTS = fleet.CONTROL, fleet.SLOTS


def safeguard(parent):
    # No stale/background task remains alive after a scheduler failure or stop.
    while True:
        now=time.time()
        try:
            failed=now-(CONTROL/'heartbeat').stat().st_mtime>45
        except OSError:
            failed=True
        if failed or os.getppid()!=parent or now >= WALL-65 or (CONTROL/'stop').exists():
            print('scheduler lost or stop condition',now,file=sys.stderr,flush=True)
            os._exit(75)
        time.sleep(1)


def main(folder):
    require(folder.parent.resolve()==SLOTS,'invalid worker directory')
    launch=load(folder/'start.json')
    g,uid=launch['physical'],launch['uuid']
    with (main_queue.CONTROL/f'gpu-{g}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        threading.Thread(target=safeguard,args=(os.getppid(),),daemon=True).start()
        require(os.environ['CUDA_VISIBLE_DEVICES']==uid,'GPU binding')
        before=devices()[g]
        require(is_free(before) and before['uuid']==uid,'GPU no longer free')
        put(folder/'before.json',dict(physical=g,time=time.time(),state=before,command=sys.orig_argv,
                                      pid=os.getpid(),lane_sha=hashfile(__file__)))
        from challenger_session import Challenger as Session
        # Check again after CPU imports and before the first CUDA call.
        before=devices()[g]
        require(is_free(before) and before['uuid']==uid,'GPU changed during initialization')
        task=load(folder/'job-00001.json')
        process=Session(task['job']['experiment'])
        print('loaded',g,uid,time.time(),flush=True)
        put(folder/'loaded.json',dict(physical=g,uuid=uid,time=time.time(),
                                     peak_allocated=process.base.torch.cuda.max_memory_allocated(),
                                     peak_reserved=process.base.torch.cuda.max_memory_reserved()))
        n=0
        while True:
            file=folder/f'job-{n+1:05}.json'
            if not file.exists():
                if (folder/'exit').exists():
                    break
                time.sleep(.12)
                continue
            task=load(file)
            require(task['physical']==g and task['uuid']==uid and task['slot']==folder.name,
                    'wrong physical device')
            state=devices()[g]
            require(set(state['pids'])=={os.getpid()} and state['uuid']==uid,
                    'GPU concurrently occupied')
            attempt=Path(task['attempt'])
            require(attempt.resolve().is_relative_to(R/'runs') and load(attempt/'task.json')==task,
                    'origin mismatch')
            put(attempt/'begin.json',dict(time=time.time(),state=state,pid=os.getpid(),slot=folder.name))
            with (attempt/'worker.log').open('x',buffering=1) as log:
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    try:
                        process.run(task)
                    except BaseException:
                        traceback.print_exc()
                        put(attempt/'failure.json',dict(time=time.time(),trace=traceback.format_exc(),
                            peak_allocated=process.base.torch.cuda.max_memory_allocated(),
                            peak_reserved=process.base.torch.cuda.max_memory_reserved()))
                        raise
            n+=1
        print('release',g,uid,time.time(),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))

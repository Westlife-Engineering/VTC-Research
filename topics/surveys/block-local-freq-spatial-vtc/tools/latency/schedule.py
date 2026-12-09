"""Resume the existing exclusive timing queue on gpu41 cards 4 and 5."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import pwd
import signal
import subprocess as sp
import sys
import time

from occupancy import load_observations, reconcile

CARDS = {'bifocal': 4, 's2prune': 5}
LOCKS = Path.home() / '.cache/vtc-gpu-locks/gpu41'


def record(event, **fields):
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), event=event, **fields)), flush=True)


def app_state(gpu):
    applications = []
    for app in gpu['apps']:
        try:
            user = pwd.getpwuid(Path(f'/proc/{app["pid"]}').stat().st_uid).pw_name
        except (FileNotFoundError, ProcessLookupError, KeyError, PermissionError):
            user = None
        applications.append(dict(app, user=user))
    return dict(used_mib=gpu['used_mib'], free_mib=gpu['free_mib'], applications=applications)


def stopped(sig, _frame):
    raise InterruptedError(f'signal {sig}')


def same_group(pid, group, observed_owned):
    try:
        owner = os.getpgid(pid)
    except ProcessLookupError:
        # NVML may briefly report a child already reaped by the worker shell.
        return pid in observed_owned
    if owner != group:
        return False
    observed_owned.add(pid)
    return True


def signal_worker(worker, sig):
    try:
        os.killpg(worker.pid, sig)
    except ProcessLookupError:
        return


def release(method, slot, reason, gpu):
    process, card, lock, output = slot
    if process.poll() is None:
        signal_worker(process, signal.SIGTERM)
    try:
        code = process.wait(timeout=5)
    except sp.TimeoutExpired:
        signal_worker(process, signal.SIGKILL)
        try:
            code = process.wait(timeout=3)
        except sp.TimeoutExpired:
            code = None
    lock.close()
    output.close()
    record('worker-released', method=method, card=card, reason=reason, code=code, group=process.pid,
           **(app_state(gpu) if gpu is not None else {}))


def initial_idle(gpu):
    # The NVML v1 memory counter includes approximately 431 MiB of driver VRAM.
    return not gpu['apps'] and gpu['used_mib'] < 512 and not gpu['utilization_pct']


def run(root, nvml, initial_idle_seconds=None):
    policy = json.loads((root / 'schedule-policy.json').read_text())
    deadline = float(policy['deadline_unix'])
    first_window = root / 'first-window'
    if initial_idle_seconds is None and not first_window.exists():
        raise RuntimeError('This scheduler resumes an already-started two-card Run.')
    uuids = sp.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).split()
    assert len(uuids) == 8
    for method, card in CARDS.items():
        assert (root / f'{method}.gpu').read_text().strip() == uuids[card], (method, card)
    full = root / 'telemetry.jsonl'
    fast = root / 'pinned-telemetry.jsonl'
    running = {}
    waiting_for_clean = {}
    release_reason = 'scheduler-exit'
    next_full_sample = 0.0
    previous = None
    jobs = None
    next_job_sample = 0.0
    readings = {}
    last_block = {}
    idle_since = {card: None for card in CARDS.values()}
    observed_owned = {}
    initial = load_observations((full, fast))
    for method in CARDS:
        reconcile(root, method, initial, record)
    del initial
    record('monitor-start', pid=os.getpid(), cards=CARDS,
           deadline=datetime.fromtimestamp(deadline, timezone.utc).isoformat())
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stopped)
    try:
        with full.open('a', buffering=1) as all_stream, fast.open('a', buffering=1) as fast_stream:
            while True:
                if time.time() >= deadline:
                    release_reason = 'deadline'
                    record('deadline-reached', deadline_unix=deadline)
                    break
                holds = [p.name for p in root.glob('*.hold') if p.exists()]
                if (root / '.hold').exists() or holds or not (root / 'ready').exists():
                    release_reason = 'operator-stop'
                    record('queue-stopped', ready=(root / 'ready').exists(), holds=holds)
                    break
                now = time.monotonic()
                if now >= next_job_sample:
                    active_jobs = sp.run(['ps', '-u', 'wuzy,tangjh', '-o', 'user=,pid=,ppid=,comm=,args='],
                                         text=True, stdout=sp.PIPE, check=False)
                    selected = [
                        line[:240] for line in active_jobs.stdout.splitlines()
                        if any(word in line.lower() for word in ('accelerate launch', 'torchrun', 'eval_amp',
                            'cuda_visible_devices', 'schedule', 'train.py', 'evaluate.py'))
                        and not any(word in line for word in ('compile_worker', 'pt_data_worker', 'resource_tracker'))
                    ]
                    if selected != jobs:
                        record('job-change', jobs=selected)
                        jobs = selected
                    next_job_sample = now + 5
                if now >= next_full_sample:
                    all_cards = [nvml.device(uid, True) for uid in uuids]
                    all_stream.write(json.dumps(dict(timestamp=time.time(), gpus=all_cards)) + '\n')
                    state = [sorted({x['pid'] for x in gpu['apps']}) for gpu in all_cards]
                    if state != previous:
                        record('occupancy-change', applications=[
                            dict(card=card, **app) for card, gpu in enumerate(all_cards)
                            for app in app_state(gpu)['applications']
                        ])
                        previous = state
                    next_full_sample = now + 1
                    readings = {card: all_cards[card] for card in CARDS.values()}
                else:
                    readings = {card: nvml.device(uuids[card], False) for card in CARDS.values()}
                fast_stream.write(json.dumps(dict(timestamp=time.time(), gpus=list(readings.values()))) + '\n')

                for method, card in CARDS.items():
                    gpu = readings[card]
                    if not initial_idle(gpu):
                        idle_since[card] = None
                    elif idle_since[card] is None:
                        idle_since[card] = now
                    current = running.get(method)
                    if current:
                        process = current[0]
                        conflict = [app for app in gpu['apps']
                                    if not same_group(app['pid'], process.pid, observed_owned[method])]
                        if conflict:
                            record('measurement-stopped-for-overlap', method=method, card=card,
                                   foreign_pids=sorted({app['pid'] for app in conflict}), **app_state(gpu))
                            release(method, current, 'foreign-process', gpu)
                            del running[method]
                            waiting_for_clean[method] = conflict
                        elif process.poll() is not None:
                            code = process.returncode
                            release(method, current, 'worker-exit', gpu)
                            del running[method]
                            if code != 0:
                                (root / f'{method}.hold').touch()
                                release_reason = 'worker-error'
                                record('queue-stopped', method=method, code=code)
                                return
                        else:
                            continue
                        reconcile(root, method, load_observations((full, fast)), record)
                        continue
                    if (root / f'{method}.done').exists():
                        continue
                    if not initial_idle(gpu):
                        occupants = tuple(sorted({entry['pid'] for entry in gpu['apps']}))
                        prev, logged_at = last_block.get(method, (None, -60))
                        if occupants != prev or now - logged_at >= 60:
                            record('waiting-for-exclusive-card', method=method, card=card,
                                   foreign_pids=list(occupants), **app_state(gpu))
                            last_block[method] = occupants, now
                        continue
                    if not first_window.exists():
                        all_ready = all(since is not None and now - since >= initial_idle_seconds
                                        for since in idle_since.values())
                        if not all_ready:
                            continue
                    uuid = uuids[card]
                    lock = (LOCKS / f'{uuid}.lock').open('a')
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        lock.close()
                        continue
                    check = nvml.device(uuid, False)
                    if not initial_idle(check):
                        lock.close()
                        continue
                    output = (root / f'{method}.worker.log').open('a', buffering=1)
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                               VTC_SLOT_LOCK_FD=str(lock.fileno()))
                    command = [sys.executable, str(root / 'worker_guard.py'), str(os.getpid()),
                               str(root / 'worker.sh'), method, str(card)]
                    try:
                        worker = sp.Popen(command, env=env, stdout=output, stderr=sp.STDOUT,
                                          start_new_session=True, pass_fds=(lock.fileno(),))
                    except BaseException:
                        output.close()
                        lock.close()
                        raise
                    running[method] = worker, card, lock, output
                    observed_owned[method] = {worker.pid}
                    if not first_window.exists():
                        first_window.touch()
                        record('first-window', idle_seconds=initial_idle_seconds)
                    before = waiting_for_clean.pop(method, [])
                    if method in last_block:
                        last_block.pop(method)
                    record('worker-restart' if before else 'worker-start', method=method, card=card,
                           uuid=uuid, cmd=command, group=worker.pid,
                           former_foreign=before, **app_state(check))
                if not running and all((root / f'{method}.done').exists() for method in CARDS):
                    release_reason = 'queue-complete'
                    record('queue-complete')
                    return
                time.sleep(.25)
    except InterruptedError as error:
        release_reason = str(error)
        record('scheduler-stop', reason=release_reason)
    finally:
        for method, slot in list(running.items()):
            release(method, slot, release_reason, readings.get(slot[1]))
        record('monitor-exit', reason=release_reason)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--initial-idle-seconds', type=float)
    args = parser.parse_args()
    sys.path.insert(0, str(Path.home() / 'vtc-runs/fourier-llava/single-3090-latency-prep/launch'))
    import nvml_status
    LOCKS.mkdir(parents=True, exist_ok=True)
    with (args.root / 'scheduler.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        nvml_status.checked('nvmlInit_v2')
        run(args.root, nvml_status, args.initial_idle_seconds)

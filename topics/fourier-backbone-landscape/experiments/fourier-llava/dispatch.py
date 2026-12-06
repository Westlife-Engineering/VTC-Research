"""CPU-side dispatch and supervision for the five-arm runner."""

import json
import os
import signal
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED


def reserve_card(directory, uuid):
    import fcntl
    directory.mkdir(parents=True, exist_ok=True)
    handle = (directory / (uuid + ".lock")).open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def dispatch(
    units, cards, idle, run, check, stop, *, serial=False, pinned=None, poll=3, width=1, reserve=None
):
    def leased_run(unit, group, leases):
        with leases:
            run(unit, group)

    pending = deque(units)
    running = {}
    if width < 1 or len(cards) < width:
        raise ValueError("Insufficient authorized cards for one worker")
    with ThreadPoolExecutor(max_workers=len(cards)) as pool:
        try:
            while pending or running:
                check()
                for job in list(running):
                    if job.done():
                        job.result()
                        del running[job]
                occupied = {c for group in running.values() for c in group.split(",")}
                available = []
                with ExitStack() as leases:
                    for card in (pinned.split(",") if pinned else cards):
                        if not pending or (serial and running):
                            break
                        if card in occupied:
                            continue
                        handle = reserve(card) if reserve else None
                        if reserve and handle is None:
                            continue
                        if not idle(card):
                            if handle:
                                handle.close()
                            continue
                        if handle:
                            leases.enter_context(handle)
                        available.append(card)
                        if len(available) < width:
                            continue
                        group = ",".join(available)
                        available.clear()
                        if reserve and not all(idle(c) for c in group.split(",")):
                            leases.close()
                            continue
                        if serial:
                            pinned = group
                        running[pool.submit(leased_run, pending.popleft(), group, leases.pop_all())] = group
                if running:
                    wait(running, timeout=poll, return_when=FIRST_COMPLETED)
                elif pending:
                    time.sleep(poll)
        except BaseException:
            stop.set()
            raise


def stop_group(child, grace=8):
    """Child is session leader. Descendants can survive even if the leader exits."""

    def send(sig):
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            return False
        return True

    if send(signal.SIGTERM):
        until = time.monotonic() + grace
        while time.monotonic() < until and send(0):
            child.poll()
            time.sleep(min(0.1, grace))
        send(signal.SIGKILL)
    child.wait(timeout=grace)


def supervise(child, path, check, save, idle_seconds, *, poll=3, grace=8):
    last = time.monotonic()
    last_wall = time.time()
    previous = (0, 0, 0)
    files = [path / n for n in ("trace.jsonl", "measurement.csv", "measurement.json")]
    try:
        while child.poll() is None:
            check()
            sizes = tuple(p.stat().st_size if p.exists() else 0 for p in files)
            if sizes != previous:
                previous = sizes
                last, last_wall = time.monotonic(), time.time()
            elapsed = time.monotonic() - last
            save(
                path / "heartbeat.json",
                dict(
                    pid=child.pid,
                    polled=time.time(),
                    last_progress=last_wall,
                    idle_seconds=elapsed,
                    progress_bytes=dict(zip([p.name for p in files], sizes)),
                ),
            )
            if elapsed >= idle_seconds:
                raise TimeoutError(
                    f"No trace, timing rows or result progress for {elapsed:.1f}s: {path}"
                )
            time.sleep(poll)
        if child.returncode:
            raise RuntimeError(f"Exit {child.returncode}: {path}")
    except BaseException as exc:
        try:
            stop_group(child, grace)
        finally:
            save(
                path / "exit.json",
                dict(code=child.poll(), ended=time.time(), error=str(exc),
                     phase=json.loads((path / "phase.json").read_text()) if (path / "phase.json").exists() else None),
            )
        raise
    save(path / "exit.json", dict(code=child.returncode, ended=time.time()))

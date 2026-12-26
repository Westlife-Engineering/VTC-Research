"""Concurrent independent quality packets on the same GPU. No multiplexing for timing."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import math
import queue
import threading
from types import FunctionType

from signalops import dispatch as ds
from signalops.provenance import write


def size(j):
    req = j['request']
    return 4*math.prod(req['size'])*len(j['methods'])*len(req['queries'])


class Memory:
    def __init__(self,total):
        self.total = self.available = total
        self.gate = threading.Condition()

    @contextmanager
    def hold(self,n):
        assert 0<n<=self.total
        with self.gate:
            self.gate.wait_for(lambda:n<=self.available)
            self.available -= n
        try:
            yield
        finally:
            with self.gate:
                self.available += n
                self.gate.notify_all()


class Pixel:
    """Serialize full-resolution AP scratch on each GPU. Never return its outputs to the front end."""
    def __init__(self,service):
        self.lock = threading.Lock()
        self.service = service
        self.process = service.process

    def execute(self,*args):
        with self.lock:
            self.service.execute(*args)


def execute(g,uuid,services,work,label,directory,space):
    """Keep each packet's exact quality and pixel PID while checking the full GPU allowlist."""
    workers = services[:-1]
    scorer = Pixel(services[-1])
    active = [s.process.pid for s in services]
    assert 2<=len(workers)<=3 and len(set(active))==len(active)
    write(directory/f'lanes-{g}.json',dict(gpu=g,uuid=uuid,quality=active[:-1],pixel=active[-1]))
    stop = threading.Event()

    def lane(worker):
        pair = [worker,scorer]
        pids = [s.process.pid for s in pair]
        def gate(device,seen):
            assert uuid==device and seen==pids
            ds.check_gpu(device,active)
        # Private namespace, no global monkey patch. Keep the pinned attempt and receipt implementation.
        original = ds.attempt_job
        attempt = FunctionType(original.__code__,dict(original.__globals__,check_gpu=gate))
        while not stop.is_set():
            try:
                j = work.get_nowait()
            except queue.Empty:
                break
            try:
                assert j['kind']=='quality' and not j['smoke']
                with space.hold(size(j)):
                    attempt(j,g,uuid,pair,label)
            except BaseException:
                stop.set()
                raise

    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        futures = [pool.submit(lane,worker) for worker in workers]
        for future in futures:
            future.result()
    ds.check_gpu(uuid,active)

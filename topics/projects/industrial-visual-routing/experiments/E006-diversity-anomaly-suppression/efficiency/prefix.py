"""One request owns all its tracks. A paused losing track cannot continue."""
import ctypes
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
import cross_routes
import routes
from common_eff import F, U, X, ACTIONS, csv_rows, digest, ref, hashfile, command, receipt
from signals import decide, WIDTH, FR, FO, SIDE

K = 192
OPTIONS = cross_routes.FLAGS


def parse():
    specs = {}
    for r in csv_rows(X / "grid.csv"):
        if r["arm"] in ACTIONS:
            specs[r["arm"]] = dict(d=r["d"], a=r["a"], b=r["b"], c=r["c"],
                                   strength=float(r["strength"]), lam=float(r["lam"]))
    assert set(specs) == set(ACTIONS) - {SIDE}
    cross_routes._valid_specs(specs)
    for arm, spec in specs.items():
        _, kind, lam, mode = arm.split("_")
        assert spec["d"] == ("res" if kind == "RO" else "base") and kind in ("RO", "OO")
        assert spec["a"] == "base" and spec["lam"] == float(lam)
        assert spec["b"] == ("fixed" if mode[0] == "F" else "linear")
        assert spec["strength"] == (.1 if mode[0] == "F" else .2)
        assert spec["c"] == ("rank" if mode[-1] == "R" else "base")
    specs[SIDE] = dict(d="base", a="window3", b="off", c="base", lam=4., strength=0.)
    return specs


SPECS = parse()
BETA = {a: cross_routes._beta_schedule(p["b"], p["strength"]) for a,p in SPECS.items()}


def build():
    source = F / "advance.cpp"
    dependencies = [ref(source), ref(X / "cross_routes.cpp")]
    compiler = command("g++", "--version").splitlines()[0]
    key = digest([dependencies, OPTIONS, compiler])
    path = U / "build" / (key + ".so")
    path.parent.mkdir(exist_ok=True)
    args = ["g++", *OPTIONS, str(source), "-o", str(path)]
    if not path.exists():
        subprocess.run(args, check=True)
    receipt(U / "native.json", dict(binary=ref(path), sources=dependencies, compiler=compiler,
                                    compile=args, specs=SPECS, script=ref(__file__)))


@lru_cache(None)
def native():
    from common_eff import load
    record = load(U / "native.json")
    assert all(hashfile(f["path"]) == f["sha256"] for f in [*record["sources"], record["binary"]])
    assert record["specs"] == SPECS
    lib = ctypes.CDLL(record["binary"]["path"])
    ptr = ctypes.c_void_p
    lib.new_track.argtypes = [ptr] * 7 + [ctypes.c_float]
    lib.new_track.restype = ptr
    lib.advance.argtypes = [ptr, ctypes.c_int]
    lib.advance.restype = ctypes.c_int
    lib.release_track.argtypes = [ptr]
    lib.release_track.restype = None
    return lib


class Track:
    def __init__(self, act, gram, distance, anomaly, residual_distance, residual_sim):
        self.act = act
        spec = SPECS[act]
        self.order = np.empty(K, dtype=np.int64)
        self.arrays = (distance, gram, anomaly,
                       residual_distance if spec["d"] == "res" else None,
                       residual_sim if spec["c"] == "rank" else None, BETA[act], self.order)
        # Never pass an untyped, non-contiguous or short view into the native loop.
        for a, dim in zip(self.arrays[:-1], (2, 2, 1, 2, 2, 1)):
            if a is not None:
                assert a.flags.c_contiguous and a.dtype == np.float32
                assert a.shape == ((576,)*dim if a is not BETA[act] else (K,))
        assert (self.arrays[3] is not None) == (spec["d"] == "res")
        assert (self.arrays[4] is not None) == (spec["c"] == "rank")
        self.lib = native()
        self.handle = self.lib.new_track(*map(routes._address, self.arrays), spec["lam"])
        self.step = 0

    def advance(self, stop):
        if not self.handle or not self.step < stop <= K:
            raise ValueError("inactive track or invalid stop")
        result = self.lib.advance(self.handle, stop)
        assert result == stop
        self.step = result
        return self.order[:result]

    def close(self):
        if self.handle:
            self.lib.release_track(self.handle)
            self.handle = None


def select(method, action, args, meter=None, trace=False):
    seg = meter.segment if meter is not None else lambda _: nullcontext()
    if action:
        with seg("single"):
            track = Track(action, *args)
            try:
                order = track.advance(K)
            finally:
                track.close()
            return order, dict(action=action, steps=track.step, tracks={action:track.step}, x=None)
    k = WIDTH[method]
    active, prefixes = {}, {}
    try:
        for act, section in ((FR, "dual_fr"), (FO, "dual_fo")):
            with seg(section):
                active[act] = Track(act, *args)
                prefixes[act] = active[act].advance(k)
        with seg("dual_gate"):
            x = len(set(prefixes[FR]) - set(prefixes[FO]))
            action = decide(method, x)
            active[FO if action == FR else FR].close()
        with seg("continuation"):
            order = active[action].advance(K)
        steps = {a: t.step for a,t in active.items()}
        result = dict(action=action, steps=sum(steps.values()), tracks=steps, x=x)
        if trace:
            result["prefixes"] = {a: v.tolist() for a,v in prefixes.items()}
        return order, result
    finally:
        for t in active.values():
            t.close()


if __name__ == "__main__":
    build()
    print("native", native()._name, flush=True)

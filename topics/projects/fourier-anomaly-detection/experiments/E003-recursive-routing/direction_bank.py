"""D71. Support-only whole-image selection under a fixed CPU ranking geometry."""
from __future__ import annotations
import csv
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from control import E, R, get, put, digest, sha
from refs import plan

CELLS, WIDTH, CAP, K = 576, 3584, 8, 10
METHODS = ("random", "cover", "identity", "direction")
EPS = 1.e-8
LIB = R/"build/direction_bank_v1.so"
CPP = E/"direction_bank.cpp"
FLAGS = ["-std=c++17", "-O3", "-fPIC", "-shared", "-fopenmp", "-fno-fast-math", "-ffp-contract=off"]


def config():
    return dict(name="D71", parents=["R00a1", "D01"], kind="analysis", pred=[],
                decision="records/R71.md", program="direction_bank.py", samples=["support"],
                seed=42, cap=CAP, neighbors=K, threads=4, methods=list(METHODS),
                code=["direction_bank.cpp", "test_direction_bank.py", "DIRECTION_BANK.md",
                      "refs.py", "frontend.py", "minimal.py"],
                reserve_bytes=100_000_000,
                outputs=["orders.json", "products.csv", "summary.json", "audit.json"])


def build():
    tmp = LIB.with_name(f".{LIB.name}.{os.getpid()}")
    LIB.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["g++", *FLAGS, f'-DD71_SHA="{sha(CPP)}"', str(CPP), "-o", str(tmp)], check=True)
        os.replace(tmp, LIB)
    finally:
        tmp.unlink(missing_ok=True)
    print(LIB, sha(LIB))


@lru_cache(None)
def native():
    lib = ct.CDLL(str(LIB))
    lib.d71_source.argtypes = []
    lib.d71_source.restype = ct.c_char_p
    if lib.d71_source().decode() != sha(CPP):
        raise RuntimeError("direction_bank.cpp changed since --build")
    p = np.ctypeslib.ndpointer
    d, i, f = [p(dtype=t, flags=("C_CONTIGUOUS", "ALIGNED")) for t in (np.float64, np.int32, np.float32)]
    lib.d71_rank.argtypes = [ct.c_int, ct.c_int, d, i, f]
    lib.d71_trial.argtypes = [ct.c_int, ct.c_int, ct.c_int, d, d, i, i, ct.c_double, ct.c_int, i, d, d]
    lib.d71_rank.restype = lib.d71_trial.restype = ct.c_int
    return lib


def _sha(x):
    return sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def _dist(sim):
    return np.float32(1) - np.clip(sim.astype(np.float32), np.float32(-1), np.float32(1))


def triangle(x, cells):
    """Each product uses a single symmetric dot matrix. The lower triangle is authoritative."""
    assert x.dtype == torch.float64 and x.device.type == "cpu" and x.is_contiguous()
    gram = torch.empty((len(x), len(x)), dtype=torch.float64, device="cpu")
    for start in range(0, len(x), cells):
        end = start+cells
        block = x[start:end] @ x[:end].T
        gram[start:end, :end] = block
        gram[:start, start:end] = block[:, :start].T
        diag = gram[start:end, start:end].numpy()
        a, b = np.triu_indices(cells, 1)
        diag[a, b] = diag[b, a]
    return gram.numpy()


def identity_order(lists, images, cells):
    votes = np.bincount((lists[:, :K]//cells).ravel(), minlength=images)
    assert votes.shape == (images,) and votes.sum() == images*cells*K
    return np.argsort(-votes, kind="stable").tolist(), votes


def _direction(x, query, ids):
    """Independent FP64 vector audit without the Gram expansion."""
    v = x[query] - x[ids].mean(1)
    norm = np.sqrt(np.einsum("ij,ij->i", v, v))
    v[norm < EPS] = x[query[norm < EPS]]
    return v / np.sqrt(np.einsum("ij,ij->i", v, v))[:, None]


class Geometry:
    def __init__(self, features, cells=CELLS):
        if (not isinstance(features, torch.Tensor) or features.device.type != "cpu"
                or features.ndim != 2 or features.dtype != torch.float32
                or type(cells) is not int or not K <= cells <= CELLS or len(features) % cells
                or not 2 <= len(features)//cells <= 32 or not 1 <= features.shape[1] <= WIDTH
                or not torch.isfinite(features).all()):
            raise ValueError("finite CPU FP32 features, 2..32 donors and 10..576 rows per donor required")
        self.n, self.cells = len(features)//cells, cells
        x = features.double().contiguous()
        if not torch.all(torch.abs(x.norm(dim=1)-1) < 1.e-4):
            raise ValueError("unit rows required")
        self.x, self.g = x.numpy(), triangle(x, cells)
        self.lists = np.empty((len(x), (self.n-1)*K), dtype=np.int32)
        self.nearest = np.empty((len(x), self.n), dtype=np.float32)
        self.threads = native().d71_rank(self.n, cells, self.g, self.lists, self.nearest)
        assert 1 <= self.threads <= 4
        self.q = np.arange(len(x))
        assert self.lists.min() >= 0 and self.lists.max() < len(x)
        assert np.array_equal(np.isposinf(self.nearest), self.q[:, None]//cells == np.arange(self.n))
        assert np.all(self.lists//cells != self.q[:, None]//cells)
        # Every list is in lexicographic (rounded distance, original row) order.
        for start in range(0, len(x), cells):
            sl = slice(start, start+cells)
            ids = self.lists[sl]
            distance = _dist(self.g[self.q[sl, None], ids])
            diff = np.diff(distance, axis=1)
            assert ((diff > 0) | ((diff == 0) & (np.diff(ids, axis=1) > 0))).all()
            assert np.array_equal(distance[:, 0], self.nearest[sl].min(1))
        self.order, self.votes = identity_order(self.lists, self.n, cells)
        self.audit_rows = np.unique(np.concatenate([np.arange(i, len(x), cells)
                                                   for i in (0, cells//2, cells-1)]))
        self.check_ranking()

    def check_ranking(self):
        # Direct per-donor sort for the same three fixed rows in every query image.
        for q in self.audit_rows:
            d = _dist(self.g[q]).reshape(self.n, self.cells)
            ids = np.argsort(d, axis=1, kind="stable")[:, :K] + np.arange(self.n)[:, None]*self.cells
            selected = np.delete(ids, q//self.cells, axis=0).ravel()
            expected = selected[np.argsort(d.ravel()[selected], kind="stable")]
            assert np.array_equal(expected, self.lists[q])

    def evaluate(self, subset, trial=False):
        s = np.asarray(subset)
        if (s.ndim != 1 or s.dtype.kind not in "iu" or len(s) < 2+int(trial)
                or len(np.unique(s)) != len(s) or s.min() < 0 or s.max() >= self.n):
            raise ValueError("invalid subset")
        keep = np.zeros(self.n, dtype=np.int32)
        keep[s] = 1
        chosen = np.empty((len(self.x), K), dtype=np.int32)
        error = np.empty(len(self.x), dtype=np.float64)
        costs = np.empty((len(self.x), self.n if trial else 0), dtype=np.float64)
        status = native().d71_trial(self.n, self.cells, self.x.shape[1], self.x, self.g, self.lists,
                                    keep, EPS, int(bool(trial)), chosen, error, costs)
        assert status == 0 and np.all(keep[chosen//self.cells])
        assert np.all((error >= 0) & (error <= 2)) and np.all((costs >= 0) & (costs <= 2))
        return chosen, error, costs

    def direct(self, subset, chosen, error):
        """Spot-check actual winners against an unrestricted row sort and raw FP64 directions."""
        rows = self.audit_rows
        valid = np.zeros(self.n, bool)
        valid[subset] = True
        for q in rows:
            d = _dist(self.g[q])
            d[~valid[self.q//self.cells] | (self.q//self.cells == q//self.cells)] = np.inf
            assert np.array_equal(chosen[q], np.argsort(d, kind="stable")[:K])
        a = _direction(self.x, rows, self.lists[rows, :K])
        b = _direction(self.x, rows, chosen[rows])
        exact = np.square(a-b).sum(1)*.5
        gap = float(np.max(np.abs(exact-error[rows])))
        assert gap < 1.e-6, gap
        return gap

    def reverse(self, cap, checkpoint=lambda: None):
        if type(cap) is not int or not 2 <= cap <= self.n:
            raise ValueError("invalid cap")
        active = list(range(self.n))
        deleted, history = [], []
        expect = np.zeros(len(self.x))
        while len(active) > cap:
            checkpoint()
            chosen, err, trials = self.evaluate(active, trial=True)
            assert np.array_equal(err, expect)
            gap = self.direct(active, chosen, err)
            totals = [float(trials[:, j].copy().sum()) for j in active]
            pos = int(np.argmin(totals))
            d = active[pos]
            history.append(dict(active=active.copy(), costs=totals, removed=d,
                                sum_error=float(err.sum()), direct_gap=gap))
            expect = trials[:, d]
            active.remove(d)
            deleted.append(d)
        chosen, err, _ = self.evaluate(active)
        assert np.array_equal(err, expect)
        self.direct(active, chosen, err)
        return active + deleted[::-1], history

    def metrics(self, ids):
        chosen, err, _ = self.evaluate(ids)
        full = self.lists[:, :K]
        order_hits = (full == chosen).sum(1)
        # A retained member of the original top ten stays in the top ten on the fixed matrix.
        keep = np.zeros(self.n, dtype=bool)
        keep[ids] = True
        retained = keep[full//self.cells].sum(1)
        assert np.array_equal(retained, (full[:, :, None] == chosen[:, None, :]).any(-1).sum(1))
        assert retained.sum() == self.votes[ids].sum() <= self.votes[self.order[:len(ids)]].sum()
        original = self.nearest.min(axis=1)
        reduced = self.nearest[:, ids].min(axis=1)
        assert np.array_equal(_dist(self.g[self.q, chosen[:, 0]]), reduced)
        assert np.all(reduced >= original)
        def second(v):
            return np.partition(v.reshape(self.n, self.cells), -2, axis=1)[:, -2].astype(np.float64)
        delta = reduced.astype(np.float64) - original
        peak = second(reduced)-second(original)
        return dict(rows=len(chosen), slots=len(chosen)*K, retained=int(retained.sum()),
                    same_rank=int(order_hits.sum()), first_same=int((full[:, 0]==chosen[:, 0]).sum()),
                    all_ten=int((retained == K).sum()), none_ten=int((retained == 0).sum()),
                    mean_error=float(err.mean()), p95_error=float(np.percentile(err, 95)),
                    max_error=float(err.max()), direct_gap=self.direct(ids, chosen, err),
                    unchanged=int((delta == 0).sum()), mean_excess=float(delta.mean()),
                    mean_second_excess=float(peak.mean()), max_second_excess=float(peak.max()),
                    slots_sha=_sha(chosen))


def binding(raw, ids, order):
    from runio import sha_tensor
    n = len(ids)
    assert raw.dtype == torch.bfloat16 and raw.shape == (n*CELLS, WIDTH)
    assert sorted(order) == list(range(n)) and n >= CAP
    indices = sorted(order[:CAP])
    pos = torch.arange(n*CELLS, dtype=torch.long, device="cpu").view(n, CELLS)[indices].flatten()
    subset = raw.index_select(0, pos)
    assert torch.equal(subset, torch.cat([raw[i*CELLS:(i+1)*CELLS] for i in indices]))
    return dict(order=order, indices=indices, ids_sha=digest([ids[i] for i in indices]),
                positions_sha=sha_tensor(pos), merger_sha=sha_tensor(subset), raw_bytes=subset.nbytes)


def analyze(name, group, record, previous, checkpoint):
    from frontend import unit_rows
    from bank.router import EPS as old_eps, NEIGHBORS
    from e007.features import MERGER_BLOCK
    from runio import sha_tensor
    from safetensors import safe_open
    assert K == NEIGHBORS and EPS == old_eps
    folder = R/"bank"/name
    assert sha(folder/"verified.json") == record["stamp"]
    verified = get(folder/"verified.json")
    assert verified["product"] == name and verified["files"] == record["files"]
    ids = [r["id"] for r in group]
    assert all(r["role"] == "support" and r["official"] == "train" and not r["label"] for r in group)
    assert len({r["group_id"] for r in group}) == len(ids)
    n = len(ids)
    assert n == len(set(ids)) == record["images"] == previous["n"]
    assert n == (12 if name == "MVTec/toothbrush" else 32)
    assert ids == [r["id"] for r in verified["refs"]] and digest(ids) == previous["ordered_id_hash"]
    assert [r["sha256"] for r in group] == [r["image"] for r in verified["refs"]]
    assert sha(folder/"normal.npy") == record["normal"]
    assert sha(folder/"loo_pairs.npy") == record["files"]["loo_pairs.npy"]["sha"]
    pairs = np.load(folder/"loo_pairs.npy", allow_pickle=False)
    normal = np.load(folder/"normal.npy", allow_pickle=False)[:, 0]
    assert pairs.dtype == np.float32 and pairs.shape == (n, n, CELLS)
    assert np.array_equal(pairs.min(1), normal)
    orders = {m: plan(pairs, ids, m, seed=42).tolist() for m in METHODS[:2]}
    assert all(orders[m] == previous["methods"][m]["order"] for m in orders)
    with safe_open(folder/"bank.safetensors", framework="pt", device="cpu") as bank:
        raw = bank.get_tensor("merger")
        assert raw.dtype == torch.bfloat16 and raw.shape == (n*CELLS, WIDTH) and raw.is_contiguous()
        merger_sha = sha_tensor(raw)
        assert merger_sha == verified["fields"]["merger"]["sha"]
        for image, ref in zip(raw.split(CELLS), verified["refs"], strict=True):
            assert sha_tensor(image) == ref["visual_hash"]
        geometry = Geometry(unit_rows(raw))
        assert geometry.threads == 4
        # Compare donor-wise minima only on off-diagonal image pairs. D71 never ranks GPU distances.
        by_image = geometry.nearest.reshape(n, CELLS, n).transpose(0, 2, 1)
        off = ~np.eye(n, dtype=bool)
        gap = np.abs(by_image[off].astype(np.float64)-pairs[off])
        assert np.isfinite(gap).all()
        orders["identity"] = geometry.order
        orders["direction"], history = geometry.reverse(CAP, checkpoint)
        methods, table = {}, []
        dataset, product = name.split("/", 1)
        for mode in METHODS:
            bound = binding(raw, ids, orders[mode])
            indices = bound["indices"]
            metric = geometry.metrics(indices)
            # Keep the historical per-reference minima separate from the CPU fixed-matrix proxy.
            reference = pairs[:, indices].copy()
            for col, donor in enumerate(indices):
                reference[donor, col] = np.inf
            reference = reference.min(1)
            assert np.all(reference >= normal)
            metric.update(r00_unchanged=int((reference == normal).sum()),
                          r00_mean_excess=float((reference.astype(np.float64)-normal).mean()),
                          r00_max_gap=float(np.max(np.abs(reference.astype(np.float64)-by_image[:, indices].min(1)))))
            methods[mode] = dict(**bound, metrics=metric)
            table.append(dict(dataset=dataset, product=product, method=mode, n=n, cap=CAP,
                              raw_bytes=bound["raw_bytes"], **metric))
        assert methods["identity"]["metrics"]["retained"] == sum(sorted(geometry.votes.tolist())[-CAP:])
        assert np.isclose(history[-1]["costs"][history[-1]["active"].index(history[-1]["removed"])],
                          methods["direction"]["metrics"]["mean_error"]*len(raw), rtol=1.e-14, atol=1.e-14)
        item = dict(n=n, ordered_id_hash=digest(ids), stamp=record["stamp"], merger_sha=merger_sha,
                    methods=methods, votes=geometry.votes.tolist(), deletions=history,
                    r00_pair_max_gap=float(gap.max()), r00_pair_mean_gap=float(gap.mean()),
                    r00_pair_changed=int(np.count_nonzero(gap)), r00_pair_count=int(gap.size),
                    top_sha=_sha(geometry.lists[:, :K]), ranking_sha=_sha(geometry.lists),
                    omp_threads=geometry.threads, normalization_block=MERGER_BLOCK)
    return item, table


def main(file):
    from runio import grouped, rows
    from study import check_stop, info, path_for, manifest
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and not torch.cuda.is_initialized()
    torch.set_num_threads(4)
    state, cfg = get(file), config()
    assert state["run_id"] == file.parent.name and state["name"] == "D71"
    assert all(state["config"][k] == v for k, v in cfg.items() if k != "code")
    assert set(cfg["code"]) <= set(state["config"]["code"])
    assert all(sha(E/k) == v for k, v in state["code"].items())
    parent, frozen, verified, _ = info("R00a1")
    d01, study, previous, _ = info("D01")
    orders = path_for("D01", "out/orders.json")
    assert orders.parent.parent == d01 and state["parents"] == [parent.name, d01.name]
    assert state["receipts"] == dict(R00a1=verified["receipt"], D01=previous["receipt"])
    assert study["parents"] == [parent.name] and study["receipts"] == {"R00a1": verified["receipt"]}
    assert study["config"]["seed"] == 42 and study["config"]["methods"] == list(METHODS[:2])
    assert state["samples"] == frozen["samples"] == study["samples"] == {"support": sha(manifest("support"))}
    assert sha(parent/"products.json") == get(parent/"review.json")["details"]["banks"]
    groups, index, original = grouped(rows(["support"])), get(parent/"products.json"), get(orders)
    assert len(groups) == 27 and groups.keys() == index.keys() == original.keys() and sum(map(len, groups.values())) == 844
    so_sha = sha(LIB)
    native()
    products, data = {}, []
    with torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
        for name, group in groups.items():
            check_stop()
            item, table = analyze(name, group, index[name], original[name], check_stop)
            products[name] = item
            data.extend(table)
            print(name, item["n"], item["r00_pair_max_gap"], [r["mean_error"] for r in table], flush=True)
    import bank.router
    import e007.features
    assert not torch.cuda.is_initialized() and torch.get_num_threads() == 4
    assert len(data) == len(groups)*len(METHODS) and sha(LIB) == so_sha
    root = file.parent/"out"
    root.mkdir()
    put(root/"orders.json", products, new=True)
    assert get(root/"orders.json") == products
    with (root/"products.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    put(root/"summary.json", dict(name="D71", methods=METHODS, cap=CAP, neighbors=K, images=844,
        products=len(products), rows=844*CELLS, seed=42, device="cpu", threads=torch.get_num_threads(),
        omp_threads=sorted({r["omp_threads"] for r in products.values()}),
        geometry="BF16 -> unit_rows FP32 -> FP64 lower Gram mirrored -> FP32 similarity -> clip -> FP32 distance",
        objective="FP64 sum of 1 - cosine of ten-row residuals vs full LOO, fallback to x below 1e-8",
        max_direct_gap=max(r["direct_gap"] for r in data),
        max_r00_pair_gap=max(r["r00_pair_max_gap"] for r in products.values()),
        d01_sha=sha(orders), orders_sha=sha(root/"orders.json"), binary=so_sha, flags=FLAGS,
        sources=state["code"], upstream={m.__name__:sha(m.__file__) for m in
                                         (bank.router, e007.features, e007.common)}), new=True)
    put(root/"audit.json", dict(inputs=state["receipts"], samples=state["samples"],
        outputs={p.name:sha(p) for p in root.iterdir()}), new=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--build"]:
        build()
    else:
        main(Path(sys.argv[1]))

"""Offline only. Recover FP64 endpoint scores, FR/FO differences and exact raw traces."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import math
import numpy as np
from common_eff import *
from common6 import verify_entry
from history6 import Archive
from contract6 import read_row, unpack

sys.path.insert(0, str(X / "coverage_choice"))
from cc_features import F155, RELEASES

F155_STAMP = "082c298839c0f145fc23753b0698f228fa0674d445b987ae46aced7a23239a91"
ENDS = ("D", *ACTIONS)


def tag(d, ph):
    return ph if ph == "dev" else ph + "-" + d


@lru_cache(None)
def indexes(d, ph):
    name = tag(d, ph)
    q = cohort(d, ph)[1]
    parent, child = run_dir(name), run_dir("extra-" + name)
    origin = R / "extension/manifest.json"
    assert hashfile(origin) == F155
    manifest = load(origin)
    assert digest(manifest["spec"]) == manifest["stamp"] == F155_STAMP
    assert hashfile(parent / "accepted.json") == manifest["spec"]["prior"][name]
    if ph != "dev":
        assert hashfile(child / "accepted.json") == RELEASES["extra-" + name]
    a, b = (load(v / "accepted.json") for v in (parent, child))
    assert b["experiment"] == F155_STAMP and b["parent"] == parent.name
    assert a["stamp"] == load(HISTORIC)["inference_sha256"]
    raw = []
    for folder, rec in [(parent, a), (child, b)]:
        assert rec["order"] == keyset(q) and rec["run"] == folder.name
        assert hashfile(folder / "index.json") == rec["index_sha256"]
        assert hashfile(folder / "scores.npy") == rec["scores_sha256"]
        ix = load(folder / "index.json")
        assert len(ix) == len(q) and set(ix) == {s["id"] for s in q}
        x = np.load(folder / "scores.npy", mmap_mode="r", allow_pickle=False)
        assert x.dtype == np.float64 and x.shape == (len(q), len(rec["arms"]))
        raw.append((ix, x, rec["arms"]))
    left, right = raw
    assert left[2] == right[2][:len(left[2])] and np.array_equal(left[1], right[1][:, :len(left[2])])
    scores = right[1][:, [right[2].index(name) for name in ENDS]]
    assert np.isfinite(scores).all()
    return left[0], right[0], scores


def original(sample, history):
    sid, d, ph = sample["id"], sample["source"], sample["split"]
    ia, ib, _ = indexes(d, ph)
    previous = history.get(sample)
    base = read_row(ia[sid])
    crossed = read_row(ib[sid])
    for x in (base, crossed):
        assert (x["id"], x["source"], x["category"], x["group_id"], x["image"], x["split"]) == (
            sid, d, sample["category"], sample["group_id"], sample["sha256"], ph)
        assert x["mapping"] == previous["mapping"] and x["bank"] == previous["bank"]
    assert base["library"] == crossed["library"] and crossed["parent_row"] == ia[sid]["sha"]
    assert base["run"] == crossed["parent_run"] and base["previous"] == previous["run"]
    assert base["stamp"] == load_stamp() and crossed["experiment"] == F155_STAMP
    rec = {"D": previous["arms"]["D"], "A5_side_3": base["outputs"]["A5_side_3"]}
    rec.update({a: crossed["outputs"][a] for a in ACTIONS if a.startswith("X_")})
    for key, r in rec.items():
        verify_entry(r, 576 if key == "D" else 192)
        assert all(math.isfinite(r[k]) for k in ("yes", "no", "s")) and r["s"] == r["yes"] - r["no"]
    return rec, base, crossed


@lru_cache(None)
def load_stamp():
    return load(HISTORIC)["inference_sha256"]


def check_group(arg):
    folder, d, ph = arg
    t0 = time()
    name = tag(d, ph)
    hist = Archive()
    q = cohort(d, ph)[1]
    assert keyset(q) == hist.audit["stages"][name]["inputs"]
    ia, ib, scores = indexes(d, ph)
    ad = R / "extension/adaptive/maps" / name
    receipt_ = load(ad / "receipt.json")
    assert receipt_["keys"] == keyset(q) and hashfile(ad / "input.npy") == receipt_["input_sha256"]
    assert receipt_["parent"] == hashfile(run_dir(name) / "accepted.json")
    assert receipt_["sources"] == hashfile(X / "adaptive/cache_maps.py")
    assert receipt_["maps"][:4] == ["a0", "a2_block8", "a2_block16", "a2_block24"]
    maps = np.load(ad / "input.npy", mmap_mode="r")
    assert maps.shape == (len(q), 5, 576) and maps.dtype == np.float32
    differences = np.empty((len(q), 2), np.int16)
    raw_scores = np.empty_like(scores)
    for i, sample in enumerate(q):
        rec, base, _ = original(sample, hist)
        for j, key in enumerate(receipt_["maps"][:4]):
            assert np.array_equal(unpack(base["signals"][key]), maps[i, j])
        fr = rec["X_OO_8_FR"]["selection_order"]
        fo = rec["X_OO_8_FO"]["selection_order"]
        differences[i] = [len(set(fr[:k]) - set(fo[:k])) for k in (41, 178)]
        raw_scores[i] = [rec[a]["yes"] - rec[a]["no"] for a in ENDS]
        if i % 1000 == 0:
            print("raw", name, i, len(q), round(time()-t0, 2), flush=True)
    assert np.array_equal(raw_scores.view(np.uint64), scores.view(np.uint64))
    path = folder / (name + ".npz")
    np.savez(path, scores=raw_scores, prefix=differences)
    evidence = [ref(ad / "receipt.json"), ref(ad / "input.npy")]
    for root in (run_dir(name), run_dir("extra-" + name)):
        evidence.extend(ref(root / f) for f in ("accepted.json", "index.json", "scores.npy"))
    print("raw verified", name, len(q), time()-t0, flush=True)
    return dict(name=name, images=len(q), rows=raw_scores.size, keyset=keyset(q), private=ref(path),
                sources=evidence, seconds=time()-t0, dense=hist.audit["stages"][name]["parent"])


if __name__ == "__main__":
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    begin = time()
    folder = U / "historical" / run_id()
    folder.mkdir(parents=True)
    src = source_check(X / "coverage_choice/cc_features.py")
    audit = Archive(validate=True)
    signed = load(R / "manifest/science.json")
    assert hashfile(run_dir("history") / "accepted.json") == signed["spec"]["history"]["history"]
    assert signed["stamp"] == load_stamp() == digest(signed["spec"])
    audit.conn.close()
    with ProcessPoolExecutor(4) as pool:
        jobs = [(folder, d, ph) for ph in ("cal", "test") for d in DS] + [(folder, "KSDD2", "dev")]
        checked = list(pool.map(check_group, jobs))
    assert sum(r["images"] for r in checked) == 17030
    receipt(U / "historical.json", dict(began=begin, seconds=time()-begin, raw=checked,
            F155=ref(R / "extension/manifest.json"), E005=ref(run_dir("history") / "accepted.json"),
            E005_db=ref(audit.path / "history.sqlite"), source=src, script=ref(__file__),
            columns=ENDS, status="verified"))

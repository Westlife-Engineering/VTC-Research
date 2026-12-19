"""Recheck source bytes, upstream modifications, roles, all RGBs, raw banks and E004 order."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from common_eff import *
import inputs6


def verify_file(record, path=None):
    actual = ref(path or path_of(record))
    require(all(actual[k] == record[k] for k in ("bytes", "sha256")), str(actual))
    return actual


def timing(lock):
    import cohort as c
    import timing_health as th
    assert hashfile(TIMER) == TIME_SHA
    # E004 stored these two read-only paths in its own run tree.
    th.SAMPLE, th.LOCK = TIMER, Path(lock["path"])
    frozen = th.frozen_cohort()["defect"]
    timed, warm = [], []
    for d, n, nw in (("MVTec", 17, 2), ("VisA", 17, 2), ("KSDD2", 16, 1)):
        rows = cohort(d, "test")[1]
        for y in (0, 1):
            b = c.sample([s for s in rows if s["gold"] == y], n + nw)
            timed.extend(b[:n])
            warm.extend(b[n:])
    assert c.organize(timed) == frozen["timed"] and c.organize(warm) == frozen["warm"]
    assert len({s["id"] for s in timed + warm}) == 110
    return frozen


def upstream(meta, folder):
    import torch, transformers
    assert torch.__version__ == "2.4.1+cu121" and transformers.__version__ == "4.49.0"
    assert not os.environ["CUDA_VISIBLE_DEVICES"] and hashfile(p.LOCK) == p.LOCK_SHA
    assert hashfile(SNAP / "sha256.txt") == load(SNAP / "accepted.json")["sha256"]
    command("sha256sum", "-c", "--quiet", "sha256.txt", cwd=SNAP)
    src = Path(os.environ["SRC"])
    assert command("git", "rev-parse", "HEAD", cwd=src) == meta["s2prune"]["revision"] == S2_REV
    for name, args, root in (("upstream.diff", ["git", "diff", "--binary"], src),
                             ("pip-freeze.txt", [sys.executable, "-m", "pip", "freeze"], ROOT)):
        raw = subprocess.check_output(args, cwd=root)
        (folder / name).write_bytes(raw)
        assert raw == (SNAP / name).read_bytes(), name
    assert hashfile(folder / "upstream.diff") == meta["s2prune"]["patch"]["sha256"]
    audit = load(SNAP / "preflight.json")
    assert audit["code"] == p.version()
    assert hashfile(SNAP / "shared/engine.py") == ENGINE
    assert hashfile(V / "inputs/backend-protocol.json") == "1380993af70bb7a4287ca1bdf94d737dbe9d014cea2c0bc54f9b70a65830e698"
    model = meta["models"]["7B"]
    assert model["revision"] == REV and model["shards"] == 5
    files = {}
    for path, h in audit["files"].items():
        files[path] = ref(path)
        require(files[path]["sha256"] == h, "source or weight drift " + path)
    weights = Path(os.environ["DATA"]) / "Qwen2.5-VL-7B-Instruct"
    for root, fields in ((weights, model["files"]), (src / "s2prune", meta["s2prune"]["files"])):
        for f, expected in fields.items():
            rec = files[str(root / f)]
            assert all(rec[k] == expected[k] for k in ("bytes", "sha256"))
    index = load(weights / "model.safetensors.index.json")
    shards = sorted(set(index["weight_map"].values()))
    assert len(shards) == 5 and all(s in model["files"] for s in shards)
    assert len(index["weight_map"]) == model["tensor_count"]
    print("model, upstream, SDPA snapshot", len(files), time())
    return dict(files=files, revision=REV, s2=S2_REV, shards=shards, engine=ENGINE,
                packages=ref(folder / "pip-freeze.txt"), patch=ref(folder / "upstream.diff"),
                torch=torch.__version__, transformers=transformers.__version__)


def banks():
    lock = load(R / "manifest/science.json")
    assert lock["stamp"] == digest(lock["spec"]) == load(HISTORIC)["inference_sha256"]
    assert lock["spec"]["weights"]["merge_chunk"] == 2048 and lock["spec"]["weights"]["patch_chunk"] == 4608
    for path, h in lock["spec"]["files"].items():
        assert hashfile(HERE / path) == h
    members = guard_path("banks")
    deck = {}
    for path, (size, h) in members.items():
        actual = R / path
        assert actual.stat().st_size == size and hashfile(actual) == h
        if not path.endswith("/bank.json"):
            continue
        info = load(actual)
        d, c = info["dataset"], info["product"]
        refs = cohort(d, "cal")[0][c]
        assert keyset(refs) == info["keyset"] and info["protocol"] == lock["stamp"]
        assert [s["id"] for s in refs] == [x["id"] for x in info["order"]]
        assert [s["group_id"] for s in refs] == [x["group_id"] for x in info["order"]]
        assert [s["sha256"] for s in refs] == [x["image"] for x in info["order"]]
        assert info["revision"] == REV and info["engine"] == ENGINE
        tensorfile = actual.with_name("bank.safetensors")
        assert members[str(tensorfile.relative_to(R))] == [info["size"], info["sha256"]]
        assert d + "/" + c not in deck
        use = ["layer8", "layer16", "layer24", "merger", "window3"]
        deck[d + "/" + c] = dict(file=str(tensorfile), info=ref(actual), n=len(refs),
                                 sha256=info["sha256"], bank=info["bank_hash"], size=info["size"],
                                 historic_s=info["timing"], keyset=info["keyset"],
                                 fields={k: info["tensors"][k] for k in use})
    assert len(deck) == 28 and sum(r["n"] for r in deck.values()) == 876
    print("banks", len(deck), time())
    return deck


def audit_roles(meta):
    previous = {(r["dataset"], r["role"]): r for r in csv_rows(p.HERE / "results/roles.csv")}
    owners = {key: {} for key in ("sha256", "group_id", "pixel_sha")}
    archives, roles, ids = {}, [], set()
    with ThreadPoolExecutor(6) as pool:
        for d in DS:
            m = meta["data"][d]
            archive = m["archive"]
            archives[d] = dict(archive=verify_file(archive), extraction=verify_file(archive["extraction"]),
                               revision=m["revision"], manifest=verify_file(m), splits=m["splits"],
                               audit=verify_file(m["extra"]["audit"]))
            for role in (["bank", "cal", "test", "dev"] if d == "KSDD2" else ["bank", "cal", "test"]):
                rows = inputs6.role(d, role)
                for s in rows:
                    assert s["id"] not in ids
                    ids.add(s["id"])
                    for key, known in owners.items():
                        owner = d, role, s["category"]
                        assert known.setdefault(s[key], owner) == owner
                _, report = inputs6.check_masks(d, role)
                prior = previous[d, role]
                assert report["identity_sha256"] == prior["identity_sha256"] and not report["support_disagreements"]
                assert sum(pool.map(inputs6.check_rgb, rows)) == len(rows) == int(prior["images"])
                roles.append(dict(report, keyset=keyset(rows)))
                print("validated", d, role, len(rows), time())
    assert len(ids) == 17906 and len(owners["group_id"]) == 17902
    return dict(archives=archives, roles=roles, n=len(ids), distinct={k: len(v) for k, v in owners.items()})


def main():
    start = time()
    directory = U / "checks" / run_id()
    directory.mkdir(parents=True)
    assert platform.node() == "gpu41" and hashfile(p.LOCK) == p.LOCK_SHA
    meta = load(p.LOCK)
    deps = [source_check(F / "PLAN.md", PLAN), source_check(HISTORIC)]
    deps += [source_check(E4 / f, E4_REV) for f in ("measure.py", "timing_health.py", "cohort.py", "segment_scope.py")]
    deps += [source_check(X / f) for f in ("cross_routes.cpp", "cross_routes.py", "grid.csv", "operations/choice.py",
                                        "peak_balance/pkb_grid.py", "gate_limits/rebuild.py")]
    deps += [source_check(HERE / f) for f in ("features6.py", "routes.py", "routes.cpp")]
    assert command("git", "rev-parse", PLAN + "^") == BASE
    print("verified sources", len(deps), time())
    static = upstream(meta, directory)
    images = timing(verify_file(meta["industrial_lock"]))
    stock = banks()
    datasets = audit_roles(meta)
    receipt(U / "assets.json", dict(start=start, private=str(directory), git=command("git", "rev-parse", "HEAD"),
            branch=command("git", "branch", "--show-current"), sources=deps, snapshot=static, banks=stock,
            data=datasets, timing=images, timing_sha=TIME_SHA, asset_lock=ref(p.LOCK),
            script=ref(__file__), seconds=time()-start))
    print("assets verified", time()-start)


if __name__ == "__main__":
    main()

from __future__ import annotations
import fcntl, gzip, os, sys, json, time, random, traceback, collections
from pathlib import Path
import torch
from shared.specs import *
from shared.engine import Engine, pixels, cpu, tensor_hash
from shared.parity import check
from shared.jobs import prepared, controls, arms_for


@lru_cache(None)
def table(d, split):
    a = prepared(d, split)
    if split in ("pilot", "probe"):
        controls(a)
    if d in IND:
        frozen = load(R / "inputs" / f"{d}.blocks.json")
        for s in a:
            s["blocks"] = frozen[s["id"]]
    items = {s["id"]: s for s in a}
    assert len(items) == len(a)
    return items


@torch.inference_mode()
def calculate(engine, s, task, source):
    im = pixels(s)
    d = s["source"]
    labels = arms_for(s, task["labels"])
    if task.get("prefix"):
        from shared.prefix import probe

        yield probe(engine, s, im)
        return
    if task["parity"]:
        for label in labels:
            yield check(engine, s, im, label)
        return
    by_key = collections.defaultdict(list)
    for label in labels:
        arm = spec(label)
        by_key[arm.key].append(arm)
    for key, arms in by_key.items():
        # Live, paired image/geometry, one model, sequential independent B1 decoders.
        # No attention or embedding files, and no reuse in latency measurements.
        x = pixels(source[s["wrong_id"]]) if key[1] == "wrong" else im
        p, meta, _ = engine.prepare(s, x, arms[0])
        if key[1] == "wrong":
            meta["wrong_id"] = s["wrong_id"]
        before = meta["visual_hash"]
        for a in arms:
            f, info = engine.prefill(s, p, a)
            result = engine.decode(f, s)
            del f
            out = dict(
                id=s["id"],
                source=d,
                group_id=s["group_id"],
                split=s["split"],
                scale=engine.scale,
                arm=a.label,
                k=a.k,
                n=a.n,
                image=s["sha256"],
                gold=field(s),
                mapping=meta,
                **info,
                **result,
            )
            if a.text == "shuffle":
                out["shuffled_id"] = s["shuffled_id"]
            if d == "TRODO":
                out["numeric"] = s["numeric"]
            yield cpu(out)
        assert tensor_hash(p.visual_tokens) == before and torch.equal(
            p.input_embeds[0, p.input_ids[0] == engine.model.config.image_token_id], p.visual_tokens
        )
        del p


def one(engine, task, run, attempt, config_sha, uuid):
    key = task["name"]
    folder = run / "outputs"
    marker = folder / (key + ".done")
    if marker.exists():
        return False
    with (folder / (key + ".lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        if marker.exists():
            return False
        started = time.time()
        print("job", started, key, len(task["ids"]), flush=True)
        torch.cuda.reset_peak_memory_stats()
        partial = attempt / (key + f".{os.getpid()}.partial")
        dest = folder / (key + ".jsonl.gz")
        source = table(task["source"], task["split"])
        expected = []
        actual = []
        with gzip.open(partial, "wt", compresslevel=1) as fp:
            for i, sid in enumerate(task["ids"]):
                s = source[sid]
                labels = arms_for(s, task["labels"])
                expected.extend((sid, l) for l in labels)
                # Calculation is grouped by geometry. Serialize in manifest order
                # and keep the strict assertions against duplicated or missing arms.
                group = list(calculate(engine, s, task, source))
                keyed = {row["arm"]: row for row in group}
                assert len(keyed) == len(group) == len(labels) and set(keyed) == set(labels)
                for label in labels:
                    row = keyed[label]
                    actual.append((row["id"], row["arm"]))
                    fp.write(
                        json.dumps(row, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
                        + "\n"
                    )
                fp.flush()
                print(
                    "progress",
                    time.time(),
                    key,
                    i + 1,
                    len(actual),
                    sid,
                    torch.cuda.max_memory_allocated(),
                    flush=True,
                )
        assert actual == expected and len(set(actual)) == len(actual) == task["predictions"]
        with gzip.open(partial, "rt") as fp:
            ids = [(r["id"], r["arm"]) for r in map(json.loads, fp)]
        assert ids == expected
        if dest.exists():
            raise RuntimeError(f"Unaccepted file at {dest}")
        partial.replace(dest)
        atomic(
            marker,
            dict(
                key=key,
                sha=digest(dest),
                bytes=dest.stat().st_size,
                config=config_sha,
                count=len(actual),
                start=started,
                end=time.time(),
                uuid=uuid,
                pid=os.getpid(),
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
                attempt=attempt.name,
            ),
        )
        print("done", key, time.time(), flush=True)
        return True


def main():
    run, attempt = map(Path, sys.argv[1:3])
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    cfg = load(run / "config.json")
    cfg_hash = digest(run / "config.json")
    assert cfg_hash == os.environ["CONFIG_LOCK"]
    assert Path(__file__).resolve().parent == run / "snapshot/shared"
    for rel, h in cfg["files"].items():
        assert digest(R / rel) == h, rel
    for rel, h in cfg["code"].items():
        assert digest(run / "snapshot" / rel) == h
    assert torch.cuda.device_count() == 1
    if cfg.get("peer"):
        from shared.peer import PeerEngine

        engine = PeerEngine(cfg["scale"], cfg["peer"])
    else:
        engine = Engine(cfg["scale"])
    for task in cfg["jobs"]:
        if (run / "cancel").exists():
            break
        if time.time() > cfg["deadline"] - 600:
            break
        one(engine, task, run, attempt, cfg_hash, uuid)
    print("finished", time.time(), flush=True)


if __name__ == "__main__":
    main()

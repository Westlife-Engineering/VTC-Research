"""Independent CPU readback and replay of the release scorers."""

from shared.public_stats import *
from transformers import AutoTokenizer
import gzip, time, sys, csv
from s2prune import data, metrics


def histories(d, k):
    if d == "MMBench":
        (p,) = Path(os.environ["HIST"]).glob(f"s-{k}/attempt-*/output/per_sample.csv")
    elif d == "POPE":
        p = Path(os.environ["LT"]) / f"followup/quality/{k}/per_sample.csv"
    records = read(p)
    lut = {r["sample_id"]: r for r in records}
    assert len(lut) == len(records)
    return p, lut


def main():
    run = Path(os.environ["P1"])
    cfg = load(run / "config.json")
    sig = digest(run / "config.json")
    assert cfg["model"] == REV["7B"] and cfg["code"] == digest(run / "replay.py")
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    start = time.time()
    tok = AutoTokenizer.from_pretrained(MODELS["7B"], local_files_only=True)
    tables = [[], [], []]
    old = []
    drift = []
    summary = []
    rowscores = []
    paper = {"MMBench": 86.4, "POPE": 81.9, "TextVQA": 69.6}
    for d, h in cfg["inputs"].items():
        assert digest(manifest(d)) == h
        expected = load(manifest(d))
        cnt = {}
        seen = {}
        for ds, k in cfg["arms"]:
            if ds != d:
                continue
            path = run / "attempt-01"
            allrows = []
            for n in range(cfg["shards"]):
                ident = f"official-{d}-{k}-{n:02}"
                m = load(path / (ident + ".done"))
                f = path / (ident + ".jsonl.gz")
                assert m["config"] == sig and digest(f) == m["sha"]
                with gzip.open(f, "rt") as fp:
                    batch = list(map(json.loads, fp))
                ids = [s["id"] for s in expected if int(s["group_id"][:12], 16) % cfg["shards"] == n]
                assert len(ids) == m["count"] and [s["id"] for s in batch] == ids
                allrows += batch
            rows = aligned(allrows, expected)
            pilots = path / f"pilot-{d}-{k}-00.jsonl.gz"
            assert digest(pilots) == load(path / f"pilot-{d}-{k}-00.done")["sha"]
            with gzip.open(pilots, "rt") as fp:
                pilot = {r["id"]: r for r in map(json.loads, fp)}
            if d in ("MMBench", "POPE") and k in (576, 64):
                historical, cache = histories(d, k)
            diff = Counter()
            for s, r in zip(expected, rows, strict=True):
                idx = r["selected"]
                n = len(r["input_ids"])
                m = n - 576 + k
                assert r["source"] == d and r["budget"] == k and r["split"] == s["split"]
                assert idx == sorted(set(idx)) and 0 <= idx[0] <= idx[-1] < 576 and len(idx) == k
                assert r["layer_lengths"] == [n] + [m] * 27 and r["kv_rows"] == m
                assert r["grid"] == [[1, 48, 48]] and r["input_ids"].count(151655) == 576
                assert s["prompt"] == data.format_prompt(s, d, data.default_instruction(d))
                if k != 576:
                    assert (
                        len(r["region_budgets"]) == {64: 25, 192: 81}[k]
                        and sum(r["region_budgets"]) == k
                    )
                key = s["id"]
                a = (r["input_hash"], r["input_ids"])
                assert seen.setdefault(key, a) == a
                if key in pilot:
                    assert all(pilot[key][c] == r[c] for c in r if c != "check")
                assert (
                    tok.decode(r["generated_ids"][: r["nt"]], skip_special_tokens=True).strip()
                    == r["raw"]
                )
                rowscores.append(
                    dict(
                        source=d,
                        arm=k,
                        id=key,
                        group=s["group_id"],
                        final=r["final"],
                        score=r["score"],
                        nt=r["nt"],
                    )
                )
                if d in ("MMBench", "POPE") and k in (576, 64):
                    h0 = cache[key]
                    checks = {
                        "question": (s["question"], h0["question"]),
                        "gold": (r["gold"], h0["gold"]),
                        "raw": (r["raw"], h0["raw_answer"]),
                        "parsed": (r["final"], h0["final_answer"]),
                        "score": (r["score"], float(h0["score"])),
                        "indices": (idx, json.loads(h0["selected_indices"])),
                        "length": (r["nt"], int(h0["generated_tokens"])),
                    }
                    for key2, (x, y) in checks.items():
                        if x != y:
                            diff[key2] += 1
                            drift.append(dict(source=d, arm=k, id=key, field=key2, now=x, then=y))
            if d in ("MMBench", "POPE") and k in (576, 64):
                assert len(cache) == len(rows)
                old.append(
                    dict(
                        source=d,
                        arm=k,
                        n=len(rows),
                        differences=sum(diff.values()),
                        by_field=dict(diff),
                        sha=digest(historical),
                    )
                )
            summary.append(
                dict(
                    source=d,
                    arm=k,
                    n=len(rows),
                    pilot_overlap=len(pilot),
                    exact_pilot=len(pilot),
                    extra_argmax=sum(len(r["generated_ids"]) > 1024 for r in rows),
                    repeated=sum(len(r["generated_ids"]) > r["nt"] and r["nt"] < 1024 for r in rows),
                )
            )
            cnt[k] = rows
        for table, extra in zip(
            tables, summarize(d, expected, cnt, 576, {192: paper[d]})[:3], strict=True
        ):
            table.extend(extra)
        print(d, tables[0][-1], flush=True)
    assert len(rowscores) == 31987
    for name, tab in zip(
        ("public", "paired", "transitions", "historical", "checks", "drift", "per_item"),
        tables + [old, summary, drift, rowscores],
        strict=True,
    ):
        if tab:
            write(dest / (name + ".csv"), tab)
    print("historical", old, "elapsed", time.time() - start)


if __name__ == "__main__":
    main()

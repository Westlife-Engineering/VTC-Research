"""V3 training order audit. Compare each site before adaptation, not its learned update."""
from collections import Counter
import csv
import gzip
import json
import math
import sys

from . import exposure_audit as ea
from . import tune_audit as ta
from . import tune_extension as ext
from .records import ROOT, labels, read
from .score_io import check, FIELDS
from .tune_prefix import prefix, state_hash

PANELS = {
    "tune_random_384": "b118a785f2bd3fb4e3dddd9a43dd70b303eb07e80e7b767899734ab44d596de1",
    "tune_random_1536": "3f907ae9442769783430cf34374d8a6432de4c0bb9e497e8b52d5527a413a1e2",
    "tune_mixed_1536": "13dfc93d8a07eeda7d76285c0d97fd91d98ec143daedd37ced633b0ce87fc452",
    "tune": ta.LOCKS["tune"],
    "tune_plus_1536": ta.LOCKS["tune_plus_1536"]
}
CASES = {"V2-fresh": "tune_plus_1536", "V2-repeat": "tune", "V3-fresh": "tune_random_1536",
         "V3-repeat": "tune_random_384", "V3-mixed": "tune_mixed_1536"}


def training_panels(root):
    data = {}
    for k, v in PANELS.items():
        p = root/"manifests"/(k+".jsonl")
        check(ea.digest(p) == v, "tune manifest lock "+k)
        data[k] = [json.loads(r) for r in p.read_bytes().splitlines()]
    source = data["tune_plus_1536"]
    check(len(source) == len({s["group_id"] for s in source}) == 1536 and
          data["tune"] == source[:384] and
          all(s["role"] == s["support_role"] == "train" for s in source), "tune group set")
    for k, order in ext.orders().items():
        check(data[k] == [source[i] for i in order], "tune order "+k)
    for k, rows in data.items():
        for j in range(0, len(rows), 8):
            check(Counter(r["visibility"] for r in rows[j:j+8]) ==
                  Counter(visible=4, normal=2, invisible=2), "per-step class balance "+k)
    return data


def unadapted(item):
    """Before/after hashes are different quantities; keep all supplied pre-adapter evidence."""
    ref, query = item["slots"]
    check(len(ref["idx"]) == 16 and len(query["idx"]) == 64 and query["meta"]["name"] == "quad"
          and ref["meta"]["name"] == "pool" and
          all(len(h) == 64 for h in (ref["feature_sha256"], query["feature_sha256"],
                                     query["extra_sha256"], query["adapted_sha256"])), "visual layout")
    return state_hash([ref, {k:v for k,v in query.items() if k != "adapted_sha256"},
                       item["qids"], item["lengths"], item["supports"]])


def observe(d, tag, f, panels):
    c, result = ea.passed(d, "train")
    name = CASES[tag]
    rows = panels[name]
    ea.expect(c, label=tag+"-"+f, panels=[name], routes=["quad"], k=64, taps=[16], seed=42,
              deterministic=True, feature=f, attention="sdpa", precision="BF16 host / FP32 adapter",
              fields=list(FIELDS[:3]), objects_per_step=8, init_sha256=ta.A1, lr=0.001,
              manifests={str(ROOT/"manifests"/(name+".jsonl")):PANELS[name]})
    check(c.get("epochs", 1)*len(rows) == 1536, "exposure")
    ea.expect(result, step=192, total_steps=192, stream=ea.digest(d/"stream.json"),
              arch="m512+"+f, training_routes={"quad":1536})
    stream = read(d/"stream.json")
    out = {}
    check(len(stream) == 1536, "stream length")
    audit = read(d/"evidence.json")
    for file in ("step-00192.pt", "result.json", "stdout.log"):
        check(ea.digest(d/file) == audit[file]["sha256"], "final state "+file)
    with gzip.open(d/"inputs.jsonl.gz", "rt") as h:
        for j, (item, line) in enumerate(zip(stream, h, strict=True)):
            obs = json.loads(line)
            epoch, i = divmod(j, len(rows))
            r = rows[i]
            ea.expect(item, i=i, epoch=epoch, route="quad", k=64, view_id=r["view_id"],
                      supports=r["support_view_ids"][:1],
                      qids=[r["questions"][field]["question_id"] for field in FIELDS[:3]])
            ea.expect(obs, step=j//8, **item)
            check(len(obs["ce"]) == 3 and all(map(math.isfinite, obs["ce"])), "per-item CE")
            z = unadapted(obs)
            check(out.setdefault(item["view_id"], z) == z, "repeat changed visual inputs")
    check(len(out) == len(rows), "unique queries")
    sig = prefix(d)
    record = dict(feature=f, tag=tag, run=d.name, panel=name, unique=len(out),
                  raw=state_hash(out), stream=result["stream"], final=result["model_hash"], **sig)
    return out, record, sig


def confirm(records, raw):
    for key in ("init", "weights_0", "opt_0", "scheduler_0"):
        check(len({v[key] for v in records.values()}) == 1, "initialization mismatch "+key)
    for phase in ("V2", "V3"):
        check(records[phase+"-fresh"] == records[phase+"-repeat"], "shared 384 prefix "+phase)
    for k, values in raw.items():
        base = raw["V2-repeat" if k.endswith("repeat") else "V2-fresh"]
        check(values == base, "pre-adapter inputs "+k)
    check(raw["V2-repeat"].items() <= raw["V2-fresh"].items(), "tune subset")


def main():
    out = []
    data = training_panels(ROOT)
    for f in ("v_peak", "v_delta", "map"):
        cases = [t for t in CASES if t != "V3-mixed" or f != "map"]
        dirs = labels(*(t+"-"+f for t in cases))
        records, raw = {}, {}
        for t, d in zip(cases, dirs, strict=True):
            raw[t], r, records[t] = observe(d, t, f, data)
            out.append(r)
        confirm(records, raw)
    w = csv.DictWriter(sys.stdout, fieldnames=list(out[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(out)


if __name__ == "__main__":
    main()

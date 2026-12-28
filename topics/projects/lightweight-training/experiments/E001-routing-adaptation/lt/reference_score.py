"""CPU audit and matched E001 reference contrasts on one frozen design panel."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
import torch

from .score_compare import compare
from .score_io import FIELDS, check, load_manifest, unique_keys

MODEL = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
DATA = "6713deac4c5fb286c2139b2d674258a25af5ddde"
INIT = "5e35563b2de117fdc8aa43f92b421bf94690a0bef1c8dfd44f65bb26461fb871"
WEIGHTS = "7dcfc5863e2179e70d5b8db4e94f6c2f62d7940a0d81a03ba535681ba7cd94eb"
TOKENIZER = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
LOCKS = {
    "dev1": "688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc",
    "dev2": "b4ca7277a0595e98c3504deba7f00918db7f052e039119e5734786614c652eb6",
    "dev1_refswap": "aa4a020563617198f7ae91ca42fb3af6c9a308140138c5c9e68cadbea01279bb",
    "dev2_refswap": "6f5bd6f53388215e43ca8a4aa204387a69a2bce93ef071e2a37b6669a6e14845",
    "dev1_ref2027": "82047858ed21bde2a95b6276ad41e99d63ad29a9b12e3db122f719569e314945",
    "dev2_ref2027": "73fd36f7e83a27565210916e1a584c996049844a06a84be256484fab40bcde97",
}
MODES = {
    "A": ("", [0], [16]), "B": ("_refswap", [0], [16]),
    "AB8": ("", [0, 1], [8, 8]), "BA8": ("_refswap", [0, 1], [8, 8]),
    "AA8": ("", [0, 0], [8, 8]), "AB16": ("", [0, 1], [16, 16]),
    "C": ("_ref2027", [0], [16]), "CD8": ("_ref2027", [0, 1], [8, 8]),
}
ROUTES = ("wide", "global", "lf", "ub")
CONTRASTS = (("A", "B"), ("A", "AB8"), ("B", "BA8"), ("B", "AB8"),
             ("AB8", "BA8"), ("A", "AA8"), ("AA8", "AB8"),
             ("A", "AB16"), ("AB8", "AB16"), ("A", "C"), ("C", "CD8"), ("AB8", "CD8"))
SUPPORT = ("support_view_ids", "support_group_ids", "supports", "support_sha256s")
N = 192


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique_keys)


def read(path):
    return parse(path.read_bytes())


def expect(actual, where, **expected):
    for key, val in expected.items():
        check(key in actual and type(actual[key]) is type(val) and actual[key] == val,
              f"{where} mismatch in {key}")


def identify(c):
    expect(c, "config", action="eval", arch="m512", adapter="m512", init_sha256=INIT,
           model_revision=MODEL, dataset_revision=DATA, attention="sdpa", deterministic=True,
           precision="BF16 host / FP32 adapter", side=448, taps=[8, 16, 24], k=64,
           start=0, stride=1, stop=None, fields=list(FIELDS))
    check(not any(c.get(k) for k in ("feature", "route_k", "mass_base")), "unexpected intervention")
    check(all(type(v) is int for v in c["slots"] + c["ref_k"]), "noninteger support plan")
    for mode, (suffix, slots, kr) in MODES.items():
        if (c["panels"] == ["dev1" + suffix, "dev2" + suffix]
                and c["slots"] == slots and c["ref_k"] == kr):
            routes = c["routes"]
            extra = {"A": "r69-1s", "AB8": "r69-2s"}.get(mode)
            check(len(routes) == len(set(routes)) and
                  (set(routes) == set(ROUTES) or (extra and set(routes) == {*ROUTES, extra})),
                  f"{mode} routes")
            return mode
    raise ValueError("unregistered panel/slot combination")


def provenance(root, path):
    c = read(path / "config.json")
    mode = identify(c)
    expect(read(path / "exit.json"), mode, status="passed", rc=0)
    expect(read(path / "request.json"), mode, config_sha256=digest(path / "config.json"))
    manifests = {str(root / "manifests" / (name + ".jsonl")): LOCKS[name] for name in c["panels"]}
    check(c["manifests"] == manifests, f"{mode} manifest locks")
    src = Path(c["source_dir"])
    check(digest(src / "sha256.json") == c["source_hash"] and
          all(digest(src / p) == h for p, h in read(src / "sha256.json").items()), f"{mode} source")
    check(digest(Path(c["init"])) == INIT, f"{mode} checkpoint")
    per_panel = N * len(c["routes"])
    result = read(path / "result.json")
    expect(result, mode, complete=True, processed=N*2, items=N*2, weights=WEIGHTS,
           layouts=per_panel*2, predictions=per_panel*8, panels={n: per_panel*4 for n in c["panels"]})
    split = [f"panel-{n}.jsonl" for n in c["panels"]]
    check((path / "pred.jsonl").read_bytes() == b"".join((path / f).read_bytes() for f in split),
          f"{mode} panel split")
    hashes = {f: digest(path / f) for f in ["config.json", "request.json", "result.json", "exit.json",
                                            "layouts.jsonl.gz", "pred.jsonl", *split]}
    evidence = path / "evidence.json"
    if evidence.exists():
        receipt = read(evidence)
        for f, h in hashes.items():
            expect(receipt[f], f, sha256=h, size=(path / f).stat().st_size)
        hashes[evidence.name] = digest(evidence)
    return mode, c, dict(path=str(path), label=c["label"], source_hash=c["source_hash"],
                         env_hash=c["env_hash"], seed=c["seed"], hashes=hashes,
                         excluded_routes=sorted(set(c["routes"]) - set(ROUTES)))


def panels(root, dev):
    for name, h in LOCKS.items():
        check(digest(root / "manifests" / (name + ".jsonl")) == h, f"{name} manifest hash")
    banks = {}
    for suffix in ("", "_refswap", "_ref2027"):
        name = dev + suffix
        # Both bank entries must be distinct. The actual slots are checked independently below.
        rows, qs, meta = load_manifest(root / "manifests" / (name + ".jsonl"), FIELDS, [], shot=2)
        expect(meta, name, groups=N, views=N, objects=N, questions=N*4, role="design",
               scope="per-camera", support_seed=2027 if suffix == "_ref2027" else 42)
        if not suffix:
            lookup = qs
        for i, row in enumerate(rows):
            check(row["support_role"] == "bank" and tuple(row["questions"]) == FIELDS
                  and len(set(row["support_sha256s"])) == 2, f"{name} reference/question lock")
            if suffix:
                base = banks[""][i]
                expect(row, name, control=name, question_seed=42, version="lt-reference-v1",
                       **{k: v for k, v in base.items() if k not in (*SUPPORT, "version", "seed")})
                if suffix == "_refswap":
                    check(all(row[k] == base[k][::-1] for k in SUPPORT), f"{name} reversal")
        banks[suffix] = rows
    return banks, lookup


@lru_cache(maxsize=4096)
def sequence(tok, prompt, shot):
    image = "<|vision_start|><|image_pad|><|vision_end|>"
    refs = ("Normal reference:\n" + image if shot == 1 else
            "Normal reference 1:\n" + image + "\nNormal reference 2:\n" + image)
    text = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
            + refs + "\nInspection image:\n" + image + "\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n")
    ids = tok.encode(text, add_special_tokens=False).ids
    offsets = [i for i, token in enumerate(ids) if token == 151655]
    check(len(offsets) == shot + 1, "image placeholders")
    return offsets, len(ids)


def position(seq, slots):
    offsets, size = seq
    parts, start = [], 0
    check(len(slots) == len(offsets), "slot count")
    for i, offset in enumerate([*offsets, size]):
        # Each native image advances the M-RoPE text counter by 16, even after selection.
        parts.append(np.tile(np.arange(start, offset) + 15*i, (3, 1)))
        if i < len(slots):
            idx = np.asarray(slots[i]["idx"])
            parts.append(np.stack([0*idx, idx//16, idx%16]) + offset + 15*i)
        start = offset + 1
    pos = np.concatenate(parts, axis=1).astype("<i8")
    return sha256(pos.tobytes()).hexdigest(), pos.shape[1]


def cached(root, vid, sha):
    key = dict(view=vid, sha256=sha, model=MODEL, image_processor="RGB+PIL-bicubic-square-v1",
               side=448, precision="bf16", backend="sdpa", batch=1, taps=[8, 16, 24], merger="native",
               layout="window-inverse-once-v1", pillow="10.4.0", transformers="4.49.0", torch="2.4.1+cu121")
    ident = sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    data = torch.load(root / "cache/vision-448" / (ident + ".pt"), map_location="cpu",
                      weights_only=True, mmap=True)
    expect(data, vid, id=ident, key=key)
    z = data["data"]["z"]
    check(z.dtype == torch.bfloat16 and tuple(z.shape) == (256, 3584), f"{vid} merger")
    return z


def signature(z):
    return sha256(z.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@lru_cache(maxsize=1024)
def pool(root, vid, sha, k):
    height = 64 // k
    groups = [[16*y+x for y in range(i, i+height) for x in range(j, j+4)]
              for i in range(0, 16, height) for j in range(0, 16, 4)]
    values = cached(root, vid, sha)[torch.tensor(groups)].float().mean(1).bfloat16()
    return dict(idx=[g[0] for g in groups], sources=groups, feature_sha256=signature(values),
                meta=dict(name="pool", hw=[16, 16], grid=[k//4, 4], k=k))


def layout(t, route, row, number, refs, z):
    expect(t, route, id=number, view_id=row["view_id"], route=route)
    check(len(t["positions"]) == 4 and t["slots"][:-1] == refs, f"{route} reference layout {number}")
    query = t["slots"][-1]
    expect(query["meta"], route, name=route, hw=[16, 16], k=64)
    check(set(query) == {"idx", "sources", "feature_sha256", "meta"}, f"{route} query payload")
    if route in ("lf", "ub") or route.startswith("r69-"):
        expect(query["meta"], route, shot=len(refs))
        if route in ("lf", "ub"):
            expect(query["meta"], route, branch=route)
    idx = query["idx"]
    check(len(idx) == 64 and all(type(i) is int and 0 <= i < 256 for i in idx)
          and idx == sorted(set(idx)) and query["sources"] == [[i] for i in idx], f"{route} indices")
    check(query["feature_sha256"] == signature(z[idx]), f"{route} query features {number}")
    return tuple(idx)


def prediction(tok, p, row, field, run, mode, route, t, j, vocab_size=None):
    if vocab_size is None:
        vocab_size = tok.get_vocab_size()
    q = row["questions"][field]
    _, slots, kr = MODES[mode]
    refs = [row["support_view_ids"][i] for i in slots]
    pos, length = position(sequence(tok, q["prompt"], len(slots)), t["slots"])
    qid = q["question_id"]
    check(pos == t["positions"][j], f"{mode}/{route} {qid} M-RoPE")
    expect(p, f"{mode}/{route} {qid}", run_id=run, object_id=row["object_id"], group_id=row["group_id"],
           view_id=row["view_id"], question_id=qid, field=field, support_view_ids=refs, route=route,
           adapter="m512", kq=64, kr=kr, kextra=0, length=length, layout_id=t["id"], target=q["target"],
           option_order=[q["option_ids"][letter] for letter in q["letters"]],
           prompt_sha256=sha256(q["prompt"].encode()).hexdigest())
    check(len(set(refs)) == len(set(slots)) and all(type(k) is int for k in p["kr"]), f"{qid} slots")
    values = p["logits"]
    check(type(p["first_id"]) is int and 0 <= p["first_id"] < vocab_size
          and tok.decode([p["first_id"]], skip_special_tokens=False) == p["pred"]
          and isinstance(values, list) and len(values) == len(q["letters"])
          and all(type(v) in (int, float) and math.isfinite(v) for v in values), f"{qid} prediction")
    return qid


def audit(root, dev, tok, banks, runs):
    # get_vocab_size builds a large table in this tokenizer. The vocabulary is immutable here.
    vocab_size = tok.get_vocab_size()
    arms, layouts, info = {}, {}, {}
    registered = {}
    for path in runs:
        mode, c, details = provenance(root, path)
        check(mode not in registered, f"duplicate {mode}")
        registered[mode] = (path, c)
        info[mode] = details
    check(registered.keys() == MODES.keys(), "need all eight modes")
    query = {r["view_id"]: cached(root, r["view_id"], r["image_sha256"]) for r in banks[""]}
    for mode, (suffix, slots, kr) in MODES.items():
        path, c = registered[mode]
        panel = dev + suffix
        for route in ROUTES:
            arms[mode, route], layouts[mode, route] = {}, []
        routes = c["routes"]
        count = N*len(routes)
        offset = count*c["panels"].index(panel)
        with gzip.open(path / "layouts.jsonl.gz") as traces, (path / f"panel-{panel}.jsonl").open("rb") as pred:
            for number in range(2*count):
                trace = parse(traces.readline())
                i, index = divmod(number, len(routes))
                route = routes[index]
                expect(trace, mode, id=number, route=route)
                if not offset <= number < offset + count:
                    continue
                row = banks[suffix][i % N]
                refs = [pool(root, row["support_view_ids"][s], row["support_sha256s"][s], k)
                        for s, k in zip(slots, kr, strict=True)]
                idx = layout(trace, route, row, number, refs, query[row["view_id"]])
                if route in ROUTES:
                    layouts[mode, route].append(idx)
                for j, field in enumerate(FIELDS):
                    p = parse(pred.readline())
                    qid = prediction(tok, p, row, field, path.name, mode, route, trace, j, vocab_size)
                    if route in ROUTES:
                        arms[mode, route][qid] = p
            check(not traces.read(1) and not pred.read(1), f"{mode} trailing records")
    return arms, layouts, info


def groups(banks):
    changed, disjoint = set(), set()
    for a, c in zip(banks[""], banks["_ref2027"], strict=True):
        if a["support_view_ids"][0] != c["support_view_ids"][0]:
            changed.add(a["group_id"])
        if set(a["support_view_ids"]).isdisjoint(c["support_view_ids"]):
            disjoint.add(a["group_id"])
    return {"first_changed": (changed, ("A", "C")), "both_disjoint": (disjoint, ("AB8", "CD8"))}


def tag(entry):
    modes = [entry["adapter"]]
    if "base_adapter" in entry:
        modes.append(entry["base_adapter"])
        entry["same_total_visual"] = len({sum(MODES[m][2]) for m in modes}) == 1
    entry["format_diagnostic"] = "AA8" in modes


def tables(rows, qs, arms, contrasts, draws, seed):
    pairs = [(f"{r}_{a}_{b}", f"{a}/{r}", f"{b}/{r}") for a, b in contrasts for r in ROUTES]
    data, meta = compare(rows, qs, arms, pairs, [], draws, seed)
    for rec in [*meta["arms"], *meta["pairs"], *data["arm"], *data["paired"], *data["transitions"]]:
        tag(rec)
    for arm in meta["arms"]:
        m = arm["adapter"]
        suffix, slots, kr = MODES[m]
        check(arm["greedy_conflicts"] == 0 and arm["ordered"], f"{m} greedy conflict/order")
        lengths = [p["length"] for p in arms[m, arm["route"]].values()]
        arm.update(weights_adapter="m512", suffix=suffix, slots=slots, kr=kr, shot=len(set(slots)),
                   distinct_support_views=len({v for p in arms[m, arm["route"]].values()
                                               for v in p["support_view_ids"]}),
                   length_min=min(lengths), length_mean=sum(lengths)/len(lengths), length_max=max(lengths))
    for rec in data["paired"]:
        rec["retained"] = (round(rec["n"] * rec["base"]) - rec["lost"]
                           if rec["lost"] is not None else None)
    return data, meta


def layout_stats(layouts, pairs):
    for pair in pairs:
        a, b, r = pair["base_adapter"], pair["adapter"], pair["route"]
        overlap = [len(set(x) & set(y)) for x, y in zip(layouts[a, r], layouts[b, r], strict=True)]
        # Even when the input images agree, LF nearest-neighbour ties may change with order.
        invariant = ((a, b) == ("AB8", "AB16") or
                     ((a, b) in (("A", "AA8"), ("AB8", "BA8")) and r in ("wide", "global")))
        pair.update(equal_query=sum(n == 64 for n in overlap), groups=len(overlap),
                    common_query_mean=sum(overlap)/len(overlap), common_query_min=min(overlap),
                    jaccard_mean=sum(n/(128-n) for n in overlap)/len(overlap),
                    check_invariance=invariant, investigate_drift=invariant and min(overlap) < 64)


def repeatability(banks, arms, layouts):
    """A and C agree on a subset fixed by the bank draw, independent of predictions."""
    same = [i for i, (a, c) in enumerate(zip(banks[""], banks["_ref2027"], strict=True))
            if a["support_view_ids"][0] == c["support_view_ids"][0]]
    qids = [q["question_id"] for i in same for q in banks[""][i]["questions"].values()]
    stats = []
    for route in ROUTES:
        a, c = arms["A", route], arms["C", route]
        changed = sum(layouts["A", route][i] != layouts["C", route][i] for i in same)
        logit = [abs(x-y) for q in qids for x, y in zip(a[q]["logits"], c[q]["logits"], strict=True)]
        stats.append(dict(route=route, groups=len(same), questions=len(qids), changed_layouts=changed,
                          changed_first=sum(a[q]["first_id"] != c[q]["first_id"] for q in qids),
                          changed_option_vectors=sum(a[q]["logits"] != c[q]["logits"] for q in qids),
                          max_abs_logit_delta=max(logit, default=None)))
    return stats


def write_tables(out, data, outputs, prefix=""):
    for kind, records in data.items():
        if records:
            path = out / f"{prefix}{kind}.csv"
            with path.open("x", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)
            outputs[path.name] = digest(path)


def report(out, dev, banks, qs, arms, layouts, info, draws, seed, argv):
    rows = banks[""]
    check(all(list(arm) == list(qs) for arm in arms.values()), "incomplete or reordered arm")
    data, summary = tables(rows, qs, arms, CONTRASTS, draws, seed)
    layout_stats(layouts, summary["pairs"])
    outputs = {}
    write_tables(out, data, outputs)
    summary["same_first"] = repeatability(banks, arms, layouts)
    write_tables(out, {"layout": summary["pairs"], "same_first": summary["same_first"]}, outputs)
    subsets = {}
    for name, (eligible, pair) in groups(banks).items():
        subset = [r for r in rows if r["group_id"] in eligible]
        part = {qid: v for qid, v in qs.items() if v[0]["group_id"] in eligible}
        matched = {k: {qid: p[qid] for qid in part} for k, p in arms.items() if k[0] in pair}
        small, _ = tables(subset, part, matched, [pair], draws, seed)
        write_tables(out, small, outputs, prefix=name + "_")
        subsets[name] = dict(pair=list(pair), groups=len(subset), visibility=Counter(r["visibility"] for r in subset),
                             ordered_gid_sha256=sha256(json.dumps([r["group_id"] for r in subset]).encode()).hexdigest())
    panel = dict(name=dev, groups=len(rows), views=len(rows), questions=len(qs), fields=list(FIELDS),
                 role="design", visibility=Counter(r["visibility"] for r in rows), shot="mixed")
    checks = {f: digest(Path(__file__).with_name(f)) for f in
              ("reference_score.py", "score_io.py", "score.py", "score_compare.py")}
    summary.update(panel=panel, subsets=subsets, runs=info, bootstrap=draws, seed=seed,
                   outputs=outputs, command=[sys.executable, "-B", "-m", "lt.reference_score", *argv],
                   python=sys.version, scorer=checks, locks=LOCKS, tokenizer=TOKENIZER, init=INIT, weights=WEIGHTS)
    with (out / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return summary


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", choices=["dev1", "dev2"], required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args(argv)
    check(len(args.runs) == len(MODES) and args.bootstrap >= 0 and args.seed >= 0, "runs/draws/seed")
    args.out.mkdir(parents=True)
    root = Path(os.environ["LT_ROOT"])
    path = Path.home() / "vtc-assets/block-local-official/Qwen2.5-VL-7B-Instruct/tokenizer.json"
    check(digest(path) == TOKENIZER, "tokenizer SHA")
    tok = Tokenizer.from_file(str(path))
    banks, qs = panels(root, args.dev)
    arms, layouts, info = audit(root, args.dev, tok, banks, args.runs)
    result = report(args.out, args.dev, banks, qs, arms, layouts, info, args.bootstrap, args.seed, argv)
    drift = [p["pair"] for p in result["pairs"] if p["investigate_drift"]]
    print(args.dev, result["panel"]["groups"], "groups,", len(result["arms"]), "arms, investigate_drift", drift)


if __name__ == "__main__":
    main()

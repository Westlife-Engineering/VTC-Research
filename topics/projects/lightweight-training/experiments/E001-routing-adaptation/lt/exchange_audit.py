"""Y1. Independently replay train-only one-for-one challenges and export aligned training arrays."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

from . import exchange, reference_score as rs
from .control_score import digest, model_lock, read, stable
from .field_order import TOKENIZER
from .routes import Routes
from .routes_map_extract import load
from .score_io import NONE, check, load_manifest, load_predictions


EXP = Path(__file__).resolve().parents[1]
CONFIG = "1d2aa8fadf77f3b267a933b903b6c83d468b5c459704196dea9e7a60d0dbcec8"
ROUTE = "0d34b6ea2ae1b87f2a7548a88be6148354255776f19f73f456517dc433c0e43a"
EXCHANGE = "d14721552b54d7f710426a448ae460d05c1e1c5978f453c9280c07481274c491"
B3 = {(16, "m512"): "04eb9e70e65b41219f4f57dfd17e59df", (64, "m512"): "b0698300a82543188fe522ac28b2981b",
      (16, "e1_map"): "e3600dda66d54b43886e1f53bbd67051", (64, "e1_map"): "d973084cb0f2485a9840f75dc85fb8c1"}
BUDGETS = (16, 64)
MODELS = ("m512", "e1_map")
FIELDS = ("vis", "type", "loc")
ARMS = ("wide", *(f"exchange_{j}" for j in range(8)))
METRICS = ("ce", "hits", "specific_ce", "specific_hits", "alarm")
TOL = 2e-5


def menus(row):
    """Independently reconstruct a one-place left rotation, including the worker ID."""
    original = [row["questions"][f] for f in FIELDS]
    rotated = []
    for q in original:
        letters = q["letters"]
        ids = list(q["option_ids"].values())
        check(ids == [q["option_ids"][l] for l in letters], "base menu order")
        stem, *_, tail = q["prompt"].splitlines()
        order = letters[1:] + letters[:1]
        labels = dict(zip(letters, ids[1:] + ids[:1]))
        words = {l: q["options"][old] for l, old in zip(letters, order)}
        prompt = "\n".join([stem, *(f"{l}. {words[l]}" for l in letters), tail])
        answer = next(l for l in letters if labels[l] == q["semantic_answer"])
        qid = sha256((q["question_id"]+"/rotate-one/"+prompt).encode()).hexdigest()
        rotated.append(dict(q, option_ids=labels, options=words, target=letters.index(answer), answer=answer,
                            prompt=prompt, question_id=qid, parent_question_id=q["question_id"], order_shift=1))
    return [*FIELDS, *(f+"_shift" for f in FIELDS)], original+rotated


def scores(q, field, p, visible):
    """Unconstrained generated symbol, full menu CE, and conditional nonempty choice."""
    letters, target = q["letters"], q["target"]
    check(isinstance(p["logits"], list) and len(p["logits"]) == len(letters)
          and all(type(v) in (int, float) and math.isfinite(v) for v in p["logits"]), "bad logits")
    v = np.asarray(p["logits"], dtype=np.float64)
    pred = p["pred"]
    if pred in letters:
        check(v[letters.index(pred)] == v.max(), "greedy conflict")
    meaning = q["option_ids"].get(pred)
    alarm = meaning == "Yes" if field == "vis" else meaning not in (NONE, None)
    def loss(z):
        return float(np.logaddexp.reduce(z-v[target]))
    specific_ce = specific_hit = np.nan
    if visible and field != "vis":
        use = [i for i, l in enumerate(letters) if q["option_ids"][l] != NONE]
        check(target in use and len(use) == len(letters)-1, "specific target or null")
        specific_ce = loss(v[use])
        specific_hit = use[int(v[use].argmax())] == target
    return loss(v), pred == q["answer"], specific_ce, specific_hit, alarm


def fields(pair):
    z = pair.z.float()
    u = torch.nn.functional.normalize(z, dim=1)
    return tuple(np.asarray(t, dtype=np.float64) for t in
                 (pair.wide, pair.deviation, pair.merger_scores, z.norm(dim=1), u@u.T))


Y, X = divmod(np.arange(256), 16)
D = np.maximum(abs(Y[:, None]-Y), abs(X[:, None]-X))
TILE, QUAD = Y//4*4+X//4, Y//8*2+X//8


def reconstruct(data, k, observed=None, witness=None):
    """Replay the competition and 69 features without calling propose or plan."""
    wide, local, merger, norm, cosine = data
    w = wide.copy()
    if observed:
        for i, score in observed.items():
            check(abs(w[i]-score) <= TOL, f"recorded wide drift {i}")
            w[i] = score
    ranked = sorted(range(256), key=lambda i: (-w[i], i))
    # Only selected anchors have auditable GPU scores. Unknown scores can cross a
    # boundary only inside a fixed CPU replay tolerance. Never relax the RNG or IDs.
    if witness is not None:
        candidates, actual, stats = witness
        prefix = sorted(observed, key=lambda i: (-w[i], i))[:k+2]
        if ranked[:k+2] != prefix:
            check(all(w[i] <= w[prefix[-1]]+TOL for i in ranked if i not in observed),
                  "unexplained threshold order")
            stats["threshold_near"] += 1
            ranked = prefix + [i for i in ranked if i not in prefix]
    top = ranked[:k]
    seed = sha256(b"Y1-wide-v1/"+bytes(top)).digest()[:8]
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(seed, "little")))
    drop = rng.permutation(top[-8:]).tolist()
    take = ranked[k:k+2]
    unused = set(ranked[k+2:])
    for family, dist in enumerate((D[:, top].min(1), np.clip(1-cosine[:, top].max(1), 0, 2))):
        selected = sorted(unused, key=lambda i: (-max(0, w[i])*math.sqrt(dist[i]), i))[:2]
        if witness is not None and selected != candidates[len(take):len(take)+2]:
            selected = candidates[len(take):len(take)+2]
            pool = unused.copy()
            for v in selected:
                check(v in pool, "repeated or ineligible candidate")
                high = max(0, w[v])*math.sqrt(dist[v]+family*TOL)
                for i in pool-{v}:
                    low = max(0, w[i]-(0 if i in observed else TOL))*math.sqrt(max(0, dist[i]-family*TOL))
                    check((low, -i) <= (high, -v), "unexplained weighted priority")
                pool.remove(v)
            stats["weighted_near"] += 1
        take.extend(selected)
        unused.difference_update(selected)
    take.extend(rng.choice(sorted(unused), 2, replace=False).tolist())
    rank = np.argsort(ranked)
    if witness is not None:
        check(take == candidates, "candidate sequence or random sample")
        # Rank/255 is an ordinal feature. An unseen competitor near a selected
        # score can change the rounded rank by 1 even when all logits are close.
        position = exchange.FEATURES.index("in_rank")
        claims = np.rint(255*actual[:, position]).astype(int)
        check(len(set(claims)) == 8 and min(claims) >= k and max(claims) <= 255
              and sorted(take, key=lambda i: (-w[i], i)) == [take[j] for j in np.argsort(claims)]
              and list(claims[:2]) == [k, k+1], "challenge rank order")
        for v, claim in zip(take, claims, strict=True):
            if claim != rank[v]:
                ahead = sum((-w[i], i) < (-w[v], v) for i in observed)
                rest = [w[i] for i in range(256) if i not in observed]
                check(ahead + sum(s > w[v]+TOL for s in rest) <= claim <=
                      ahead + sum(s >= w[v]-TOL for s in rest), "unexplained ordinal change")
                rank[v] = claim
                stats["rank_near"] += 1
    peak = top[0]
    common = [w[peak], w[top[-1]], np.median(w), w.std(), D[top][:, top].mean()/15, w[peak]-w[top[1]]]
    result = []
    for j, (a, b) in enumerate(zip(drop, take, strict=True)):
        keep = sorted(set(top)-{a})
        def traits(i):
            ring = w[D[i] == 1]
            sim = cosine[i, keep]
            return np.array([w[i], local[i], merger[i], rank[i]/255, norm[i]/max(1e-6, norm.mean()),
                             ring.mean(), ring.max(), np.mean(TILE[keep] == TILE[i]), np.mean(D[i, keep] == 1),
                             np.mean(QUAD[keep] == QUAD[i]), D[i, keep].min()/15, D[i, peak]/15,
                             cosine[i, peak], sim.max(), sim.mean(), np.sort(sim)[-3:].mean(), X[i]/15, Y[i]/15])
        u, v = traits(b), traits(a)
        jump = (np.searchsorted(keep, b)-np.searchsorted(keep, a))/(k-1)
        result.append([*common, *u, *v, *(u-v), D[a, b]/15, cosine[a, b], float(QUAD[a] == QUAD[b]),
                       jump, abs(jump), *(float(j//2 == i) for i in range(4))])
    return sorted(top), drop, take, np.array(result, dtype=np.float32)


def panel(root):
    files = []
    path = root/"manifests/route.jsonl"
    check(digest(path) == ROUTE, "route lock")
    rows, questions, meta = load_manifest(path, FIELDS, files, shot=1)
    check(len(rows) == meta["objects"] == meta["groups"] == 768 and len(questions) == 2304
          and all(r["role"] == r["support_role"] == "train" for r in rows)
          and sum(r["visibility"] == "visible" for r in rows) == 384, "route coverage")
    data = read(EXP/"configs/y1.json")
    check(digest(EXP/"configs/y1.json") == CONFIG and digest(EXP/"lt/exchange.py") == EXCHANGE
          and tuple(data["common"]["routes"]) == ARMS and len(exchange.FEATURES) == 69, "Y1 specification")
    spec = {job["label"]: {**data["common"], **job} for job in data["jobs"]}
    c = dict(data["common"], slots=[0], ref_k=[16], manifests={str(path): ROUTE})
    qids = []
    for r in rows:
        keys, qs = menus(r)
        check((keys, qs) == exchange.both_menus(r, c), "rotation drift")
        qids.extend(q["question_id"] for q in qs)
    check(len(set(qids)) == 4608, "repeated shifted identity")
    return rows, questions, spec, dict(panel=meta, route=ROUTE, config=CONFIG, ordered_qids=sha256(
        "\n".join(qids).encode()).hexdigest())


def receipt(path, required):
    rec = read(EXP/"results/runs"/(path.name+".json"))
    evidence = read(path/"evidence.json")
    check(rec["status"] == "passed" and rec["config_hash"] == digest(path/"config.json")
          and rec["evidence"][0]["sha256"] == digest(path/"evidence.json"), "unregistered run")
    hashes = {name: digest(path/name) for name in ("config.json", "exit.json", "result.json", *required)}
    check(all(evidence[f]["sha256"] == sha for f, sha in hashes.items()), "changed evidence")
    c, result = read(path/"config.json"), read(path/"result.json")
    check(read(path/"exit.json")["status"] == "passed" and result["complete"]
          and c["label"] == rec["label"], "failed or incomplete job")
    return c, result, dict(run=path.name, label=c["label"], files=hashes, source=c["source_hash"],
                           evidence=digest(path/"evidence.json"), protocol=model_lock(c, result))


def prior(root, rows, questions, tok):
    baseline, info = {}, {}
    for (k, ad), suffix in B3.items():
        d = root/"runs"/("20261227T222538Z-gpu41-"+suffix)
        c, result, report = receipt(d, ["panel-route.jsonl"])
        check(c["label"] == f"B3-{ad}-{k}" and c["routes"] == ["wide"] and c["fields"] == list(FIELDS)
              and c["k"] == k and c["adapter"] == ad and c["micro_eval"] == 3 and c["slots"] == [0]
              and c["ref_k"] == [16] and c["taps"] == [16] and c["side"] == 448
              and c["manifests"][str(root/"manifests/route.jsonl")] == ROUTE
              and result["panels"]["route"] == 2304, "wrong B3 parent")
        arm, = load_predictions([d/"panel-route.jsonl"], questions, []).values()
        check(list(arm) == [
            r["questions"][f]["question_id"] for r in rows for f in FIELDS], "B3 order")
        for i, r in enumerate(rows):
            for f in FIELDS:
                q = r["questions"][f]
                p = arm[q["question_id"]]
                rs.expect(p, "B3", adapter=ad, route="wide", run_id=d.name, object_id=r["object_id"],
                          kr=[16], kq=k, kextra=0, option_order=list(q["option_ids"].values()))
                check(tok.decode([p["first_id"]], skip_special_tokens=False) == p["pred"], "B3 token")
                scores(q, f, p, r["visibility"] == "visible")
        baseline[k, ad] = arm
        info[c["label"]] = report
    return baseline, info


def images(rows, out):
    ref = lru_cache(maxsize=120)(load)
    with (out/"inputs.jsonl").open("x") as log:
        for i, row in enumerate(rows):
            q, qid, qsha = load(row["view_id"], row["image_sha256"])
            r, rid, rsha = ref(row["support_view_ids"][0], row["support_sha256s"][0])
            print(json.dumps(dict(i=i, query=qid, qsha=qsha, ref=rid, rsha=rsha)), file=log)
            pair = Routes(q, [r])
            yield i, row, pair, fields(pair)


def preflight(rows, out, baseline, tok):
    from .host import make_slots, slot_info
    from .evidence import add_evidence
    stats = Counter()
    maxerr = 0.
    with (out/"plans.jsonl").open("x") as log:
        for i, row, pair, data in images(rows, out):
            for k in BUDGETS:
                parent, drop, take, f = reconstruct(data, k)
                actual = exchange.plan(pair, k)
                check(list(actual.parent) == parent and list(actual.drop) == drop
                      and list(actual.take) == take, f"CPU exchange {i} k{k}")
                err = float(abs(actual.features-f).max())
                maxerr = max(err, maxerr)
                check(err <= 1e-6 and f.shape == (8, 69), "CPU features")
                vals = np.sort(data[0])[::-1]
                stats[f"close_top_{k}"] += int(min(-np.diff(vals[:k])) <= TOL)
                stats[f"close_cut_{k}"] += int(vals[k-1]-vals[k] <= TOL)
                # Exercise the actual two input paths. Adapted output is a shape-only
                # placeholder here. No checkpoint is evaluated on the CPU.
                traces = {ad: [] for ad in MODELS}
                for j, name in enumerate(ARMS):
                    for ad in MODELS:
                        slots = make_slots(pair, name, k, [16])
                        if ad == "e1_map":
                            add_evidence(pair, slots[-1], "map")
                            slots[-1]["adapted"] = slots[-1]["z"]
                        traces[ad].append(dict(id=9*(i % 384)+j, route=name, view_id=row["view_id"],
                                               slots=slot_info(slots), positions=[None]*6))
                actual_fields = audit_layout(json.loads(json.dumps(traces)), i, row, k, pair.z,
                                             reference(pair.refs[0]["z"]), data, stats)
                check(np.array_equal(actual.features, actual_fields), "ordinal replay")
                for j in range(8):
                    expected = sorted((set(parent)-{drop[j]}) | {take[j]})
                    check(actual.select([j]) == expected, "CPU one-for-one")
                    stats["substitutions"] += 1
                for field in FIELDS:
                    q = row["questions"][field]
                    seq = rs.sequence(tok, q["prompt"], 1)
                    for ad in MODELS:
                        old = baseline[k, ad][q["question_id"]]
                        check(old["length"] == seq[1]-2+16+k, "B3 prompt length")
                        stats["prior_questions"] += 1
                print(json.dumps(dict(i=i, k=k, parent=parent, drop=drop, take=take,
                                      error=err, sha256=sha256(f.tobytes()).hexdigest())), file=log)
    return dict(stats, maxerr=maxerr)


def jobs(root, runs, spec, old_info):
    todo, info = {}, {}
    for d in runs:
        check(d.resolve() == (root/"runs"/d.name).resolve(), "wrong worker directory")
        c, result, report = receipt(d, ["request.json", "pred.jsonl", "layouts.jsonl.gz"])
        label = c["label"]
        check(label in spec and label not in info, "unknown or duplicate shard")
        rs.expect(c, label, **spec[label], slots=[0], ref_k=[16], side=448, taps=[16], stride=1,
                  manifests={str(root/"manifests/route.jsonl"): ROUTE})
        check(c.get("feature") == spec[label].get("feature") and c.get("control", "aligned") == "aligned"
              and not any(c.get(key) for key in ("route_k", "mass_base", "pool", "spatial", "resolution",
                                                 "pixel_mirror", "bridge", "scan_order", "distractors")),
              "unexpected intervention")
        rs.expect(result, label, processed=384, items=384, cache_hits=768, cache_writes=0,
                  layouts=3456, predictions=20736)
        check(read(d/"request.json")["config_sha256"] == report["files"]["config.json"], "request")
        src = Path(c["source_dir"])
        index = read(src/"sha256.json")
        for name in ("exchange", "host", "routes", "learn", "menu_train", "worker", "objectives", "evidence"):
            rel = f"lt/{name}.py"
            check(index[rel] == digest(src/rel), "worker snapshot")
        check(index["lt/exchange.py"] == EXCHANGE and digest(src/"configs/y1.json") == CONFIG, "worker spec")
        k, ad = c["k"], c["adapter"]
        check(report["protocol"] == old_info[f"B3-{ad}-{k}"]["protocol"], "B3 protocol or weight drift")
        todo[k, ad, c["start"]//384] = d, result
        info[label] = report
    check(info.keys() == spec.keys() and len(todo) == 8, "missing Y1 shard")
    return todo, info


def reference(z):
    groups = [[16*(y+dy)+x+dx for dy in range(4) for dx in range(4)]
              for y in range(0, 16, 4) for x in range(0, 16, 4)]
    return dict(idx=[g[0] for g in groups], sources=groups, meta=dict(name="pool", k=16, hw=[16, 16],
                grid=[4, 4]), feature_sha256=rs.signature(z[torch.tensor(groups)].float().mean(1).bfloat16()))


def audit_layout(batches, idx, row, k, z, ref, data, stats):
    """Both workers must expose the same challenges and the same bit-exact FP32 matrix."""
    cache, observed = {}, {}
    for ad in MODELS:
        for j, t in enumerate(batches[ad]):
            name = ARMS[j]
            rs.expect(t, name, id=9*(idx % 384)+j, route=name, view_id=row["view_id"])
            r, q = t["slots"]
            check(r == ref and len(t["positions"]) == 6, "pool reference or prompts")
            ids, m = q["idx"], q["meta"]
            rs.expect(m, name, name=name, hw=[16, 16], k=k)
            check(len(ids) == k and ids == sorted(set(ids)) and all(type(i) is int and 0 <= i < 256 for i in ids)
                  and q["sources"] == [[i] for i in ids] and q["feature_sha256"] == rs.signature(z[ids]),
                  "original wide content")
            if ad == "e1_map":
                rs.expect(m, name, evidence="map", control="aligned")
                check(all(len(bytes.fromhex(q[f])) == 32 for f in ("extra_sha256", "adapted_sha256")), "map")
                for i, score in zip(ids, m["selected_wide"], strict=True):
                    stable(observed, i, score, "wide score across exchanges")
            else:
                check("extra_sha256" not in q and "adapted_sha256" not in q and "evidence" not in m,
                      "unexpected map in A1")
            stable(cache, j, [ids, t["positions"], q["feature_sha256"]], "cross-adapter layout")
            check(("exchange_features" in m) == (j == 1), "feature logging scope")
            if j == 1:
                f = np.asarray(m["exchange_features"], np.float32)
                check(f.shape == (8, 69) and np.isfinite(f).all(), "nonfinite exchange features")
                stable(cache, "features", f.tobytes(), "cross-adapter features")
    actual = np.frombuffer(cache["features"], dtype=np.float32).reshape(8, 69)
    fingerprint = sha256(cache["features"]).hexdigest()
    incoming = [set(cache[j][0])-set(cache[0][0]) for j in range(1, 9)]
    check(all(len(s) == 1 for s in incoming) and len(observed) == k+8, "expected disjoint exchanges")
    witness = [next(iter(v)) for v in incoming], actual, stats
    parent, drop, take, expected = reconstruct(data, k, observed, witness)
    check(len(observed) == k+8 and cache[0][0] == parent, "wide selection or challenge count")
    for j in range(8):
        ids = sorted((set(parent)-{drop[j]}) | {take[j]})
        check(cache[j+1][0] == ids, f"one-for-one choice {idx} k{k} j{j}")
        for ad in MODELS:
            rs.expect(batches[ad][j+1]["slots"][1]["meta"], "exchange", chosen=[j], drop=drop,
                      take=take, feature_hash=fingerprint)
    delta = float(np.max(abs(actual-expected)))
    check(delta <= TOL, f"feature error {delta} for {idx} k{k} at {np.unravel_index(abs(actual-expected).argmax(), expected.shape)}")
    stats["max_error"] = max(stats["max_error"], delta)
    stats["max_wide_error"] = max(stats["max_wide_error"], max(abs(data[0][i]-s) for i, s in observed.items()))
    stats["cpu_order_changes"] += int(np.argsort(-data[0], kind="stable")[:k].tolist() !=
                                      sorted(parent, key=lambda i: -observed[i]))
    stats["plans"] += 1
    return actual


def question(tok, vocab, p, row, f, q, adapter, route, run, k, number, length):
    rs.expect(p, q["question_id"], field=f, question_id=q["question_id"], group_id=row["group_id"],
              view_id=row["view_id"], object_id=row["object_id"], support_view_ids=row["support_view_ids"][:1],
              adapter=adapter, route=route, run_id=run, kr=[16], kq=k, kextra=0, length=length, layout_id=number,
              target=q["target"], option_order=[q["option_ids"][l] for l in q["letters"]],
              prompt_sha256=sha256(q["prompt"].encode()).hexdigest())
    check(type(p["first_id"]) is int and 0 <= p["first_id"] < vocab
          and tok.decode([p["first_id"]], skip_special_tokens=False) == p["pred"], "first symbol")


def arrays():
    shape = (2, 2, 768, 9, 2, 3)
    return dict(features=np.full((2, 768, 8, 69), np.nan, np.float32),
                **{key: np.full(shape, np.nan, np.float64 if "ce" in key else np.float32) for key in METRICS})


def verify(values, rows):
    visible = np.array([r["visibility"] == "visible" for r in rows])
    eligible = visible[None, None, :, None, None, None] & np.array([False, True, True])
    check(np.isfinite(values["features"]).all(), "incomplete features")
    for name in METRICS:
        a = values[name]
        if name.startswith("specific"):
            check(np.all(np.isnan(a) == ~eligible), "specific coverage")
            a = a[~np.isnan(a)]
        check(np.isfinite(a).all() and np.all(a >= 0), "invalid metric")
        if "ce" not in name:
            check(((a == 0) | (a == 1)).all(), "nonbinary result")


def evaluate(rows, out, baseline, tok, todo):
    values, stats = arrays(), Counter()
    vocab = tok.get_vocab_size()
    correct = defaultdict(lambda: defaultdict(Counter))
    with ExitStack() as stack:
        streams = {key: (stack.enter_context(gzip.open(d/"layouts.jsonl.gz")),
                         stack.enter_context((d/"pred.jsonl").open("rb"))) for key, (d, _) in todo.items()}
        ledger = stack.enter_context((out/"rows.jsonl").open("x"))
        for i, row, pair, data in images(rows, out):
            keys, qs = menus(row)
            seq = [rs.sequence(tok, q["prompt"], 1) for q in qs]
            ref = reference(pair.refs[0]["z"])
            print(json.dumps(dict(i=i, view_id=row["view_id"], group=row["group_id"],
                                  questions=[q["question_id"] for q in qs])), file=ledger)
            shard = i//384
            for h, k in enumerate(BUDGETS):
                traces = {ad: [rs.parse(next(streams[k, ad, shard][0])) for _ in ARMS] for ad in MODELS}
                values["features"][h, i] = audit_layout(traces, i, row, k, pair.z, ref, data, stats)
                for j, route in enumerate(ARMS):
                    positions = [rs.position(s, traces[MODELS[0]][j]["slots"]) for s in seq]
                    for b, ad in enumerate(MODELS):
                        key = (k, ad, shard)
                        d = todo[key][0]
                        t = traces[ad][j]
                        check(t["positions"] == [v[0] for v in positions], "M-RoPE or menu positions")
                        for n, (name, q) in enumerate(zip(keys, qs, strict=True)):
                            order, col = divmod(n, 3)
                            p = rs.parse(next(streams[key][1]))
                            question(tok, vocab, p, row, name, q, ad, route, d.name, k, t["id"], positions[n][1])
                            v = scores(q, FIELDS[col], p, row["visibility"] == "visible")
                            for metric, result in zip(METRICS, v, strict=True):
                                values[metric][h, b, i, j, order, col] = result
                            correct[key][route][name] += int(v[1])
                            stats["predictions"] += 1
                            stats["invalid"] += int(p["pred"] not in q["letters"])
                            if j == order == 0:
                                old = baseline[k, ad][q["question_id"]]
                                check(all(old[f] == p[f] for f in ("pred", "first_id", "logits", "length")),
                                      f"B3 replay drift {q['question_id']} k{k} {ad}")
                                stats["prior_exact"] += 1
            if (i+1) % 96 == 0:
                print(i+1, dict(stats), flush=True)
        for key, pair in streams.items():
            check(all(not s.read(1) for s in pair), "trailing layouts or predictions")
            check(correct[key] == todo[key][1]["correct"], "worker correctness totals")
    verify(values, rows)
    check(stats["predictions"] == 165888 and stats["prior_exact"] == 9216, "prediction coverage")
    with (out/"arrays.npz").open("xb") as f:
        np.savez(f, **values)
    stats["specific_count"] = int(np.isfinite(values["specific_ce"]).sum())
    return dict(stats)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--runs", nargs=8, type=Path)
    mode.add_argument("--preflight", action="store_true")
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    out, root = a.out, Path(os.environ["LT_ROOT"])
    check(out.parent.resolve() == (root/"scores").resolve() and out.name.startswith("exchange-audit-")
          and not out.is_symlink() and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU training audit")
    check(digest(TOKENIZER) == rs.TOKENIZER, "tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))
    rows, questions, spec, meta = panel(root)
    baseline, old_info = prior(root, rows, questions, tok)
    out.mkdir(exist_ok=True)
    check(not (out/"summary.json").exists() and not (out/"arrays.npz").exists(), "existing audit")
    if a.preflight:
        info = {}
        stats = preflight(rows, out, baseline, tok)
        files = ["inputs.jsonl", "plans.jsonl"]
    else:
        todo, info = jobs(root, a.runs, spec, old_info)
        stats = evaluate(rows, out, baseline, tok, todo)
        files = ["inputs.jsonl", "rows.jsonl", "arrays.npz"]
    src = {n: digest(EXP/f"lt/{n}.py") for n in ("exchange_audit", "exchange", "reference_score",
           "control_score", "field_order", "routes_map_extract", "host", "routes", "routes_map",
           "score_io", "menu_train", "objectives", "evidence")}
    summary = dict(**meta, scope="route", preflight=a.preflight, b3=old_info, runs=info,
                   command=sys.argv, source=src, tokenizer=rs.TOKENIZER, audit=stats, tol=TOL,
                   budgets=BUDGETS, adapters=MODELS, arms=ARMS, orders=["original", "shift"], fields=FIELDS,
                   features=exchange.FEATURES, outputs={n: digest(out/n) for n in files})
    with (out/"summary.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print(stats)


if __name__ == "__main__":
    main()

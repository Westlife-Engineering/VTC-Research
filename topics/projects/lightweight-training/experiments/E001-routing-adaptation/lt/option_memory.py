"""DScale4b. Score only the archived warm-anchor panels under the original menus."""
import csv
import gzip
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import platform
import sys

import numpy as np

from . import view_diversity as vd
from .score_io import NONE, check, unique_keys

ROOT = Path(os.environ["LT_ROOT"])
SOURCES = {
    "DScale3": ("dscale3-select-20261228T083421Z-gpu41-d9a4e6ae-99ad-4583-be10-d8eb74d4111c",
                "a9c8b65bbb091bd8aa055b7c48bcd6a62145b0ee81ed930e149911943b129830"),
    "DScale4": ("dscale4-select-20261228T093544Z-gpu41-7ec9056e-eb04-477d-a695-4a02186c9581",
                "61b81143b175d37d8cf8a03104fbc030bbf44126beb554251b9d195259d2b605"),
}
PLAN = "9cea4cd0bc807d11b602e5df330b753d3803b00649573097e810b928445903e4"
ANCHOR = "651777d4cafd2fa9fe61835a487d178faba8fde5ad59b03a58c940fa6a5ff84b"
WARM = "4556302aed5a38f9cdbd1a5b3267716c6e4ef7b5e4e697242a3dbd722f3c6632"
NEW = "976927cb66a3cf275bf9b13cd5b6c8a273f13e03a5efe5550406b3d45d211743"
PANEL = "panel-fit_anchor192.jsonl"
ARCH = ("m512", "t320")
ARMS = ("replay", "options", "support2")
STEPS = (576, 672)
DRAWS, SEED = 2000, 20261228


def digest(data):
    return sha256(data).hexdigest()


def locked(path, expected):
    check(path.resolve() == path, "unexpected file location")
    raw = path.read_bytes()
    check(digest(raw) == expected, f"digest mismatch {path}")
    return raw


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique_keys)


def source(family):
    folder, expected = SOURCES[family]
    p = ROOT / "scores" / folder
    summary = parse(locked(p / "summary.json", expected))
    check(summary["stage"] == "select", "wrong source")
    for module in (["score_io", "view_diversity"] if family == "DScale4" else ["score_io"]):
        locked(Path(__file__).with_name(module + ".py"), summary["modules"][module])
    hashes = summary["outputs"]
    rows = csv.DictReader(io.StringIO(locked(p / "sources.csv", hashes["sources.csv"]).decode()))
    return list(rows), parse(locked(p / "branches.json", hashes["branches.json"]))


def menu(q):
    return dict(ids=list(range(32, 32 + len(q["letters"]))),
                options=[q["option_ids"][a] for a in q["letters"]], target=q["target"],
                prompt_sha256=digest(q["prompt"].encode()))


def training(branch, rows, arm):
    """Archived checkpoint chain plus the actual ordered targets consumed by the worker."""
    evidence = branch["evidence"]
    ident = evidence["identity"]
    check(ident["suffix"] == vd.REPLAY and ident["prefix"] == vd.PREFIX
          and ident.get("transformed", vd.REPLAY) == (NEW if arm == "options" else vd.REPLAY)
          and evidence["prefix"]["step"] == 384, "training identity")
    segment, = evidence["segments"]
    check((segment["first"], segment["last"]) == (385, 672), "incomplete suffix")
    folder = ROOT / "runs" / segment["run"]
    index = parse(locked(folder / "evidence.json", segment["evidence"]))

    def records(name):
        key = name + ".jsonl.gz"
        lock = segment["files"][key]
        check(index[key]["sha256"] == lock, "training archive")
        return map(parse, gzip.decompress(locked(folder / key, lock)).splitlines())

    triples = zip(rows, records("inputs"), records("candidates"), strict=True)
    for i, (row, item, record) in enumerate(triples):
        expected = vd.presentation(row, i, arm)
        check(all(item[k] == v for k, v in expected.items()) and item["step"] == 384 + i // 8,
              "training input/order mismatch")
        check(record == dict(i=i, qids=expected["qids"],
                             candidates=[menu(row["questions"][f]) for f in vd.FIELDS]),
              "training menu mismatch")
    return segment["run"]


def validate_prediction(p, row, i, field, run, adapter):
    q = row["questions"][field]
    m = menu(q)
    fields = dict(index=i, layout_id=576+i, panel="fit_anchor192", run_id=run, adapter=adapter,
                  group_id=row["group_id"], object_id=row["object_id"], view_id=row["view_id"],
                  support_view_ids=row["support_view_ids"][:1], route=vd.ROUTES[i % 3],
                  kq=64, kr=[16], kextra=0, field=field, question_id=q["question_id"],
                  target=m["target"], option_order=m["options"], prompt_sha256=m["prompt_sha256"])
    check(all(p[k] == v for k, v in fields.items()), "anchor order, identity, route or menu")
    z = np.asarray(p["logits"], dtype=float)
    check(z.shape == (len(m["ids"]),) and np.isfinite(z).all() and
          math.isclose(np.logaddexp.reduce(z)-z[q["target"]], p["ce"], abs_tol=2e-6),
          "anchor logits or target CE")
    check((p["first_id"] in m["ids"]) == (p["pred"] in q["letters"]) and
          (p["first_id"] not in m["ids"] or
           p["pred"] == q["letters"][m["ids"].index(p["first_id"])]), "letter id")
    return z, p["pred"], p["length"]


def anchor_predictions(label, src, point, anchors):
    family, _, arm, arch, step = label.split("-")
    owner = f"{family}-{arm}-{arch}"
    check(point["candidate"] and point["file"] == src["checkpoint_sha256"]
          and point["model"] == src["weights"] and point["run"] == src["parent"],
          "checkpoint mismatch")
    folder = ROOT / "runs" / src["run"]
    index = parse(locked(folder / "evidence.json", src["evidence"]))
    check(index["config.json"]["sha256"] == src["config"], "configuration digest")
    config = parse(locked(folder / "config.json", src["config"]))
    adapter = f"{family.lower()}_{arm}_{arch}_{step}"
    fixed = dict(action="eval", label=label, adapter=adapter, fit_stage="select", fit_step=int(step),
                 fit_owner=owner, arch=arch, init_sha256=point["file"], source_hash=src["source_hash"],
                 seed=42, side=448, k=64, slots=[0], ref_k=[16], taps=[16], routes=list(vd.ROUTES),
                 fields=list(vd.FIELDS), precision="BF16 host / FP32 adapter", attention="sdpa",
                 model_revision="cc594898137f460bfe9f0759e9844b3ce807cfb5",
                 dataset_revision="6713deac4c5fb286c2139b2d674258a25af5ddde",
                 commit="67c791f3f5a24d0a0986d26682d841d947ef2040")
    check(all(config[k] == v for k, v in fixed.items()) and src["parent"] in config["parents"]
          and config["manifests"][str(ROOT/"manifests/fit_anchor192.jsonl")] == ANCHOR
          and parse(locked(folder/"exit.json", index["exit.json"]["sha256"]))["status"] == "passed",
          "unmatched evaluation")
    # Never open pred.jsonl, mixed layouts, or another panel.
    raw = locked(folder / PANEL, index[PANEL]["sha256"])
    expected = ((i, r, f) for i, r in enumerate(anchors) for f in vd.FIELDS)
    data = {(i, f): validate_prediction(parse(line), r, i, f, src["run"], adapter)
            for (i, r, f), line in zip(expected, raw.splitlines(), strict=True)}
    return data, dict(src, panel=str(folder / PANEL), **index[PANEL])


def load():
    ma = ROOT / "manifests"
    anchors = vd.read_train(ma/"fit_anchor192.jsonl", 192, ANCHOR)
    warm = vd.read_train(ma/"warm.jsonl", 768, WARM)
    prefix = vd.read_train(ma/"a2_original_3072.jsonl", 3072, vd.PREFIX)
    check(anchors == warm[:192] == prefix[:192], "warm alignment")
    rows = vd.paired_train(ROOT)
    changed = vd.transform(rows, "options")
    check(vd.rows_hash(changed) == NEW, "menu lock")
    suffix = {r["group_id"]: (i, r) for i, r in enumerate(changed)}
    sources = {family: source(family) for family in SOURCES}
    data, parents = {}, []
    for arch in ARCH:
        for arm in ARMS:
            family = "DScale3" if arm == "replay" else "DScale4"
            listings, branches = sources[family]
            branch = branches[f"{family}-{arm}-{arch}"]
            if arm == "replay":
                baseline = branch
            check(branch["evidence"]["prefix"] == baseline["evidence"]["prefix"]
                  and (branch["summary"]["input_trace"] == baseline["summary"]["input_trace"])
                  == (arm != "support2"), "prefix or visual trace")
            train = training(branch, changed if arm == "options" else rows, arm)
            for step in STEPS:
                label = f"{family}-select-{arm}-{arch}-{step}"
                src, = (s for s in listings if s["label"] == label)
                check(src["parent"] == train, "training parent")
                point = branch["evidence"]["checkpoints"][str(step)]
                values, record = anchor_predictions(label, src, point, anchors)
                if data:
                    check([v[2] for v in values.values()] == lengths, "sequence length mismatch")
                else:
                    lengths = [v[2] for v in values.values()]
                data[step, arch, arm] = values
                parents.append(record)
    return anchors, suffix, data, parents


def subset(anchors, suffix, step, field, truth_null):
    """Return exposed anchors with a new letter pointing at an old concrete distractor."""
    rows, exposed, excluded = [], 0, 0
    for i, row in enumerate(anchors):
        pair = suffix.get(row["group_id"])
        if pair is None or pair[0] >= (step - 384) * 8:
            continue
        j, changed = pair
        exposed += 1
        q, new = (r["questions"][field] for r in (row, changed))
        check(row["view_id"] == changed["view_id"] and i % 3 == j % 3
              and q["question_id"] == new["question_id"]
              and q["semantic_answer"] == new["semantic_answer"] and q["answer"] != new["answer"],
              "unmatched re-exposure")
        if (q["semantic_answer"] == NONE) != truth_null:
            continue
        labels = menu(q)["options"]
        wrong = [k for k, v in enumerate(labels) if v != NONE and k != q["target"]]
        target = new["target"]
        if target not in wrong:
            excluded += 1
            continue
        # Put the letter assigned by options first. All positions refer to the OLD menu.
        choices = [target] + [k for k in wrong if k != target]
        rows.append(dict(index=i, group=row["group_id"], product=row["category"], exposure=j,
                         question=q["question_id"], truth=q["target"], letters=choices,
                         semantics=[labels[k] for k in choices]))
    return rows, exposed, excluded


def centered_indicators(values):
    _, code = np.unique(values, return_inverse=True)
    x = np.eye(code.max()+1)[code.reshape(values.shape)]
    return x - x.mean(axis=1, keepdims=True)


def adjusted(nuisance, y):
    """Project the within-question new-letter indicator off letter and semantic effects."""
    n, width, outputs = y.shape
    x = nuisance.reshape(n * width, -1)
    marker = np.tile(np.eye(width)[0] - 1 / width, n)
    residual = marker - x @ np.linalg.lstsq(x, marker, rcond=None)[0]
    norm = residual @ residual
    check(norm > 1e-8, "new letter not identifiable")
    return residual @ y.reshape(n * width, outputs) / norm


def estimates(letters, semantics, delta, draws):
    """Shape n x (old truth, new letter, other concrete errors) x paired contrasts."""
    x = np.concatenate([centered_indicators(v) for v in (letters, semantics)], axis=2)
    y = delta[:, 1:]
    y = y - y.mean(axis=1, keepdims=True)
    raw = delta[:, :2] - delta[:, 2:].mean(axis=1, keepdims=True)

    def fit(idx):
        return np.vstack((raw[idx].mean(axis=0), adjusted(x[idx], y[idx])))

    point = fit(np.arange(len(y)))
    bounds = np.quantile([fit(idx) for idx in draws], [.025, .975], axis=0)
    return np.stack((point, *bounds), axis=-1)


def summarize(anchors, suffix, data, detail):
    products = sorted({r["category"] for r in anchors})
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(products), np.full(len(products), 1/len(products)), DRAWS)
    check(len(products) == 24, "anchor product coverage")
    comparisons = [(a, before, after) for a in ARCH for before, after in
                   (("replay", "options"), ("replay", "support2"), ("support2", "options"))]
    for step in STEPS:
        for field in ("type", "loc"):
            for null in (False, True):
                rows, exposed, excluded = subset(anchors, suffix, step, field, null)
                pos = [products.index(r["product"]) for r in rows]
                draws = (np.repeat(np.arange(len(rows)), w[pos]) for w in weights)
                letters = np.array([r["letters"] for r in rows])
                semantics = np.array([r["semantics"] for r in rows])
                diffs, transitions = [], []
                for a, before, after in comparisons:
                    pairs, hits = [], []
                    for r in rows:
                        key = r["index"], field
                        l, pl, _ = data[step, a, before][key]
                        h, ph, _ = data[step, a, after][key]
                        pairs.append((h-l)[[r["truth"], *r["letters"]]])
                        old, new = (chr(65+k) for k in (r["truth"], r["letters"][0]))
                        hits.append([pl != old == ph, pl == old != ph, pl != new == ph, pl == new != ph])
                        if before == "replay":
                            detail.write(json.dumps(dict(**r, arch=a, arm=after, step=step, field=field,
                                null=null, replay=l.tolist(), logits=h.tolist(), pred=ph, replay_pred=pl))+"\n")
                    diffs.append(pairs)
                    transitions.append(np.sum(hits, axis=0))
                result = estimates(letters, semantics, np.stack(diffs, axis=-1), draws)
                for j, (a, before, after) in enumerate(comparisons):
                    row = dict(step=step, field=field, truth="null" if null else "concrete",
                               arch=a, contrast=after+"_minus_"+before, exposed=exposed,
                               new_on_null=excluded, n=len(rows), products=len(set(pos)))
                    for metric, values in zip(("old_raw", "new_raw", "new_adjusted"), result[:, j], strict=True):
                        for suffix_name, v in zip(("", "_lo", "_hi"), values, strict=True):
                            row[metric+suffix_name] = float(v)
                    keys = ("old_gained", "old_lost", "new_gained", "new_lost")
                    row.update(zip(keys, transitions[j], strict=True))
                    yield row


def main(out):
    check(out.parent == ROOT/"scores" and out.resolve() == out and out.name.startswith("dscale4b-"),
          "use a new dscale4b score directory")
    locked(out / "plan.md", PLAN)
    anchors, suffix, data, parents = load()
    with (out/"detail.jsonl").open("x") as f:
        rows = list(summarize(anchors, suffix, data, f))
    with (out/"option_memory.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    hashes = {name: digest((out/name).read_bytes()) for name in ("option_memory.csv", "detail.jsonl")}
    script = Path(__file__)
    files = [script, script.with_name("view_diversity.py"), script.with_name("score_io.py"),
             script.with_name("data_build.py"), script.parents[1]/"tests/test_option_memory.py"]
    record = dict(cpu=sorted(os.sched_getaffinity(0)), host=platform.node(), python=sys.version,
                  numpy=np.__version__, plan=PLAN, command=sys.orig_argv, sources=SOURCES,
                  code={p.name: digest(p.read_bytes()) for p in files}, parents=parents, outputs=hashes,
                  seed=SEED, draws=DRAWS, anchors=ANCHOR, warm=WARM, replay=vd.REPLAY,
                  prefix=vd.PREFIX, transformed=NEW)
    with (out/"summary.json").open("x") as f:
        json.dump(record, f, indent=2, sort_keys=True)
    print(len(parents), "training panels verified,", len(rows), "contrasts", hashes)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

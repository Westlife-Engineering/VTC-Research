"""O5 fixed-prompt and fully reversed MCQs, restricted to the three opened panels."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from .data_build import key, render
from .score_io import NAMES, NONE, STEMS_V1, load_manifest

VERSION = "lt-swap-v1"
INPUTS = {
    "dev1": (192, "688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc"),
    "dev2": (192, "b4ca7277a0595e98c3504deba7f00918db7f052e039119e5734786614c652eb6"),
    "dev3a": (197, "4450a008502a31f02a4a5119239c9e2fe22728b466c7f9ba6d2bde72d998aac4"),
}
ORDERS = {
    "vis": ("Yes", "No"),
    "type": ("AK", "BX", "CH", "HS", NONE, "PS", "QS", "YW", "ZW"),
    "loc": ("upper-left", "upper-right", NONE, "lower-left", "lower-right"),
}
OUTPUTS = {
    "o5_dev1.jsonl": "eb2502d6cb4feb2c603526890befb142b196b326d8caa464e566fbc560cc5026",
    "o5_dev1_rev.jsonl": "eac081030d24af9de8b149c0efcae81c8808234d6c2cc7fa505f16c747296ed9",
    "o5_dev2.jsonl": "bfcddf1b88300a2cac55073274f8c611ad8a35b98c29108f1e11f21b68b6213d",
    "o5_dev2_rev.jsonl": "5fb0c122fff62ddc1ea3422399dcfb30e87490c539011cd933b5b81bb1757965",
    "o5_dev3a.jsonl": "2d9c6e9e6efd70a0b68570d84fc639d0f4e5985425add375d1f6e5bfd2c46fc3",
    "o5_dev3a_rev.jsonl": "a8a1fb27f14fad292114e413cb7fea0eed0a8d5c636db3df92964536939e5d9d",
}


def stem(source, reverse):
    if source not in INPUTS or type(reverse) is not bool:
        raise ValueError("unexpected source or order")
    return "o5_"+source+("_rev" if reverse else "")


def questions(row, source, reverse):
    name = stem(source, reverse)
    assert row["version"] == "lt-real-v1" and row["role"] == "design" and row["support_role"] == "bank"
    out = dict(row, version=VERSION, source_panel=source,
               option_order="reverse" if reverse else "forward", questions={})
    for field, order in ORDERS.items():
        old = row["questions"][field]
        truth = old["semantic_answer"]
        render(out, field, NAMES[field], order[::-1] if reverse else order, truth)
        out["questions"][field].update(question_id=key(VERSION, name, row["view_id"], field),
                                       parent_question_id=old["question_id"])
    return out


def wire(rows):
    return b"".join(json.dumps(row, separators=(",", ":")).encode()+b"\n" for row in rows)


def load(root, source):
    n, digest = INPUTS[source]
    path = Path(root)/(source+".jsonl")
    assert sha256(path.read_bytes()).hexdigest() == digest
    files = []
    rows, qs, info = load_manifest(path, tuple(ORDERS), files, shot=2)
    assert files[0]["sha256"] == digest and len(rows) == info["groups"] == info["objects"] == n
    assert len(qs) == 3*n and info["role"] == "design" and info["available"] == 2
    return rows


def check_pair(old, forward, reverse):
    unchanged = {k: v for k, v in old.items() if k not in ("version", "questions")}
    for row, direction in ((forward, "forward"), (reverse, "reverse")):
        assert row["version"] == VERSION and row["option_order"] == direction
        assert {k: row[k] for k in unchanged} == unchanged and tuple(row["questions"]) == tuple(ORDERS)
    for field, menu in ORDERS.items():
        a, b = forward["questions"][field], reverse["questions"][field]
        parent = old["questions"][field]
        assert a["parent_question_id"] == b["parent_question_id"] == parent["question_id"]
        assert a["semantic_answer"] == b["semantic_answer"] == parent["semantic_answer"]
        assert a["target"] + b["target"] == len(menu)-1
        for q, wanted in ((a, menu), (b, menu[::-1])):
            assert tuple(q["option_ids"].values()) == wanted
            assert q["prompt"].splitlines()[0] == STEMS_V1["design"][field]
            assert q["prompt"].splitlines()[-1] == "Answer with one option letter only."


def verify(root, directory):
    """Read-only replay against the exact original and derived byte locks."""
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    root, directory = Path(root), Path(directory)
    panels, prompts, slots = {}, {}, {}
    ids, parents, groups, objects, views, files, rgb, bank = (set() for _ in range(8))
    for source in INPUTS:
        rows = load(root, source)
        panels[source] = dict(groups=len(rows), visibility=Counter(r["visibility"] for r in rows))
        for r in rows:
            key_ = (r["category"], r["camera"])
            refs = tuple(tuple(r[k]) for k in ("support_group_ids", "support_view_ids",
                                                "support_sha256s", "supports"))
            assert slots.setdefault(key_, refs) == refs
            bank.update(r["support_group_ids"])
            for s, name in ((groups, "group_id"), (views, "view_id"), (objects, "object_id"),
                            (files, "image_sha256"), (rgb, "rgb_sha256")):
                assert r[name] not in s
                s.add(r[name])
            parents.update(q["question_id"] for q in r["questions"].values())
        both = []
        for reverse in (False, True):
            path = directory/(stem(source, reverse)+".jsonl")
            data = path.read_bytes()
            assert sha256(data).hexdigest() == OUTPUTS[path.name]
            assert wire([questions(r, source, reverse) for r in rows]) == data
            hashes = []
            shot1, qs, info = load_manifest(path, tuple(ORDERS), hashes, shot=1)
            assert len(shot1) == len(rows) and info["questions"] == 3*len(rows)
            assert hashes[0]["sha256"] == OUTPUTS[path.name] and ids.isdisjoint(qs)
            ids.update(qs)
            for r, old in zip(shot1, rows, strict=True):
                assert r["support_view_ids"] == old["support_view_ids"][:1]
            for _, field, q in qs.values():
                k = field + ("_rev" if reverse else "")
                assert prompts.setdefault(k, q["prompt"]) == q["prompt"]
            both.append(list(map(json.loads, data.splitlines())))
        for old, a, b in zip(rows, *both, strict=True):
            check_pair(old, a, b)
    assert len(groups) == 581 and len(ids) == 3486 and len(parents) == 4*581
    assert groups.isdisjoint(bank) and ids.isdisjoint(parents)
    assert views.isdisjoint(v for _, vpair, _, _ in slots.values() for v in vpair)
    assert files.isdisjoint(h for _, _, hpair, _ in slots.values() for h in hpair)
    assert len(set(prompts.values())) == len(prompts) == 6
    return dict(version=VERSION, inputs=INPUTS, outputs=OUTPUTS, panels=panels, prompts=prompts,
                groups=len(groups), questions=len(ids), cells=len(slots),
                first_support_views=len({v[1][0] for v in slots.values()}),
                first_support_groups=len({v[0][0] for v in slots.values()}))


def build(root, out):
    root, out = Path(root), Path(out).resolve()
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only with assertions enabled")
    if out.parent != (root/"scores").resolve() or not out.name.startswith("swap-panel-"):
        raise ValueError("expected a dedicated scores/swap-panel-* directory")
    draft = out/"draft"
    draft.mkdir(parents=True)
    for source in INPUTS:
        rows = load(root/"manifests", source)
        for rev in (False, True):
            data = wire([questions(r, source, rev) for r in rows])
            name = stem(source, rev)+".jsonl"
            assert sha256(data).hexdigest() == OUTPUTS[name]
            with (draft/name).open("xb") as f:
                f.write(data)
    report = verify(root/"manifests", draft)
    paths = [Path(__file__).with_name(k+".py") for k in ("swap_panel", "score_io", "data_build")]
    report.update(python=sys.version, sources={p.name: sha256(p.read_bytes()).hexdigest() for p in paths})
    with (out/"summary.json").open("x") as f:
        print(json.dumps(report, sort_keys=True, indent=2), file=f)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    build(Path(os.environ["LT_ROOT"]), args.out)
    print(args.out/"summary.json", sha256((args.out/"summary.json").read_bytes()).hexdigest())

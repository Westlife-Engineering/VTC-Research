"""DScale7b. Training labels only. Audit the two matched horizons without loading a model."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from math import fsum, log, log2
import os
from pathlib import Path

from . import axis_questions as aq, view_diversity as vd
from .data_build import LOC, NONE, TYPES, key
from .score_io import NAMES, check

# Freeze AXIS-QUESTIONS.md independently of the training entry point.
LAYOUT = "782f7103d975536ab294860081e03fa6d7544da037fe5a4803e7f00a16bbd349"
LOCKS = {
    "replay": vd.REPLAY,
    "coarse_first": "401a1016d13298f61058d80d212227f7511383feb104e3b1b9589960bb98d3ad",
    "coarse_last": "911f199dba0d58fb641d37ddd3a402306a8d8d755ebd2e58e754709c60001d42",
    "factored": "0e1e6a515aa837e1d8d7492d340dd65eb43d3d808ee2af1c2693a5fdc10f61f9",
    "reword": "3dde258fdd2de6dc16d5cc977e6fd358f804f8230874529e6a02243a15e387d6",
}
MENUS = NAMES | aq.OPTIONS
STATES = [(NONE, NONE), *product(TYPES, LOC)]


def tasks(arm, first):
    check(arm in LOCKS and first in aq.AXES, "unknown arm or axis")
    second = aq.AXES[1 - aq.AXES.index(first)]
    return (first if arm in ("coarse_first", "factored") else "vis", "type",
            second if arm in ("coarse_last", "factored") else "loc")


def project(arm, first, code, quadrant):
    """Forward map from the allowed semantics, independent of the generated menus."""
    vertical, horizontal = (NONE, NONE) if quadrant == NONE else quadrant.split("-")
    values = dict(vis="No" if quadrant == NONE else "Yes", type=code, loc=quadrant,
                  left_right=horizontal, upper_lower=vertical)
    return tuple(values[k] for k in tasks(arm, first))


def decode(source, row, first, arm):
    """Check menu indices and question identities, then drop all presentation data."""
    aq.answers(source)  # checks train roles, original answers and majority from mask counts
    view = source["view_id"]
    check(row["view_id"] == view and row["role"] == row["support_role"] == "train", "row drift")
    actual = []
    for slot, kind in zip(vd.FIELDS, tasks(arm, first), strict=True):
        q = row["questions"][slot]
        new = kind != slot or (arm == "reword" and slot != "type")
        version = aq.VERSION if new else "v1"
        check(q.get("semantic_field", slot) == kind and q["question_id"] == key(version, view, kind),
              "task or question identity")
        letters, ids, index = q["letters"], q["option_ids"], q["target"]
        check(letters == list(ids) and len(ids) == len(MENUS[kind]) and
              set(ids.values()) == MENUS[kind].keys() and 0 <= index < len(ids) and
              letters[index] == q["answer"] and ids[q["answer"]] == q["semantic_answer"],
              "answer mapping")
        actual.append(ids[letters[index]])
    t, q = source["code"], source["loc"]
    check((t, q) in STATES and tuple(actual) == project(arm, first, t, q), "semantic projection")
    a, _, b = actual
    return dict(s=first, v=q != NONE, t=t, q=q, a=a, b=b)


def counts(rows, keys):
    return Counter(tuple(r[k] for k in keys) for r in rows)


def entropy(rows, keys, given="s"):
    """Empirical conditional entropy in bits, weighted by observations, not by cells."""
    joint, context = counts(rows, given + keys), counts(rows, given)
    return fsum(n * log2(context[k[:len(given)]] / n) for k, n in joint.items()) / len(rows)


def summarize(rows, arm):
    """s = first axis. a,t,b = the three decoded labels. q includes the negative class."""
    inverse = defaultdict(set)
    for first in aq.AXES:
        for t, q in STATES:
            inverse[(first, *project(arm, first, t, q))].add(q)
    observed = defaultdict(set)
    for r in rows:
        k = (r["s"], r["a"], r["t"], r["b"])
        check(r["q"] in inverse[k], "unsupported semantic combination")
        observed[k].add(r["q"])
    freq = counts(rows, "satb")
    strict = sum(n for k, n in freq.items() if len(inverse[k]) == 1)
    sample = sum(n for k, n in freq.items() if len(observed[k]) == 1)

    def h(keys, given="s"):
        return entropy(rows, keys, given)

    marginal = [h(k) for k in "atb"]
    original, joint = h("tq"), h("atb")
    extra, lost = h("ab", "stq"), h("q", "satb")
    check(extra == 0 and abs(original - joint - lost) < 1e-12, "information balance")
    check(all(h("v", "s" + k) == 0 for k in "atb"), "visibility ambiguity")
    check(strict == (sum(not r["v"] for r in rows) if arm == "coarse_last" else len(rows)),
          "unexpected inverse")
    return dict(n=len(rows), strict_unique=strict, sample_unique=sample,
                bits=dict(original=original, joint=joint, extra=extra, lost=lost,
                          lost_without_type=h("q", "sab"), marginals=marginal,
                          private=[h("a", "stb"), h("t", "sab"), h("b", "sat")],
                          redundancy=fsum(marginal)-joint, repeated_visibility=2*h("v"),
                          position_given_type=h("ab", "st"), quadrant_given_type=h("q", "st"),
                          type_quadrant_mi_given_visibility=h("q", "sv")-h("q", "st"),
                          outer_mi_given_visibility=h("a", "sv")+h("b", "sv")-h("ab", "sv")))


def identities(rows):
    ids, semantic = set(), set()
    for r in rows:
        for f in vd.FIELDS:
            q = r["questions"][f]
            ids.add(q["question_id"])
            semantic.add((r["view_id"], q.get("semantic_field", f)))
    check(len(ids) == len(semantic) == len(rows)*3, "duplicate question or image-task pair")
    return ids, semantic


def uniform_ce(widths):
    # Each menu has exactly one negative answer. Decompose the uniform *distribution*
    # into visibility and conditional positive choice, at the observed 1/2 prevalence.
    per_slot = [log(k) for k in widths]
    gate = fsum(log(k) + log(k/(k-1)) for k in widths) / 6
    detail = fsum(log(k-1) for k in widths) / 3
    mean = fsum(per_slot) / 3
    check(abs(gate + detail/2 - mean) < 1e-12, "uniform CE decomposition")
    return dict(widths=widths, uniform_nats=per_slot, mean_uniform_nats=mean,
                visibility_nats=gate, detail_given_visible_nats=detail)


def audit(root):
    rows = vd.paired_train(root)
    prefix = vd.read_train(root/"manifests/a2_original_3072.jsonl", 3072, vd.PREFIX)
    prior_ids, prior_tasks = identities(prefix)
    layout = aq.design(len(rows))
    check(vd.rows_hash(layout) == LAYOUT, "axis design lock")
    report = dict(prefix=vd.PREFIX, layout=LAYOUT, arms={})
    for arm, lock in LOCKS.items():
        changed = rows if arm == "replay" else aq.transform(rows, arm)
        check(vd.rows_hash(changed) == lock, "changed suffix lock")
        labels = [decode(r, x, plan["vis"][0], arm)
                  for r, x, plan in zip(rows, changed, layout, strict=True)]
        widths, = {tuple(len(MENUS[f]) for f in tasks(arm, s)) for s in aq.AXES}
        result = dict(suffix=lock, horizons={}, **uniform_ce(widths))
        for step in (576, 672):
            n = (step-384)*8
            part = labels[:n]
            ids, semantic = identities(changed[:n])
            hist = counts(part, "stq")
            scope = dict(n=n, suffix_hash=vd.rows_hash(changed[:n]), new_ids=len(ids-prior_ids),
                         new_image_tasks=len(semantic-prior_tasks), total_ids=len(ids|prior_ids),
                         total_image_tasks=len(semantic|prior_tasks), order_type_quadrant=[
                             [*k, v] for k, v in sorted(hist.items())])
            for name, group in (("all", part), ("visible", [r for r in part if r["v"]])):
                check(len(group) == (n if name == "all" else n//2), "unexpected visibility counts")
                scope[name] = dict(pooled=summarize(group, arm))
                for s in aq.AXES:
                    scope[name][s] = summarize([r for r in group if r["s"] == s], arm)
            result["horizons"][str(step)] = scope
        report["arms"][arm] = result
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    root = Path(os.environ["LT_ROOT"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and out.resolve() == out and
          out.parent == root/"scores" and out.name.startswith("axis-information-"), "CPU path")
    out.mkdir()
    report = audit(root)
    with (out/"summary.json").open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print("DScale7b train labels verified", out/"summary.json")


if __name__ == "__main__":
    main()

"""V5. Paired readouts from the 16 combinations of completed global writes."""
import argparse
from collections import defaultdict
import csv
from itertools import combinations, product
import json
import math
from pathlib import Path
import shlex
import sys

import numpy as np

from .config import EXP, digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_fuse import read, require, sha
from .inc_fuse_stats import SUPPORTS, bootstrap
from .inc_recipient_stats import CROSS, FLAGS, MODELS, REGIONS, TERMS, estimates
from .inc_restore_input import X_GRAPH
from .runlog import write_json

BLOCKS = (8, 16, 24, 32)
ARMS = tuple(f"{i:04b}" for i in range(16))
PRIMARY = {"early": "1100", "late": "0011"}
CORNERS = ("0000", "1100", "0011", "1111")
DIRECT = (*((a, "0000") for a in ARMS[1:]),
          *(("1111", a) for a in ARMS[1:-1]), ("1100", "0011"))
METRICS = ("rank", "D", "C", "V_m", "N_m", "yes_sep", "V_yes", "N_yes")
SHAPLEY = (*(f"phi{b}" for b in BLOCKS), "early", "late", "early-late")
DRAWS, SEED = 4000, 42


def index(rows):
    """Pair, model and support must have all 32 region/arm outcomes exactly once."""
    pairs, data = {}, {}
    for row in rows:
        key = i, m, s, g, a = tuple(row[k] for k in ("pair_id", "model", "support", "region", "arm"))
        require(None not in row and None not in row.values() and i and m in MODELS and s in SUPPORTS
                and g in REGIONS and a in ARMS and key not in data, f"case key {key}")
        meta = {k: row[k] for k in ("product", "camera", "batch", "bin", "code")}
        nt, nu = int(row["n_t"]), int(row["n_u"])
        require(all(meta.values()) and 1 <= nt <= 12 and nu == 576-32*nt, f"identity or budget {key}")
        require(all(str(row[k]) in ("0", "1") for k in (*FLAGS, "same_p")), f"flag {key}")
        meta.update(n_t=nt, n_u=nu, same_p=int(row["same_p"]))
        require(pairs.setdefault(i, meta) == meta, f"pair drift {key}")
        values = (float(row["v"]), float(row["n"]), *(int(row[k]) for k in FLAGS))
        for side in (0, 1):
            margin, yes, invalid, tie, changed = values[side::2]
            require(math.isfinite(margin) and yes+invalid <= 1 and changed <= tie, f"answer {key}")
        data[key] = values
    require(pairs and len(data) == len(pairs)*len(MODELS)*len(SUPPORTS)*len(REGIONS)*len(ARMS),
            "incomplete crossing")
    return pairs, data


def metrics(data, ids, m, s):
    """Evaluate nonlinear answers on each physical arm before any subtraction."""
    values = np.array([[[data[i, m, s, g, a] for a in ARMS] for g in REGIONS] for i in ids])
    v, n = values[..., 0], values[..., 1]
    x = {k: values[..., j] for j, k in enumerate(FLAGS, 2)}
    x.update(V_m=v, N_m=n, D=v-n, C=(v+n)/2, rank=(v > n).astype(float), rank_tie=(v == n).astype(float),
             yes_sep=x["V_yes"]-x["N_yes"], N_correct=1-x["N_yes"]-x["N_invalid"])
    return x


def effects(values):
    """Pair x region x arm -> paired contrasts with columns T, P, E."""
    raw = {a: values[..., j] for j, a in enumerate(ARMS)}
    diff = {a+"-"+b: raw[a]-raw[b] for a, b in DIRECT}
    diff["1111-1100-0011+0000"] = diff["1111-1100"]-diff["0011-0000"]

    # MSB is block 8. Sizes 0..3 have 1,3,3,1 subsets respectively.
    # Accumulate in twelfths so a cancelling pair of marginal effects is exactly zero.
    bits = dict(zip(BLOCKS, (8, 4, 2, 1), strict=True))
    for b, bit in bits.items():
        diff[f"phi{b}"] = sum((3, 1, 1, 3)[j.bit_count()] * (values[..., j | bit]-values[..., j])
                              for j in range(16) if not j & bit)
    diff["early"] = diff["phi8"]+diff["phi16"]
    diff["late"] = diff["phi24"]+diff["phi32"]
    diff["early-late"] = diff["early"]-diff["late"]
    for b, c in combinations(BLOCKS, 2):
        u, v = bits[b], bits[c]
        diff[f"interaction{b}_{c}"] = sum(
            (values[..., j | u | v]-values[..., j | u]) - (values[..., j | v]-values[..., j])
            for j in range(16) if not j & (u | v)) / 4

    out = {}
    for name, z in diff.items():
        terms = np.column_stack((z, z[:, 0]-z[:, 1]))
        out[name] = terms / 12 if name in SHAPLEY else terms
    require(np.allclose(sum(out[f"phi{b}"] for b in BLOCKS), out["1111-0000"], rtol=1e-12, atol=1e-12),
            "pairwise Shapley sum")
    return out


def transitions(tabs, x, subsets, m, s):
    """Only observed arm-to-arm changes. Keep rank ties and invalid answers separate."""
    for j, g in enumerate(REGIONS):
        for name, mask in subsets.items():
            head = dict(stratum=name, model=m, support=s, region=g, n=int(mask.sum()))
            z = {k: col[mask, j] for k, col in x.items()}
            for b, a in enumerate(ARMS):
                counts = {k: int(z[k][:, b].sum()) for k in (*FLAGS, "N_correct", "rank", "rank_tie")}
                tabs["answers"].append(dict(head, arm=a, **counts))
            for k in ("rank", "V_yes", "N_correct", "N_yes", "V_invalid", "N_invalid"):
                for a, ref in DIRECT:
                    before, after = z[k][:, ARMS.index(ref)], z[k][:, ARMS.index(a)]
                    tabs["changes"].append(dict(head, contrast=a+"-"+ref, reference=ref, arm=a, metric=k,
                        before=int(before.sum()), after=int(after.sum()), added=int((after > before).sum()),
                        lost=int((after < before).sum())))
            # A ceiling on strict wins can induce a negative interaction despite additive D.
            # Keep all four corners together and show the underlying continuous changes.
            for k, score in (("rank", "D"), ("V_yes", "V_m"), ("N_yes", "N_m")):
                idx = [ARMS.index(a) for a in CORNERS]
                codes = z[k][:, idx].astype(int) @ [8, 4, 2, 1]
                for pattern in np.unique(codes):
                    selected = codes == pattern
                    avg = z[score][selected][:, idx].mean(0)
                    tabs["patterns"].append(dict(head, metric=k, pattern=ARMS[pattern], count=int(selected.sum()),
                        score=score, **{"mean_"+a: avg[t] for t, a in enumerate(CORNERS)},
                        interaction=avg[3]-avg[1]-avg[2]+avg[0]))


def contrasts(tabs, pairs, ids, data, subsets):
    cols = {}
    for s, m in product(SUPPORTS, MODELS):
        x = metrics(data, ids, m, s)
        transitions(tabs, x, subsets, m, s)
        block = {k: effects(x[k]) for k in METRICS}
        for k in METRICS:
            for j, term in enumerate(TERMS[:2]):
                for b, a in enumerate(ARMS):
                    cols[m, s, a, term, k] = x[k][:, j, b]
        for c in block["rank"]:
            fields = {}
            for j, term in enumerate(TERMS):
                for k in METRICS:
                    values = block[k][c][:, j]
                    fields[term+"_"+k] = values
                    cols[m, s, c, term, k] = values
            for b, i in enumerate(ids):
                tabs["examples"].append(dict(pair_id=i, **pairs[i], model=m, support=s, contrast=c,
                                              **{k: v[b] for k, v in fields.items()}))
    for (m, s, c, t, k), z in list(cols.items()):
        if m == "ad" and k in CROSS:
            cols["ad-qwen", s, c, t, k] = z-cols["qwen", s, c, t, k]
    return list(cols), np.column_stack(list(cols.values()))


def decisions(main):
    """Each gate must hold for the same contrast and direction under both supports."""
    cells = {(z["model"], z["support"], z["contrast"], z["term"], z["metric"]): z
             for z in main if z["stratum"] == "all"}
    results = defaultdict(list)

    def both(m, c, k, field="lo", term="E"):
        return [cells[m, s, c, term, k][field] for s in SUPPORTS]

    def positive(m, c, k, direction=1, point=False):
        field = "value" if point else "lo" if direction == 1 else "hi"
        return int(all(direction * z > 0 for z in both(m, c, k, field, "T" if point else "E")))

    for m in MODELS:
        decisions = []
        for group, a in PRIMARY.items():
            c = a+"-0000"
            checks = dict(E_rank_size=int(min(both(m, c, "rank", "value")) >= .05),
                          E_rank_lower=positive(m, c, "rank"), E_D_lower=positive(m, c, "D"),
                          T_rank_lower=int(min(both(m, c, "rank", term="T")) > 0),
                          T_D_lower=int(min(both(m, c, "D", term="T")) > 0),
                          residual_E_rank_bounded=int(max(both(m, "1111-"+a, "rank", "hi")) < .05))
            decisions.append(dict(model=m, group=group, arm=a, **checks, passed=int(all(checks.values()))))
        for row in decisions:
            row["both_sufficient"] = int(all(z["passed"] for z in decisions))
        results["decision"].extend(decisions)
        for group, direction in (("early", 1), ("late", -1)):
            c = "early-late"
            for k in ("rank", "yes_sep"):
                checks = {}
                for metric in (("rank", "D") if k == "rank" else ("yes_sep",)):
                    checks["E_"+metric] = positive(m, c, metric, direction)
                    checks["T_"+metric] = positive(m, c, metric, direction, point=True)
                results["dominance"].append(dict(model=m, group=group, metric=k, **checks,
                                                  passed=int(all(checks.values()))))
                if m == "ad":
                    diff = dict(ad_passed=int(all(checks.values())),
                                segment_lower=positive("ad-qwen", group, k),
                                segment_gap=positive("ad-qwen", c, k, direction))
                    results["increment"].append(dict(group=group, metric=k, **diff, passed=int(all(diff.values()))))
    return results


def summarize(pairs, data, draws=DRAWS):
    ids = sorted(pairs)
    products = sorted({p["product"] for p in pairs.values()})
    groups = np.array([products.index(pairs[i]["product"]) for i in ids])
    weights = bootstrap(len(products), draws, SEED)
    subsets = {"all": np.ones(len(ids), bool)}
    for key, val, name in (("bin", "tiny", "tiny"), ("code", "QS", "QS"),
                           ("same_p", 1, "same_p"), ("same_p", 0, "changed_p")):
        mask = np.array([pairs[i][key] == val for i in ids])
        if mask.any():
            subsets[name] = mask
    tabs = defaultdict(list)
    labels, values = contrasts(tabs, pairs, ids, data, subsets)
    require(np.isfinite(values).all(), "nonfinite contrast")
    # Bootstrap discrete Shapley contributions in integer twelfths. In particular,
    # equal wins and losses must not produce a spurious nonzero CI boundary.
    scaled = [j for j, (_, _, c, _, k) in enumerate(labels) if c in SHAPLEY and k in CROSS]
    values[:, scaled] = np.rint(12*values[:, scaled])
    for name, mask in dict(subsets, product_equal=subsets["all"]).items():
        estimates(tabs, labels, values, groups, products, weights, name, mask)
    for tab, fields in (("main", ("value", "lo", "hi")), ("product", ("value", "omitted_value"))):
        for row in tabs[tab]:
            if row["contrast"] in SHAPLEY and row["metric"] in CROSS:
                for field in fields:
                    row[field] /= 12
    tabs.update(decisions(tabs["main"]))
    return tabs


def run(root, out):
    require(__debug__ and out == root/"summary/write-stats" and not out.exists(), "fresh V5 output only")
    src = root/"summary/write"
    proof = {}
    meta = json.loads(read(src/"audit.json", proof))
    raw = read(src/"cases.csv", proof)
    require(meta.get("stage") == "write01" and meta.get("manifest") == X_MANIFEST and
            meta.get("n") == X_GRAPH["pairs"] and meta.get("root", str(root)) == str(root) and
            meta.get("sha", {}).get("cases.csv") == sha(raw), "V5 source audit")
    reader = csv.DictReader(raw.decode().splitlines(), strict=True)
    require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), "duplicate header")
    pairs, data = index(reader)
    require(len(pairs) == meta["n"] and len({p["product"] for p in pairs.values()}) == X_GRAPH["products"]
            and sum(1-p["same_p"] for p in pairs.values()) == X_GRAPH["changed"], "X coverage")
    tabs = summarize(pairs, data, draws=DRAWS)
    require(all(digest(p) == h for p, h in proof.items()), "input changed")
    out.mkdir()
    for k, rows in tabs.items():
        table(out/(k+".csv"), rows)
    modules = ("inc_write_stats", "inc_recipient_stats", "inc_cascade", "inc_restore_input",
               "inc_fuse", "inc_fuse_stats", "inc_account", "config", "runlog")
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), root=str(root), inputs=proof,
        manifest=X_MANIFEST, n=len(pairs), cases=len(data), draws=DRAWS, seed=SEED, numpy=np.__version__,
        modules={k: digest(EXP/"e002"/(k+".py")) for k in modules},
        sha={k+".csv": digest(out/(k+".csv")) for k in tabs},
        decision=tabs["decision"], dominance=tabs["dominance"], increment=tabs["increment"],
        scope="V5 on exposed S9 pairs, label-derived masks, read all U and 576 support rows without comparison "
              "rows. Each completed write contains its earlier context. No claim of layer removal or first onset.",
        inference="Pair-weighted percentile 95% intervals from common draws of sorted products with replacement. "
                  "Redraw fewer than two distinct products. Omit empty subset draws. Supports remain separate. "
                  "Tiny and QS refer to V. same_p uses identical P across supports. product_equal averages "
                  "product means. omitted_value drops the named product.",
        effects="Bits from left to right are blocks 8,16,24,32. One takes the open write and zero the closed. "
                "Raw arms have T and P. E for a contrast subtracts the P contrast from the T contrast. "
                "D=V_m-N_m, C=(V_m+N_m)/2, rank=1(D>0), yes_sep=V_yes-N_yes. Rates are fractions. "
                "ad-qwen compares rank and Yes quantities only, paired before resampling.",
        attribution="phiB averages adding B over subset sizes 0..3 equally, equally within size. "
                    "Their sum matches 1111-0000 for every pair, term and metric within 1e-12 absolute and "
                    "relative tolerance. early=phi8+phi16, late=phi24+phi32. interactionB_C averages second "
                    "differences over all four configurations of the other blocks.",
        trace="examples records all pair contrasts, with raw scores in cases. Changes count physical arms "
              "reference to arm. Correctness uses V_yes and N_correct, invalid answers are wrong. Ties "
              "stay in denominators. patterns gives event indicators in order 0000,1100,0011,1111, with "
              "conditional means and interaction of the corresponding continuous score. Descriptive only.",
        gates="All pairs and both supports, no multiplicity adjustment. Sufficiency requires E rank >=.05, "
              "E and T rank and D lower>0, 1111 minus group E rank upper<.05. Both groups may pass. "
              "Dominance tests target minus opposite group Shapley sums with positive E lower and T point "
              "on rank and D jointly. yes_sep is screened separately. AD increment further requires positive "
              "ad-qwen E lower for the target sum and target-minus-opposite gap on the same event."))
    print(out, {k: len(v) for k, v in tabs.items()}, tabs["decision"], tabs["dominance"], tabs["increment"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve())

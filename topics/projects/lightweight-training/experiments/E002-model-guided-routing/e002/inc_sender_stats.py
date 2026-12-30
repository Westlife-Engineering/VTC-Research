"""V1. Within-receiver sender contrasts and paired product intervals on exposed X."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import product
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
from .inc_restore_input import X_GRAPH
from .runlog import write_json

MODELS = ("ad", "qwen")
ROLES = "VNO"
REGIONS = ("t", "p")
KINDS = ("kv", "k", "v")
FLAGS = ("yes", "invalid", "tie", "changed_tie")
FIELDS = ("m", *FLAGS)
ARMS = tuple((r, d, g, k) for r, d in product(ROLES, repeat=2)
             for g, k in ((("a", "a"),) if r == d else product(REGIONS, KINDS)))
PRIMARY, REPEAT, NORMAL = "O.V-N", "N.V-O", "V.N-O"
FIXED = {f"{r}.{a}-{b}": (r, a, b) for r, a, b in ("OVN", "NVO", "VNO", "VVN", "NVN")}
CROSS = ("W", "win", "yes", "rank", "V_yes", "N_yes", "yes_sep")
DRAWS, SEED = 4000, 42
EXPECTED = dict(n=X_GRAPH["pairs"], products=X_GRAPH["products"], same_p=227, R1=174, R2=177)


def index(rows):
    """One identity and C2 partition per pair. O is the peer's N, potentially reused."""
    pairs, views, data = {}, {}, {}
    for row in rows:
        key = i, m, s, r, d, g, k = tuple(row[f] for f in
            ("pair_id", "model", "support", "receiver", "donor", "region", "kind"))
        require(None not in row and None not in row.values() and i and m in MODELS and s in SUPPORTS and
                (r, d, g, k) in ARMS and key not in data, f"case key {key}")
        meta = {f: row[f] for f in ("product", "camera", "batch", "bin", "code", "anchor", "peer")}
        nt, nu = int(row["n_t"]), int(row["n_u"])
        anchor = SUPPORTS[sha256(("C2-"+i).encode()).digest()[0] % 2]
        require(all(meta.values()) and meta["peer"] != i and meta["anchor"] == anchor and
                1 <= nt <= 12 and nu == 576-32*nt, f"identity or budget {key}")
        require(all(str(row[f]) in ("0", "1") for f in (*FLAGS, "same_p")), f"flag {key}")
        meta.update(n_t=nt, n_u=nu, same_p=int(row["same_p"]))
        require(pairs.setdefault(i, meta) == meta, f"pair drift {key}")
        view = row["view_id"]
        require(view and views.setdefault((i, r), view) == view, f"receiver drift {key}")
        value = margin, yes, invalid, tie, changed = (float(row["m"]), *(int(row[f]) for f in FLAGS))
        require(math.isfinite(margin) and yes+invalid <= 1 and changed <= tie, f"answer {key}")
        data[key] = value
    require(pairs and len(data) == len(pairs)*len(MODELS)*len(SUPPORTS)*len(ARMS), "incomplete crossing")
    require(len({p["peer"] for p in pairs.values()}) == len(pairs), "repeated peer")
    groups, owners = defaultdict(set), {}
    for i, p in pairs.items():
        peer = p["peer"]
        groups[p["product"], p["camera"]].update((i, peer))
        for r in ROLES:
            view = views[i, r]
            owner = (peer, "N") if r == "O" else (i, r)
            require(owners.setdefault(view, owner) == owner, f"aliased view {i} {r}")
            p[r+"_view"] = view
        if peer in pairs:
            require((p["product"], p["camera"], p["O_view"]) ==
                    (pairs[peer]["product"], pairs[peer]["camera"], views[peer, "N"]), f"peer mismatch {i}")
    # Groups can have missing pairs. An observed peer must still be the next known ID.
    for group in groups.values():
        ids = sorted(group)
        require(len(ids) <= 4, "product-camera group")
        for i, peer in zip(ids, ids[1:]+ids[:1]):
            require(i not in pairs or pairs[i]["peer"] == peer, f"peer order {i}")
    return pairs, data


def endpoints(data, ids, m, s):
    """Index physical endpoints once. Only mixed endpoints have a region and replacement kind."""
    result = {}
    for arm in ARMS:
        arr = np.array([data[(i, m, s, *arm)] for i in ids])
        result[arm] = {f: arr[:, j] for j, f in enumerate(FIELDS)}
    return result


def donor(a, b):
    """All comparisons are within one pair. A score tie is independent of the BF16 flag."""
    f = a["m"]-b["m"]
    win, tie = (f > 0).astype(float), (f == 0).astype(float)
    return dict(F=f, win=win, tie=tie, W=win+.5*tie, yes=a["yes"]-b["yes"])


def paired(v, n):
    d = v["m"]-n["m"]
    return dict(D=d, C=(v["m"]+n["m"])/2, rank=(d > 0).astype(float), rank_tie=(d == 0).astype(float),
                V_m=v["m"], N_m=n["m"], V_yes=v["yes"], N_yes=n["yes"], yes_sep=v["yes"]-n["yes"])


def difference(a, b):
    return {name: a[name]-b[name] for name in a}


def effects(raw):
    """Construct direct scores before subtracting placebo, controls, kinds or models."""
    identity = paired(raw["V", "V", "a", "a"], raw["N", "N", "a", "a"])
    result = {("a", "identity"): identity}
    for k in KINDS:
        # A self donor has just one observation, shared across T and P.
        endpoint = {}
        for r, d in product(ROLES, repeat=2):
            regions = ("a",) if r == d else REGIONS
            rows = [raw[r, d, g, "a" if r == d else k] for g in regions]
            endpoint[r, d] = {f: np.column_stack([z[f] for z in rows]) for f in ("m", "yes")}
        for c, (r, a, b) in FIXED.items():
            result[k, c] = donor(endpoint[r, a], endpoint[r, b])
        result[k, "O-V"] = difference(result[k, PRIMARY], result[k, NORMAL])
        result[k, "swap"] = paired(endpoint["V", "N"], endpoint["N", "V"])
        result[k, "bothO"] = paired(endpoint["V", "O"], endpoint["N", "O"])
        for c in ("swap", "bothO"):
            result[k, "identity-"+c] = difference({f: x[:, None] for f, x in identity.items()}, result[k, c])
        result[k, "bothO-swap"] = difference(result[k, "bothO"], result[k, "swap"])
        require(np.allclose(result[k, "identity-swap"]["D"],
                            result[k, "V.V-N"]["F"]+result[k, "N.V-N"]["F"]), "sender decomposition")
    for c in (*FIXED, "O-V"):
        for a, b in (("kv", "v"), ("kv", "k"), ("k", "v")):
            result[a+"-"+b, c] = difference(result[a, c], result[b, c])
        result["kv-k-v", c] = {"F": result["kv-k", c]["F"]-result["v", c]["F"]}
    return result


def transitions(tabs, raw, scored, subsets, m, s):
    """Original to intervention and right donor to left donor. Include every invalid answer."""
    states = {arm: (z["yes"]+2*z["invalid"]).astype(int) for arm, z in raw.items()}
    ranks = {}

    def state(r, d, g, k):
        return states[r, d, "a", "a"] if r == d else states[r, d, g, k]

    for j, g in enumerate(REGIONS):
        for k, c in product(KINDS, ("identity", "swap", "bothO")):
            z = scored["a" if c == "identity" else k, c]
            rank = (z["rank"]+2*z["rank_tie"]).astype(int)
            ranks[g, k, c] = rank if c == "identity" else rank[:, j]
    for label, mask in subsets.items():
        head = dict(model=m, support=s, stratum=label, n=int(mask.sum()))
        for (r, d, g, k), z in raw.items():
            totals = {name: int(z[name][mask].sum()) for name in FLAGS}
            tabs["answers"].append(dict(head, receiver=r, donor=d, region=g, kind=k, **totals,
                                        no=head["n"]-totals["yes"]-totals["invalid"]))

        def log(c, side, before, after, x, y):
            counts = np.bincount((3*x+y)[mask], minlength=9).reshape(3, 3)
            good = int(side in ("V", "rank"))
            tabs["changes"].append(dict(head, region=g, kind=k, contrast=c, side=side,
                before=before, after=after, added=int(counts[:, 1].sum()-counts[1, 1]),
                removed=int(counts[1].sum()-counts[1, 1]),
                rescued=int(counts[:, good].sum()-counts[good, good]),
                lost=int(counts[good].sum()-counts[good, good]),
                **{f"n{i}{j}": int(counts[i, j]) for i, j in product(range(3), repeat=2)}))

        for g, k in product(REGIONS, KINDS):
            for c, (r, a, b) in FIXED.items():
                log(c, r, b, a, state(r, b, g, k), state(r, a, g, k))
            for d in "VN":
                log(f"O.{d}-O", "O", "O", d, state("O", "O", g, k), state("O", d, g, k))
            for c, before, after, left, right in (
                ("identity-swap", "identity", "swap", "VN", "NV"),
                ("identity-bothO", "identity", "bothO", "VN", "OO"),
                ("bothO-swap", "swap", "bothO", "NV", "OO")):
                for r, a, b in zip("VN", left, right):
                    log(c, r, before, after, state(r, a, g, k), state(r, b, g, k))
                log(c, "rank", before, after, ranks[g, k, before], ranks[g, k, after])


def contrasts(tabs, pairs, ids, data, subsets):
    cols = {}
    for s, m in product(SUPPORTS, MODELS):
        raw = endpoints(data, ids, m, s)
        scored = effects(raw)
        transitions(tabs, raw, scored, subsets, m, s)
        examples = [dict(pair_id=i, **pairs[i], model=m, support=s) for i in ids]
        for (r, d, g, k), z in raw.items():
            for j, row in enumerate(examples):
                row.update({f"{k}_{g}_{r}{d}_{f}": float(x[j]) if f == "m" else int(x[j]) for f, x in z.items()})
        for (k, c), block in scored.items():
            for f, x in block.items():
                terms = {"A": x} if k == "a" else {"T": x[:, 0], "P": x[:, 1], "E": x[:, 0]-x[:, 1]}
                for t, z in terms.items():
                    cols[m, s, k, c, t, f] = z
                    if m == "qwen" and f in CROSS:
                        cols["ad-qwen", s, k, c, t, f] = cols["ad", s, k, c, t, f]-z
                    if c == PRIMARY or (t == "E" and k in KINDS):
                        name = f"{k}_{t}_{c}_{f}"
                        for j, row in enumerate(examples):
                            row[name] = float(z[j])
        tabs["examples"].extend(examples)
    return list(cols), np.column_stack(list(cols.values()))


def estimates(tabs, labels, values, groups, products, weights, name, mask):
    """The peer never gets its own sampling weight. Draw zero counts each product once."""
    sizes = np.bincount(groups[mask], minlength=len(products))
    sums = np.zeros((len(products), len(labels)))
    np.add.at(sums, groups[mask], values[mask])
    den = sizes
    if name == "product_equal":
        sums /= np.maximum(sizes[:, None], 1)
        den = (sizes > 0).astype(int)
    counts = weights @ den
    keep = counts > 0
    require(keep[0] and keep.sum() >= 2, f"empty draws for {name}")
    w = weights[keep].astype(float)
    n = int(sizes.sum())
    for start in range(0, len(labels), 128):
        draws = w @ sums[:, start:start+128] / counts[keep, None]
        lo, hi = np.quantile(draws[1:], [.025, .975], axis=0)
        for j, (m, s, k, c, t, f) in enumerate(labels[start:start+128]):
            head = dict(model=m, support=s, kind=k, contrast=c, term=t, metric=f)
            tabs["main"].append(dict(head, stratum=name, n=n, products=int((sizes > 0).sum()), draws=len(w)-1,
                                     value=float(draws[0, j]), lo=float(lo[j]), hi=float(hi[j])))
            if name == "all":
                totals = sums[:, start+j]
                total = totals.sum()
                for p, label in enumerate(products):
                    other = n-sizes[p]
                    tabs["product"].append(dict(head, product=label, n=sizes[p], value=totals[p]/sizes[p],
                        omitted_n=other, omitted_value=(total-totals[p])/other))


def decisions(main):
    """All-pair gates only. Compare lower bounds with zero strictly, sizes inclusively."""
    cells = {(z["model"], z["support"], z["kind"], z["contrast"], z["term"], z["metric"]): z
             for z in main if z["stratum"] == "all"}
    result = defaultdict(list)
    for m in MODELS:
        def both(k, metric="W", field="lo", term="E", contrast=PRIMARY):
            return [cells[m, s, k, contrast, term, metric][field] for s in SUPPORTS]

        passed = {}
        for k in KINDS:
            screen = dict(E_W_size=min(both(k, field="value")) >= .05, E_W_lower=min(both(k)) > 0,
                          T_W_lower=min(both(k, term="T")) > .5, T_F_lower=min(both(k, "F", term="T")) > 0,
                          E_F_lower=min(both(k, "F")) > 0)
            checks = dict(screen, standalone=all(screen.values()))
            if k != "kv":
                delta = "kv-v" if k == "k" else "kv-k"
                checks.update(kv_required=passed["kv"], increment_W_lower=min(both(delta)) > 0,
                              increment_F_lower=min(both(delta, "F")) > 0)
            passed[k] = all(checks.values())
            control = dict(N_W_positive=min(both(k, field="value", contrast=REPEAT)) > 0,
                           N_F_positive=min(both(k, "F", "value", contrast=REPEAT)) > 0,
                           O_over_V_lower=min(both(k, contrast="O-V")) > 0)
            yes = dict(E_yes_size=min(both(k, "yes", "value")) >= .02, E_yes_lower=min(both(k, "yes")) > 0,
                       T_yes_positive=min(both(k, "yes", "value", "T")) > 0)
            flags = dict(**checks, passed=passed[k], **control, normal_control=passed[k] and all(control.values()),
                         **yes, yes_screen=all(yes.values()), passed_with_yes=passed[k] and all(yes.values()))
            result["decision"].append(dict(model=m, kind=k, **{key: int(v) for key, v in flags.items()}))
        for f in ("W", "F", "yes"):
            result["strength"].append(dict(model=m, metric=f,
                k_minus_v_lower_positive=int(min(both("k-v", f)) > 0),
                k_minus_v_upper_negative=int(max(both("k-v", f, "hi")) < 0)))
    for (m, s, k, c, t, f), row in cells.items():
        if m == "ad-qwen" and s == "R1" and t == "E":
            other = cells[m, "R2", k, c, t, f]
            result["model_diff"].append(dict(kind=k, contrast=c, term=t, metric=f,
                ad_higher=int(min(row["lo"], other["lo"]) > 0)))
    return result


def summarize(pairs, data, draws=DRAWS):
    ids = sorted(pairs)
    products = sorted({p["product"] for p in pairs.values()})
    groups = np.array([products.index(pairs[i]["product"]) for i in ids])
    weights = bootstrap(len(products), draws, SEED)
    subsets = {"all": np.ones(len(ids), bool)}
    for key, value, name in (("bin", "tiny", "tiny"), ("code", "QS", "QS"),
                             ("same_p", 1, "same_p"), ("same_p", 0, "changed_p")):
        mask = np.array([pairs[i][key] == value for i in ids])
        if mask.any():
            subsets[name] = mask
    tabs = defaultdict(list)
    labels, values = contrasts(tabs, pairs, ids, data, subsets)
    require(np.isfinite(values).all(), "nonfinite contrast")
    for name, mask in dict(subsets, product_equal=subsets["all"]).items():
        estimates(tabs, labels, values, groups, products, weights, name, mask)
    tabs.update(decisions(tabs["main"]))
    return tabs


def run(root, out):
    require(__debug__ and out == root/"summary/sender-stats" and not out.exists(), "fresh V1 output only")
    src = root/"summary/sender"
    proof = {}
    meta = json.loads(read(src/"audit.json", proof))
    raw = read(src/"cases.csv", proof)
    require(meta.get("stage") in ("sender01","sender01b") and meta.get("manifest") == X_MANIFEST and
            meta.get("n") == EXPECTED["n"] and meta.get("root", str(root)) == str(root) and
            meta.get("sha", {}).get("cases.csv") == sha(raw), "V1 source audit")
    reader = csv.DictReader(raw.decode().splitlines(), strict=True)
    require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), "duplicate header")
    pairs, data = index(reader)
    counts = dict(n=len(pairs), products=len({p["product"] for p in pairs.values()}),
                  same_p=sum(p["same_p"] for p in pairs.values()),
                  **{s: sum(p["anchor"] == s for p in pairs.values()) for s in SUPPORTS})
    require(counts == EXPECTED, f"X coverage {counts}")
    tabs = summarize(pairs, data, draws=DRAWS)
    require(all(digest(p) == h for p, h in proof.items()), "input changed")
    out.mkdir()
    for k, rows in tabs.items():
        table(out/(k+".csv"), rows)
    modules = ("inc_sender_stats", "inc_cascade", "inc_restore_input", "inc_fuse",
               "inc_fuse_stats", "inc_account", "config", "runlog")
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), root=str(root), inputs=proof,
        manifest=X_MANIFEST, n=len(pairs), counts=counts, cases=len(data), draws=DRAWS, seed=SEED,
        peers_in_sample=sum(p["peer"] in pairs for p in pairs.values()), numpy=np.__version__,
        modules={k: digest(EXP/"e002"/(k+".py")) for k in modules},
        sha={k+".csv": digest(out/(k+".csv")) for k in tabs}, decision=tabs["decision"], strength=tabs["strength"],
        scope="V1 exploratory block-8 mechanism screen on exposed X. Label-derived T, common U, 576 normal "
              "rows and no comparison rows. O reuses a normal item in the same product-camera group. "
              "No independent validation, quality gain, dose matching or defect-only attribution.",
        inference="Pair-weighted percentile 95% intervals. Draw sorted products with replacement, resampling "
                  "if fewer than two distinct products. All quantities share draws. O and repeated supports "
                  "never add observations. Omit empty subset draws. Tiny and QS condition on V. "
                  "product_equal weights products equally. omitted_value drops one product.",
        effects="Rates are fractions. R.A-B means receiver R with donor A minus B. F is the margin change, "
                "win=1(F>0), tie=1(F=0), W=win+tie/2, yes is the first-answer Yes difference. O-V subtracts "
                "V.N-O from O.V-N. T and P are direct and E=T-P. Kind differences subtract the indicated "
                "scored quantities. kv-k-v is F nonadditivity including downstream computation. "
                "Identity (a,A), swap and bothO use respective V/N donors VN, NV and OO. D=V_m-N_m, "
                "C=(V_m+N_m)/2, rank=1(D>0), rank_tie=1(D=0), yes_sep=V_yes-N_yes. "
                "ad-qwen subtracts matched win rates and Yes events only.",
        trace="Examples link by pair_id, model, support and receiver view to cases. Raw columns use "
              "kind_region_receiverDonor_field with a_a for originals. Raw tie is the BF16 flag. "
              "Changes nIJ count before-to-after No/Yes/invalid or rank loss/win/tie as 0/1/2. "
              "Donors go right to left, identity to swap or bothO, swap to bothO. added/removed count "
              "entering/leaving 1. rescued/lost use 1 for V and strict rank, 0 for N/O. Invalid and tied "
              "outcomes remain in denominators. Mixed inputs are diagnostics.",
        gates="All pairs and both supports, no multiplicity adjustment. Standalone O requires E W>=.05 "
              "and lower>0, T W lower>.5, T and E F lower>0. k/v also need kv and positive E W and F lower "
              "for kv minus the other kind. Normal control adds positive N.V-O E W and F points and O-V E W "
              "lower>0. Yes screen requires E yes>=.02 and lower>0 and T yes point>0. Strength records "
              "k-v E interval signs only. ad_higher requires positive E lower for both supports."))
    print(out, {k: len(v) for k, v in tabs.items()}, tabs["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve())

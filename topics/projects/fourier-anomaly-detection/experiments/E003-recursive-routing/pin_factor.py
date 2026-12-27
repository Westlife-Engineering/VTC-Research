"""G87. Independent (8,24) and 16 retrieval banks crossed with two-cell nomination."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import os
from pathlib import Path
import sys

import numpy as np

import binary_inputs as bi
import gate_replay as g
import map_store as maps
import paired
from paired import check
import pin_gate as pg
import row_verify as rv
from runio import grouped, product, rows
import spread_gate as sg
import study as st


GROUPS = ("ff", "ft", "tf", "tt")
MODES = ("full", "pin")
OLD = {("ff", "full"): pg.FULL, ("ff", "pin"): pg.arm("b", "pin"),
       ("tt", "full"): "r66_typical_uen_mad", ("ff", "base"): pg.BASE["b"],
       ("ff", "shift"): pg.arm("b", "shift")}
CUBE = [(k, m) for k in GROUPS for m in MODES]
CONTROL = [(k, m) for k in ("ff", "tt") for m in ("base", "shift")]
DESIGN = {(k, m): OLD.get((k, m), "r87_t_base" if m == "base" else f"r87_{k}_{m}")
          for k, m in CUBE + CONTROL}
SPECS = {v: c for c, v in DESIGN.items()}
ARMS = [v for c, v in DESIGN.items() if c not in OLD]
PRED = [*pg.PRED, "G66", "G84"]
PARENTS = [*PRED, "D09", "Q09", "D22", "Q22"]
FILES = [*pg.FILES, "changes.csv"]
CODE = list(dict.fromkeys([*pg.CODE, "pin_gate.py", "spread_gate.py", "spread_stability.py",
                           "drop_reference.py", "pair_removal.py", "tables.py", "row_gate.py",
                           "row_verify.py", "row_memory.py", "row_subset.py", "spatial_mean.py",
                           "stage_pin_factor.py", "test_pin_factor.py", "PIN_FACTOR.md"]))


def config():
    return dict(name="G87", kind="replay", program="pin_factor.py", decision="records/R87.md",
                samples=list(pg.TOTAL), parents=PARENTS, pred=PRED, arms=ARMS, outputs=FILES,
                code=CODE, reserve_bytes=1_500_000_000)


def arm(group, mode):
    if mode == "base" and group in GROUPS:
        group = group[0]*2
    return DESIGN[group, mode]


def comparisons():
    """All 28 cube contrasts plus controls. Direction is candidate minus reference."""
    pairs = [(DESIGN[b], DESIGN[a]) for a, b in combinations(CUBE, 2)]
    pairs += [(arm(k, m), arm(k, "base")) for k, m in CUBE]
    for k in ("ff", "tt"):
        pairs += [(arm(k, m), arm(k, "shift")) for m in MODES]
        pairs.append((arm(k, "shift"), arm(k, "base")))
    pairs += [(arm("tt", m), arm("ff", m)) for m in ("base", "shift")]
    return pairs


def fields(full, typical):
    for x in (full, typical):
        check(isinstance(x, np.ndarray) and x.shape == (4, 576) and x.dtype == np.float32
              and 0 <= x.min() <= x.max() <= 2, "unexpected physical maps")
    check(np.array_equal(full[0], typical[0]), "merger drift")
    by = dict(f=full, t=typical)
    return {k: np.stack([full[0], by[k[0]][1], by[k[1]][2], by[k[0]][3]]) for k in GROUPS}


def measure(x):
    """Each B nominates independently. Only 16 changes between ff/ft or tf/tt."""
    check(set(x) == set(GROUPS), "missing map combination")
    z = {k: pg.measure(x[k]) for k in GROUPS}
    for k in GROUPS:
        b, s = k[0]*2, k[1]*2
        check(np.array_equal(x[k][[0, 1, 3]], x[b][[0, 1, 3]]) and np.array_equal(x[k][2], x[s][2]),
              "hybrid source")
        check(z[k]["b"]["nominees"] == z[b]["b"]["nominees"]
              and z[k]["b"]["values"]["base"] == z[b]["b"]["values"]["base"], "nominee drift")
    return z


def values(z):
    return {a: z[k]["b"]["values"][m] for a, (k, m) in SPECS.items()}


def fit(examples):
    """Pool in G64 units. The factor 8 is applied only at the G66 evidence boundary."""
    check(len(examples) in (12, 32), "LOO roster")
    results = {}
    scores = [values(z) for z in examples]
    for name in SPECS:
        y = np.array([s[name] for s in scores], dtype=np.float64)
        center = float(np.median(y))
        mad = float(np.median(np.abs(y-center)))
        check(mad > 0 and np.isfinite(y).all(), "zero MAD or nonfinite support")
        cut = center+g.old.RISK_THRESHOLD*g.old.MAD_TO_SD*mad
        results[name] = dict(median=center, mad=mad, cut=cut, score_sha=g.sha_array(y),
                             support_high=int((y >= cut).sum()))
    return results


def check_fit(stats, old84, old66):
    for k, bank in (("ff", "full"), ("tt", "typical")):
        model = stats[arm(k, "full")]
        ref = old66[bank]["rules"]["uen"]["mad"]
        check((8*model["median"], 8*model["mad"], 8*model["cut"], model["support_high"])
              == (ref["median"], ref["spread"], ref["cut"], ref["high"]), "G66 UEN fit")
    for (k, _), name in OLD.items():
        if k == "ff":
            check(stats[name] == old84[name], "G84 fit mismatch")


def validate(item, x, z, gates, blocks, old84):
    original, _, _, _, observed66, observed84 = blocks
    pg.validate(item, x["ff"], z["ff"], gates, blocks[:4])
    replay = {r["arm"]: r for r in pg.derive(x["ff"], z["ff"], old84, original)}
    check(replay == observed84, "G84 witness rows")
    name = arm("tt", "full")
    value = 8*z["tt"]["b"]["values"]["full"]
    cut = 8*gates[name]["cut"]
    action = bi.HIGH if value >= cut else bi.LOW
    row = bi.copy_action(original[action], name, value >= cut, action, dict(pool=value, cut=cut))
    row["maps_sha"] = g.sha_array(x["tt"])
    check(row == observed66[name], "G66 UEN witness")


def derive(x, z, gates, original):
    for name in ARMS:
        k, mode = SPECS[name]
        data, d = z[k]["b"], x[k]
        value, cut = data["values"][mode], gates[name]["cut"]
        high = bool(value >= cut)
        action = bi.HIGH if high else bi.LOW
        row = bi.copy_action(original[action], name, high, action, dict(pool=value, cut=cut))
        ids = {"pin": data["nominees"], "shift": data["shifted"]}.get(mode)
        read = d[2:3] if mode == "full" else d[2:3, ids] if ids is not None else None
        row.update(group=k, mode=mode, nominees=data["nominees"], maps_sha=g.sha_array(d),
                   base_sha=g.sha_array(d[[0, 1, 3]]), action_source="R01", readout_source="R01",
                   supplement_ids=[ids] if ids is not None else None if mode == "full" else [],
                   supplement_sha=None if read is None else g.sha_array(read))
        check(all(row[j] == original[action][j] for j in bi.SOURCE), "R01 readout mismatch")
        yield row


def _positions(entry, mode):
    return entry["final"] if mode == "full" else entry["nominees"]


def _at(vec, ids):
    return float(vec[ids[0]]+vec[ids[1]])


def decompose(x, z):
    """For every arm expose its score as base + supplement on two cells."""
    base = {k: d[[0, 1, 3]].sum(axis=0, dtype=np.float64) for k, d in x.items()}
    out = {}
    for name, (k, mode) in SPECS.items():
        layer = x[k][2].astype(np.float64)
        if mode == "base":
            layer.fill(0.)
        if mode == "shift":
            layer = np.roll(layer, -288)
        b = z[k]["b"]
        pair = _positions(b, mode)
        value = _at(base[k], pair)+_at(layer, pair)
        check(value == b["values"][mode], "peak decomposition")
        out[name] = (base[k], layer, pair, value)
    return out


def change(parts, z, gates, name, ref):
    a, b, pair, v = parts[name]
    u, w, prev, old = parts[ref]
    # Change fields on the old two cells before allowing the candidate to reselect.
    inc_b = _at(a, prev)-_at(u, prev)
    inc_16 = _at(b, prev)-_at(w, prev)
    pick = v-(_at(a, prev)+_at(b, prev))
    check(v-old == inc_b+inc_16+pick, "fixed-pair decomposition")
    c = gates[ref]["cut"]
    prior, fixed, actual = old >= c, v >= c, v >= gates[name]["cut"]
    row = dict(n=1, reference_high=int(prior), fixed_high=int(fixed), high=int(actual),
               fixed_up=int(fixed and not prior), fixed_down=int(prior and not fixed),
               refit_up=int(actual and not fixed), refit_down=int(fixed and not actual),
               up=int(actual and not prior), down=int(prior and not actual),
               canceled=int(actual == prior and fixed != actual), fixed_equal=int(v == c),
               score_delta=v-old, base_on_old=inc_b, d16_on_old=inc_16, reselect=pick,
               reselect_down=int(pick < 0), reselect_up=int(pick > 0),
               abs_reselect=abs(pick), score_up=int(v > old), score_down=int(v < old))
    candidate, previous = z[SPECS[name][0]]["b"], z[SPECS[ref][0]]["b"]
    for key, left, right in (("nominee", candidate["nominees"], previous["nominees"]),
                             ("full", candidate["final"], previous["final"]), ("used", pair, prev)):
        same = len(set(left) & set(right))
        row[key+"_common"] = same
        row[key+"_changed"] = int(same < 2)
        row[key+"_same_order"] = int(left == right)
        row[key+"_changed_flip"] = int(same < 2 and prior != actual)
    return row


class Diagnostics:
    def __init__(self):
        self.geos = defaultdict(Counter)
        self.routes = defaultdict(Counter)
        self.changes = defaultdict(Counter)
        self.counts = Counter()
        self.pairs = comparisons()

    def observe(self, item, x, z, gates):
        ds, p, role = item["dataset"], item["product"], item["role"]
        size = paired.label(item) if role == "A" else role
        check(p != "*" and role in pg.TOTAL, "stratum")
        self.counts[role] += 1
        keys = ((ds, p, role, size), (ds, "*", role, size))
        parts = decompose(x, z)
        for k in GROUPS:
            modes = (*MODES, "base", "shift") if k in ("ff", "tt") else MODES
            # Translate names only. The G84 counters use the current hybrid's own cutoffs.
            local = {pg.arm("b", m): gates[arm(k, m)] for m in (*modes, "base")}
            d = z[k]["b"]
            geo = pg.geometry(d, "b", local)
            for key in keys:
                self.geos[(*key, k)].update(geo)
            for mode in modes:
                row = pg.decisions(d["values"], "b", mode, local)
                for key in keys:
                    self.routes[(*key, k, mode)].update(row)
        for name, ref in self.pairs:
            row = change(parts, z, gates, name, ref)
            for key in keys:
                self.changes[(*key, name, ref)].update(row)

    def geometry(self):
        # Identical definitions and denominator checks to G84. 'group' now carries two bank IDs.
        yield from pg.Diagnostics.geometry(self)

    def dispatch(self):
        for (ds, p, role, size, k, mode), c in sorted(self.routes.items()):
            n = c["n"]
            check(n == self.geos[ds, p, role, size, k]["n"], "dispatch denominator")
            for ref in ("base_", "full_"):
                check(c["high"]-c[ref+"high"] == c[ref+"up"]-c[ref+"down"]
                      == c[ref+"fixed_up"]-c[ref+"fixed_down"]+c[ref+"refit_up"]-c[ref+"refit_down"],
                      "dispatch balance")
            yield dict(dataset=ds, product=p, role=role, size=size, group=k, mode=mode,
                       arm=arm(k, mode), **c, high_rate=c["high"]/n)

    def contrasts(self):
        for (ds, p, role, size, name, ref), c in sorted(self.changes.items()):
            k, mode = SPECS[name]
            r, source = SPECS[ref]
            check(c["n"] == self.routes[ds, p, role, size, k, mode]["n"]
                  and c["high"] == self.routes[ds, p, role, size, k, mode]["high"]
                  and c["reference_high"] == self.routes[ds, p, role, size, r, source]["high"]
                  and c["high"]-c["reference_high"] == c["up"]-c["down"]
                  == c["fixed_up"]-c["fixed_down"]+c["refit_up"]-c["refit_down"],
                  "contrast denominator or flips")
            yield dict(dataset=ds, product=p, role=role, size=size, group=k, mode=mode, arm=name,
                       reference=ref, reference_group=r, reference_mode=source, **c)

    def verify(self, replay):
        check(self.counts == pg.TOTAL, "coverage")
        for name, (g0, m) in SPECS.items():
            for role, n in pg.TOTAL.items():
                bucket = [c for (_, p, t, _, k, mode), c in self.routes.items()
                          if p == "*" and (t, k, mode) == (role, g0, m)]
                check(sum(v["n"] for v in bucket) == n, "missing group")
                if role != "support" and name in ARMS:
                    seen = sum(v for (_, _, t, _, a, b), v in replay.dispatch.items()
                               if (t, a, b) == (role, name, "H"))
                    check(sum(v["high"] for v in bucket) == seen, "readout count")


def registry(state):
    check(state["config"] == config() and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "G87 design")
    extra = {k: st.info(k) for k in ("G84", "G66", "D22", "Q22")}
    parent = extra["G84"][1]
    ids, specs, prompts, proof = pg.registry(parent)
    names = dict(zip(pg.PARENTS, parent["parents"], strict=True))
    names.update({k: v[0].name for k, v in extra.items()})
    receipts = {**parent["receipts"], **{k: v[2]["receipt"] for k, v in extra.items()}}
    check(state["samples"] == parent["samples"] and state["receipts"] == receipts
          and state["parents"] == [names[k] for k in PARENTS], "G87 lineage")
    for tag, (_, frozen, _, paths) in extra.items():
        cfg = frozen["config"]
        roles = state["samples"] if tag != "D22" else {"support": state["samples"]["support"]}
        check(cfg["name"] == tag and frozen["samples"] == roles, "source samples")
        for k, v in frozen.get("receipts", {}).items():
            if k in receipts:
                check(receipts[k] == v, "cross-parent receipt")
        if tag in PRED:
            expected = pg.ARMS if tag == "G84" else sg.ARMS
            arms = st.get(st.path_for(tag, "out/summary.json"))["arms"]
            check(paths and all(Path(p).name == "predictions.jsonl" for p in paths)
                  and cfg["arms"] == arms == expected and frozen["code"][cfg["program"]]
                  == state["code"][cfg["program"]], "old predictive source")
            specs[tag] = (paths, arms)
    check(extra["G66"][1]["config"]["parents"] == sg.PARENTS, "G66 lineage")
    frozen = extra["Q22"][1]
    cfg = frozen["config"]
    check(cfg["maps"] == "Q09" and cfg["map_pool"] == "full" and not cfg["audit"]
          and cfg["arms"] == list(rv.ALL) and cfg["focus"] == "row_subset"
          and cfg["prompt_source"] == names["R01"], "Q22 identity")
    for k in ("D09", "D22"):
        check(frozen["cpu"][k] == dict(run_id=names[k], receipt=receipts[k]), "row library parent")
    path = st.path_for("D22", "out/summary.json")
    book = st.get(path)
    check(book["methods"] == list(rv.mem.POLICIES) and path.parent == st.R/cfg["row_directory"]
          and st.sha(path) == frozen["assets"][str(path)], "D22 catalog")
    for key, entry in book["products"].items():
        p = st.path_for("D22", f"out/{key}.npy")
        check(st.sha(p) == entry["sha256"] == frozen["assets"][str(p)], "D22 offsets")
    return ids, specs, prompts, proof, book["products"]


def aligned(ids, specs):
    extra = [pg.tp.ld.stream(specs[k], ids) for k in ("G66", "G84")]
    for (item, group), (sid, old66), (other, old84) in zip(pg.ag.aligned(ids, specs), *extra, strict=True):
        check(item["id"] == sid == other, "source ID order")
        yield item, [*group, old66, old84]


def typical(item, q09, q22, entry, omit=None):
    sid = item["id"]
    raw = q22.read(item)
    row = q22.index[sid]
    rv.check_row(item, row, q09.index[sid], raw, entry, audit=False)
    check(row["support_index"] == omit and row["row_counts"]["typical"] ==
          (entry["n"]-int(omit is not None))*576, "LOO row count")
    return rv.four(raw, "typical")


def support(q09, q22, book, stats):
    certified = pg.tp.prepare(q09)
    old84 = st.get(st.path_for("G84", "out/fits.json"))
    old66 = st.get(st.path_for("G66", "out/fits.json"))
    check(old84.keys() == old66.keys() == book.keys() == certified.keys(), "product roster")
    output = {}
    for key, records in grouped(rows(["support"])).items():
        st.check_stop()
        n = len(records)
        p = st.R/"bank"/key/"normal.npy"
        cert, bank = certified[key], book[key]
        check(n == bank["n"] == cert["n"] == old84[key]["n"]
              and st.sha(p) == cert["source"] == bank["normal"] == old84[key]["source"]
              and st.digest([r["id"] for r in records]) == cert["ids"] == bank["ids"] == old84[key]["ids"],
              "LOO roster")
        d = np.load(p, allow_pickle=False)
        sparse = np.stack([typical(r, q09, q22, bank, j) for j, r in enumerate(records)])
        for name, current in (("full", d), ("typical", sparse)):
            check(old66[key][name]["normal"] == g.sha_array(current)
                  and old66[key][name]["n"] == n, "G66 normal fingerprint")
        xs = [fields(a, b) for a, b in zip(d, sparse, strict=True)]
        zs = [measure(x) for x in xs]
        gates = fit(zs)
        check(pg.fit([z["ff"] for z in zs]) == old84[key]["gates"], "G84 LOO fits")
        check_fit(gates, old84[key]["gates"], old66[key])
        for item, x, z in zip(records, xs, zs, strict=True):
            check(item["label"] == 0, "abnormal support")
            stats.observe(item, x, z, gates)
        output[key] = dict(n=n, ids=cert["ids"], source=cert["source"], rows=bank["sha256"],
                           normal={k: g.sha_array(np.stack([x[k] for x in xs])) for k in GROUPS},
                           gates=gates)
    return output, old84


def main(path):
    state = st.get(path)
    items, specs, prompts, proof, book = registry(state)
    out, stats = path.parent/"out", Diagnostics()
    with maps.Evidence("Q09") as q09, rv.RowEvidence("Q22") as q22, bi.Replay(out, ARMS) as replay:
        banks, old84 = support(q09, q22, book, stats)
        for i, (item, blocks) in enumerate(aligned(items, specs)):
            if i % 500 == 0:
                st.check_stop()
                print(i, flush=True)
            key = product(item)
            full = pg.tp.ld.query_maps(q09, item, prompts[item["id"]], blocks[0][g.P61], banks[key]["n"])
            x = fields(full, typical(item, q09, q22, book[key]))
            z, gates = measure(x), banks[key]["gates"]
            validate(item, x, z, gates, blocks, old84[key]["gates"])
            replay.emit(item, derive(x, z, gates, blocks[0]))
            stats.observe(item, x, z, gates)
    stats.verify(replay)
    paired.write(out/"fits.json", banks)
    pg.ag._write(out/"geometry.csv", stats.geometry())
    pg.ag._write(out/"dispatch.csv", stats.dispatch())
    pg.ag._write(out/"changes.csv", stats.contrasts())
    replay.finish(state, cache_index=proof, new_forwards=0, role_counts=stats.counts,
                  support_queries=pg.TOTAL["support"], witnesses=list(OLD.values()),
                  witness_checks=len(items)*len(OLD), groups=GROUPS, shift=288,
                  threshold=g.old.RISK_THRESHOLD, mad_to_sd=g.old.MAD_TO_SD)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

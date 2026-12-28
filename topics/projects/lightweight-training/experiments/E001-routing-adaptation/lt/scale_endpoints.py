"""DScale12. Join audited training ledgers to frozen, main-protocol endpoint tables on CPU."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re

from . import scale_account
from .locks import ROOT, digest
from .score_io import check, unique_keys


# Main releases only. Do not import the probe modules (torch) or discover additional evaluations.
STUDIES = {
    3: ("scale", ("replay", "camera", "new"), (576, 672)),
    4: ("view", ("route_plus", "route_minus", "support2", "options"), (576, 672)),
    5: ("large", ("replay", "camera", "newnormal"), (1056, 1152)),
    7: ("axis", ("coarse_first", "coarse_last", "factored", "reword"), (576, 672)),
    8: ("rate_scale", ("new", "replay"), (576,)),
    9: ("balance", ("matched", "random"), (672,)),
}
PANELS = {  # fit_probe.LOCK and rate_probe.ANCHOR_SHA
    "a6_select": "46df531941b3d9990a877d1cdf3c593f7ed5b05cf24765bb9fad728c8a322f3d",
    "a6_recheck": "6860040c1ed97086cbb070780263b47bc2d4f96f3d8d33daf243eb4d419ec9d2",
}
ANCHOR = "651777d4cafd2fa9fe61835a487d178faba8fde5ad59b03a58c940fa6a5ff84b"
METRICS = ("n", "visible", "normal", "invisible", "ce", "vis_ce", "type_ce", "loc_ce", "hit",
           "visible_singles", "visible_vis_alarm", "normal_vis_alarm", "invisible_vis_alarm")
COST = ("trainable", "lr", "fork", "nonzero_lr", *scale_account.FIELDS,
        "full_step_s", "suffix_step_s", "suffix_gpu_s")


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_keys)


def table(path):
    with path.open(newline="") as f:
        reader = csv.DictReader(f, strict=True)
        names = reader.fieldnames
        check(names and all(names) and len(set(names)) == len(names), f"CSV header {path}")
        rows = list(reader)
    check(rows and all(None not in r and None not in r.values() for r in rows), f"CSV width {path}")
    return rows


def index(rows, expected, name):
    out = {(r["arch"], r["mode"], int(r["step"])): r for r in rows}
    check(len(out) == len(rows) and out.keys() == expected, f"duplicate or missing {name} endpoints")
    return out


def verify_summary(d, sha, study, stage):
    path = d/"summary.json"
    check(d.parent == ROOT/"scores" and path.resolve() == path and digest(path) == sha,
          f"{stage} path or summary SHA256")
    meta = read(path)
    name = STUDIES[study][0]
    expected = {"branches.json", "metrics.csv", "sources.csv", "comparisons.csv"}
    if study != 3:
        expected.add("cost.csv")
    if stage == "select":
        expected.update({"training.csv", "grid.csv", "decisions.csv", "exposure.csv", name+"_choices.json"})
    check(meta["stage"] == stage and meta["version"] == name.replace("_", "-")+"-probe-v1"
          and set(meta["outputs"]) == expected, f"{stage} study or file set")
    for f, h in meta["outputs"].items():
        check((d/f).resolve() == d/f and digest(d/f) == h, f"{stage} digest {f}")
    return meta


def receipt(study, s, sel, rev):
    name = STUDIES[study][0]+"_choices.json"
    c = read(s/name)
    parents = ("a6", "a7") if study == 8 else ("scale",) if study in (4, 5, 7) else ("a6",)
    check(sel["choice"] is None and rev["choice"] == sel["outputs"][name]
          and rev["command"].count("--recheck") == 1
          and rev["command"][rev["command"].index("--recheck")+1] == str(s/name)
          and sel["draws"] == rev["draws"] == 2000 and sel["seed"] == rev["seed"] == 20261228
          and sel["version"] == c["version"] and sel["modules"] == rev["modules"]
          and sel["outputs"]["branches.json"] == c["branches"] == rev["outputs"]["branches.json"]
          and c["panels"] == PANELS and c["anchor"] == ANCHOR, "choice link or panel lock")
    for key in parents:
        check(sel[key] == rev[key] == c[key+"_choices"], f"changed {key} parent")
    for key in ("grid", "decisions"):
        check(table(s/(key+".csv")) == [{k:str(v) for k,v in r.items()} for r in c[key]],
              f"choice {key} CSV")
    return c


def canonical(study, a, m, t):
    if study == 5 and t == 672:
        return a, "new", t
    return a, "original" if t == 384 else m, t


def release(study, c):
    """Expand only the registered fixed and already chosen points, including reused controls."""
    _, arms, fixed = STUDIES[study]
    nets = ("m128", "m512", "m1536", "t320") if study == 8 else ("m512", "t320")
    steps = range(672, 1153, 96) if study == 5 else range(384, 673, 96)
    paths = {(a,m) for a in nets for m in arms}
    grid = index(c["grid"], {(a,m,t) for a,m in paths for t in steps}, "grid")
    check(c["decisions"] == [r for r in c["grid"] if r["selected"] == 1]
          and all(r["selected"] in (0, 1) for r in c["grid"]), "selected flags")
    modes = arms + STUDIES[3][1] if study in (4, 7) else arms
    candidates = {canonical(study,a,m,t) for a in nets for m in modes for t in steps}
    required = {k for k in candidates if k[2] == steps.start or k[2] in fixed}
    groups = {"decisions": arms}
    if study in (4, 7):
        groups["controls"] = STUDIES[3][1]
    for group, allowed in groups.items():
        rows = c[group]
        check(len(rows) == len(nets)*len(allowed) and all(r["selected"] == 1 and r["step"] in steps for r in rows)
              and {(r["arch"],r["mode"]) for r in rows} == {(a,m) for a in nets for m in allowed},
              "duplicate or missing choices")
        required.update(canonical(study,r["arch"],r["mode"],r["step"]) for r in rows)
    refs = {(a,m,t):h for a,m,t,h in c["candidate_weights"]}
    check(refs.keys() == candidates and len(refs) == len(c["candidate_weights"]) == len(set(refs.values()))
          and all(re.fullmatch("[a-f0-9]{64}", h) for h in refs.values()), "candidate weights")
    check(required <= candidates and c["required"] == [list(k) for k in sorted(required)]
          and c["selected_weights"] == [[*k,refs[k]] for k in sorted(required)]
          and c["evaluations"] == {f"DScale{study}-recheck-{m}-{a}-{t}":refs[a,m,t]
                                   for a,m,t in required if m in arms}, "unexpected recheck release")
    return grid, refs, required


def sources(d, stage, c, refs, expected, study):
    arms = STUDIES[study][1]
    rows = [dict(r, step=int(r["step"]), reused=int(r["reused"])) for r in table(d/"sources.csv")]
    if stage == "select":
        raw = json.dumps(rows, sort_keys=True, separators=(",",":"), allow_nan=False).encode()
        check(hashlib.sha256(raw).hexdigest() == c["provenance"], "selection provenance")
    out = index(rows, expected, stage+" sources")
    check(len({r["run"] for r in rows}) == len(rows), "duplicate evaluation run")
    for k, r in out.items():
        a,m,t = k
        if m in arms:
            check(r["label"] == f"DScale{study}-{stage}-{m}-{a}-{t}", f"{stage} evaluation label")
        check(r["stage"] == stage and r["reused"] == int(k[1] not in arms)
              and r["checkpoint_sha256"] == refs[k], f"{stage} source {k}")
    return out


def metrics(path, cohort, expected):
    out = index(table(path), expected, cohort)
    n = 192 if cohort == "fixed192" else 576
    for k, r in out.items():
        check(r["cohort"] == cohort and r["route"] == "all"
              and [int(r[f]) for f in METRICS[:4]] == [n,n//2,n//4,n//4], f"panel {cohort} {k}")
        losses = [float(r[f]) for f in METRICS[4:8]]
        hit = float(r["hit"])
        check(all(math.isfinite(x) and x >= 0 for x in losses)
              and math.isclose(losses[0],sum(losses[1:])/3,abs_tol=1e-12)
              and 0 <= hit <= 1 and abs(hit*3*n-round(hit*3*n)) < 1e-8, f"CE or hit {cohort} {k}")
        check(0 <= int(r["visible_singles"]) <= int(r["visible_vis_alarm"]) <= n//2
              and all(0 <= int(r[f]) <= n//4 for f in METRICS[-2:]), f"alarm counts {cohort} {k}")
    return out


def ledger(study, s, sha, path, grid):
    # Training registrations and update traces only, via the existing cost audit.
    rows = scale_account.audit(s, sha, study)
    check(table(path) == [{k:"" if v is None else str(v) for k,v in r.items()} for r in rows],
          "ledger differs from training audit")
    for r in rows:
        family, mode, arch = r["label"].split("-")
        check(family == f"DScale{study}" and arch == r["arch"] and r["schedule"] == "constant"
              and r["fork"] == (672 if study == 5 else 384)
              and r["lr"] == (2e-4 if study == 8 and arch != "m1536" else 1e-4), "ledger path")
        r["mode"] = mode
    return index(rows, grid.keys(), "ledger")


def audit(study, s, sha, r, rsha, path):
    sel = verify_summary(s,sha,study,"select")
    rev = verify_summary(r,rsha,study,"recheck")
    c = receipt(study,s,sel,rev)
    grid, refs, required = release(study,c)
    fixed = STUDIES[study][2]
    book = ledger(study,s,sha,path,grid)
    branches = read(s/"branches.json")
    before = sources(s,"select",c,refs,refs.keys(),study)
    after = sources(r,"recheck",c,refs,required,study)
    panels = {"train":metrics(s/"training.csv","fixed192",refs.keys()),
              "select":metrics(s/"metrics.csv","a6_select",refs.keys()),
              "recheck":metrics(r/"metrics.csv","a6_recheck",required)}
    check({x["run"] for x in after.values()}.isdisjoint(x["run"] for x in before.values()),
          "selection and recheck run overlap")
    for k, row in after.items():
        check(all(row[f] == before[k][f] for f in ("parent","weights")),
              f"recheck source {k}")
    out = []
    for a,m,t in sorted(book):
        row = book[a,m,t]
        k = canonical(study,a,m,t)
        parent = t == row["fork"]
        evidence = branches[row["label"]]["evidence"]
        source = before[k]
        if parent:
            p = evidence["prefix"]
            point = p["parent"], p["checkpoint"], p["weights"]
        else:
            p = evidence["checkpoints"][str(t)]
            check(p["candidate"], "training save")
            point = p["run"], p["file"], p["model"]
        check(point == (source["parent"], refs[k], source["weights"]), f"training source {k}")
        g = grid[a,m,t]
        check(g["selected"] == row["selected"] and g["ce"] == float(panels["select"][k]["ce"]),
              f"frozen choice or CE {k}")
        if study == 8:
            check(g["lr"] == row["lr"] and all(float(panel[k]["lr"]) == row["lr"]
                  for tag,panel in panels.items() if tag != "train" and k in panel), "A7 rate")
        status = "parent" if parent else "fixed" if t in fixed else "chosen" if k in required else "not_scheduled"
        item = dict(study=study, arch=a, mode=m, step=t, metric_mode=k[1], selected=row["selected"],
                    recheck_status=status, checkpoint_sha256=refs[k], **{f:row[f] for f in COST})
        for tag, panel in panels.items():
            item.update({tag+"_"+f:panel[k][f] if k in panel else None for f in METRICS})
        out.append(item)
    return out


def merge(studies):
    out, seen, origins = [], {}, {}
    for study, rows in sorted(studies.items()):
        for row in rows:
            # Shared forks repeat a measurement. Branch-relative timings and choices may differ.
            source = study
            if row["step"] == row["fork"]:
                source = 3 if study == 5 else "A7" if study == 8 else "A6"
            key = source, row["arch"], row["metric_mode"], row["step"]
            sha = row["checkpoint_sha256"]
            check(origins.setdefault(key, sha) == sha, "conflicting shared checkpoint")
            prev = seen.setdefault(sha, row)
            fields = ("arch", "step", "metric_mode", "lr", "trainable", "nonzero_lr", *scale_account.FIELDS)
            check(row["study"] == study and all(row[f] == prev[f] for f in fields)
                  and math.isclose(row["full_step_s"], prev["full_step_s"], abs_tol=1e-8)
                  and all(row[tag+"_"+f] == prev[tag+"_"+f] for tag in ("train","select","recheck")
                          for f in METRICS), "inconsistent shared endpoint")
            out.append(row)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", nargs=6, action="append", required=True,
                   metavar=("ID","SELECT","SELECT_SHA","RECHECK","RECHECK_SHA","LEDGER"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    studies = {}
    for number,s,sha,r,rsha,path in args.study:
        study = int(number)
        check(study in STUDIES and study not in studies, "unknown or duplicate study")
        rows = audit(study,Path(s),sha,Path(r),rsha,Path(path))
        studies[study] = rows
        print(study, len(rows), len({x["checkpoint_sha256"] for x in rows}),
              sum(x["recheck_status"] == "not_scheduled" for x in rows), digest(path))
    rows = merge(studies)
    with args.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(args.out, len(rows), digest(args.out))


if __name__ == "__main__":
    main()

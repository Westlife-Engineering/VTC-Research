"""A6d. Freeze one A1 mean update per architecture and independently verify interventions."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import sys

import torch

from . import fit_movement as movement
from . import fit_training as audit
from .host import Adapter, tensor_hash
from .locks import ROOT, digest
from .records import EXP, RUNS, new
from .score_io import check

BASE = ROOT/"scores/a6-fit-offset"
MODES = ("none", "shared", "object", "spatial", "mean", "center", "shared_spatial", "native")


def load_model(arch, snap):
    path = RUNS/snap["run"]/"step-00096.pt"
    check(digest(path) == snap["file"], "A1 checkpoint")
    state = torch.load(path, map_location="cpu", weights_only=False)
    audit.expect(state, arch=arch, step=96)
    model = Adapter(arch)
    model.load_state_dict(state["weights"], strict=True)
    return model.requires_grad_(False).eval()


def update(model, z):
    values = []
    hook = model.up.register_forward_hook(lambda module, args, output: values.append(output))
    try:
        y = model(z)
    finally:
        hook.remove()
    u, = values
    check(z.dtype == torch.bfloat16 and u.dtype == torch.float32 and u.shape == z.shape
          and torch.isfinite(u).all() and torch.equal((z.float()+u).bfloat16(), y), "projection output")
    return u


def template(model, x):
    # Per-image rows first, then images. Do not subtract two rounded outputs.
    means = torch.stack([update(model, z).double().mean(0) for z in x])
    mean = means.mean(0)
    saved = mean.float().contiguous()
    check(torch.isfinite(saved).all() and saved.count_nonzero(), "empty or invalid offset")
    return saved, dict(means=tensor_hash(means), norm=saved.double().norm().item(),
                       max_cast_error=(mean-saved.double()).abs().max().item())


def generate(out):
    rows, reports = movement.verified_runs(True)
    x, objects, files = movement.cohort(rows, reports["A1-m128"])
    movement.grouped(objects)
    templates = {}
    out.mkdir()
    shutil.copyfile(__file__, out/"generation.py")
    for arch in audit.PARAMS:
        label = "A1-"+arch
        snap = reports[label]["saved"][96]
        offset, stats = template(load_model(arch, snap), x)
        check(offset.shape == (3584,), "template dimension")
        file = out/(arch+".pt")
        torch.save(offset, file)
        check(torch.equal(torch.load(file, map_location="cpu", weights_only=True), offset), "readback")
        templates[arch] = dict(label=label, run=snap["run"], weights=snap["weights"], step=96,
                               checkpoint=snap["file"], path=str(file), file_sha256=digest(file),
                               tensor_sha256=tensor_hash(offset), **stats)
        print(arch, templates[arch]["tensor_sha256"], stats["norm"], flush=True)
    sources = {k: digest(EXP/"lt"/(k+".py")) for k in ("host", "routes", "fit_movement", "fit_training")}
    new(out/"summary.json", dict(argv=sys.argv, generation=digest(out/"generation.py"), sources=sources,
                                 warm=audit.LOCKS["warm"], runs=reports, query_sha256=tensor_hash(x),
                                 cache_files=files, objects=objects, templates=templates,
                                 torch=str(torch.__version__), threads=torch.get_num_threads()))
    print("templates", out, digest(out/"summary.json"))



SUMMARY = "9056a8e084aa326c199afcc4844dac83755cd5cb65cead36efdb6364775a3542"
BASES = ("wide", "div")
BUDGETS = (16, 64)
DEV = ("dev1", "dev2")


def components(u, m, s):
    # Independent arithmetic, without importing the worker's composition or name mapping.
    shift = s.unsqueeze(0).repeat(len(u), 1)
    avg = m.unsqueeze(0).repeat(len(u), 1)
    return dict(none=torch.zeros_like(u), shared=shift, object=avg-shift, spatial=u-avg,
                mean=avg, center=u-shift, shared_spatial=shift+(u-avg), native=u)


def error(a, b, name):
    diff = a.double()-b.double()
    rel = float(diff.norm()/b.double().norm().clamp_min(1e-30))
    check(rel <= 1e-4, f"{name} mismatch {rel}")
    return {name+"_relative": rel, name+"_absolute": float(diff.abs().max())}


def probe(model, obj, z, view, s, evidence):
    audit.expect(obj, view_id=view)
    u, m = obj["u"], obj["m"]
    check(obj["z"].dtype == z.dtype == torch.bfloat16 and torch.equal(z, obj["z"]) and
          u.shape == z.shape and m.shape == s.shape == u.shape[1:] and
          m.dtype == u.dtype == s.dtype == torch.float32, "probe tensors")
    errors = dict(**error(m, u.double().mean(0), "mean"), **error(u, update(model, z), "projection"))
    for name, d in components(u, m, s).items():
        audit.expect(evidence[name], update=tensor_hash(u), mean=tensor_hash(m),
                     applied=tensor_hash(d), after=tensor_hash((z.float()+d).bfloat16()))
    return errors


def locked():
    check(digest(BASE/"summary.json") == SUMMARY, "template summary")
    record = audit.read(BASE/"summary.json")
    check(digest(BASE/"generation.py") == record["generation"], "template generator")
    # Regenerate from train alone, independently of any deployment outputs.
    rows, reports = movement.verified_runs(True)
    x, objects, files = movement.cohort(rows, reports["A1-m128"])
    audit.expect(record, query_sha256=tensor_hash(x), objects=objects, cache_files=files)
    offsets, models = {}, {}
    for a in audit.PARAMS:
        snap = reports["A1-"+a]["saved"][96]
        rec = record["templates"][a]
        path = BASE/(a+".pt")
        audit.expect(rec, path=str(path), file_sha256=digest(path), label="A1-"+a, step=96,
                     checkpoint=snap["file"], run=snap["run"], weights=snap["weights"])
        offsets[a] = torch.load(path, map_location="cpu", weights_only=True)
        models[a] = load_model(a, snap)
        t, stats = template(models[a], x)
        audit.expect(rec, tensor_sha256=tensor_hash(t), means=stats["means"])
        check(offsets[a].dtype == torch.float32 and torch.equal(offsets[a], t), "template recomputation")
    return record["templates"], offsets, models


def development():
    rows = []
    for panel in DEV:
        files = []
        data, _, meta = audit.load_manifest(ROOT/"manifests"/(panel+".jsonl"), audit.FIELDS, files)
        audit.expect(meta, views=192, groups=192, role="design", questions=768)
        audit.expect(files[0], sha256=audit.LOCKS[panel])
        rows.extend(data)
    used = {r["group_id"] for r in rows}
    check(len(used) == 384 and all(r["support_role"] == "bank" for r in rows), "dev identities")
    train = {gid for r in audit.training()["a2_original_3072"]
             for gid in (r["group_id"], *r["support_group_ids"])}
    check(not train.intersection(used | {r["support_group_ids"][0] for r in rows}), "train/dev leakage")
    return rows


def vs(k, a):
    return f'{"VS1" if a in ("none", "m512") else "VS3"}-{k}-{a}'


def label(k, b, a):
    return f"A6d-{k}-{b}-{a}"


def specs(templates, dirs):
    jobs = {}
    for k in BUDGETS:
        cfg = audit.read(EXP/"configs"/f"a6d-{k}.json")
        audit.expect(cfg["common"], action="eval", deterministic=True, k=k, micro_eval=4,
                     offset_version="offset-v1", panels=list(DEV), require_cache=True)
        for job in cfg["jobs"]:
            a, b = job["arch"], job["offset_base"]
            name = label(k, b, a)
            t = templates[a]
            audit.expect(job, label=name, adapter=f"a6d_{k}_{b}_{a}",
                         init=str(RUNS/t["run"]/"step-00096.pt"), offset_path=t["path"],
                         offset_sha256=t["file_sha256"], offset_tensor=t["tensor_sha256"],
                         offset_summary=SUMMARY, routes=[b+"__"+m for m in MODES])
            check(set(job["parents"]) == {t["run"], dirs[vs(k, "none")].name, dirs[vs(k, a)].name}
                  and name not in jobs and b in BASES, "A6d job ancestry")
            jobs[name] = {**job, **cfg["common"]}
    check(len(jobs) == 16, "A6d grid")
    return jobs


def load_run(d, name, k, a, templates, spec=None):
    reg = audit.read(audit.REGISTER/(d.name+".json"))
    audit.expect(reg, label=name, run_id=d.name, status="passed", action="eval", artifact_uri=str(d),
                 config_hash=digest(d/"config.json"), environment=audit.ENV)
    audit.expect(reg["evidence"][0], uri=str(d/"evidence.json"), sha256=digest(d/"evidence.json"))
    ledger = audit.read(d/"evidence.json")
    files = ["config.json", "exit.json", "result.json", "request.json", "layouts.jsonl.gz"]
    if spec:
        files.append("probes.pt")
    for f in files:
        audit.expect(ledger[f], sha256=digest(d/f))
    c = audit.read(d/"config.json")
    audit.expect(audit.read(d/"request.json"), config_sha256=reg["config_hash"], command=reg["command"])
    audit.expect(audit.read(d/"exit.json"), status="passed", rc=0)
    audit.expect(c, action="eval", label=name, deterministic=True, seed=42, precision="BF16 host / FP32 adapter",
                 attention="sdpa", micro_eval=4, panels=list(DEV), start=0, stop=None, stride=1, k=k,
                 fields=list(audit.FIELDS), side=448, slots=[0], ref_k=[16], require_cache=True,
                 manifests={str(ROOT/"manifests"/(p+".jsonl")): audit.LOCKS[p] for p in DEV},
                 model_revision=audit.REVISION, dataset_revision=audit.REAL, env_hash=audit.ENV,
                 source_hash=reg["working_tree_hash"], parents=reg["parent_run_ids"])
    src = Path(c["source_dir"])
    check(digest(src/"sha256.json") == c["source_hash"], "source index")
    index = audit.read(src/"sha256.json")
    for module in ["worker", "host", "learn", "routes"] + (["offset_intervention"] if spec else []):
        f = f"lt/{module}.py"
        check(digest(src/f) == index[f], "source file "+f)
    n = len(c["routes"])
    r = audit.read(d/"result.json")
    weights = "none" if a == "none" else templates[a]["weights"]
    audit.expect(r, complete=True, processed=384, items=384, predictions=n*384*4, weights=weights,
                 panels={p:n*192*4 for p in DEV}, cache_hits=768, cache_writes=0)
    if a != "none":
        audit.expect(c, arch=a, init=str(RUNS/templates[a]["run"]/"step-00096.pt"),
                     init_sha256=templates[a]["checkpoint"])
    if spec:
        audit.expect(c, **spec)
        audit.expect(c, taps=[16])
        audit.expect(r, model_hash=weights, template=templates[a]["tensor_sha256"], probes=4,
                     offset_version="offset-v1")
        check(index[f"configs/a6d-{k}.json"] == digest(EXP/"configs"/f"a6d-{k}.json"), "spec hash")
    else:
        audit.expect(c, adapter=a, taps=[8, 16, 24])
        check(all(c["routes"].count(b) == 1 for b in BASES), "VS controls")
    info = dict(run=d.name, evidence=reg["evidence"][0]["sha256"], config=reg["config_hash"],
                source=c["source_hash"], layouts=ledger["layouts.jsonl.gz"]["sha256"])
    return c, r, info


def records(d, rows, routes):
    with gzip.open(d/"layouts.jsonl.gz", "rt") as h:
        for i, row in enumerate(rows):
            items = []
            for j, route in enumerate(routes):
                line = h.readline()
                check(line, "missing layout")
                item = json.loads(line, object_pairs_hook=audit.unique_keys)
                audit.expect(item, id=i*len(routes)+j, view_id=row["view_id"], route=route)
                items.append(item)
            yield i, items
        check(not h.readline(), "extra layout")


def baseline(dirs, templates, rows, runs):
    layouts = {}
    for k in BUDGETS:
        for a in ("none", *audit.PARAMS):
            name = vs(k, a)
            d = dirs[name]
            c, _, runs[name] = load_run(d, name, k, a, templates)
            for i, items in records(d, rows, c["routes"]):
                for b in BASES:
                    item = items[c["routes"].index(b)]
                    ref, query = item["slots"]
                    audit.expect(ref["meta"], name="pool", k=16, hw=[16, 16])
                    audit.expect(query["meta"], name=b, k=k, hw=[16, 16])
                    check(len(item["positions"]) == 4 and len(ref["idx"]) == 16 and
                          len(query["idx"]) == len(set(query["idx"])) == k and
                          min(query["idx"]) >= 0 and max(query["idx"]) < 256 and
                          query["sources"] == [[i] for i in query["idx"]], "VS layout")
                    observed = item["slots"], item["positions"]
                    check(layouts.setdefault((i, k, b), observed) == observed, "VS input mismatch")
    return layouts


def dev_inputs(rows, layouts):
    files, inputs = {}, {}
    for i, r in enumerate(rows):
        ref = movement.cached(r["support_view_ids"][0], r["support_sha256s"][0], files)
        z = movement.cached(r["view_id"], r["image_sha256"], files)
        first = layouts[i, 16, "wide"][0][0]
        movement.rebuild(ref, first)
        for k in BUDGETS:
            for b in BASES:
                slots, pos = layouts[i, k, b]
                check(slots[0] == first, "reference changed")
                q = z[slots[1]["idx"]]
                check(tensor_hash(q) == slots[1]["feature_sha256"], "deployment input")
                inputs[i, k, b] = q
    return inputs, files


def job(d, spec, templates, offsets, models, rows, layouts, inputs):
    k, b, a, name = (spec[f] for f in ("k", "offset_base", "arch", "label"))
    c, result, info = load_run(d, name, k, a, templates, spec)
    probes = torch.load(d/"probes.pt", map_location="cpu", weights_only=True)
    check(len(probes) == 4, "probe coverage")
    s = offsets[a]
    zero = torch.zeros(k, len(s))
    shared_hash = tensor_hash(s.expand_as(zero))
    zero_hash = tensor_hash(zero)
    errors = []
    changes = {name:0 for name in MODES}
    for i, items in records(d, rows, c["routes"]):
        z = inputs[i, k, b]
        evidence = {}
        for mode, item in zip(MODES, items, strict=True):
            check((item["slots"], item["positions"]) == layouts[i, k, b], "intervention input")
            e = item["offset"]
            audit.expect(e, mode=mode, shared=templates[a]["tensor_sha256"])
            check(all(len(e[key]) == 64 for key in ("update", "mean", "applied", "after")), "trace hash")
            evidence[mode] = e
        for key in ("update", "mean"):
            check(len({e[key] for e in evidence.values()}) == 1, "inconsistent "+key)
        baseline_hash = tensor_hash((z.float()+zero).bfloat16())
        audit.expect(evidence["none"], applied=zero_hash, after=baseline_hash)
        audit.expect(evidence["shared"], applied=shared_hash, after=tensor_hash((z.float()+s).bfloat16()))
        audit.expect(evidence["native"], applied=evidence["native"]["update"])
        for mode in MODES:
            changes[mode] += int(evidence[mode]["after"] != baseline_hash)
        if i < len(probes):
            errors.append(probe(models[a], probes[i], z, rows[i]["view_id"], s, evidence))
    audit.expect(result, changed=changes)
    return dict(info, probes=digest(d/"probes.pt"), changes=changes,
                errors={key:max(e[key] for e in errors) for key in errors[0]})


def validate(preflight, out):
    templates, offsets, models = locked()
    print("recomputed templates", flush=True)
    rows = development()
    names = [vs(k, a) for k in BUDGETS for a in ("none", *audit.PARAMS)]
    dirs = dict(zip(names, audit.registered(names), strict=True))
    runs = {}
    specs_by_name = specs(templates, dirs)
    layouts = baseline(dirs, templates, rows, runs)
    print("matched VS1 and VS3 layouts", len(layouts), flush=True)
    inputs, files = dev_inputs(rows, layouts)
    print("verified deployment input tensors", len(inputs), flush=True)
    if not preflight:
        for name, d in zip(specs_by_name, audit.registered(specs_by_name), strict=True):
            runs[name] = job(d, specs_by_name[name], templates, offsets, models, rows, layouts, inputs)
            print("verified", name, flush=True)
    out.mkdir()
    new(out/"summary.json", dict(preflight=preflight, argv=sys.argv, script=digest(__file__),
                                 template_summary=SUMMARY, runs=runs, dev_cache=files,
                                 dev_inputs=len(inputs), verified_probes=0 if preflight else 64,
                                 layout_hash=audit.state_hash([layouts[key] for key in sorted(layouts)]),
                                 manifests={p:audit.LOCKS[p] for p in DEV},
                                 specs={k:digest(EXP/"configs"/f"a6d-{k}.json") for k in BUDGETS}))
    print("verified", out, digest(out/"summary.json"))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--templates", action="store_true")
    group.add_argument("--preflight", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    check(os.getenv("CUDA_VISIBLE_DEVICES") == "" and __debug__, "CPU-only")
    check(a.out.resolve().parent == (ROOT/"scores").resolve() and not a.out.exists(), "new scores dir")
    torch.set_num_threads(3)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True)
    if a.templates:
        generate(a.out)
    else:
        validate(a.preflight, a.out)


if __name__ == "__main__":
    main()

"""O7. First language-layer Q/K on M7's frozen inputs, conditioned on the 16 reference rows.

CPU FP32 diagnostic only. No comparison rows, value projections, subsequent
layers or task scores. The reference precedes every query in the packed
sequence, so every reference key is causally visible at every query.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace

from safetensors import safe_open
import torch
import torch.nn.functional as F

from . import inc_camera_inputs, inc_lens, inc_resume, inc_subspace, inc_subspace_design as design
from .config import AD_DIR, PILOT, QWEN_DIR, digest, load_pilot
from .inc_fuse import cohort, read, require, sha
from .runlog import write_json

DESIGN = "3fc638f8cebc0494b02b6a01593f2161a1825c9c62f981cc5ab8a989d4b5e628"
CONFIG = {
    "qwen": "77d9ec7321cc572e3579e2c84799c9cadaded63c49ce93b101733349fc330c43",
    "ad": "7332074f6c79568e455b418630a9f85a18d0c9d9f3a4ea004f2889e5928e2bce",
}
HEADS, KV, DIM = 28, 4, 128
EPS, THETA, SECTIONS = 1e-6, 1e6, [16, 24, 24]
GAPS = (26, 102)
PHASES = ("live", "roll", "center")
MODES = ("same", "shift")
DONORS = {"R1": "ab", "R2": "cd"}
FIELDS = ("pair_id", "product", "camera", "batch", "role", "view_id", "model", "support",
          "camera_mode", "ref_id", "gap", "phase", "H", "matched", "baseline", "n_regions")


def check_config(model, cfg):
    rope = dict(mrope_section=SECTIONS, type="mrope") if model == "qwen" else dict(
        mrope_section=SECTIONS, type="default", rope_type="default")
    expected = dict(hidden_size=HEADS*DIM, num_attention_heads=HEADS, num_key_value_heads=KV,
                    rope_theta=THETA, rms_norm_eps=EPS, rope_scaling=rope, use_sliding_window=False)
    for c in ([cfg, cfg["text_config"]] if model == "ad" else [cfg]):
        require(all(c[k] == v for k, v in expected.items())
                and c.get("layer_types", ["full_attention"])[0] == "full_attention", "language config")


def weights(model, inventory, proof):
    """Read just five BF16 tensors and verify each against the R inventory."""
    checked = inc_lens.checked
    meta = json.loads(checked(inventory/"audit.json", inc_lens.PARAMS, proof).read_bytes())
    folder = {"ad": AD_DIR, "qwen": QWEN_DIR}[model]
    index = folder/"model.safetensors.index.json"
    require(meta["revisions"] == load_pilot()["revisions"] and str(index) == meta[model]["index"],
            "checkpoint revision or index")
    check_config(model, json.loads(checked(folder/"config.json", CONFIG[model], proof).read_bytes()))
    mapping = json.loads(checked(index, meta[model]["sha256"], proof).read_bytes())["weight_map"]
    with checked(inventory/"parameters.csv", meta["sha"]["parameters.csv"], proof).open() as stream:
        params = {r["key"]: r for r in csv.DictReader(stream)}
    width = HEADS*DIM
    shapes = {"input_layernorm.weight": (width,)}
    for kind, size in (("q", width), ("k", KV*DIM)):
        shapes[f"self_attn.{kind}_proj.weight"] = (size, width)
        shapes[f"self_attn.{kind}_proj.bias"] = (size,)
    values, checks = {}, {}
    for name, shape in shapes.items():
        key = "model.layers.0."+name
        path = folder/mapping[key]
        with safe_open(path, framework="pt", device="cpu") as sf:
            t = sf.get_tensor(key)
            require(t.shape == shape and t.is_contiguous() and t.dtype == torch.bfloat16, "tensor layout")
            h = hashlib.sha256(memoryview(t.view(torch.uint8).numpy())).hexdigest()
            require(h == params[key][model] and torch.isfinite(t).all(), "tensor content")
            checks[key] = dict(path=str(path), sha256=h, shape=shape)
            values[name] = t.float()
    return values, checks


def project(x, weights, kind):
    """[batch, rows, width] -> [batch, Q or KV heads, rows, head size]. Bias precedes rotation."""
    require(kind in ("q", "k") and x.ndim == 3 and x.dtype == torch.bfloat16, "projection input")
    x = x.float()
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * weights["input_layernorm.weight"]
    prefix = f"self_attn.{kind}_proj."
    z = F.linear(y, weights[prefix+"weight"], weights[prefix+"bias"])
    return z.unflatten(-1, (HEADS if kind == "q" else KV, DIM)).transpose(1, 2)


def rotate(x, cells, start):
    """MRoPE at start+(0, y, x), with channel pairs j and j+64, in FP32."""
    # x: [..., heads, rows, 128], cells: [..., rows]. Extra leading axes broadcast.
    pos = torch.stack((torch.zeros_like(cells), cells//24, cells%24), -1) + start
    inv = 1.0 / (THETA ** (torch.arange(0, DIM, 2, dtype=torch.float32)/DIM))
    angle = torch.cat([pos[..., i:i+1]*f for i, f in enumerate(inv.split(SECTIONS))], -1)
    cos, sin = angle.cos().unsqueeze(-3), angle.sin().unsqueeze(-3)
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a*cos-b*sin, b*cos+a*sin), -1)


def query_phases(cells):
    # No row movement. The last variant assigns (12,12) to every query.
    return torch.stack([cells.roll(i) for i in range(12)] + [torch.full_like(cells, 12*24+12)])


def targets(cells):
    return (cells//24//6)*4 + (cells%24//6)


def conditional(q, k, phases, gap):
    """[13 rotations, 2 cameras, 28 heads, 12 queries, 16 keys]. Separate softmax per camera."""
    require(q.shape == (HEADS, 12, DIM) and k.shape == (2, KV, 16, DIM)
            and q.dtype == k.dtype == torch.float32 and phases.shape == (13, 12)
            and gap in GAPS, "QK layout")
    qr = rotate(q, phases, 15+gap)
    keys = k.repeat_interleave(HEADS//KV, dim=1)
    logits = qr[:, None] @ keys.transpose(-2, -1)
    return (logits * (DIM**-0.5)).softmax(-1)


def ordered_mean(z, dim):
    # Keep the reduction order independent of a reference's slot (same vs shift).
    return z.movedim(dim, -1).contiguous().mean(-1)


def summarize(prob, target):
    """[3 phases, cameras, heads, (H, matched, baseline)]. Keep repeated target columns."""
    cross = prob.index_select(-1, target)
    matched = cross.diagonal(dim1=-2, dim2=-1).mean(-1)
    baseline = cross.mean((-1, -2))
    z = torch.stack((matched-baseline, matched, baseline), -1)
    require(z.size(0) == 13 and torch.isfinite(z).all(), "phase count or invalid probabilities")
    return torch.stack((z[0], ordered_mean(z[1:12], 0), z[12]))


def bindings(pairs, donors, entries):
    """Require the same physical cells for both models, separately for each original support."""
    seen, refs, jobs = set(), {}, []
    for pid, p in sorted(pairs.items()):
        for role in design.ROLES:
            view = p[role]["view_id"]
            require(view not in seen, "duplicate M7 view")
            seen.add(view)
            for support, codes in DONORS.items():
                same, shift = (donors[pid][c] for c in codes)
                require(same == p["support"][support] and same != shift, "support assignment")
                a, b = (entries[m, support, view] for m in design.MODELS)
                require(a["query_cells"] == b["query_cells"], "model coordinates")
                for m, e in zip(design.MODELS, (a, b), strict=True):
                    require(e["ref"] == same, "M7 reference identity")
                    sig = e["ref_pixels"], e["ref_z_sha"], e["row_hashes"][0]
                    require(refs.setdefault((m, same), sig) == sig, "reference content drift")
                jobs.append(((pid, p["product"], p["camera"], p["batch"], role, view),
                             support, (same, shift)))
    require(len(entries) == 2*len(jobs) and all((m, rid) in refs for _, _, ids in jobs
            for rid in ids for m in design.MODELS), "incomplete model bank")
    return jobs, refs


def inputs(root, parent, proof):
    data = root/"dataset/data"
    pairs, groups, manifest = cohort(data, proof)
    require(manifest == design.X_MANIFEST and len(groups) == 720 and len(pairs) == 360, "X cohort")
    lock = dict(line.split()[::-1] for line in read(data/"MANIFEST.sha256", proof).decode().splitlines())
    raw = read(data/"supports.jsonl", proof)
    require(sha(raw) == lock["supports.jsonl"], "X support manifest")
    bank = {r["view_id"]: r for r in map(json.loads, raw.splitlines())}
    donors = inc_camera_inputs.allocation(SimpleNamespace(pairs=list(pairs.values()), support_rows=bank))
    base = parent/"summary/subspace-design"
    inc_lens.checked(base/"audit.json", DESIGN, proof)
    entries, meta = inc_subspace.index(parent)
    for name in ("inputs.jsonl", "rows.bin"):
        inc_lens.checked(base/name, meta["sha"][name], proof)
    jobs, refs = bindings(pairs, donors, entries)
    require(len(bank) == 180 and set(refs) == {(m, r) for m in design.MODELS for r in bank},
            "M7 reference coverage")
    for e in entries.values():
        path = str(parent/e["ref_file"])
        h = e["row_hashes"][0]
        require(meta["inputs"][path] == h == proof.setdefault(path, h), "M7 reference file identity")
    return entries, jobs


def emit(cases, heads, identity, ids, q, k, cells):
    phase_cells, target = query_phases(cells), targets(cells)
    n_regions = len(target.unique())
    for gap in GAPS:
        z = summarize(conditional(q, k, phase_cells, gap), target)
        means = ordered_mean(z, 2)
        for j, phase in enumerate(PHASES):
            for i, mode in enumerate(MODES):
                key = (*identity, mode, ids[i], gap, phase)
                cases.writerow((*key, *means[j, i].tolist(), n_regions))
                heads.writerows((*key, *values, n_regions, h) for h, values in enumerate(z[j, i].tolist()))


def process(model, parent, entries, jobs, params, cases, heads):
    refs, queries = {}, []
    with (parent/"summary/subspace-design/rows.bin").open("rb") as stream:
        for meta, support, ids in jobs:
            entry = entries[model, support, meta[-1]]
            ref, rows = design.read_rows(parent, stream, entry)
            refs.setdefault(ids[0], ref)
            queries.append(rows["a"].clone())
    # Compute each physical key once per model. No cross-model features or projections.
    k = rotate(project(torch.stack(list(refs.values())), params, "k"), torch.tensor(design.POOL), 15)
    keys = dict(zip(refs, k, strict=True))
    for start in range(0, len(jobs), 16):
        qs = project(torch.stack(queries[start:start+16]), params, "q")
        for (meta, support, ids), q in zip(jobs[start:start+16], qs, strict=True):
            cells = torch.tensor(entries[model, support, meta[-1]]["query_cells"])
            emit(cases, heads, (*meta, model, support), ids, q, torch.stack([keys[r] for r in ids]), cells)


@torch.inference_mode()
def run(root, inventory, out):
    root, inventory, out = root.resolve(), inventory.resolve(), out.resolve()
    require(__debug__ and out == root/"summary/affinity" and not out.exists(), "use a fresh O7 directory")
    torch.set_num_threads(1)
    parent = inc_resume.history(root)
    require(parent != root, "expected a continuation")
    proof = {str(p): digest(p) for p in (PILOT, root/"provenance/initial.json", root/"acceptance/parent.json",
                                        parent/"MANIFEST.increment.sha256")}
    entries, jobs = inputs(root, parent, proof)
    out.mkdir(parents=True)
    checks = {}
    with (out/"cases.csv").open("x", newline="") as f, (out/"heads.csv").open("x", newline="") as g:
        cases, heads = csv.writer(f, lineterminator="\n"), csv.writer(g, lineterminator="\n")
        cases.writerow(FIELDS)
        heads.writerow((*FIELDS, "head"))
        for model in design.MODELS:
            params, checks[model] = weights(model, inventory, proof)
            process(model, parent, entries, jobs, params, cases, heads)
    modules = (inc_camera_inputs, inc_lens, inc_resume, inc_subspace, design,
               sys.modules[cohort.__module__], sys.modules[inc_camera_inputs.j5.__module__],
               sys.modules[digest.__module__], sys.modules[write_json.__module__])
    n = len(entries)*len(GAPS)*len(PHASES)*len(MODES)
    write_json(out/"audit.json", dict(schema="e002/O7-v1", stage="affinity", command=shlex.join(sys.orig_argv),
        root=str(root), parent=str(parent), manifest=design.X_MANIFEST, inputs=proof, module=digest(__file__),
        dependencies={m.__name__:digest(m.__file__) for m in modules}, weights=checks,
        revisions=load_pilot()["revisions"], packets=len(entries), n=360, cases=n, heads=n*HEADS,
        torch=str(torch.__version__), device="cpu", dtype="float32", gaps=GAPS, phases=PHASES,
        sections=SECTIONS, theta=THETA, eps=EPS, anchors=design.POOL, center=[12,12], donors=DONORS,
        scope="M7 a, first layer QK only. Conditional softmax over 16 earlier reference pools. "
              "Mean diagonal less full 12x12 mean, with repeated original target pools. "
              "Roll averages all 11 nonidentity offsets. Head IDs 0..27 averaged equally.",
        sha={name:digest(out/name) for name in ("cases.csv", "heads.csv")}))
    print(out, n, n*HEADS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "inventory", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))

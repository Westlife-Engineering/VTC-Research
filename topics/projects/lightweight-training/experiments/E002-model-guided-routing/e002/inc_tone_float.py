"""N5. Frozen N4 gains, before RGB rounding and at the vision BF16 input."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys

import numpy as np
from PIL import Image
import torch

from . import images, inc_photometry as n1, inc_tone as n4
from .config import QWEN_DIR, digest
from .inc_account import table
from .inc_tone import require
from .runlog import write_json

BRANCHES = ("continuous", "uint8", "bf16", "uint8_bf16")
KEYS = ("pair_id", "side", "support", "query_id", "support_id", "batch", "product", "camera")


def expand(x, lut):
    result = np.empty(x.shape, dtype=lut.dtype)
    for c in range(3):
        result[:, :, c] = lut[x[:, :, c], c]
    return result


def pack(x, lut):
    """Apply the host processor's scalar operations to the 256 possible codes.

    Index BF16 words, duplicating time and packing 2x2 groups exactly as the
    processor does. No intermediate conversion to PIL or another spatial resize.
    """
    p = images.image_processor()
    scaled = p.rescale(lut[None], scale=p.rescale_factor, input_data_format="channels_last")
    norm = p.normalize(scaled, mean=p.image_mean, std=p.image_std, input_data_format="channels_last")
    words = torch.from_numpy(norm[0]).bfloat16().view(torch.int16).numpy()
    rows = expand(x, words).reshape(24, 2, 14, 24, 2, 14, 3).transpose(0, 3, 1, 4, 6, 2, 5)
    both = np.empty((24, 24, 2, 2, 3, 2, 14, 14), dtype=np.int16)
    both[...] = rows[..., None, :, :]
    return torch.from_numpy(both.reshape(2304, 1176)).view(torch.bfloat16)


def tensor_sha(px):
    """Same byte stream as runlog.tensor_digest without copying it to bytes."""
    return hashlib.sha256(px.view(torch.uint8).numpy()).hexdigest()


def lut_for(mean, state):
    gain = np.asarray(state["gain"])
    require(gain.shape == (3,) and np.all((n4.MIN_GAIN**2 <= gain) & (gain <= 1)), "invalid gain")
    lut = mean + (np.arange(256)[:, None] - mean)*gain
    require(np.all((0 <= lut) & (lut <= 255)), "RGB clipping")
    return lut


def pixels(x, proof, role, state, rounded=False):
    """Construct one CPU [2304,1176] BF16 input from an N4 or N5 record."""
    z = proof[role][state]
    require(x.shape == (672, 672, 3) and x.dtype == np.uint8
            and n4.pixel_hash(x) == proof[role]["O"]["sha256"], "wrong original RGB")
    lut = lut_for(x.mean((0, 1)), z)
    px = pack(x, np.rint(lut).astype(np.uint8) if rounded else lut)
    field = "uint8_bf16_sha256" if rounded else "bf16_sha256"
    if field in z:
        require(tensor_sha(px) == z[field], "pixel input differs from N5 proof")
    return px


def inverse_moments(px):
    """Undo channel normalization on moments of the physical BF16 input.

    Per-channel inverse is affine with positive slope. Take one temporal copy,
    group the four 14x14 patches of each cell, and invert before log1p.
    """
    p = images.image_processor()
    require(px.shape == (2304, 1176) and px.dtype == torch.bfloat16, "expected BF16 grid")
    cells = px.view(576, 4, 3, 2, 196)[:, :, :, 0].float().numpy()
    mean = cells.mean((1, 3), dtype=np.float64)
    sd = cells.std((1, 3), dtype=np.float64)
    rgb_mean = (mean*p.image_std + p.image_mean)/p.rescale_factor
    rgb_sd = sd*p.image_std/p.rescale_factor
    return np.stack((rgb_mean, np.log1p(rgb_sd)))


def verify_stock(x, lut, px, original):
    if original:
        target, grid = images.pixels([Image.fromarray(x)])
    else:
        z = images.image_processor()(images=[expand(x, lut)], do_resize=False, return_tensors="pt")
        target, grid = z.pixel_values.bfloat16(), z.image_grid_thw
    require(grid.tolist() == [[1, 48, 48]] and torch.equal(target.view(torch.int16), px.view(torch.int16)),
            "BF16 tensor differs from image processor")


class Source:
    """Reusable original for multiple same-image operations, no answer fields."""
    def __init__(self, x):
        self.x = x
        self.sha = n4.pixel_hash(x)
        self.raw, self.sd = n4.moments(x)
        self.mean = x.mean((0, 1))
        self.identity = None

    def encode(self, states, sample=False):
        require(states["O"]["sha256"] == self.sha and states["O"]["gain"] == [1., 1., 1.],
                "N4 original mismatch")
        meta, stats = {}, {}
        for key in "O01":
            z = states[key]
            gain = np.array(z["gain"])
            lut = lut_for(self.mean, z)
            rounded = np.rint(lut).astype(np.uint8)
            rgb8 = expand(self.x, rounded)
            require(n4.pixel_hash(rgb8) == z["sha256"], "N4 quantization mismatch")
            identity = bool(np.all(gain == 1))
            if identity and self.identity is not None:
                stats[key], meta[key] = self.identity
                continue
            px = pack(self.x, lut)
            if key == "O" or sample:
                verify_stock(self.x, lut, px, key == "O")
            actual = inverse_moments(px)
            sha = tensor_sha(px)
            if identity:
                int_actual, int_sha = actual, sha
            else:
                int_px = pack(self.x, rounded)
                int_actual, int_sha = inverse_moments(int_px), tensor_sha(int_px)
            # The unrounded RGB transform is affine. This is its population
            # mean and SD evaluated analytically, before processor rescaling.
            center = self.mean + (self.raw[0] - self.mean)*gain
            continuous = np.stack((center, np.log1p(self.sd*gain))) if not identity else self.raw
            stats[key] = dict(continuous=continuous, bf16=actual, uint8_bf16=int_actual)
            meta[key] = dict(gain=z["gain"], sha256=z["sha256"], bf16_sha256=sha,
                             uint8_bf16_sha256=int_sha)
            if identity:
                self.identity = stats[key], meta[key]
        return stats, meta


def assess(arms, eligible):
    result = n4.assess(arms)
    result["eligible"] = eligible
    result["passed"] = eligible and arms["OO"]["contrast"] > 0 and all(result["checks"].values())
    return dict(arms=arms, **result)


def measure(q, r, parent, sample=False):
    Q, qm = q.encode(parent["Q"], sample)
    R, rm = r.encode(parent["R"], sample)
    eligible = parent["arms"]["OO"]["contrast"] >= .01
    require(eligible == parent["eligible"], "N4 eligibility mismatch")
    branches = {}
    for branch in BRANCHES:
        arms = {}
        for a, b in n4.ARMS:
            if branch == "uint8":
                arms[a+b] = dict(parent["arms"][a+b])
            else:
                rms, offsets = n1.offsets(Q[a][branch], R[b][branch])
                arms[a+b] = dict(level=float(rms[0]), level_rgb=offsets[0].tolist(),
                                 contrast=float(rms[1]), contrast_rgb=offsets[1].tolist())
        branches[branch] = assess(arms, eligible)
    require(branches["uint8"]["passed"] == parent["passed"]
            and branches["uint8"]["checks"] == parent["checks"]
            and branches["continuous"]["arms"]["OO"] == branches["uint8"]["arms"]["OO"]
            and branches["bf16"]["arms"]["OO"] == branches["uint8_bf16"]["arms"]["OO"],
            "N4 or OO mismatch")
    delta = branches["bf16"]["arms"]["OO"]["contrast"] - parent["arms"]["OO"]["contrast"]
    return dict(Q=qm, R=rm, t=parent["t"], capped=parent["capped"], eligible=eligible,
                sampled=sample, oo_delta=delta, branches=branches)


def prepare(root):
    data, folder = root/"dataset/data", root/"summary/tone"
    inputs = {}

    def lock(path, expected=None):
        sha = digest(path)
        require(expected is None or expected == sha, f"wrong fingerprint {path}")
        inputs[str(path)] = sha
        return path

    audit = json.loads(lock(folder/"audit.json").read_bytes())
    require(audit["module"] == digest(n4.__file__) and audit["n1_module"] == digest(n1.__file__)
            and audit["pairs"] == 360 and audit["views"] == 1440, "wrong N4 parent")
    lock(data/"MANIFEST.sha256", audit["manifest"])

    def read(name):
        path = data/name
        return list(map(json.loads, lock(path, audit["inputs"][str(path)]).read_bytes().splitlines()))

    pairs = {p["pair_id"]: p for p in read("pairs.jsonl")}
    archive = {i["view_id"]: i for i in read("supports.jsonl")+read("items.jsonl")}
    proof = lock(folder/"proof.jsonl", audit["sha"]["proof.jsonl"])
    parents = list(map(json.loads, proof.read_bytes().splitlines()))
    expected = {(pid, side, s) for pid in pairs for side in n4.ROLES for s in n1.SUP}
    require(len(pairs) == 360 and len(archive) == 900 and len(parents) == 1440
            and {(z["pair_id"], z["side"], z["support"]) for z in parents} == expected, "N4 coverage")
    for z in parents:
        pair = pairs[z["pair_id"]]
        require(pair[n4.ROLES[z["side"]]]["view_id"] == z["query_id"]
                and pair["support"][z["support"]] == z["support_id"]
                and all(pair[k] == z[k] for k in ("product", "camera", "batch")), "N4 key mismatch")
    return data, archive, parents, inputs


def collect(data, archive, parents):
    def source(name):
        item = archive[name]
        path = data/item["image"]
        require(path.resolve().is_relative_to(data) and digest(path) == item["image_sha256"], "wrong image")
        src = Source(np.asarray(images.rgb(path)))
        require(src.sha == item["resized_sha256"], "resized hash mismatch")
        return src

    refs, tested, samples = {}, set(), set()
    previous = None
    for i, z in enumerate(sorted(parents, key=lambda row: (row["query_id"], row["support"]))):
        view, ref = z["query_id"], z["support_id"]
        if previous != view:
            q = source(view)
            previous = view
            tested.add(view)
        if ref not in refs:
            refs[ref] = source(ref)
        # Deterministic first query in each product x support x side.
        key = z["product"], z["support"], z["side"]
        sample = key not in samples
        samples.add(key)
        row = measure(q, refs[ref], z, sample)
        yield dict(**{k: z[k] for k in KEYS}, **row)
        if (i+1) % 180 == 0:
            print(i+1, "of", len(parents), flush=True)
    require(len(tested) == 720 and len(refs) == 180 and tested.isdisjoint(refs)
            and len(samples) == 72, "incomplete physical audit")


def summarize(records):
    for branch in BRANCHES:
        rows = [dict(side=z["side"], support=z["support"], capped=z["capped"],
                     **z["branches"][branch]) for z in records]
        for g in n4.summarize(rows):
            group = [z for z in records if z["side"] == g["side"] and z["support"] == g["support"]]
            d = np.array([z["oo_delta"] for z in group])
            valid = [z["branches"][branch] for z in group if z["eligible"]]
            require(len(group) == 360 and valid, "empty group")
            yield dict(branch=branch, **g, oo_bf16_mean_change=float(d.mean()),
                       oo_bf16_mae=float(np.abs(d).mean()), oo_bf16_max=float(np.abs(d).max()),
                       **{"median_"+a: float(np.median([r["arms"][a]["contrast"] for r in valid]))
                          for a in n4.ARMS})


def run(root, out):
    require(not out.exists() and out.parent.is_dir(), "expected new output directory")
    data, archive, parents, inputs = prepare(root.resolve())
    proc = images.image_processor()
    records = list(collect(data, archive, parents))
    main = list(summarize(records))
    out.mkdir()
    table(out/"main.csv", main)
    table(out/"cases.csv", [dict(n4.flatten(z)) for z in records])
    with (out/"proof.jsonl").open("x") as f:
        for row in records:
            print(json.dumps(row, allow_nan=False, sort_keys=True), file=f)
    gate = {b: all(row["gate"] for row in main if row["branch"] == b) for b in BRANCHES}
    names = ("proof.jsonl", "main.csv", "cases.csv")
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), module=digest(__file__),
        n4_module=digest(n4.__file__), n1_module=digest(n1.__file__), images_module=digest(images.__file__),
        processor=type(proc).__name__, preprocessor_config=digest(QWEN_DIR/"preprocessor_config.json"),
        image_mean=proc.image_mean, image_std=proc.image_std, rescale_factor=proc.rescale_factor,
        numpy=np.__version__, torch=str(torch.__version__), pairs=360, views=len(records), inputs=inputs,
        manifest=inputs[str(data/"MANIFEST.sha256")], sha={k: digest(out/k) for k in names}, gate=gate,
        stock_oo_images=900, sampled_pairs=sum(z["sampled"] for z in records),
        scope="X, N4 coefficients, fixed N4 eligibility, own OO per branch. OO BF16 changes over all 360 "
              "per group. Medians and gates over eligible pairs. Stock checks on every original and "
              "nonidentity 0/1 for first query ID per product/support/side. N4 uint8 values reused. "
              "Physical tensor SHA uses raw BF16 words [2304,1176], T repeated, one temporal copy for SD."))
    print(out, gate, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.out)

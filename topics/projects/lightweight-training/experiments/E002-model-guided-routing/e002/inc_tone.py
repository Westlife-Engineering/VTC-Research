"""N4. Audit a contrast crossover on 672-square RGB arrays before inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_photometry as n1
from .config import digest
from .inc_account import table
from .runlog import write_json

ARMS = ("OO", "00", "10", "01", "11")
ROLES = {"V": "visible", "N": "normal"}
MIN_GAIN = .80


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def moments(x):
    """N1 population moments. Reduce in the original order across 784 pixels.

    Putting the pixel index first vectorizes each update across 576 RGB cells.
    """
    require(x.shape == (672, 672, 3) and x.dtype == np.uint8, "expected 672x672 RGB uint8")
    cells = x.reshape(24, 28, 24, 28, 3).transpose(1, 3, 0, 2, 4).reshape(784, 576, 3)
    work = cells.astype(np.float64)
    mean = work.mean(0)
    work -= mean
    np.square(work, out=work)
    sd = np.sqrt(work.mean(0))
    return np.stack((mean, np.log1p(sd))), sd


def solve(q, r, d):
    """Rightmost nonpositive strong-minus-weak median, bounded below at .80."""
    q_stronger = d > 0
    high = np.where(q_stronger, q, r)
    low = np.log1p(np.where(q_stronger, r, q))

    def error(gain):
        return np.median(np.log1p(high * gain) - low, axis=0)

    capped = error(MIN_GAIN) > 0
    left, right = np.full(3, MIN_GAIN), np.ones(3)
    for _ in range(52):
        mid = (left + right) * .5
        ok = error(mid) <= 0
        left, right = np.where(ok, mid, left), np.where(ok, right, mid)
    t = np.where(d == 0, 1., left)
    require(np.all((MIN_GAIN <= t) & (t <= 1.)), "invalid gain")
    residual = error(t)
    require(np.all(capped | (np.abs(residual) < 1e-12)), "failed bisection")
    return t, capped, residual


def pixel_hash(x):
    """images.resized_digest, with the fixed 672x672 header."""
    h = hashlib.sha256(b"672x672\n")
    h.update(np.ascontiguousarray(x))
    return h.hexdigest()


def render(x, stats, t, strong):
    values = np.arange(256)[:, None]
    hist = np.stack([np.bincount(x[:, :, i].ravel(), minlength=256) for i in range(3)], axis=1)
    mean = (hist * values).sum(0) / (672 * 672)
    images, measured, details = {}, {}, {}
    for key, gain in (("O", np.ones(3)), ("0", t), ("1", np.where(strong, t*t, 1.))):
        lut = mean + (values - mean) * gain
        clipped = int(hist[(lut < 0) | (lut > 255)].sum())
        require(not clipped, "clipping outside RGB range")
        lut = np.rint(lut).astype(np.uint8)
        delta = lut - values
        if not np.any(delta * hist):
            img, m = x, stats
        else:
            img = np.empty_like(x, order="C")
            for c in range(3):
                img[:, :, c] = lut[x[:, :, c], c]
            m = moments(img)[0]
        images[key], measured[key] = img, m
        drift = (hist * delta).sum(0) / (672 * 672)
        require(np.max(np.abs(drift)) <= .5, "invalid mean drift")
        details[key] = dict(sha256=pixel_hash(img), gain=gain.tolist(), mean_drift=drift.tolist(),
                            clipped=clipped, changed=int(hist[delta != 0].sum()),
                            mae=float((hist * np.abs(delta)).sum()/x.size),
                            rms=float(np.sqrt((hist * delta**2).sum()/x.size)))
    return images, measured, details


def assess(arms):
    base = arms["OO"]["contrast"]
    checks = {}
    for key in ARMS:
        arm = arms[key]
        dot = float(np.dot(arm["contrast_rgb"], arms["OO"]["contrast_rgb"]))
        size = arm["contrast"]
        arm.update(dot=dot, ratio=size/base if base else None)
        if key in ("00", "11"):
            same = dot > 0 if key == "00" else dot < 0
            checks[key] = same and .5*base <= size <= 1.5*base
        elif key != "OO":
            checks[key] = size <= .5*base
    return dict(eligible=base >= .01, checks=checks, passed=base >= .01 and all(checks.values()))


def transform(q, r):
    """Return two O/0/1 image dictionaries and JSON evidence. Treat arrays as read-only."""
    qm, qs = moments(q)
    rm, rs = moments(r)
    d = n1.offsets(qm, rm)[1][1]
    t, capped, residual = solve(qs, rs, d)
    Q, qstats, qproof = render(q, qm, t, d > 0)
    R, rstats, rproof = render(r, rm, t, d < 0)
    arms = {}
    for key in ARMS:
        rms, signed = n1.offsets(qstats[key[0]], rstats[key[1]])
        arms[key] = dict(level=float(rms[0]), level_rgb=signed[0].tolist(),
                         contrast=float(rms[1]), contrast_rgb=signed[1].tolist())
    proof = dict(t=t.tolist(), capped=capped.tolist(), residual=residual.tolist(),
                 Q=qproof, R=rproof, arms=arms, **assess(arms))
    return Q, R, proof


def prepare(root):
    data = root/"dataset/data"
    folder = root/"summary/photometry"
    inputs = {}

    def lock(path, expected=None):
        sha = digest(path)
        require(expected is None or sha == expected, f"fingerprint mismatch {path}")
        inputs[str(path)] = sha
        return path

    manifest = lock(data/"MANIFEST.sha256")
    files = {name: sha for sha, name in (s.split("  ", 1) for s in manifest.read_text().splitlines())}

    def rows(name):
        return list(map(json.loads, lock(data/name, files[name]).read_bytes().splitlines()))

    pairs, items, refs = rows("pairs.jsonl"), rows("items.jsonl"), rows("supports.jsonl")
    by = {p["pair_id"]: p for p in pairs}
    archive = {i["view_id"]: i for i in items + refs}
    require(len(by) == len(pairs) == 360 and len(items) == 720 and len(refs) == 180
            and len(archive) == 900, "expected X dataset")
    audit = json.loads(lock(folder/"audit.json").read_bytes())
    require(audit["inputs"][str(manifest)] == inputs[str(manifest)] and audit["pairs"] == 360, "N1 source mismatch")
    expected = {}
    with lock(folder/"cases.csv", audit["sha"]["cases.csv"]).open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        require(len(header) == len(set(header)), "duplicate N1 column")
        # Project by index. No answer or ranking columns enter the join.
        pid, sup, ref = [header.index(k) for k in ("pair_id", "support", "support_id")]
        for row in reader:
            i, s = row[pid], row[sup]
            require(s in n1.SUP and row[ref] == by[i]["support"][s], "wrong N1 support")
            for side in ROLES:
                k = i, s, side
                require(k not in expected, "duplicate N1 view")
                expected[k] = [float(row[header.index(f"{factor}_{side.lower()}{suffix}")])
                               for factor in n1.FACTORS for suffix in ("", "_r", "_g", "_b")]
    require(len(expected) == 1440, "incomplete N1")
    return data, by, archive, expected, inputs


def measure(data, by, archive, expected):
    from .images import rgb

    def image(view, pair):
        item = archive[view]
        require(all(item[k] == pair[k] for k in ("product", "camera")), "wrong product or camera")
        path = data/item["image"]
        require(path.resolve().is_relative_to(data) and digest(path) == item["image_sha256"], "image mismatch")
        img = np.asarray(rgb(path))
        require(pixel_hash(img) == item["resized_sha256"], "resized image mismatch")
        return img

    seen, refs = set(), {}
    for pid, pair in sorted(by.items()):
        for side, role in ROLES.items():
            view = pair[role]["view_id"]
            require(archive[view]["role"] == role and archive[view]["pair_id"] == pid
                    and view not in seen, "wrong query")
            seen.add(view)
            q = image(view, pair)
            for s in n1.SUP:
                ref = pair["support"][s]
                if ref not in refs:
                    refs[ref] = image(ref, pair)
                require(all(archive[ref][k] == pair[k] for k in ("product", "camera")), "wrong support")
                _, _, proof = transform(q, refs[ref])
                orig = proof["arms"]["OO"]
                actual = [x for f in n1.FACTORS for x in [orig[f], *orig[f+"_rgb"]]]
                require(actual == expected[pid, s, side], f"N1 mismatch {pid} {s} {side}")
                yield dict(pair_id=pid, product=pair["product"], camera=pair["camera"], batch=pair["batch"],
                           side=side, support=s, query_id=view, support_id=ref, **proof)
    require(len(refs) == 180 and not seen.intersection(refs), "invalid support set")


def summarize(records):
    for s in n1.SUP:
        for side in ROLES:
            group = [z for z in records if (z["support"], z["side"]) == (s, side)]
            subset = [z for z in group if z["eligible"]]
            n, count = len(subset), sum(z["passed"] for z in subset)
            yield dict(support=s, side=side, total=len(group), eligible=n, passed=count,
                       fraction=count/n if n else None, gate=count >= 40 and 2*count > n,
                       capped_any=sum(any(z["capped"]) for z in subset),
                       **{"ok_"+a: sum(z["checks"][a] for z in subset) for a in ARMS[1:]})


def flatten(record):
    for key, value in record.items():
        if isinstance(value, dict):
            for subkey, field in flatten(value):
                yield key+"_"+subkey, field
        elif isinstance(value, list):
            for c, field in zip("rgb", value, strict=True):
                yield key+"_"+c, field
        else:
            yield key, value


def run(root, out):
    require(not out.exists() and out.parent.is_dir(), "expected new output directory")
    data, by, archive, expected, inputs = prepare(root.resolve())
    records = list(measure(data, by, archive, expected))
    main = list(summarize(records))
    out.mkdir()
    table(out/"cases.csv", [dict(flatten(z)) for z in records])
    table(out/"main.csv", main)
    with (out/"proof.jsonl").open("x") as f:
        for row in records:
            print(json.dumps(row, sort_keys=True, allow_nan=False), file=f)
    names = ("cases.csv", "main.csv", "proof.jsonl")
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), module=digest(__file__),
        n1_module=digest(n1.__file__), manifest=inputs[str(data/"MANIFEST.sha256")], inputs=inputs,
        sha={name: digest(out/name) for name in names}, pairs=len(by), views=len(records),
        gate=all(z["gate"] for z in main), min_gain=MIN_GAIN, numpy=np.__version__,
        scope="X N4 RGB only. Q first, R second. OO original. SHA uses resized_digest framing. "
              "Changed counts channel values, MAE/RMS use all RGB values. Residual uses strong minus weak "
              "before rounding. Eligible if OO contrast >= .01. Gate per support and role >50% and >=40."))
    print(out, main)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.out)

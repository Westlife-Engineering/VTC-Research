"""DINO13c. Fixed absolute positions, number of patches, and global bank."""

import argparse
import numpy as np
import torch
from common import OUT, expired, parent_file, save, sha
from contrast.score import P
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import parents, read, table
from smalltower.encoder import Small
from spatialzoom.diagnose import data
from spatialzoom.regions import proposals, keep, auxiliary, donor, ranked, overlap
from spatialzoom.short import pack, encode, project, distance

ARMS = {
    0: ("mix", "order", "displace", "cross", "cross2", "repeat", "phase", "mean"),
    1: ("low", "center", "spread", "mixdonor", "mixflip", "core", "centerarea", "area", "corealt"),
}
REAL = {
    "mix",
    "phase",
    "low",
    "center",
    "spread",
    "mixdonor",
    "mixflip",
    "core",
    "centerarea",
    "area",
    "corealt",
}


def policies(low, objects):
    pri = proposals(low, objects)
    raw = pri["area"]
    c = pri["center"][0]
    rank = raw.argsort(1)
    core = rank.copy()
    core[:, c[:98]] = -1
    clipped = rank.copy()
    clipped[:, c[392:]] += 784
    pri.update(low=raw[:, ::-1], mixflip=783 - pri["mix"], core=ranked(-core), centerarea=ranked(-clipped))
    pri["corealt"] = pri["core"][donor(objects)]
    return pri


def slot(pri, key):
    control = "mix" if key not in REAL or key == "phase" else key
    k = keep(pri[control], 196)
    inside = np.where(k)[1].reshape(len(k), 784)
    outside = auxiliary(inside, "sample")[:, :, 0]
    if key == "phase":
        y, x = outside // 56, outside % 56
        outside = (y ^ 1) * 56 + (x ^ 1)
    assert np.all(~np.take_along_axis(k, outside, axis=1))
    return np.concatenate([inside, outside], axis=1)


def embed(net, row):
    layer = net.network.embeddings
    px = net.pixels(load_rgb(row), 784)
    raw = layer.patch_embeddings(px)
    cls = layer.cls_token
    pos = layer.interpolate_pos_encoding(torch.cat([cls, raw], 1), 784, 784)
    return raw[0], (cls + pos[:, :1])[0], pos[0, 1:]


def order(key, row):
    val = int(sha(("DINO13c/" + row["id"]).encode())[:16], 16)
    rng = np.random.default_rng(val)
    s = rng.permutation(588)
    ix = np.empty_like(s)
    ix[s] = np.roll(s, 1)
    assert not (ix == np.arange(588)).any()
    return ix


def prepare(net, objects, refs):
    pieces = []
    for row in objects:
        x, cls, pos = embed(net, row)
        pieces.append(x)
    full = pack(torch.stack([encode(net, project(net, r)) for r in refs]))
    return torch.stack(pieces), cls, pos, full


def query(arm, raw, cls, pos, i, indices, variants):
    ix = indices[:784]
    context = indices[784:]
    head = raw[i].index_select(0, ix) + pos.index_select(0, ix)
    content = raw[i]
    if arm in ("cross", "cross2"):
        content = raw[variants[arm][i]]
    add = pos.index_select(0, context)
    if arm == "repeat":
        back = head.index_select(0, variants["repeat"])
    elif arm == "mean":
        p = variants["mean"][i]
        back = (
            (content.index_select(0, p) + pos.index_select(0, p))
            .view(588, 4, 384)
            .float()
            .mean(1)
            .to(raw.dtype)
        )
    else:
        values = content.index_select(0, context)
        if arm == "displace":
            values = values.index_select(0, variants["perm"][i])
        back = values + add
        if arm == "order":
            back = back.index_select(0, variants["perm"][i])
    out = torch.cat([cls, head, back], 0)
    assert out.shape == (1373, 384)
    return out[None]


def collect(net, p, keys, job, probe):
    meta = read(read(job)["geometry"])
    rows, h, g, tiny, bank, (low, high) = data(meta["curve"], meta["read9"], p)
    objects = rows + h
    refs = groups(p)[3]
    ids = [r["id"] for r in objects]
    pri = policies(low, objects)
    indices = {k: slot(pri, k) for k in keys}
    make = lambda x: torch.as_tensor(x, device="cuda")
    alt = donor(objects)
    variants = dict(
        cross=alt,
        cross2=alt[alt],
        repeat=make(np.arange(588) * 4 // 3),
        mean=make(auxiliary(slot(pri, "mix")[:, :784], "pool").reshape(len(ids), -1)),
        perm=make(np.stack([order("shared", r) for r in objects])),
    )
    assert np.all(alt[alt] != np.arange(len(ids)))
    cfg = read(job)
    checks = {}
    for source in cfg["jobs"]:
        with np.load(parent_file(source, p + ".npz")) as z:
            for k in keys:
                old = k + "196sample" if k != "mean" else "mix196pool"
                if old + ".scores" in z:
                    np.testing.assert_array_equal(z[old + ".ix"], indices[k][:, :784])
                    checks[k] = z[old + ".scores"][:, 0]
    raw, cls, pos, full = prepare(net, objects, refs)
    gpu = {k: make(v) for k, v in indices.items()}
    limit = 4 if probe else len(objects)
    out = {}
    log = []
    for k in keys:
        values = []
        for i in range(limit):
            expired()
            x = query(k, raw, cls, pos, i, gpu[k][i], variants)
            z = encode(net, x)
            d = distance(z[:784], full)
            if k in REAL:
                d = torch.cat((d, distance(z[784:], full)))
            v = d.cpu().numpy()
            assert np.isfinite(v).all()
            if k in checks:
                np.testing.assert_array_equal(v[:784], checks[k][i])
            values.append(v)
            log.append(dict(product=p, id=ids[i], arm=k, sha=sha(v.tobytes())))
        out[k + ".d"] = np.stack(values)
        out[k + ".ix"] = indices[k][:limit].astype(np.int16)
        print(p, k, limit, flush=True)
    np.savez_compressed(OUT / (p + ".npz"), **out)
    save(p + ".json", dict(ids=ids, cross=alt.tolist(), cross2=alt[alt].tolist(), regression=list(checks)))
    return log


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard", type=int)
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    job = parents()[0]
    source = read(read(job)["jobs"][0])["source"]
    net = Small(read(source)["asset"])
    keys = ARMS[args.shard] if not args.probe else ARMS[0] + ("core", "spread")
    logs = []
    for p in (P[:1] if args.probe else P):
        logs.extend(collect(net, p, keys, job, args.probe))
    table("checks.csv", logs)
    save(
        "summary.json",
        dict(
            score=job,
            keys=keys,
            shard=args.shard,
            probe=args.probe,
            count=len(logs),
            source=source,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            support="784 query locations, 588 context slots, 1 CLS, all 25088 reference positions, depths 1 through 12. Real outer slots scored separately for readout controls.",
        ),
    )


if __name__ == "__main__":
    main()

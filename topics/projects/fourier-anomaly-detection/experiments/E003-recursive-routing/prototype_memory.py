"""D27. One support-only assignment and mean update on CPU. No query data."""
from pathlib import Path
import os
import sys

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from control import R, digest, get, put, sha
from frontend import unit_rows
from runio import sha_tensor

CELLS, WIDTH, CAP = 576, 3584, 8


def config():
    return dict(name="D27", kind="analysis", program="prototype_memory.py", pred=[],
                decision="records/R27.md", parents=["R00a1", "D01"], samples=["support"],
                code=["PROTOTYPE.md", "prototype_memory.py", "test_prototype_memory.py", "frontend.py", "minimal.py"],
                seed=42, method="random", cap=CAP, block=CELLS, outputs=["summary.json"],
                reserve_bytes=3_000_000_000)


def chosen(ids, plan):
    """Recreate the D01 permutation from the ordered support IDs, then sort its prefix."""
    n = len(ids)
    assert n == len(set(ids)) == plan["n"] and n in (12, 32)
    assert digest(ids) == plan["ordered_id_hash"]
    order = plan["methods"]["random"]["order"]
    rng = np.random.Generator(np.random.PCG64(int(digest([42, ids]), 16)))
    assert order == rng.permutation(n).tolist()
    return sorted(order[:CAP])


def positions(n, indices):
    assert n in (12, 32) and all(type(i) is int for i in indices)
    assert len(indices) == CAP and indices == sorted(set(indices))
    assert 0 <= indices[0] and indices[-1] < n
    return torch.arange(n * CELLS, device="cpu").view(n, CELLS)[indices].flatten()


@torch.no_grad()
def fit(raw, indices):
    """Return FP32 means and an int16 assignment per original support row."""
    assert raw.device.type == "cpu" and raw.dtype == torch.bfloat16 and raw.is_contiguous()
    n = len(raw) // CELLS
    assert raw.shape == (n * CELLS, WIDTH)
    pos = positions(n, indices)
    x = unit_rows(raw)
    assert x.dtype == torch.float32 and torch.isfinite(x).all()
    centers = x.index_select(0, pos)
    # All columns in ascending original row order. Ties use the first maximum.
    owner = torch.cat([(block @ centers.T).argmax(1) for block in x.split(CELLS)])
    owner[pos] = torch.arange(len(pos), device="cpu")
    sizes = torch.bincount(owner, minlength=len(pos))
    assert sizes.min() > 0
    sums = np.zeros(centers.shape, dtype=np.float64)
    for group, row in zip(owner.tolist(), x.numpy(), strict=True):
        sums[group] += row
    means = (sums / sizes.numpy()[:, None]).astype(np.float32)
    return torch.from_numpy(means), owner.short()


def rebuild(raw, indices, means, members):
    """Verify persisted rows via a second assignment and group-by-group reconstruction."""
    n = len(raw) // CELLS
    x = unit_rows(raw)
    centers = x.view(n, CELLS, WIDTH)[indices].reshape(-1, WIDTH)
    owner = []
    for image, block in enumerate(x.split(CELLS)):
        if image in indices:
            offset = indices.index(image) * CELLS
            owner.extend(range(offset, offset + CELLS))
        else:
            owner.extend(np.argmax((block @ centers.T).numpy(), axis=1).tolist())
    assert owner == members.tolist()
    groups = [[] for _ in range(len(centers))]
    for i, group in enumerate(owner):
        groups[group].append(i)
    sums = torch.zeros_like(means, dtype=torch.float64)
    for total, rows in zip(sums, groups, strict=True):
        assert rows
        for i in rows:
            total.add_(x[i])
        total.div_(len(rows))
    assert sha_tensor(sums.float()) == sha_tensor(means)


def _path(root, name):
    assert len(name.split("/")) == 2 and all(p not in ("", ".", "..") for p in name.split("/"))
    return root / (name + ".safetensors")


def _write(root, name, raw, indices, ids_sha, stamp):
    means, members = fit(raw, indices)
    pos = positions(len(raw) // CELLS, indices)
    sizes = torch.bincount(members.long())
    binding = dict(product=name, n=len(raw) // CELLS, indices=indices, ids_sha=ids_sha,
                   stamp=stamp, merger_sha=sha_tensor(raw), positions_sha=sha_tensor(pos))
    path = _path(root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert not path.exists()
    save_file(dict(means=means, members=members), str(path), metadata={"binding": digest(binding)})
    return dict(binding=binding, sha256=sha(path), means_sha=sha_tensor(means),
                members_sha=sha_tensor(members), means_bytes=means.nbytes, members_bytes=members.nbytes,
                singleton=int((sizes == 1).sum()), largest=int(sizes.max()))


def _read(root, name, desc):
    binding = desc["binding"]
    assert binding["product"] == name
    n, indices = binding["n"], binding["indices"]
    pos = positions(n, indices)
    assert binding["positions_sha"] == sha_tensor(pos)
    path = _path(root, name)
    assert sha(path) == desc["sha256"]
    with safe_open(path, framework="pt", device="cpu") as archive:
        assert archive.metadata() == {"binding": digest(binding)}
        assert set(archive.keys()) == {"means", "members"}
        x, m = archive.get_tensor("means"), archive.get_tensor("members")
    assert x.shape == (CAP * CELLS, WIDTH) and x.dtype == torch.float32 and x.is_contiguous()
    assert m.shape == (n * CELLS,) and m.dtype == torch.int16 and m.is_contiguous()
    assert x.nbytes == desc["means_bytes"] and sha_tensor(x) == desc["means_sha"]
    assert m.nbytes == desc["members_bytes"] and sha_tensor(m) == desc["members_sha"]
    assert torch.isfinite(x).all() and 0 <= m.min() and m.max() < len(x)
    assert torch.equal(m[pos].long(), torch.arange(len(x), device="cpu"))
    sizes = torch.bincount(m.long())
    assert desc["singleton"] == int((sizes == 1).sum()) and desc["largest"] == int(sizes.max())
    return x, m, indices


def load(name, summary_path, *, pin=False):
    """Read one product from a caller-authenticated D27 summary, without the raw bank."""
    path = Path(summary_path)
    summary = get(path)
    assert summary["name"] == "D27" and summary["seed"] == 42 and summary["cap"] == CAP
    means, _, indices = _read(path.parent, name, summary["products"][name])
    return (means.pin_memory() if pin else means), indices


def _product(root, name, group, index, plan):
    folder = R / "bank" / name
    assert sha(folder / "verified.json") == index["stamp"]
    record = get(folder / "verified.json")
    assert record["product"] == name and record["files"] == index["files"]
    ids = [r["id"] for r in group]
    assert all(r["role"] == "support" and r["official"] == "train" for r in group)
    assert len(ids) == index["images"] and ids == [r["id"] for r in record["refs"]]
    assert [r["sha256"] for r in group] == [r["image"] for r in record["refs"]]
    indices = chosen(ids, plan)
    with safe_open(folder / "bank.safetensors", framework="pt", device="cpu") as bank:
        raw = bank.get_tensor("merger")
        assert raw.shape == (len(ids) * CELLS, WIDTH)
        assert sha_tensor(raw) == record["fields"]["merger"]["sha"]
        for image, ref in zip(raw.split(CELLS), record["refs"], strict=True):
            assert sha_tensor(image) == ref["visual_hash"]
        desc = _write(root, name, raw, indices, digest(ids), index["stamp"])
        means, members, selected = _read(root, name, desc)
        assert selected == indices
        rebuild(raw, indices, means, members)
    return desc


def main(file):
    from runio import grouped, rows
    from study import check_stop, info, path_for

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and not torch.cuda.is_initialized()
    state = get(file)
    assert state["config"] == config() and state["run_id"] == file.parent.name
    parent, frozen, verified, _ = info("R00a1")
    orders = path_for("D01", "out/orders.json")
    d01 = orders.parent.parent
    study = get(d01 / "study.json")
    assert state["parents"] == [parent.name, d01.name] and study["parents"] == [parent.name]
    assert state["receipts"] == dict(R00a1=verified["receipt"], D01=sha(d01 / "receipt.json"))
    assert state["samples"] == frozen["samples"] == study["samples"] and study["config"]["seed"] == 42
    assert sha(parent / "products.json") == get(parent / "review.json")["details"]["banks"]
    index, plans = get(parent / "products.json"), get(orders)
    groups = grouped(rows(["support"]))
    assert len(groups) == 27 and groups.keys() == index.keys() == plans.keys()
    assert sum(map(len, groups.values())) == 844
    root = file.parent / "out"
    root.mkdir()
    products = {}
    with torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
        for name, group in groups.items():
            check_stop()
            desc = _product(root, name, group, index[name], plans[name])
            products[name] = desc
            print(name, len(group), desc["singleton"], desc["largest"], desc["sha256"], flush=True)
    assert not torch.cuda.is_initialized()
    put(root / "summary.json", dict(name="D27", seed=42, cap=CAP, products=products,
                                    parents=state["parents"], orders_sha=sha(orders),
                                    means_bytes=sum(v["means_bytes"] for v in products.values()),
                                    members_bytes=sum(v["members_bytes"] for v in products.values())), new=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

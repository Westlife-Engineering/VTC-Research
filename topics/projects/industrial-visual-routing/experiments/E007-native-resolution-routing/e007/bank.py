"""Product normal library at the working resolution, and the per-image feature bundle.

E006 built one library per product from at most 32 normal development images (the E005
partition). The same references, arithmetic and tie rules are kept; only the grid size
follows the image. Block features are stored in BF16 and normalised per GEMM chunk.
"""
from __future__ import annotations

import fcntl
import os
import time
from pathlib import Path

import numpy as np
import torch

from .common import EPSILON_FLOOR, R, REV, TAPS, WINDOWS, digest, load, log, put, sha256_file
from .data import check_image
from .features import leave_image_out, local_stats, loo_distances, normalize, patch_scores, stable_neighbors, unit_rows
from .signals import SignalModel


def bank_folder(ds, cat):
    return R / "banks" / f"{ds}-{cat}"


def keyset(rows):
    return digest([[s[k] for k in ("source", "split", "id", "category", "group_id", "sha256")] for s in rows])


class Bank:
    def __init__(self, folder, device):
        meta = load(folder / "bank.json")
        path = folder / "bank.pt"
        assert sha256_file(path) == meta["sha256"], "bank file changed"
        data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        assert tuple(data["refmaps"].shape) == (meta["references"], 4, meta["n"]), "bank maps"
        self.hash = meta["sha256"]
        self.meta = meta
        self.shape = tuple(meta["cells"])
        self.n = int(meta["n"])
        self.references = meta["references"]
        self.unit = unit_rows(data["merger"].to(device))
        self.layers = {n: data[f"layer{n}"].to(device) for n in TAPS}  # raw BF16 on the GPU
        self.windows = {w: data[f"window{w}"].to(device) for w in WINDOWS}
        self.refmaps = data["refmaps"].numpy()
        self.loo = data["loo"].numpy()
        self.model = SignalModel(self.refmaps, self.n)
        self.device = device

    def features(self, prep):
        """Merger Gram matrix, A0 with its stable top-20, the three layer maps and A5."""
        timer = {}
        torch.cuda.synchronize()
        t = time.perf_counter()
        x = normalize(prep["visual_tokens"])
        sim = x @ x.T
        a0, distances, indices = stable_neighbors(x, self.unit)
        torch.cuda.synchronize()
        timer["merger_search"] = time.perf_counter() - t
        t = time.perf_counter()
        layer = {}
        for n in TAPS:
            layer[n], ref = patch_scores(prep["blocks"][n], self.layers[n], self.n, template=(n == 16))
            if n == 16:
                reference16 = ref
        torch.cuda.synchronize()
        timer["layer_search"] = time.perf_counter() - t
        a5 = {w: (a0 - pair[0]) / pair[1].clamp_min(EPSILON_FLOOR) for w, pair in self.windows.items()}
        return dict(x=x, sim=sim, a0=a0, indices=indices, layer=layer, reference16=reference16, a5=a5,
                    timer=timer)

    def free(self):
        self.unit = self.layers = None
        torch.cuda.empty_cache()


def check_bank(dest, wanted):
    old = load(dest / "bank.json")
    assert old["config"] == wanted, f"library was built for another configuration: {old['config']} vs {wanted}"


def build(engine, dataset, cat, cfg, dest=None):
    """Run the vision tower on every reference image and fit the library. Concurrent callers wait."""
    dest = Path(dest) if dest else bank_folder(dataset.name, cat)
    wanted = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()
              if k in ("resize", "max_pixels") and v is not None}
    if (dest / "bank.json").exists():
        check_bank(dest, wanted)
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (dest / "bank.json").exists():
            check_bank(dest, wanted)
            return dest
        began = time.time()
        refs = dataset.banks[cat]
        merger, layers, records, shape = [], {n: [] for n in TAPS}, [], None
        for i, sample in enumerate(refs):
            image = check_image(sample)
            prep = engine.prepare(sample, image, resize=cfg.get("resize"), max_pixels=cfg.get("max_pixels"), verify=True)
            image.close()
            if shape is None:
                shape = tuple(prep["mapping"]["cells"])
            assert tuple(prep["mapping"]["cells"]) == shape, "a reference grid changed"
            merger.append(prep["visual_tokens"].cpu())
            for n in TAPS:
                layers[n].append(prep["blocks"][n].cpu())
            records.append(dict(id=sample["id"], image=sample["sha256"], visual_hash=prep["mapping"]["visual_hash"],
                                position_hash=prep["mapping"]["position_hash"]))
            del prep
            if i == 0 or (i + 1) % 8 == 0:
                log("reference", dataset.name, cat, i + 1, len(refs), f"{time.time() - began:.1f}s")
        torch.cuda.synchronize()
        t = time.perf_counter()
        height, width = shape
        cells = height * width
        device = engine.device
        merger = torch.cat(merger).to(device)
        normalized = unit_rows(merger)
        loo = loo_distances(normalized, rows=cells)
        windows = {w: local_stats(loo, w, (height, width)) for w in WINDOWS}
        maps = [loo.cpu().numpy()]
        del normalized
        for n in TAPS:
            z = normalize(torch.cat(layers[n]).to(device)).view(len(refs), 4 * cells, -1)
            maps.append(leave_image_out(z))
            del z
        merger = merger.cpu()
        refmaps = np.stack(maps, axis=1).astype(np.float32)
        assert refmaps.shape == (len(refs), 4, cells) and np.isfinite(refmaps).all(), "normal maps"
        tensors = dict(merger=merger.cpu(), loo=loo.cpu(), refmaps=torch.from_numpy(refmaps),
                       **{f"layer{n}": torch.cat(layers[n]).cpu() for n in TAPS},
                       **{f"window{w}": v.cpu() for w, v in windows.items()})
        library_seconds = time.perf_counter() - t
        del merger, layers, windows, loo
        torch.cuda.empty_cache()
        tmp = dest / "bank.partial"
        torch.save(tensors, tmp)
        os.replace(tmp, dest / "bank.pt")
        meta = dict(dataset=dataset.name, category=cat, revision=REV, cells=[height, width], n=cells,
                    references=len(refs), order=records, keyset=keyset(refs),
                    config=wanted,
                    backend=engine.backend, vision_call=engine.attention, sha256=sha256_file(dest / "bank.pt"),
                    bytes=(dest / "bank.pt").stat().st_size, signals=SignalModel(refmaps, cells).state(),
                    seconds=dict(total=time.time() - began, library=library_seconds), finished=time.time())
        put(dest / "bank.json", meta, pretty=True)
        log("bank", dataset.name, cat, height, width, cells, len(refs), f"{time.time() - began:.1f}s",
            f"{meta['bytes'] / 2**30:.2f} GiB")
        return dest

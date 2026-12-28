"""N4. Cross-fit directional matching errors on the other three quadrants of one image."""
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

from .routes_geometry import _input
from .routes_geometry_residual import innovation_evidence

PLAN = "b48277f477658fc74281746d7917784160321ffb526919b9eb68233e5db5132b"
ARMS = ("wide", "innovation", "held", "channel", "single", "reference", "untrim", "own")


def quadrants(device):
    i = torch.arange(256, device=device)
    return (i // 16 >= 8).long() * 2 + (i % 16 >= 8).long()


def basis(centers, risk, target, ref):
    """Use only other quadrants, including in the ranking and reference centering."""
    idx = torch.where(~target)[0]
    picked = idx[risk[idx].argsort(stable=True)[:144]]
    b = centers[picked]
    ref_other = ref[idx]
    ref_centered = ref_other - ref_other.mean(dim=0)
    take = torch.arange(len(idx), device=idx.device) % 4 < 3
    return {"held": b, "channel": b.roll(b.shape[-1] // 2, -1),
            "single": F.normalize(b.mean(dim=0, keepdim=True), dim=-1),
            "reference": ref_centered[take], "untrim": centers[idx]}


def ridge(b):
    return b.square().sum(1).mean().clamp_min(1e-8)


def discount(x, b, lam):
    """Half the reduction in penalized squared error, in cosine distance units."""
    g = b @ b.T
    g.diagonal().add_(lam)
    chol = torch.linalg.cholesky(g)
    y = torch.linalg.solve_triangular(chol, b @ x.T, upper=False)
    return y.square().sum(0) * .5


def estimate(pair):
    q, r = _input(pair)
    value, j = (q @ r.T).max(1)
    diff = q - r[j]
    gap = (1 - value).reshape(256, 4)
    risk = gap.amax(1)
    u = diff.reshape(256, 4, -1)
    centers = u.mean(1)
    ref = r.reshape(256, 4, -1).mean(1)
    maps = {"wide": risk, "innovation": innovation_evidence(pair)[1]}
    maps.update({k: torch.zeros_like(risk) for k in ARMS[2:]})
    quad = quadrants(q.device)
    own = centers[risk.argsort(stable=True)[:144]]
    maps["own"] = (gap - discount(diff, own, ridge(own)).view(256, 4)).clamp_min(0).amax(1)
    diag = []
    for z in range(4):
        test = quad == z
        b = basis(centers, risk, test, ref)
        x = u[test].flatten(0, 1)
        reg = ridge(b["held"])
        for key, mat in b.items():
            lam = reg if key in ("held", "channel", "single") else ridge(mat)
            delta = discount(x, mat, lam).reshape(-1, 4)
            maps[key][test] = (gap[test] - delta).clamp_min(0).amax(1)
        diag.append(float(reg))
    assert all(torch.isfinite(t).all() and t.shape == (256,) for t in maps.values())
    assert all(torch.all((0 <= maps[k]) & (maps[k] <= risk.clamp_min(0))) for k in ARMS[2:])
    return maps, diag


def cpu():
    if not (__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
            set(os.sched_getaffinity(0)) <= set(range(8, 12))):
        raise RuntimeError("N4 extraction and scoring use CPUs 8-11 only")


@torch.no_grad()
def collect(out):
    from .locks import digest
    from .routes import Routes
    from .routes_map import spatial_evidence
    from .routes_map_extract import load, panel, SHA
    cpu()
    assert digest(out / "plan.md") == PLAN
    rows = panel()
    refs = lru_cache(maxsize=120)(load)
    start = time.monotonic()
    with (out / "maps.jsonl").open("x") as f:
        for i, row in enumerate(rows):
            q, qkey, qsha = load(row["view_id"], row["image_sha256"])
            r, rkey, rsha = refs(row["support_view_ids"][0], row["support_sha256s"][0])
            pair = Routes(q, [r])
            maps, lam = estimate(pair)
            assert tuple(maps) == ARMS and torch.equal(maps["wide"], spatial_evidence(pair, "wide")[1])
            if i % 64 == 0:
                print(i, round(time.monotonic() - start, 2), flush=True)
            item = dict(view=row["view_id"], group=row["group_id"], query=qkey, qsha=qsha,
                        ref=rkey, rsha=rsha, ridge=lam, maps={k: t.tolist() for k, t in maps.items()})
            print(json.dumps(item, allow_nan=False, separators=(",", ":")), file=f)
    assert refs.cache_info().currsize == 120
    spec = dict(maps=digest(out / "maps.jsonl"), manifest=SHA, count=len(rows), plan=PLAN,
                refs=refs.cache_info().currsize, seconds=time.monotonic()-start, torch=torch.__version__,
                source={k:digest(Path(__file__).with_name(k+".py")) for k in
                        ("matched_drift", "routes_geometry", "routes_geometry_residual",
                         "routes_map", "routes_map_extract", "routes")})
    with (out / "lock.json").open("x") as f:
        print(json.dumps(spec), file=f)
    print("locked", digest(out / "lock.json"), round(spec["seconds"], 2), flush=True)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))

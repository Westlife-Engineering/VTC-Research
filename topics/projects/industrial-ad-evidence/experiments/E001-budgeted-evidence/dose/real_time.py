"""DOSE5t. Real matched elapsed time and equality test, candidate and fixed alternatives."""

import sys, time, json
from dose.real_effect import READS, k_for
import numpy as np
import torch
from common import OUT, expired, save, sha, parent_file
from dose.real import observe as encode, SIDES, qwen, Radii, VisualOnly
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import read, parents
from timing import observe, stat
from contrast.score import P

ARMS = ("natural", "avgrepeat", "avgP", "large", "larger")
VIEW = dict(
    natural=("repeat",),
    avgrepeat=("repeat", "repeat"),
    avgP=("repeat", "bothP"),
    large=("large",),
    larger=("larger",),
)


def request(e, rgb, banks, name):
    maps = [qwen(banks[k], encode(e, rgb, k)).amax(-1) for k in VIEW[name]]
    x = maps[0] if len(maps) == 1 else (maps[0] + maps[1]) * 0.5
    ks = [k_for(SIDES[VIEW[name][0]], mode) for mode in READS]
    best = x.topk(max(ks)).values.cpu().numpy().astype(float)
    return [float(best[:k].mean()) for k in ks]


@torch.inference_mode()
def main():
    score, asset = parents()[:2]
    e = VisualOnly(asset, "3B")
    products = [P[int(i)] for i in sys.argv[1:]]
    meta = {}
    with np.load(parent_file(score, "scores.npz")) as truth, observe(), (OUT / "latency.jsonl").open(
        "x"
    ) as log:
        for p in products:
            rows, h, g, refs = groups(p)
            selected = sorted(
                range(16, len(rows)), key=lambda i: sha(("DOSE5/18/" + rows[i]["id"]).encode())
            )[:10]
            images = [load_rgb(rows[i]) for i in selected]
            ids = [rows[i]["id"] for i in selected]
            bank = {}
            builds = {}
            for k in ("repeat", "bothP", "large", "larger"):
                expired()
                torch.cuda.synchronize()
                t = time.perf_counter()
                bank[k] = Radii(torch.stack([encode(e, load_rgb(r), k) for r in refs]), SIDES[k])
                torch.cuda.synchronize()
                builds[k] = (time.perf_counter() - t) * 1000.0
            values = {key: np.stack([truth[f"{p}.{mode}.{key}"] for mode in READS], axis=-1) for key in ARMS}
            cuts = {k: z[:16].max(0).tolist() for k, z in values.items()}
            results = {k: [] for k in ARMS}
            offset = P.index(p) % len(ARMS)
            order = ARMS[offset:] + ARMS[:offset]
            for phase in ("warm", "forward", "reverse"):
                seq = list(range(10 if phase == "warm" else 8))
                if phase == "reverse":
                    order = order[::-1]
                    seq.reverse()
                for key in order:
                    for j in seq:
                        expired()
                        torch.cuda.synchronize()
                        t0 = time.perf_counter_ns()
                        score_now = request(e, images[j], bank, key)
                        alert = [x > t for x, t in zip(score_now, cuts[key])]
                        torch.cuda.synchronize()
                        elapsed = (time.perf_counter_ns() - t0) / 1e6
                        assert values[key][selected[j]].tolist() == score_now, (
                            key,
                            j,
                            values[key][selected[j]],
                            score_now,
                        )
                        print(
                            json.dumps(
                                dict(
                                    product=p,
                                    phase=phase,
                                    index=j,
                                    id=ids[j],
                                    arm=key,
                                    ms=elapsed,
                                    score=score_now,
                                    cut=cuts[key],
                                    alert=alert,
                                )
                            ),
                            file=log,
                        )
                        if phase != "warm":
                            results[key].append(elapsed)
                    log.flush()
                    print(p, phase, key, flush=True)
            meta[p] = dict(
                ids=ids,
                refs=[r["id"] for r in refs],
                build_ms=builds,
                stats={k: stat(v) for k, v in results.items()},
            )
            del bank
    save(
        "summary.json",
        dict(
            score=score,
            products=products,
            seed="DOSE5/18",
            measured=8,
            reads=READS,
            arms=ARMS,
            views=VIEW,
            warm=10,
            batch=1,
            metadata=meta,
        ),
    )


if __name__ == "__main__":
    main()

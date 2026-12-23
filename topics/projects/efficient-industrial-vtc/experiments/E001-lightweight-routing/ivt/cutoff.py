"""Replay the vision path on the public timing inputs. Never generate or time an answer here."""
from __future__ import annotations

import gzip
from pathlib import Path
import sys

import torch

from .model import Host, tensor_hash
from .route import Arm, Selector
from .spec import VERSIONS, digest, put, stable
from .timing import Watch, groups, pixels


@torch.inference_mode()
def trace(folder):
    rows, _ = groups("public")
    assert len(rows) == 152
    h = Host()
    router = Selector(list(VERSIONS), h.device)
    watch = Watch()
    refs, seen = {}, []
    with gzip.open(folder/"scores.jsonl.gz","xt") as out:
        for i, r in enumerate(rows):
            watch.read()
            im, ref = pixels([r])[r["id"]]
            q = r["questions"][0]
            p = h.prepare(im, q["prompt"], reference=ref, check=True)
            assert len(p.query) == p.ref_n == 576
            ref_idx = torch.nonzero(p.inputs[0] == h.vtoken).flatten()[:p.ref_n]
            ref_hash = tensor_hash(p.hidden[0,ref_idx])
            assert refs.setdefault(r["reference_sha256"], ref_hash) == ref_hash
            methods, scores = {}, {}
            for name, implementation in VERSIONS.items():
                x = router.head.scores(p.query, implementation=implementation)
                assert x.shape == (576,) and torch.isfinite(x).all()
                scores[name] = x.float().tolist()
                for d in (3,8):
                    arm = Arm(name,d)
                    idx, info = router.pick(arm, p, trace=True)
                    assert torch.equal(idx, torch.topk(x,arm.count(576)).indices.sort().values)
                    methods[arm.name] = dict(**info, selected_sha=tensor_hash(idx))
            assert scores["vs"] == scores["vs_fast"]
            item = dict(image=r["id"], qid=q["id"], input_hash=tensor_hash(p.inputs),
                        reference_sha256=r["reference_sha256"], reference_merger=ref_hash,
                        visual_hash=tensor_hash(p.query), scores=scores, methods=methods)
            out.write(stable(item)+"\n")
            seen.append(r["id"])
            im.close()
            ref.close()
            watch.read()
            if i in (0,1) or (i+1)%20 == 0:
                print("checked", i+1, flush=True)
    assert len(seen) == len(set(seen))
    put(folder/"summary.json", dict(images=len(seen), order=digest(seen), methods=len(methods),
                                  refs=len(refs), generated=0, peak=torch.cuda.max_memory_allocated(),
                                  reserved=torch.cuda.max_memory_reserved()))


if __name__ == "__main__":
    trace(Path(sys.argv[1]))

"""Development-only protocol tests on KSDD2, including two-image mock requests."""
import gzip
import sys
import time
from pathlib import Path

import torch

from .model import Host, tensor_hash
from .route import Arm, Selector
from .spec import FREE, PROMPT, RUNS, VERSIONS, put, read, stable, verified_image


@torch.inference_mode()
def main(folder):
    h = Host()
    cohort = read(RUNS / "provenance/historical.json")["smoke"]
    images = [verified_image(s["image_path"], s["sha256"]) for s in cohort]
    head = Selector([*FREE, *VERSIONS], h.device)
    arms = [Arm("full"), *(Arm(m, d) for m in (*FREE, "vs_fast", "vs_mean") for d in (3, 8))]
    summary = []
    with gzip.open(folder / "raw.jsonl.gz", "xt") as out:
        for edge, paired in ((672, False), (672, True), (1024, False)):
            for i, (s, im) in enumerate(zip(cohort, images, strict=True)):
                ref = images[i - 1] if paired else None
                text = "Question: Which image is last? \nA. Reference\nB. Query\n" if paired else PROMPT
                t0 = time.perf_counter()
                p = h.prepare(im, text, edge=edge, reference=ref, check=True)
                options = h.options(p, "AB" if paired else ["Yes", "No"])
                if paired:
                    independent = h.prepare(im, text, edge=edge, reference=images[i - 2], check=True)
                    assert torch.equal(independent.query, p.query), "reference changed query"
                    assert not torch.equal(p.hidden, independent.hidden)
                    assert p.ref_n == 576
                elif edge == 672:
                    old = h.q.prepare_input(h.model, h.processor, text, im, 576)
                    for x, y in ((p.query, old.visual_tokens), (p.inputs, old.input_ids),
                                 (p.hidden, old.input_embeds), (p.mask, old.attention_mask),
                                 (p.pos, old.position_ids)):
                        assert torch.equal(x, y), "E006 input mismatch"
                cached = {}
                for arm in arms:
                    idx, info = head.pick(arm, p, trace=True)
                    if arm.method == "vs_fast":
                        assert torch.equal(idx, cached[arm.divisor])
                    if arm.method == "vs":
                        cached[arm.divisor] = idx
                    row = dict(arm=arm.name, edge=edge, paired=paired, id=s["id"], action=info)
                    prev = None
                    for projection in ("last", "all"):
                        gen = h.answer(p, idx, projection, limit=8 if paired else 32, check=True)
                        result = h.result(p, idx, gen, options, detail=True)
                        assert result["k"] == arm.count(len(p.query))
                        row[projection] = result
                        if prev is not None:
                            delta = gen[1].float() - prev.float()
                            row.update(max_logit_diff=float(delta.abs().max()), changed_logits=int(delta.count_nonzero()))
                        prev = gen[1]
                    out.write(stable(row) + "\n")
                out.flush()
                stats = dict(edge=edge, paired=paired, id=s["id"], grid=p.grid, n=len(p.query),
                             reference=p.ref_n, visual=tensor_hash(p.query), wall=time.perf_counter()-t0,
                             peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
                summary.append(stats)
                print(stable(stats), flush=True)
    put(folder / "summary.json", summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

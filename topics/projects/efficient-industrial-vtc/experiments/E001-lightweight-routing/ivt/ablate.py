"""Additional controls isolated from the locked E001 primary inference and timing paths."""
from __future__ import annotations

import argparse
import gc
import gzip
import os
from pathlib import Path
import time

import torch

from .model import Host, Prompt, section
from .quality import COLUMNS
from .route import Arm, Selector, reshape
from .spec import RUNS, digest, put, read, sha, stable
from .timing import ALL, FREE_COMPARE, REJECT, THERMAL, Watch, groups, pairs, pixels, prompts, trial


class FixedSubset:
    """Materialize the ascending prefix before warm-up. No in-request scoring or sorting."""
    def __init__(self, arm, n, device):
        assert arm.method == "prefix"
        self.indices = torch.arange(arm.count(n), device=device, dtype=torch.long)
        self.arm, self.n = arm, n

    def pick(self, arm, p, product=None, meter=None):
        assert product is None and len(p.query) == self.n
        if arm.method == "full":
            return None, {}
        assert arm == self.arm
        return self.indices, {}


class CausalMask:
    """Instance-specific SDPA prefill dispatch. All other Qwen operations remain unchanged."""
    def __init__(self, q):
        self.base = q

    def __getattr__(self, item):
        return getattr(self.base, item)

    @staticmethod
    def _make_mask(lm, hidden, mask):
        assert not lm.config.use_sliding_window and lm.config._attn_implementation == "sdpa"
        assert mask.shape == (1, hidden.shape[1]) and hidden.shape[1] > 1
        # Only B1 unpadded prompts are admitted, double checked against HF in kernel.py.
        assert mask.bool().all()
        return {"full_attention": None, "sliding_attention": None}


class AspectHost(Host):
    """Two-image resize control. The reference input stays at 672² and is never pruned."""
    @torch.inference_mode()
    def prepare(self, query, prompt, arm=Arm("full"), *, reference=None, edge=672, meter=None, check=False):
        if arm.method != "resize" or reference is None:
            return super().prepare(query, prompt, arm, reference=reference, edge=edge, meter=meter, check=check)
        from mmad import build_messages
        assert edge == 672
        with section(meter, "preprocess"):
            im, ref = reshape(query, arm, edge), reshape(reference, Arm("full"), edge)
            text = self.processor.apply_chat_template(
                build_messages(ref, im, prompt), tokenize=False, add_generation_prompt=True, add_vision_id=True)
            b = self.processor(text=[text], images=[ref, im], return_tensors="pt")
            ids, mask, grid = (b[k].to(self.device) for k in ("input_ids", "attention_mask", "image_grid_thw"))
            px = b["pixel_values"].to(device=self.device, dtype=torch.bfloat16)
            grids = b["image_grid_thw"].tolist()
            h, w = im.height // 28, im.width // 28
            assert grids == [[1, 48, 48], [1, 2*h, 2*w]]
            pos = self.q._build_position_ids(self.model, b, ids, mask, grid)
        with section(meter, "vision"):
            visual = self.vi(px, grid).view(-1, 3584)
        with section(meter, "embed"):
            vpos = torch.nonzero(ids[0] == self.vtoken).flatten()
            assert len(visual) == len(vpos) == 576 + h*w
            hidden = self.model.get_input_embeddings()(ids)
            hidden[0, vpos] = visual
        if check:
            assert torch.equal(hidden[0, vpos], visual) and torch.isfinite(visual).all()
            assert vpos[576] > vpos[575] + 1 and mask.bool().all()
        return Prompt(ids, mask, pos, hidden, visual[576:], (h, w), vpos[576:],
                      576, {}, None, grids, text)


def data_name(dataset):
    return "cal" if dataset in ("cal-implicit", "cal-explicit") else dataset


def matrix():
    result = {name: {} for name in ("soft", "aspect", "parts", "preindex", "causal")}
    for col in COLUMNS:
        for div in (3, 8):
            for scale in ("legacy", "high"):
                for mode in ("wall", "segments"):
                    key = f"preindex.{scale}.{mode}.{col}.{div}"
                    result["preindex"][key] = ["ablate", scale, f"prefix-{div}", col, mode, "1", "8"]
            for path in ("implicit", "explicit"):
                key = f"causal.{path}.{col}.{div}"
                result["causal"][key] = ["ablate", "cal-" + path, f"uniform-{div}", col, "wall", "1", "8", "0"]
        for block in range(4):
            for name, arm in ALL.items():
                if arm.method in ("vs_fast", "vs_mean", "resize"):
                    kind = "aspect" if arm.method == "resize" else "soft"
                    key = f"{kind}.{col}.{name}.{block}"
                    result[kind][key] = ["ablate", f"public-{block}", name, col, "wall", "0"]
                elif arm not in FREE_COMPARE:
                    continue
                key = f"parts.{col}.{name}.{block}"
                result["parts"][key] = ["ablate", f"public-{block}", name, col, "segments", "0"]
    return result


def save():
    for name, runs in matrix().items():
        target = RUNS / "matrix" / (name + ".json")
        if not target.exists():
            put(target, runs)
        assert read(target) == runs
        print(name, len(runs), sha(target))


def measure(folder, dataset, candidate, projection, suite, lengths):
    assert not torch.autograd._profiler_enabled() and not torch.distributed.is_initialized()
    args = ["ablate", dataset, candidate, projection, suite]
    subset = [item for tasks in matrix().values() for item in tasks.values() if item[:5] == args]
    assert len(subset) == 1 and len(set(lengths)) == len(lengths) and set(map(str, lengths)) <= set(subset[0][5:])
    rows, warm = samples = groups(data_name(dataset))
    arm = ALL[candidate]
    edge = 1024 if dataset == "high" else 672
    contents = dict(dataset=dataset, candidate=candidate, projection=projection, lengths=lengths,
                    suite=suite, edge=edge, timed=[item[1] for item in prompts(rows, False)],
                    warm=[item[1] for item in prompts(warm, True)], groups_hash=digest(samples))
    assert len(contents["warm"]) == 10 and len(set(contents["timed"])) == len(contents["timed"])
    put(folder / "protocol.json", contents)
    gc.collect()
    h = AspectHost() if arm.method == "resize" else Host()
    if dataset == "cal-implicit":
        h.q = CausalMask(h.q)
    watch = Watch()
    start = time.monotonic()
    if arm.method == "prefix":
        router = FixedSubset(arm, 1369 if dataset == "high" else 576, h.device)
    else:
        router = Selector([arm.method], h.device)
    preload = time.monotonic() - start
    images = pixels(rows + warm)
    torch.cuda.empty_cache()
    gc.collect()
    gc.disable()
    t0 = time.time()
    status, count = {}, 0
    with gzip.open(folder / "timing.jsonl.gz", "xt", compresslevel=1) as log:
        for fixed in lengths:
            before = watch.counters()
            warnings = []
            start = time.time()
            for phase in range(1 if suite == "segments" else 2):
                for record, choice, item in pairs(arm, fixed, phase, samples):
                    im, ref = images[item[0]["id"]]
                    rec = trial(h, router, watch, im, ref, item, choice, projection, fixed,
                                edge, suite == "segments")
                    rec.update(record)
                    log.write(stable(rec) + "\n")
                    flags = (rec["before"]["reasons"] | rec["after"]["reasons"]) & REJECT
                    if flags:
                        warnings.append([count, flags])
                    count += 1
                    if count % 40 == 0 or count in (1, 20):
                        print("progress", fixed, phase, count, time.time()-t0, "s", flush=True)
                        log.flush()
            after = watch.counters()
            delta = {k: after[k] - before[k] for k in after}
            assert min(delta.values()) >= 0
            clean = not warnings and not any(delta[n] for n in THERMAL)
            status[str(fixed)] = dict(begin=before, end=after, delta=delta, warnings=warnings,
                                      clean=clean, wall=time.time()-start)
            put(folder / f"health-{fixed}.json", status[str(fixed)])
    put(folder / "summary.json", dict(rows=count, pid=os.getpid(), gpu=watch.uid,
                                      duration=time.time()-t0, status=status, router_load=preload))
    print("complete", count, "clean", [k for k, v in status.items() if v["clean"]], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("dataset")
    p.add_argument("arm")
    p.add_argument("column", choices=COLUMNS)
    p.add_argument("suite", choices=("wall", "segments"))
    p.add_argument("lengths", nargs="+", type=int)
    a = p.parse_args()
    measure(a.folder, a.dataset, a.arm, a.column, a.suite, a.lengths)

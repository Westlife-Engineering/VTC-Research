"""R1. Use the pinned author functions directly. One isolated model per process."""

import os, sys, time, hashlib, random, json, gzip, fcntl, csv, traceback
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from s2prune import qwen as q, data, metrics
from s2prune.allocation import default_grid_size


def sha(x):
    return hashlib.sha256(x).hexdigest()


def sig(t):
    return sha(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())


def save(f, d):
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, sort_keys=True))
    tmp.replace(f)


def load(f):
    return json.loads(f.read_bytes())


def kv(c):
    return list(zip(c.key_cache, c.value_cache, strict=True))


def step(model, p, token, j):
    n = p.pruned_sequence_length + j
    v = model.get_input_embeddings()(torch.tensor([[token]], device="cuda"))
    m = torch.ones((1, n + 1), dtype=torch.long, device="cuda")
    return model(
        inputs_embeds=v,
        attention_mask=m,
        cache_position=torch.tensor([n], device="cuda"),
        position_ids=q._decode_step_position_ids(int(p.position_ids[0, 0, -1]), j, v.device),
        past_key_values=p.cache,
        use_cache=True,
    ).logits[0, -1]


@torch.inference_mode()
def single(s, b, check=False):
    name = s["source"]
    file = Path(s["image_path"])
    assert sha(file.read_bytes()) == s["sha256"]
    image = Image.open(file).convert("RGB")
    prompt = data.format_prompt(s, name, data.default_instruction(name))
    assert prompt == s["prompt"]
    vision = []
    h = model.visual.register_forward_pre_hook(lambda m, a: vision.append(a[0]))
    p = q.prepare_input(model, proc, prompt, image, target_visual_tokens=576)
    h.remove()
    measured = []

    def trace(m, a):
        measured.append(a[0].shape[1])

    hooks = [l.register_forward_pre_hook(trace) for l in model.model.layers]
    f = q.s2prune_prefill(model, p, b, default_grid_size(b) if b != 576 else None)
    for h in hooks:
        h.remove()
    n, m = f.full_sequence_length, f.pruned_sequence_length
    assert measured == [n] + [m] * 27 and n - m == 576 - b
    assert len(kv(f.cache)) == 28 and all(k.size(2) == v.size(2) == m for k, v in kv(f.cache))
    sel = f.selection
    idx = sel.selected_indices.tolist() if sel else list(range(576))
    assert len(idx) == b and sorted(set(idx)) == idx and 0 <= idx[0] <= idx[-1] < 576
    keep = p.input_ids[0] != model.config.image_token_id
    keep[(~keep).nonzero().flatten()[idx]] = True
    assert torch.equal(p.position_ids[:, :, keep], f.position_ids)
    info = {}
    if check:
        first = model.lm_head(model.model.norm(f.hidden_states))[:, -1]
        assert torch.isfinite(first).all()
        info["first_hash"] = sig(first)
        info["kv"] = [list(k.size()) for k, v in kv(f.cache)]
        if b == 576:
            stock = model(
                input_ids=p.input_ids,
                attention_mask=p.attention_mask,
                pixel_values=vision[0],
                image_grid_thw=p.image_grid_thw,
                use_cache=True,
                return_dict=True,
            )
            info["max_diff"] = float((stock.logits[:, -1].float() - first.float()).abs().max())
            info["equal_layers"] = sum(
                torch.equal(k, x) and torch.equal(v, y)
                for (k, v), (x, y) in zip(kv(f.cache), kv(stock.past_key_values), strict=True)
            )
            assert info["equal_layers"] == 28 and info["max_diff"] == 0, info
            del stock
    ids = []

    def cap(module, args, out):
        ids.append(int(out[0, -1].argmax()))

    h = model.lm_head.register_forward_hook(cap)
    ans, nt = q.greedy_decode(model, tok, f, p.eos_token_id, 1024, name)
    h.remove()
    final, score = metrics.score_sample(ans, s, name)
    assert nt <= len(ids) and tok.decode(ids[:nt], skip_special_tokens=True).strip() == ans
    return dict(
        id=s["id"],
        source=name,
        group_id=s["group_id"],
        split=s["split"],
        image=s["sha256"],
        input_hash=sig(vision[0]),
        grid=p.image_grid_thw.tolist(),
        input_ids=p.input_ids[0].tolist(),
        position_hash=sig(f.position_ids),
        budget=b,
        layer_lengths=measured,
        kv_rows=m,
        selected=idx,
        region_budgets=sel.region_budgets if sel else [],
        raw_complexity=sel.raw_complexity.tolist() if sel else [],
        gold=s.get("answer", s.get("answers")),
        raw=ans,
        generated_ids=ids[:1024],
        projections=len(ids),
        nt=nt,
        final=final,
        score=score,
        check=info,
    )


def runone(task, stage, subset):
    name, b, sh = task
    key = f"{stage}-{name}-{b}-{sh:02}"
    samples = [s for s in inputs[name] if subset(s)]
    if stage == "pilot" and name == "MMBench":
        samples = samples[:8]
    assert samples
    lock = (dest / f"{key}.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    done = dest / f"{key}.done"
    target = dest / f"{key}.jsonl.gz"
    if done.exists():
        assert load(done)["config"] == cfg_hash and sha(target.read_bytes()) == load(done)["sha"]
        return
    print("start", time.time(), key, len(samples), flush=True)
    t = time.time()
    torch.cuda.reset_peak_memory_stats()
    partial = dest / f"{key}.{os.getpid()}.part"
    with gzip.open(partial, "wt", compresslevel=1) as w:
        for i, s in enumerate(samples):
            row = single(s, b, stage == "pilot" and i < 8)
            w.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            if not i or (i + 1) % 50 == 0:
                w.flush()
                print(time.time(), key, i + 1, s["id"], torch.cuda.max_memory_allocated(), flush=True)
    with gzip.open(partial, "rt") as w:
        ids = [json.loads(line)["id"] for line in w]
    assert ids == [s["id"] for s in samples] and len(set(ids)) == len(ids)
    partial.replace(target)
    save(
        done,
        dict(
            config=cfg_hash,
            sha=sha(target.read_bytes()),
            count=len(ids),
            seconds=time.time() - t,
            started=t,
            pid=os.getpid(),
            uuid=os.environ["CUDA_VISIBLE_DEVICES"],
            peak=torch.cuda.max_memory_allocated(),
        ),
    )
    print("end", key, time.time(), flush=True)


if __name__ == "__main__":
    root = Path(os.environ["R"])
    run = Path(sys.argv[1])
    rank = int(sys.argv[2])
    dest = run / "attempt-01"
    cfg_hash = sha((run / "config.json").read_bytes())
    cfg = load(run / "config.json")
    assert sha(Path(__file__).read_bytes()) == cfg["code"]
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    assert Path(q.__file__).resolve().parent == (Path(os.environ["SRC"]) / "s2prune").resolve()
    for row in (root / "public/model.log").read_text().splitlines():
        h, loc = row.split(maxsplit=1)
        if loc.endswith(".py"):
            assert sha(Path(loc).read_bytes()) == h
    inputs = {}
    for name, h in cfg["inputs"].items():
        f = root / "public" / f"{name}.json"
        assert sha(f.read_bytes()) == h
        inputs[name] = load(f)
    print("load", os.getpid(), time.time(), sys.argv, os.environ["CUDA_VISIBLE_DEVICES"], flush=True)
    model, proc, tok = q.load_model(str(Path(os.environ["DATA"]) / "Qwen2.5-VL-7B-Instruct"))
    assert model.config._attn_implementation == "eager" and model.dtype == torch.bfloat16
    jobs = cfg["arms"]
    for name, b in jobs[rank:] + jobs[:rank]:
        runone((name, b, 0), "pilot", lambda s: s["dev"] or name == "MMBench")
    while len(list(dest.glob("pilot-*.done"))) < len(jobs):
        if list(dest.glob("*.failed")):
            raise RuntimeError("pilot failed")
        time.sleep(1)
    for sh in range(cfg["shards"]):
        for name, b in jobs[rank:] + jobs[:rank]:
            runone(
                (name, b, sh), "official", lambda s: int(s["group_id"][:12], 16) % cfg["shards"] == sh
            )

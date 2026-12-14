"""Read-only check against historical Qwen outputs. Do not store predictions."""

import os, csv, sys, time, random, json, hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from s2prune.qwen import load_model, prepare_input, s2prune_prefill, greedy_decode
from s2prune.data import default_instruction, format_prompt
from s2prune.metrics import score_sample

rank = int(sys.argv[1])
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
data, hist = [Path(os.environ[x]) for x in ("DATA", "HIST")]
records = {}
for k in (64, 576):
    out = next((hist / f"s-{k}").glob("attempt-*/output"))
    records[k] = list(csv.DictReader((out / "per_sample.csv").open()))
    assert len(records[k]) == 4329
samples = json.loads((Path(os.environ["R"]) / "public/MMBench.json").read_bytes())
assert len(samples) == 4329 and all(Path(s["image_path"]).exists() for s in samples)
model, processor, tok = load_model(str(data / "Qwen2.5-VL-7B-Instruct"), device="cuda:0", two_gpu=False)
dig = hashlib.sha256()
n = bad = 0
for i in [*range(8), *range(8 + rank, len(samples), 8)]:
    s = samples[i]
    im = Image.open(s["image_path"]).convert("RGB")
    prompt = format_prompt(s, "MMBench", default_instruction("MMBench"))
    p = prepare_input(model, processor, prompt, im, target_visual_tokens=576)
    for k in (576, 64):
        ref = records[k][i]
        assert (
            s["id"] == ref["sample_id"]
            and s["answer"] == ref["gold"]
            and s["question"] == ref["question"]
        )
        f = s2prune_prefill(model, p, budget=k, grid_size=5 if k == 64 else None)
        idx = f.selection.selected_indices.tolist() if k == 64 else list(range(576))
        assert len(set(idx)) == k and f.full_sequence_length - f.pruned_sequence_length == 576 - k
        answer, length = greedy_decode(model, tok, f, p.eos_token_id, 1024, "MMBench")
        final, score = score_sample(answer, s, "MMBench")
        ok = (
            idx == json.loads(ref["selected_indices"])
            and answer == ref["raw_answer"]
            and float(score) == float(ref["score"])
        )
        n += 1
        bad += int(not ok)
        if not ok:
            print("difference", i, k, s["id"], idx == json.loads(ref["selected_indices"]), flush=True)
        dig.update(str((i, k, answer, length, idx)).encode())
        del f
    if n % 100 == 0 or n in (2, 16):
        print(
            time.time(), n, bad, s["id"], dig.hexdigest(), torch.cuda.max_memory_allocated(), flush=True
        )
print("end", time.time(), n, bad, dig.hexdigest(), torch.cuda.max_memory_allocated(), flush=True)

"""Qwen2.5-VL-3B B1, original dense 2-D coordinates with independent row contents.

The E009 single-image path is restated for fp16, variable square grids and arbitrary
visual rows. Text never changes its dense positions in the deletion experiment.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import torch
from PIL import Image
import transformers
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

PROMPT = "Does this image show a defective product or surface? Answer yes or no only."
TOKENS = (9454, 2753)
IMAGE_TOKEN = 151655
WEIGHTS = Path.home() / "vtc-assets/models-by-rev/Qwen/Qwen2.5-VL-3B-Instruct@66285546d2b8"
REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"


def tensor_hash(tensor):
    return sha256(tensor.contiguous().detach().cpu().numpy().tobytes()).hexdigest()


def answer(logits):
    fp = logits.float()
    lp = fp.log_softmax(-1)
    yes, no, ok = torch.stack([lp[TOKENS[0]], lp[TOKENS[1]], torch.isfinite(lp).all()]).tolist()
    if not ok:
        raise ValueError("Nonfinite first-answer log probabilities")
    return dict(yes=yes, no=no, score=yes - no)


def verify_assets():
    exp = Path(os.environ["IED_EXP"])
    lock = exp.parents[2] / "fourier-backbone-landscape/experiments/E008-qwen25vl-3b-fourier-finetune/models.lock.json"
    model = json.loads(lock.read_text())["models"]["training_base"]
    assert model["revision"] == REVISION
    receipt = Path(os.environ["IED_ROOT"]) / "setup/weights.sha256"
    control = {name: h for h, name in (s.split(maxsplit=1) for s in receipt.read_text().splitlines())}
    for name, size in model["file_sizes_bytes"].items():
        path = WEIGHTS / name
        assert path.stat().st_size == size
        if name in model["lfs_sha256"]:
            assert control[name] == model["lfs_sha256"][name]
            assert path.stat().st_mtime_ns <= receipt.stat().st_mtime_ns
        else:
            import hashlib
            blob = b"blob %d\0" % size + path.read_bytes()
            assert hashlib.sha1(blob).hexdigest() == model["git_blob_sha1"][name]
    return sha256(lock.read_bytes()).hexdigest()


class Engine:
    width = 2048

    def __init__(self):
        self.lock = verify_assets()
        assert __debug__ and torch.cuda.device_count() == 1
        assert torch.__version__ == "2.5.1+cu118" and transformers.__version__ == "4.51.3"
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        self.device = torch.device("cuda:0")
        self.processor = AutoProcessor.from_pretrained(WEIGHTS, local_files_only=True, use_fast=False)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            WEIGHTS, local_files_only=True, torch_dtype=torch.float16, attn_implementation="sdpa",
            device_map={"": self.device}).eval()
        self.vi, self.lm = self.model.visual, self.model.model
        assert all(t.dtype == torch.float16 and t.device == self.device for t in self.model.parameters())
        assert len(self.vi.blocks) == 32 and len(self.lm.layers) == 36
        assert all(type(b.attn).__name__ == "Qwen2_5_VLVisionSdpaAttention" for b in self.vi.blocks)
        assert all(type(b.self_attn).__name__ == "Qwen2_5_VLSdpaAttention" for b in self.lm.layers)
        assert self.model.config.image_token_id == IMAGE_TOKEN
        assert not getattr(type(self.processor), "_fourier_compressor_patched", False)
        assert not getattr(self.vi, "_fourier_compressor_patched", False)
        self.tokenizer = self.processor.tokenizer
        assert tuple(self.tokenizer.encode(t, add_special_tokens=False) for t in ("Yes", "No")) == ([9454], [2753])
        self._inv = {}
        self._last_first = None

    def inputs(self, image, side, prompt=PROMPT):
        assert side % 28 == 0 and side >= 56
        im = image.convert("RGB").resize((side, side), Image.Resampling.BICUBIC)
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}],
            tokenize=False, add_generation_prompt=True)
        data = self.processor(text=[text], images=[im], return_tensors="pt")
        n = (side // 28) ** 2
        assert data["image_grid_thw"].tolist() == [[1, side // 14, side // 14]]
        assert data["pixel_values"].shape == (n * 4, 1176)
        ids = data["input_ids"]
        vs = torch.where(ids[0] == IMAGE_TOKEN)[0]
        pre = int(vs[0])
        assert torch.equal(vs, torch.arange(pre, pre + n)) and data["attention_mask"].all()
        assert ids[0, pre - 1] == 151652 and ids[0, pre + n] == 151653
        return dict(ids=ids.to(self.device), mask=data["attention_mask"].to(self.device),
                    grid=data["image_grid_thw"].to(self.device), pixels=data["pixel_values"].to(self.device, torch.half),
                    n=n, side=side, prefix=pre, text=ids.shape[1] - n, prompt_text=text)

    def inverse(self, side):
        if side not in self._inv:
            index, _ = self.vi.get_window_index(torch.tensor([[1, side // 14, side // 14]]))
            self._inv[side] = index.argsort().to(self.device)
        return self._inv[side]

    @torch.inference_mode()
    def prepare(self, image, side=672, taps=(), prompt=PROMPT):
        p = self.inputs(image, side, prompt)
        pos, _ = self.model.get_rope_index(p["ids"], p["grid"], attention_mask=p["mask"])
        blocks = {}

        def tap(i):
            def capture(module, args, output):
                blocks[i] = output
            return capture
        assert all(1 <= i <= 32 for i in taps) and len(set(taps)) == len(taps)
        handles = [self.vi.blocks[i - 1].register_forward_hook(tap(i)) for i in taps]
        try:
            visual = self.vi(p["pixels"], grid_thw=p["grid"])
        finally:
            for h in handles:
                h.remove()
        n, pre = p["n"], p["prefix"]
        assert visual.shape == (n, self.width) and visual.dtype == torch.float16
        assert set(blocks) == set(taps)
        for key, value in blocks.items():
            blocks[key] = value.reshape(n, 4, 1280).index_select(0, self.inverse(side))
        embeds = self.model.get_input_embeddings()(p["ids"])
        p.update(visual=visual, blocks=blocks, pos=pos,
                 before=embeds[:, :pre].clone(), after=embeds[:, pre + n:].clone())
        return p

    def assemble(self, p, rows, coords):
        k = len(rows)
        pre, n = p["prefix"], p["n"]
        assert 0 < k and rows.shape == (k, self.width) and rows.device == self.device and rows.dtype == torch.float16
        ix = torch.as_tensor(coords, device=self.device)
        assert ix.shape == (k,) and ix.dtype in (torch.int64, torch.int32, torch.int16)
        ix = ix.long()
        if not ((ix >= 0) & (ix < n)).all():
            raise ValueError("Visual coordinate outside original grid")
        embeds = torch.cat([p["before"], rows.unsqueeze(0), p["after"]], 1)
        pos = p["pos"]
        pos = torch.cat([pos[:, :, :pre], pos[:, :, pre:pre+n].index_select(2, ix), pos[:, :, pre+n:]], 2)
        mask = p["mask"].new_ones((1, p["text"] + k))
        return dict(inputs_embeds=embeds, position_ids=pos, attention_mask=mask, use_cache=False)

    @torch.inference_mode()
    def read(self, p, rows=None, coords=None, *, trace=False):
        if rows is None:
            rows = p["visual"]
        if coords is None:
            assert len(rows) == p["n"]
            coords = torch.arange(p["n"], device=self.device)
        data = self.assemble(p, rows, coords)
        first = []

        def record(mod, args):
            first.append(args[0].shape[1])
        hook = self.lm.layers[0].register_forward_pre_hook(record)
        try:
            logits = self.model(**data).logits[0, -1]
        finally:
            hook.remove()
        assert first == [p["text"] + len(rows)]
        result = dict(**answer(logits), k=len(rows), text=p["text"], first_length=first[0])
        if trace:
            result.update(logits_sha256=tensor_hash(logits), pos_sha256=tensor_hash(data["position_ids"]),
                          embeds_sha256=tensor_hash(data["inputs_embeds"]), mask_sha256=tensor_hash(data["attention_mask"]))
        return result

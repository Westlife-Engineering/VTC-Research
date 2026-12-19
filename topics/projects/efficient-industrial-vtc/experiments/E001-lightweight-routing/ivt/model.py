"""Qwen2.5-VL B1 SDPA. Projection is the only difference between 'last' and 'all'."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import random
import time

import numpy as np
import torch
import transformers

from .route import Arm, reshape
from .spec import BANKS, BASELINE, MODEL, SEED, fast_check, read
from e007.features import tensor_hash, window_cells
from e007.vision import import_qwen, masked_forward


def section(meter, label):
    return meter.segment(label) if meter else nullcontext()


@dataclass
class Prompt:
    inputs: torch.Tensor
    mask: torch.Tensor
    pos: torch.Tensor
    hidden: torch.Tensor
    query: torch.Tensor
    shape: tuple
    qpos: torch.Tensor
    ref_n: int
    blocks: dict
    inverse: torch.Tensor | None
    grid: list
    template: str


class Host:
    def __init__(self):
        fast_check()
        assert __debug__ and torch.cuda.device_count() == 1
        assert torch.__version__ == "2.4.1+cu121" and transformers.__version__ == "4.49.0"
        q = self.q = import_qwen()
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.model, self.processor, self.tok = q.load_model(str(MODEL), attention_implementation="sdpa")
        self.lm = self.model.model
        self.vi = self.model.visual
        self.device = self.model.device
        self.vtoken = self.model.config.image_token_id
        self.eos = set(self.model.generation_config.eos_token_id)
        assert self.eos == {151643, 151645} and self.vtoken == 151655
        expected = read(MODEL / "model.safetensors.index.json")["weight_map"]
        assert set(self.model.state_dict()) == set(expected) and len(expected) == 729
        assert all(v.device == self.device and v.dtype == torch.bfloat16 for v in self.model.parameters())
        assert not self.model.training and self.model.config._attn_implementation == "sdpa"
        assert len(self.lm.layers) == 28 and len(self.vi.blocks) == 32
        assert all(type(b.attn).__name__ == "Qwen2_5_VLVisionSdpaAttention" for b in self.vi.blocks)
        assert all(type(b.self_attn).__name__ == "Qwen2_5_VLSdpaAttention" for b in self.lm.layers)
        assert [self.tok.encode(a, add_special_tokens=False) for a in ("Yes", "No")] == [[9454], [2753]]
        self.orders = {}
        print("Loaded", BASELINE, self.device, "BF16 SDPA", len(expected), "tensors", flush=True)

    def inverse(self, shape):
        if shape not in self.orders:
            h, w = shape
            order = self.vi.get_window_index(torch.tensor([[1, 2 * h, 2 * w]]))[0]
            assert order.tolist() == window_cells(h, w, 4)
            self.orders[shape] = order.argsort().to(self.device)
        return self.orders[shape]

    @torch.inference_mode()
    def prepare(self, query, prompt, arm=Arm("full"), *, reference=None, edge=672, meter=None, check=False):
        """Run one utterance. Reusing this immutable result is permitted only across quality arms."""
        bank = arm.method in BANKS
        with section(meter, "preprocess"):
            im = reshape(query, arm, edge)
            if reference is None:
                images = [im]
                turns = [dict(role="user", content=[dict(type="image", image=im),
                                                    dict(type="text", text=prompt)])]
            else:
                from mmad import build_messages

                assert not bank and arm.method != "resize"
                ref = reshape(reference, Arm("full"), edge)
                images = [ref, im]
                turns = build_messages(ref, im, prompt)
            text = self.processor.apply_chat_template(
                turns, tokenize=False, add_generation_prompt=True, add_vision_id=reference is not None)
            b = self.processor(text=[text], images=images, return_tensors="pt")
            ids, mask, grid = (b[k].to(self.device) for k in ("input_ids", "attention_mask", "image_grid_thw"))
            px = b["pixel_values"].to(device=self.device, dtype=torch.bfloat16)
            grids = b["image_grid_thw"].tolist()
            assert len(grids) == len(images) and all(t == 1 and not h % 2 and not w % 2 for t, h, w in grids)
            h, w = (v // 2 for v in grids[-1][1:])
            n = h * w
            ref_n = sum(y * x // 4 for _, y, x in grids[:-1])
            pos = self.q._build_position_ids(self.model, b, ids, mask, grid)
        with section(meter, "vision"):
            if bank:
                from bank import capture_blocks
                scope = capture_blocks(self.vi, arm.method)
            else:
                scope = nullcontext({})
            with scope as taps:
                visual = self.vi(px, grid).view(-1, 3584)
        with section(meter, "embed"):
            assert len(visual) == n + ref_n
            vpos = torch.nonzero(ids[0] == self.vtoken).flatten()
            assert len(vpos) == len(visual)
            qpos = vpos[ref_n:]
            hidden = self.model.get_input_embeddings()(ids)
            hidden[0, vpos] = visual
            inverse = self.inverse((h, w)) if bank and taps else None
        if check:
            assert torch.all(mask == 1) and (qpos.diff() == 1).all()
            assert torch.isfinite(visual).all() and visual.dtype == torch.bfloat16
            assert torch.equal(hidden[0, qpos], visual[ref_n:])
            assert torch.equal(hidden[0, vpos[:ref_n]], visual[:ref_n])
            if ref_n:
                assert (vpos[:ref_n].diff() == 1).all() and qpos[0] > vpos[ref_n - 1] + 1
                # 4.49.0 ProcessorMixin does not forward the requested add_vision_id
                # flag to the tokenizer. Preserve the official processor call verbatim.
                assert text.count("<|vision_start|><|image_pad|><|vision_end|>") == 2
                assert "Picture 1:" not in text and "Picture 2:" not in text
                from importlib import import_module
                wrapper = import_module("mmad")
                parts = text.split("<|vision_start|><|image_pad|><|vision_end|>")
                assert parts[0].endswith(wrapper.REFERENCE_INSTRUCTION)
                assert parts[1] == wrapper.QUERY_INSTRUCTION
                assert parts[2].startswith(wrapper.QUESTION_INSTRUCTION + prompt)
        return Prompt(ids, mask, pos, hidden, visual[ref_n:], (h, w), qpos,
                      ref_n, taps, inverse, grids, text)

    def compact(self, p, indices, check):
        if indices is None:
            return p.hidden, p.mask, p.pos
        assert indices.ndim == 1 and indices.dtype == torch.long and indices.device == self.device
        # Delete only the requested query placeholders. Text, punctuation, both vision
        # delimiters, reference and the original 3-axis positions remain at full resolution.
        live = torch.ones(p.mask.shape[-1], dtype=torch.bool, device=self.device)
        live[p.qpos] = False
        live[p.qpos.index_select(0, indices)] = True
        keep = torch.nonzero(live).flatten()
        x, mask, pos = (p.hidden.index_select(1, keep), p.mask.index_select(1, keep),
                        p.pos.index_select(2, keep))
        if check:
            assert len(keep) == p.hidden.size(1) - len(p.query) + len(indices)
            assert (indices.diff() > 0).all() and (mask == 1).all()
            visual = p.inputs[0] == self.vtoken
            old = torch.nonzero(visual).flatten()
            expected = torch.cat([old[:p.ref_n], p.qpos[indices]])
            assert torch.equal(keep[visual[keep]], expected)
            assert torch.equal(keep[~visual[keep]], torch.nonzero(~visual).flatten())
            assert torch.equal(pos[:, :, -1], p.pos[:, :, -1])
            assert torch.equal(x[0, visual[keep]][p.ref_n:], p.query.index_select(0, indices))
        return x, mask, pos

    def options(self, p, labels):
        # The unexpanded template is a complete assistant prefix. Check its final
        # tokens against the processor result, including any trailing newline.
        raw = self.tok.encode(p.template, add_special_tokens=False)
        assert p.inputs[0, -5:].tolist() == raw[-5:]
        options = []
        for s in labels:
            tokens = self.tok.encode(p.template + s, add_special_tokens=False)
            assert tokens[:-1] == raw, "non-single-ID option requires a separate likelihood readout"
            options.append(tokens[-1])
        assert len(set(options)) == len(options)
        return options

    @torch.inference_mode()
    def answer(self, p, keep, projection, *, limit=32, fixed=0, check=False, meter=None, stamp=None):
        """No scores, strings or hashes on the timed route. Clock stops on host-visible last ID."""
        assert projection in ("last", "all")
        with section(meter, "compact"):
            x, mask, pos = self.compact(p, keep, check)
        with section(meter, "prefill"):
            cache = self.q._new_dynamic_cache(self.lm.config)
            hidden = masked_forward(self.q, self.lm, x, pos, mask, cache, 0, 28)
        if check:
            assert len(cache.key_cache) == len(cache.value_cache) == 28
            assert all(a.shape == b.shape == (1, 4, x.size(1), 128)
                       for a, b in zip(cache.key_cache, cache.value_cache, strict=True))
        with section(meter, "projection"):
            # clone releases the historical sequence-wide temporary before decoding.
            states = hidden[:, -1:, :] if projection == "last" else hidden
            first = self.model.lm_head(self.lm.norm(states))[0, -1].clone()
            first_tok = first.argmax()
            ids = [int(first_tok)]
            first_at = time.perf_counter()
        with section(meter, "decode"):
            token = first_tok
            end = None
            while len(ids) < (fixed or limit) and (fixed or ids[-1] not in self.eos):
                if end is None:
                    end = int(pos[0, 0, -1])
                emb = self.model.get_input_embeddings()(token.view(1, 1))
                mask = torch.cat([mask, mask.new_ones((1, 1))], dim=1)
                dec_pos = self.q._decode_step_position_ids(end, len(ids) - 1, self.device)
                out = self.model(inputs_embeds=emb, attention_mask=mask, position_ids=dec_pos,
                                 past_key_values=cache, use_cache=True,
                                 cache_position=torch.tensor([mask.size(1) - 1], device=self.device))
                token = out.logits[0, -1].argmax()
                ids.append(int(token))
        if stamp is not None:
            torch.cuda.synchronize()
            stamp.update(end=time.perf_counter(), first=first_at)
        if check:
            assert all(z.shape[-2] == x.shape[1] + len(ids) - 1 for z in cache.key_cache)
            assert torch.isfinite(first).all()
        return ids, first, pos

    def result(self, p, keep, generated, opt_ids, *, fixed=0, detail=False):
        ids, first, pos = generated
        n = len(p.query)
        k = n if keep is None else len(keep)
        selected = keep.tolist() if keep is not None else None
        assert pos.shape[2] == p.mask.shape[1] - n + k
        raw = self.tok.decode(ids, skip_special_tokens=True)
        obj = dict(generated_ids=ids, raw_response=raw, first_id=ids[0], nt=len(ids),
                   stop="fixed" if fixed else "eos" if ids[-1] in self.eos else "limit",
                   n=n, k=k, reference_n=p.ref_n, text_n=p.mask.size(1) - n - p.ref_n,
                   length=pos.size(2), grid=p.grid, position_hash=tensor_hash(pos),
                   selected=selected, selected_sha=tensor_hash(keep) if keep is not None else None,
                   option_ids=opt_ids, option_logits=first[opt_ids].float().tolist())
        if detail:
            obj.update(visual_hash=tensor_hash(p.query), input_hash=tensor_hash(p.inputs),
                       first_hash=tensor_hash(first), pre_position_hash=tensor_hash(p.pos))
        if opt_ids == [9454, 2753]:
            yes, no = torch.log_softmax(first.float(), dim=-1)[opt_ids].tolist()
            obj.update(yes=yes, no=no, s=yes - no)
        return obj

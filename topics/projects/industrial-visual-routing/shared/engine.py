"""B1 BF16 eager Qwen2.5-VL. Only quality runs share a live RGB input across paired arms."""

from __future__ import annotations
import collections, hashlib, os, random, re, time, math
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from s2prune import qwen as q, metrics
from shared.specs import *
from shared import routing as rt


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def tensor_hash(t):
    return sha_bytes(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())


def cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [cpu(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def check_upstream():
    root = (Path(os.environ["SRC"]) / "s2prune").resolve()
    for f in (q, metrics, rt.alloc):
        assert Path(f.__file__).resolve().parent == root
    paths = []
    for line in (R / "public/model.log").read_text().splitlines():
        val, loc = line.split(maxsplit=1)
        if loc.endswith(".py"):
            assert digest(loc) == val
            paths.append(loc)
    assert len(paths) >= 5


def pixels(s):
    fname = Path(s["image_path"])
    assert digest(fname) == s["sha256"], fname
    with Image.open(fname) as opened:
        assert list(opened.size) == s["size"]
        im = opened.convert("RGB")
    return im


def gen_limit(s):
    return dict(MMBench=1024, POPE=1024, TextVQA=1024, OCRBench=128).get(s["source"], 32)


def segment(meter, label):
    return meter.segment(label) if meter else nullcontext()


def marker(meter, label):
    if meter:
        meter.mark(label)


def template(proc, text, image):
    prompt = text.replace("<image>", "").strip() or "Please describe this image."
    return proc.apply_chat_template(
        [dict(role="user", content=[dict(type="image", image=image), dict(type="text", text=prompt)])],
        tokenize=False,
        add_generation_prompt=True,
    )


def transform(im, s, geo, color):
    w, h = im.size
    box = [0, 0, w, h]
    offset = [0, 0]
    if geo == "pad":
        edge = max(w, h)
        offset = [(edge - w) // 2, (edge - h) // 2]
        tmp = Image.new("RGB", (edge, edge), color)
        tmp.paste(im, tuple(offset))
        im = tmp
    elif geo == "roi":
        assert s["split"] == "dev" and s.get("box")
        l, t, r, b = s["box"]
        # Ground-truth opportunity diagnostic only. 10% context on each side.
        dx, dy = (r - l) / 10, (b - t) / 10
        box = [
            max(0, math.floor(l - dx)),
            max(0, math.floor(t - dy)),
            min(w, math.ceil(r + dx)),
            min(h, math.ceil(b + dy)),
        ]
        im = im.crop(tuple(box))
    return im, dict(original=[w, h], crop=box, pad=offset, canvas=im.size)


def cache_evidence(cache, nlayers, expected):
    assert len(cache.key_cache) == len(cache.value_cache) == nlayers
    shapes = []
    total = 0
    for k, v in zip(cache.key_cache, cache.value_cache, strict=True):
        assert k.shape == v.shape and k.shape[2] == expected
        total += k.numel() * k.element_size() + v.numel() * v.element_size()
        shapes.append(list(k.shape))
    return shapes, total


def attention_ids(p, model):
    return torch.nonzero(p.input_ids[0] == model.config.image_token_id).flatten()


def keep_positions(p, model, idx, verify):
    full = p.input_ids[0]
    visual = full == model.config.image_token_id
    vpos = torch.nonzero(visual).flatten()
    surviving = vpos.index_select(0, idx)
    other = torch.nonzero(~visual).flatten()
    keep = torch.cat((other, surviving)).sort().values
    if verify:
        assert len(idx) == len(torch.unique(idx))
        assert torch.equal(keep[visual[keep]], surviving) and torch.equal(keep[~visual[keep]], other)
    return keep


def masked_forward(lm, h, pos, mask, cache, start, end, attention_at=-1):
    if start == end:
        return h, None
    rot = lm.rotary_emb(h, pos)
    masks = q._make_mask(lm, h, mask)
    physical = torch.arange(h.shape[1], device=h.device)
    att = None
    for i in range(start, end):
        want = i == attention_at
        outs = lm.layers[i](
            h,
            attention_mask=q._layer_attention_mask(lm, masks, i),
            position_embeddings=rot,
            position_ids=None,
            past_key_value=cache,
            use_cache=True,
            cache_position=physical,
            output_attentions=want,
        )
        h = outs[0]
        if want:
            att = outs[1][0, :, -1, :].mean(0)
    return h, att


def state(h, mask, pos, cache, original):
    return q.PrunedPrefill(h, mask, pos, cache, None, int(original), int(h.shape[1]))


def force_next(model, f, token, j, mask, end_pos):
    emb = model.get_input_embeddings()(token.reshape(1, 1))
    mask = torch.cat([mask, mask.new_ones((1, 1))], dim=1)
    pos = q._decode_step_position_ids(end_pos, j, emb.device)
    step = torch.tensor([mask.shape[1] - 1], device=emb.device)
    out = model(
        inputs_embeds=emb,
        attention_mask=mask,
        position_ids=pos,
        past_key_values=f.cache,
        use_cache=True,
        cache_position=step,
    )
    return out.logits[0, -1], mask


class Engine:
    def __init__(self, scale, seed=42):
        check_upstream()
        torch.backends.cuda.matmul.allow_tf32 = False
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.scale = scale
        self.model, self.processor, self.tok = q.load_model(str(MODELS[scale]))
        self.lm = self.model.model
        self.layers = len(self.lm.layers)
        self.device = self.model.device
        self.end = {int(self.model.config.eos_token_id)}
        eos = self.model.generation_config.eos_token_id
        if eos is not None:
            self.end.update(eos if isinstance(eos, list) else [eos])
        self.color = tuple(int(x * 255) for x in self.processor.image_processor.image_mean)
        self.answer = []
        for ans in ("Yes", "No"):
            tokens = self.tok.encode(ans, add_special_tokens=False)
            assert len(tokens) == 1
            self.answer.extend(tokens)
        assert self.answer == [9454, 2753]
        assert self.layers == {"7B": 28, "3B": 36}[scale]
        assert not self.model.training and self.model.dtype == torch.bfloat16
        assert self.model.config._attn_implementation == "eager"
        assert "Sdpa" not in type(self.model.visual.blocks[0].attn).__name__
        assert "Flash" not in type(self.model.visual.blocks[0].attn).__name__
        print(
            "model", self.scale, self.layers, self.device, self.answer, self.color, self.end, flush=True
        )

    @torch.inference_mode()
    def prepare(self, s, im, arm, trace=True, meter=None, store_pixels=False):
        x, mapping = transform(im, s, arm.geometry, self.color)
        buffers = []
        handles = []
        if trace or store_pixels:
            handles.append(
                self.model.visual.register_forward_pre_hook(lambda m, a: buffers.append(a[0]))
            )
        if meter and meter.segments:
            handles.append(
                self.model.visual.register_forward_pre_hook(lambda m, a: meter.begin("vision"))
            )
            handles.append(
                self.model.visual.register_forward_hook(lambda m, a, y: meter.finish("vision"))
            )
        try:
            p = q.prepare_input(self.model, self.processor, s["prompt"], x, arm.n)
        finally:
            for handle in handles:
                handle.remove()
        if trace:
            assert p.visual_tokens.size(0) == arm.n and p.visual_tokens.dtype == torch.bfloat16
            assert int((p.input_ids == self.model.config.image_token_id).sum()) == arm.n
            mapping.update(
                input_ids=p.input_ids[0].tolist(),
                input_hash=tensor_hash(buffers[0]),
                grid=p.image_grid_thw.tolist(),
                visual_hash=tensor_hash(p.visual_tokens),
                position_hash=tensor_hash(p.position_ids),
            )
            if s["source"] in DEF:
                prefix = template(self.processor, s["prompt"], x)
                raw = self.tok.encode(prefix, add_special_tokens=False)
                for tokid, answer in zip(self.answer, ("Yes", "No"), strict=True):
                    assert self.tok.encode(prefix + answer, add_special_tokens=False) == raw + [tokid]
                assert raw[-5:] == mapping["input_ids"][-5:]
        return p, mapping, buffers[0] if store_pixels else None

    def query(self, s, arm):
        text = s["question"].strip()
        if arm.text == "shuffle":
            text = s["shuffled_question"]
            assert text != s["question"] and s["source"] in ("POPE", "TextVQA")
        # Exclude chat roles, image placeholders, answer-format suffixes and options.
        ids = self.tok.encode(text.replace("<image>", "").strip(), add_special_tokens=False)
        assert ids
        query = self.model.get_input_embeddings()(torch.tensor(ids, device=self.device)).float().mean(0)
        return ids, query

    def entry(self, p, s, arm, trace, live_blocks):
        x = p.visual_tokens
        mode = arm.mode
        k = arm.k
        key = groupkey(s)
        info = {}
        repl = None
        if mode == "D" or k == arm.n:
            return torch.arange(arm.n, device=self.device), None, {}
        if mode == "U":
            ids = torch.tensor(rt.UNIFORM, device=x.device)
        elif mode == "Rand":
            ids = torch.tensor(rt.rng(key).choice(arm.n, k, replace=False), device=x.device)
        elif mode in ("V", "Q", "N"):
            query_ids, query = self.query(s, arm) if mode == "Q" else ([], None)
            ids, info = rt.diversity(x, k, mode, query, arm.text == "negative")
            if trace:
                info.update(selection_order=ids, query_ids=query_ids)
        elif mode in M3:
            count = (k - 144) // 12
            if live_blocks:
                chosen, signal = rt.blocks(p.source_image, key, count, mode[0])
            else:
                frozen = s["blocks"]
                assert frozen["sha256"] == s["sha256"]
                chosen = frozen[mode[0] + str(count)]
                signal = frozen["scores"] if mode[0] == "L" else None
            ids, repl, focus = rt.encode_blocks(x, chosen, mode[1])
            info = dict(blocks=chosen, focus=focus, raw_complexity=signal, background=k - focus.numel())
        else:
            raise ValueError(mode)
        ids = ids.sort().values
        if arm.swap:
            ids, swap = rt.swap_target(ids, s, key, arm.swap)
            info.update(swap)
        return ids, repl, info

    @torch.inference_mode()
    def prefill(self, s, p, arm, trace=True, meter=None, live_blocks=False):
        model, lm = self.model, self.lm
        mode = arm.mode
        full = p.input_ids.size(1)
        n = arm.n
        k = arm.k
        depth = arm.depth
        assert 0 < k <= n
        lengths = []
        hooks = []
        if trace:

            def observe(layer, args):
                lengths.append(int(args[0].size(1)))

            hooks = [layer.register_forward_pre_hook(observe) for layer in lm.layers]
        info = {}
        try:
            if mode == "C" and not arm.swap and k != n:
                # Original release, including its 576-only assert and cache semantics.
                assert n == 576
                initial = []
                if trace:
                    hooks.append(
                        lm.layers[0].register_forward_hook(lambda m, a, y: initial.append(y[0]))
                    )
                f = q.s2prune_prefill(model, p, k, arm.grid)
                selection = f.selection
                ids = selection.selected_indices
                if trace:
                    vis = attention_ids(p, model)
                    erc = (initial[0][0, vis] - p.input_embeds[0, vis]).float().norm(dim=-1)
                    info = dict(
                        grid=arm.grid,
                        region_budgets=selection.region_budgets,
                        raw_complexity=selection.raw_complexity,
                        erc=erc,
                    )
                if meter and meter.segments:
                    meter.note_original = True
            else:
                h = p.input_embeds
                mask = p.attention_mask
                pos = p.position_ids
                cache = q._new_dynamic_cache(lm.config)
                if depth:
                    h, att = masked_forward(
                        lm, h, pos, mask, cache, 0, depth, 1 if mode == "FastV" else -1
                    )
                with segment(meter, "routing") if k < n else nullcontext():
                    if k == n:
                        ids = torch.arange(n, device=h.device)
                    else:
                        if depth == 0:
                            ids, repl, info = self.entry(p, s, arm, trace, live_blocks)
                        else:
                            vis = attention_ids(p, model)
                            if mode == "FastV":
                                scores = att[vis].float()
                                ids = torch.argsort(scores, descending=True, stable=True)[:k]
                                if trace:
                                    info["attention"] = scores
                            else:
                                scores = (h[0, vis] - p.input_embeds[0, vis]).float().norm(dim=-1)
                                ids, info = rt.erc_route(
                                    scores, p.source_image, groupkey(s), k, arm.grid, mode, arm.seed
                                )
                                if trace:
                                    info["erc"] = scores
                            ids = ids.sort().values
                            if arm.swap:
                                ids, extra = rt.swap_target(ids, s, groupkey(s), arm.swap)
                                info.update(extra)
                            repl = None
                        keep = keep_positions(p, model, ids, trace)
                        h = h.index_select(1, keep)
                        mask = mask.index_select(1, keep)
                        pos = pos.index_select(2, keep)
                        kept_input_ids = p.input_ids.index_select(1, keep)
                        if repl is not None:
                            h[0, kept_input_ids[0] == model.config.image_token_id] = repl
                        if depth:
                            q._gather_cache(cache, depth, keep)
                        if arm.compact:
                            pos = (
                                torch.arange(h.size(1), device=h.device).view(1, 1, -1).expand(3, 1, -1)
                            )
                h, _ = masked_forward(lm, h, pos, mask, cache, depth, self.layers)
                f = state(h, mask, pos, cache, full)
        finally:
            for hook in hooks:
                hook.remove()
        if trace:
            target = full - n + k
            assert lengths == [full] * depth + [target] * (self.layers - depth)
            assert f.pruned_sequence_length == target and len(ids) == k
            keep = keep_positions(p, model, ids, True)
            if not arm.compact:
                assert torch.equal(f.position_ids, p.position_ids.index_select(2, keep))
            shape, nbytes = cache_evidence(f.cache, self.layers, target)
            assert len({tuple(sh) for sh in shape}) == 1
            info.update(
                selected=ids,
                layer_lengths=lengths,
                kv_shape=shape[0],
                kv_bytes=nbytes,
                position_hash=tensor_hash(f.position_ids),
            )
        return f, info

    @torch.inference_mode()
    def decode(self, f, s, fixed=0, meter=None, trace=True):
        # The release projects the complete normalized prefill, including on dense.
        with segment(meter, "projection"):
            first = self.model.lm_head(self.lm.norm(f.hidden_states))[0, -1]
        logits = first
        out = []
        mask = f.attention_mask
        end = int(f.position_ids[0, 0, -1])
        source = s["source"]
        closed = source in ("POPE", "MMBench", "TextVQA")
        eos = self.end
        stop = "limit"
        consumed = []
        scores = None
        max_new = fixed or gen_limit(s)
        for j in range(max_new):
            token = logits.argmax()
            t = int(token)
            out.append(t)
            if j == 0:
                marker(meter, "first")
                if source in DEF:
                    lp = torch.log_softmax(first.float(), dim=-1)
                    yes, no = [float(lp[i]) for i in self.answer]
                    scores = dict(yes=yes, no=no, s=yes - no)
                    marker(meter, "candidates")
            if not fixed:
                if t in eos:
                    stop = "eos"
                    break
                if closed:
                    text = self.tok.decode(out, skip_special_tokens=True)
                    if q._closed_answer_complete(text, source):
                        stop = "closed"
                        break
                    cut = q._repeated_suffix_start(out)
                    if cut is not None:
                        stop = "repeat"
                        consumed = out
                        out = out[:cut]
                        break
            if j + 1 < max_new:
                logits, mask = force_next(self.model, f, token, j, mask, end)
        marker(meter, "last")
        text = self.tok.decode(out, skip_special_tokens=True)
        marker(meter, "end")
        if trace:
            assert torch.isfinite(first).all()
            assert len(f.cache.key_cache) == self.layers
            assert all(
                k.shape[2] == f.pruned_sequence_length + len(consumed or out) - 1
                for k in f.cache.key_cache
            )
        row = dict(
            raw=text.strip() if closed else text,
            generated_ids=consumed or out,
            nt=len(out),
            stop="fixed" if fixed else stop,
            first_id=(consumed or out)[0],
        )
        if scores:
            row.update(scores)
        if closed:
            row["final"], row["score"] = metrics.score_sample(row["raw"], s, source)
        return row

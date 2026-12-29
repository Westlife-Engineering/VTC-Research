"""Language side of a Qwen2.5-VL-style 7B, shared by native Qwen and AD-Copilot.

Packing keeps every text token and its original coordinate; a visual row enters at the original
position of the cell it comes from. One unpadded sequence at a time, and no attention mask is ever
passed. Attention rows and edge blocks run through one attention function that returns the stock
SDPA output unless the active request names the layer.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
import functools

import torch
from torch.nn import functional as F
from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .config import EOS, IMAGE_TOKEN, VISION_END, VISION_START

ATTENTION_NAME = "e002_attn"
IMAGE_PAD = "<|image_pad|>"
TOP = 5


@dataclass(frozen=True)
class EdgeBlock:
    """Direct reads from `query_rows` to `key_cols` are cut before the softmax at `layers` (1-based).

    By default SDPA's own row is kept and the blocked share is removed, renormalised by the remaining
    mass, so an empty block leaves the row exactly as SDPA wrote it. `recompute` rebuilds the whole row
    from the restricted softmax instead.

    The forward is BF16: any non-empty block rewrites its rows, and rounding in the later layers turns a
    change of any size into logit differences of 0.06-0.25 on the probe pair. Read `LM.last_block` for
    the blocked mass and the row change per layer before interpreting a logit gap.
    """
    layers: frozenset
    query_rows: torch.Tensor
    key_cols: torch.Tensor
    recompute: bool = False


@dataclass
class Spans:
    stem: torch.Tensor
    options: torch.Tensor
    stem_text: str
    options_text: str
    method: str


@dataclass
class Packed:
    embeds: torch.Tensor
    pos: torch.Tensor
    ref_rows: torch.Tensor
    query_rows: torch.Tensor
    stem_rows: torch.Tensor
    option_rows: torch.Tensor
    pred_row: int
    index: list
    input_ids: torch.Tensor
    spans: Spans | None


@dataclass
class Answer:
    ids: list
    first_token: int
    library_token: int
    bf16_tie: bool
    candidates: list
    scores: torch.Tensor | None
    top: tuple
    stop: str
    steps: int
    decode_positions: list


class _Request:
    def __init__(self, tap=None, block=None, check=False):
        if tap is not None and block is not None:
            raise ValueError("read attention rows and apply an edge block in separate forwards")
        self.tap, self.block, self.check = tap, block, check
        self.probs, self.pv, self.gaps, self.mass = {}, {}, {}, {}


_REQUEST: _Request | None = None


def _attention(module, query, key, value, attention_mask=None, dropout=0.0, scaling=None, is_causal=None, **_):
    out = sdpa_attention_forward(module, query, key, value, attention_mask, dropout, scaling, is_causal)[0]
    request = _REQUEST
    if request is None or query.shape[2] == 1:
        return out, None
    layer = module.layer_idx + 1
    block = request.block if request.block is not None and layer in request.block.layers else None
    rows = request.tap if request.tap is not None else block.query_rows if block is not None else None
    if rows is None:
        return out, None
    values = repeat_kv(value, module.num_key_value_groups)
    scores = torch.matmul(query[:, :, rows].float(),
                          repeat_kv(key, module.num_key_value_groups).float().transpose(-1, -2)) * scaling
    allowed = torch.arange(key.shape[2], device=query.device)[None, :] <= rows[:, None]
    scores = scores.masked_fill(~allowed[None, None], -torch.inf)
    probs = torch.softmax(scores, -1)
    if request.tap is not None:
        request.probs[layer] = probs[0].transpose(0, 1)
        if request.check:
            rebuilt = torch.matmul(probs.to(value.dtype), values)
            stock = out[:, rows].transpose(1, 2)
            request.pv[layer] = (float((rebuilt - stock).abs().max()), float((rebuilt.float() - stock.float()).abs().max()
                                                                              / stock.float().abs().max()))
    if block is None or not (len(block.key_cols) or block.recompute):
        return out, None
    stock, cols = out[:, rows].transpose(1, 2), block.key_cols
    share = probs[..., cols]
    request.mass[layer] = float(share.sum(-1).max()) if len(cols) else 0.0
    if request.mass[layer] >= 1.0:
        raise ValueError("an edge block leaves a query row nothing to read")
    if block.recompute:
        rebuilt = torch.matmul(torch.softmax(scores.index_fill(-1, cols, -torch.inf), -1).to(value.dtype), values)
    else:
        # (sum p v - sum_blocked p v) / (1 - mass_blocked): the restricted softmax, anchored on SDPA's row.
        removed = torch.matmul(share, values[:, :, cols].float())
        rebuilt = ((stock.float() - removed) / (1 - share.sum(-1, keepdim=True))).to(value.dtype)
    request.gaps[layer] = float((rebuilt.float() - stock.float()).abs().max())
    out = out.clone()
    out[:, rows] = rebuilt.transpose(1, 2)
    return out, None


ALL_ATTENTION_FUNCTIONS[ATTENTION_NAME] = _attention


class _LogProb(torch.autograd.Function):
    """FP32 log-probability of one token over the whole vocabulary, with its exact vector-Jacobian product.

    The head is evaluated one vocabulary chunk at a time, so the BF16 head never needs an FP32 copy.
    """

    CHUNK = 16384

    @staticmethod
    def forward(ctx, hidden: torch.Tensor, weight: torch.Tensor, target: int) -> torch.Tensor:
        chunks = weight.split(_LogProb.CHUNK)
        logits = torch.cat([F.linear(hidden, part.float()) for part in chunks])
        prob = torch.softmax(logits, 0).split(_LogProb.CHUNK)
        vector = weight[target].float() - sum((p[:, None] * part.float()).sum(0) for p, part in zip(prob, chunks))
        ctx.save_for_backward(vector)
        return logits[target] - torch.logsumexp(logits, 0)

    @staticmethod
    def backward(ctx, grad_output):
        vector, = ctx.saved_tensors
        return grad_output * vector, None, None


class LM:
    """Text model, head and tokenizer of one loaded vision-language model."""

    def __init__(self, model, tokenizer, prefix: str):
        self.model, self.tok, self.prefix = model, tokenizer, prefix
        self.im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.last_block: dict = {}
        self.vl = model.model
        self.text = self.vl.language_model
        layers = self.text.layers
        if self.text.config._attn_implementation != "sdpa":
            raise ValueError("load the model with attn_implementation='sdpa'")
        # Every decoder layer shares this one config, so an implementation is switched for all of them.
        if not all(layer.self_attn.config is self.text.config for layer in layers):
            raise ValueError("decoder layers do not share the text config")
        if any(layer.attn.config is self.text.config for layer in self.vl.visual.blocks):
            raise ValueError("vision blocks share the text config")
        if not all(0 <= layer < len(layers) for layer in (layers[0].self_attn.layer_idx, layers[-1].self_attn.layer_idx)):
            raise ValueError("attention modules need a layer index")
        if [layer.self_attn.layer_idx for layer in layers] != list(range(len(layers))):
            raise ValueError("layer indices are not contiguous")
        self.device = self.text.embed_tokens.weight.device

    @property
    def n_layers(self) -> int:
        return len(self.text.layers)

    def template(self, prompt: str) -> str:
        return self.tok.apply_chat_template(
            [dict(role="user", content=[dict(type="image"), dict(type="image"),
                                        dict(type="text", text=self.prefix + "\n" + prompt)])],
            tokenize=False, add_generation_prompt=True)

    def ids_for(self, text: str, per_image) -> torch.Tensor:
        """Token ids of a rendered template, each image placeholder widened as the processor does."""
        per_image = list(per_image)
        ids, seen = [], 0
        for piece in text.split(IMAGE_PAD):
            if seen:
                ids.extend([IMAGE_TOKEN] * per_image[seen - 1])
            ids.extend(self.tok.encode(piece, add_special_tokens=False))
            seen += 1
        if seen - 1 != len(per_image) or any(n < 1 for n in per_image):
            raise ValueError("template and per-image token counts disagree")
        return torch.tensor([ids], dtype=torch.long)

    def layout(self, input_ids) -> list:
        """Half-open [start, end) of every image block; the prediction row is the last token."""
        visual = input_ids[0] == IMAGE_TOKEN
        if not bool(visual.any()):
            raise ValueError("no image block")
        first = visual & ~torch.cat([visual.new_zeros(1, dtype=torch.bool), visual[:-1]])
        last = visual & ~torch.cat([visual[1:], visual.new_zeros(1, dtype=torch.bool)])
        ids = input_ids[0]
        blocks = []
        for start, end in zip(torch.nonzero(first).flatten(), torch.nonzero(last).flatten() + 1):
            start, end = int(start), int(end)
            if ids[start - 1] != VISION_START or ids[end] != VISION_END:
                raise ValueError("image block without its delimiters")
            blocks.append((start, end))
        return blocks

    def text_spans(self, input_ids, prompt: str) -> Spans:
        """Token rows of the question stem and of the option lines, in the original sequence.

        The stem is the first line of the question, the options are the other lines without a closing
        instruction. A token belongs to a span when it overlaps its text, so a line break merged into the
        stem's last token stays with the stem and the breaks between option lines belong to neither.
        """
        stem, newline, rest = prompt.partition("\n")
        lines = rest.split("\n")
        options = "\n".join(lines[:-1] if newline and lines[-1].startswith("Answer ") else lines)
        ids = input_ids[0].tolist()
        start = self.layout(input_ids)[-1][1] + 1
        text = self.prefix + "\n" + prompt
        pieces = self.tok.tokenize(text)
        strings = [self.tok.convert_tokens_to_string([piece]) for piece in pieces]
        if ("".join(strings) != text or self.tok.convert_tokens_to_ids(pieces) != ids[start:start + len(pieces)]
                or ids[start + len(pieces)] != self.im_end):
            raise ValueError("tokenizer pieces do not rebuild the question tokens")
        bounds, cursor = [], 0
        for string in strings:
            bounds.append((cursor, cursor + len(string)))
            cursor += len(string)
        head = len(self.prefix) + 1

        def rows(a, b):
            return [start + i for i, (s, e) in enumerate(bounds) if s < b and e > a] if a < b else []

        first = head + len(stem) + len(newline)
        return Spans(torch.tensor(rows(head, head + len(stem)), dtype=torch.long),
                     torch.tensor(rows(first, first + len(options)), dtype=torch.long), stem, options, "pieces")

    def positions(self, input_ids, image_grid_thw) -> torch.Tensor:
        """Original three-axis positions [3, 1, L] of every token, compare rows included."""
        pos, _ = self.vl.get_rope_index(input_ids, image_grid_thw, attention_mask=torch.ones_like(input_ids))
        return pos

    @torch.no_grad()
    def assemble(self, input_ids, pos, rows_by_slot, index_by_slot=None, prompt: str | None = None) -> Packed:
        """Swap each image block for the given rows at the original position of the cells they come from."""
        input_ids, pos = input_ids.to(self.device), pos.to(self.device)
        slots = self.layout(input_ids)
        index_by_slot = [None] * len(slots) if index_by_slot is None else list(index_by_slot)
        if len(rows_by_slot) != len(slots) or len(index_by_slot) != len(slots):
            raise ValueError("need rows and cell indices for every image block")
        embeds = self.vl.get_input_embeddings()(input_ids)[0]
        embed_parts, pos_parts, chosen, cursor = [], [], [], 0
        for (start, end), rows, index in zip(slots, rows_by_slot, index_by_slot):
            embed_parts.append(embeds[cursor:start])
            pos_parts.append(pos[:, :, cursor:start])
            cursor = end
            index = torch.arange(end - start, device=self.device) if index is None else torch.as_tensor(index, device=self.device)
            if index.dtype != torch.int64 or index.shape != (rows.size(0),):
                raise ValueError("cell indices must be one int64 index per row")
            if rows.dtype != embeds.dtype or rows.device != self.device or rows.dim() != 2 or rows.size(1) != embeds.size(-1):
                raise ValueError("rows must be [n, D] of the embedding dtype on the model device")
            if not bool(((index >= 0) & (index < end - start)).all()) or not bool((index.diff() > 0).all()):
                raise ValueError("cell indices must be unique, ascending and inside the block")
            embed_parts.append(rows)
            pos_parts.append(pos[:, :, start:end].index_select(2, index))
            chosen.append(start + index)
        embed_parts.append(embeds[cursor:])
        pos_parts.append(pos[:, :, cursor:])
        keep = torch.ones(input_ids.size(1), dtype=torch.bool, device=self.device)
        for (start, end), index in zip(slots, chosen):
            keep[start:end] = False
            keep[index] = True
        length = sum(part.size(0) for part in embed_parts)
        packed_index = torch.full((input_ids.size(1),), -1, dtype=torch.long, device=self.device)
        packed_index[keep] = torch.arange(length, device=self.device)
        spans = self.text_spans(input_ids, prompt) if prompt is not None else None
        if spans is not None:
            spans = Spans(packed_index[spans.stem], packed_index[spans.options], spans.stem_text, spans.options_text,
                          spans.method)
        empty = torch.zeros(0, dtype=torch.long, device=self.device)
        return Packed(torch.cat(embed_parts).unsqueeze(0), torch.cat(pos_parts, 2), packed_index[chosen[0]],
                      packed_index[chosen[1]], empty if spans is None else spans.stem,
                      empty if spans is None else spans.options, length - 1, chosen, input_ids, spans)

    @contextmanager
    def _instrumented(self, tap=None, block=None, check=False):
        global _REQUEST
        if _REQUEST is not None:
            raise RuntimeError("nested instrumented forward")
        _REQUEST = _Request(tap, block, check)
        config = self.text.config
        config._attn_implementation = ATTENTION_NAME
        try:
            yield _REQUEST
        finally:
            config._attn_implementation = "sdpa"
            _REQUEST = None

    def _rows(self, packed, rows) -> torch.Tensor:
        rows = torch.as_tensor(rows, dtype=torch.long, device=self.device).reshape(-1)
        if rows.numel() and not bool(((rows >= 0) & (rows < packed.embeds.size(1))).all()):
            raise ValueError("row outside the packed sequence")
        return rows

    def _block(self, packed, block: EdgeBlock | None) -> EdgeBlock | None:
        """Validated edge block on the device, or None when it names no layer."""
        if block is None:
            return None
        block = replace(block, query_rows=self._rows(packed, block.query_rows), key_cols=self._rows(packed, block.key_cols))
        if not block.layers <= set(range(1, self.n_layers + 1)):
            raise ValueError("edge block names a layer outside the model")
        if torch.unique(block.key_cols).numel() != block.key_cols.numel():
            raise ValueError("edge block columns must be distinct")
        return block if block.layers else None

    @torch.no_grad()
    def first_logits(self, packed, block: EdgeBlock | None = None) -> torch.Tensor:
        """BF16 head output of the prediction row, taken from the last row only as `generate` does.

        After a blocked call `LM.last_block` maps each layer to the largest blocked attention mass over
        heads and the largest change to the target rows.
        """
        with self._instrumented(block=self._block(packed, block)) as request:
            out = self.text(inputs_embeds=packed.embeds, position_ids=packed.pos, use_cache=False, return_dict=True)
        self.last_block = {layer: (request.mass[layer], request.gaps[layer]) for layer in request.gaps}
        return self.model.lm_head(out.last_hidden_state[:, -1:])[0, 0]

    @torch.no_grad()
    def answer(self, packed, limit: int, block: EdgeBlock | None = None, candidates=()) -> Answer:
        """One greedy generation. BF16 argmax as the library does; a BF16 tie among candidates is settled in FP32."""
        if type(limit) is not int or limit < 1:
            raise ValueError("the generation limit must be a positive integer")
        candidates = [int(c) for c in candidates]
        if len(set(candidates)) != len(candidates):
            raise ValueError("duplicate candidate")
        with self._instrumented(block=self._block(packed, block)) as request:
            out = self.text(inputs_embeds=packed.embeds, position_ids=packed.pos, use_cache=True, return_dict=True)
        self.last_block = {layer: (request.mass[layer], request.gaps[layer]) for layer in request.gaps}
        last = out.last_hidden_state[:, -1:]
        first = self.model.lm_head(last)[0, 0]
        scores = None
        if candidates:
            scores = torch.log_softmax(self.model.lm_head.weight[candidates].float() @ last[0, 0].float(), -1)
        token, library, tie = self.pick(first, candidates, scores)
        ids = [token]
        base = int(packed.pos.max()) + 1
        positions, n = [], packed.embeds.size(1)
        while len(ids) < limit and token not in EOS:
            step = len(ids) - 1
            place = torch.full((3, 1, 1), base + step, dtype=torch.long, device=self.device)
            positions.append([base + step] * 3)
            embeds = self.vl.get_input_embeddings()(torch.tensor([[token]], device=self.device))
            out = self.text(inputs_embeds=embeds, position_ids=place, past_key_values=out.past_key_values, use_cache=True,
                            cache_position=torch.tensor([n + step], device=self.device), return_dict=True)
            token = int(self.model.lm_head(out.last_hidden_state[:, -1:])[0, 0].argmax())
            ids.append(token)
        top = torch.topk(first, TOP)
        return Answer(ids, ids[0], library, tie, candidates, None if scores is None else scores.detach().cpu(),
                      (top.indices.tolist(), top.values.float().tolist()), "eos" if ids[-1] in EOS else "limit", len(ids), positions)

    @staticmethod
    def pick(first: torch.Tensor, candidates, exact: torch.Tensor | None):
        """Opening token: the BF16 argmax, with a BF16 tie among candidates settled by `exact` FP32 log-softmax values."""
        library = int(first.argmax())
        tied = [c for c in candidates if bool(first[c] == first[library])]
        token = library
        if len(tied) > 1:
            token = tied[int(exact[[candidates.index(c) for c in tied]].argmax())]
        return token, library, len(tied) > 1

    @torch.no_grad()
    def attention(self, packed, rows, check: bool = False):
        """FP32 attention of `rows` to every key at every layer: [n_layers, n_rows, heads, L'].

        With `check`, also the largest gap per layer between the tapped rows' P @ V and SDPA's own
        output rows, and the gap of the final hidden states to an un-instrumented forward.
        """
        rows = self._rows(packed, rows)
        if not rows.numel():
            raise ValueError("no rows to read")
        with self._instrumented(tap=rows, check=check) as request:
            hidden = self.text(inputs_embeds=packed.embeds, position_ids=packed.pos, use_cache=False,
                               return_dict=True).last_hidden_state
        if sorted(request.probs) != list(range(1, self.n_layers + 1)):
            raise RuntimeError("attention rows were not captured at every layer")
        probs = torch.stack([request.probs[layer] for layer in range(1, self.n_layers + 1)])
        if not check:
            return probs
        stock = self.text(inputs_embeds=packed.embeds, position_ids=packed.pos, use_cache=False,
                          return_dict=True).last_hidden_state
        return probs, request.pv, float((hidden.float() - stock.float()).abs().max())

    @contextmanager
    def _checkpointed(self):
        layers = self.text.layers
        original = [layer.forward for layer in layers]
        for layer, forward in zip(layers, original):
            layer.forward = functools.partial(torch.utils.checkpoint.checkpoint, forward, use_reentrant=False)
        try:
            yield
        finally:
            for layer in layers:
                del layer.forward

    def grad_x_act(self, packed, target_token: int, mode: str = "checkpoint", candidates=None):
        """Signed dot product of every query row's input with the gradient of a candidate's FP32 log-probability.

        The head is recomputed in FP32 from the prediction row. The probability is over `candidates` when they
        are given (the values `answer` reports), otherwise over the whole vocabulary. Parameters stay frozen;
        the leaf is the FP32 copy of the packed embeddings and the forward sees the BF16 values.
        """
        if mode not in ("plain", "checkpoint", "math"):
            raise ValueError("unknown gradient mode")
        candidates = None if candidates is None else [int(c) for c in candidates]
        vocabulary = self.text.config.vocab_size
        if not 0 <= target_token < vocabulary or (candidates is not None and (
                len(set(candidates)) != len(candidates) or target_token not in candidates
                or any(not 0 <= c < vocabulary for c in candidates))):
            raise ValueError("the target must be one of the distinct candidate tokens")
        with torch.inference_mode(False), torch.enable_grad():
            leaf = packed.embeds.detach().to(torch.float32).requires_grad_(True)
            embeds = leaf.to(packed.embeds.dtype)
            kernels = (torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
                       if mode == "math" else nullcontext())
            with kernels, self._checkpointed() if mode == "checkpoint" else nullcontext():
                hidden = self.text(inputs_embeds=embeds, position_ids=packed.pos, use_cache=False,
                                   return_dict=True).last_hidden_state[:, -1]
            weight = self.model.lm_head.weight
            if candidates is None:
                target = _LogProb.apply(hidden[0].float(), weight, target_token)
            else:
                target = torch.log_softmax(weight[candidates].float() @ hidden[0].float(), -1)[candidates.index(target_token)]
            target.backward()
            if leaf.grad is None:
                raise RuntimeError("no gradient reached the packed embeddings")
            rows = packed.query_rows
            scores = ((leaf.grad[0, rows] * leaf.detach()[0, rows]).sum(-1)).cpu()
        return scores, float(target)

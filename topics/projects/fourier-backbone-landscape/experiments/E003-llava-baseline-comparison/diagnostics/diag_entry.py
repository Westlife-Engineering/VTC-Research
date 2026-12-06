"""gpu39 diagnostics on the accepted baseline path (additive: no accepted file is edited).

RefCOCO   : one intervention per run, on the same 144 visual tokens.
            Positions (only the RoPE positions fed to the LLM change; selection, features, order,
            prompt and generation settings stay as they are). ``sparse`` gives CDPruner's kept
            patches their original positions. ``rpme`` applies the RPME formula of Nuwa, ICLR 2026,
            Algorithm 3, to the tokens' own indices. ``clip`` gives every kept token the position it
            has in the uncompressed 577-token CLIP sequence (CLS 35, patch i 35+i, text from 612).
            ``gap`` and ``tail`` number the visual tokens contiguously again but keep the Vanilla
            numbering of the text and the decode steps (text from 611): ``gap`` from the first
            position after the prefix (35..), ``tail`` ending at the last original position (..610).
            ``shuffle`` gives the kept tokens the same set of positions as the true-position scheme
            of the arm (``sparse`` for CDPruner, ``clip`` for VisionZip), assigned in a seeded
            random order: the spread over the image stays, the token-to-position correspondence does
            not. ``spread`` draws the same number of distinct positions uniformly from the image's
            original range and numbers the tokens with them in ascending order. ``uniform`` stretches
            the kept sequence evenly over the same range (equal spacing, ascending): the layout a
            method can use that does not know any token's index. The text and the decode steps keep
            the numbering of the arm's true-position scheme in the last three. The seed of each of
            the last three is the expression's id in the frozen plan.
            Features. ``anchors`` (VisionZip only) keeps the positions of ``clip`` and replaces each
            of the 24 contextual tokens by its anchor's own feature: VisionZip writes a contextual
            token as the anchor's hidden state plus the mean of the patches assigned to it, and only
            the second term is removed. CLS, the 119 dominant tokens, the selection and the order do
            not move.
            Documents flagged ``replay`` are first generated with the original method so that both
            passes can be compared on identical inputs. ``control`` runs the original method again.
ScienceQA : ``crop``: Vanilla with the 2023-10-11 LLaVA centre-crop image path instead of padding.

Plan fields: ``mode`` is one of sparse / rpme / clip / gap / tail / shuffle / spread / uniform / anchors / crop / control
and ``attention`` is ``sdpa`` (default) or ``eager``. ``eager`` replaces the LLM's SDPA attention by the
eager attention of the 2023 software stack; nothing else moves.

Configuration arrives by environment: DIAG_PLAN (per-document plan JSON), DIAG_TRACE (output JSONL).
"""

import hashlib
import json
import os
import random
import sys
import time
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from copy import copy
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP))

import baseline_entry as base  # noqa: E402  (applies the offline protocol)

import torch  # noqa: E402
import placement  # noqa: E402
from llava.constants import IMAGE_TOKEN_INDEX  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402

PROMPT = base.PROMPT
digest = base.digest
PLAN = ContextVar("diag_plan", default=None)
REC = ContextVar("diag_rec", default=None)
GRID = 576
VISIONZIP_LENGTH = 577
VISIONZIP_LAYER = -2
ROPE_LAYERS = (0, 16, 31)
KV_LAYERS = (0, 16, 31)
ACTIVE_MODES = ("sparse", "rpme", "clip", "gap", "tail", "shuffle", "spread", "uniform", "anchors")
SAME = ("selected", "sequence_indices", "embeds_sha256", "visual_features_sha256")
SPLITS = {144: (120, 24), 64: (54, 10), 128: (108, 20), 192: (162, 30)}
ORIGINAL_CACHE_UPDATE = DynamicCache.update


def sequence_indices(arm, selected, dominant, contextual):
    """Original index of every visual token, in the order the tokens enter the LLM."""
    if arm == "vanilla":
        return list(range(GRID)), None
    raw = [int(x) for x in selected[0]]
    if arm == "cdpruner":
        if raw != sorted(raw) or len(set(raw)) != len(raw) or max(raw) >= GRID:
            raise ValueError("CDPruner selection is not a sorted set of grid indices")
        return raw, None
    if arm == "visionzip":
        if len(raw) != dominant or len(set(raw)) != dominant or raw[0] != 0 or max(raw) >= VISIONZIP_LENGTH:
            raise ValueError("VisionZip dominant indices are not CLS plus distinct patch indices")
        kept = [False] * VISIONZIP_LENGTH
        for i in raw:
            kept[i] = True
        remaining = [i for i in range(VISIONZIP_LENGTH) if not kept[i]]
        step = max(1, len(remaining) // contextual)
        targets = [remaining[j] for j in range(0, len(remaining), step)][:contextual]
        return sorted(raw) + targets, targets
    raise ValueError(arm)


def rpme(indices, start, end):
    """Nüwa ICLR 2026, appendix B.4, Algorithm 3, on each token's own index.

    new[0] = s; new[j] = ceil(I[j] * (e - s) / max(I)) + s.  The ceiling is exact integer arithmetic.
    """
    top = max(indices)
    return [start] + [(i * (end - start) + top - 1) // top + start for i in indices[1:]]


def shuffled(indices, doc, p):
    """The true positions of the kept tokens as a set, assigned to them in a seeded random order."""
    return random.Random(f"diag-shuffle:{doc}").sample([p + i for i in indices], len(indices))


def spread(k, doc, p, width):
    """k distinct positions drawn uniformly from the image's original range, ascending: a layout that
    covers the range in order but gives no token a position of its own."""
    return sorted(random.Random(f"diag-spread:{doc}").sample(range(p, p + width), k))


def uniform(k, p, width):
    """The kept sequence stretched evenly over the image's original range of `width` positions: k distinct
    ascending positions from p to p + width - 1, the nearest integers to equal spacing (integer arithmetic)."""
    return [p + (j * (width - 1) + (k - 1) // 2) // (k - 1) for j in range(k)]


def after_image(mode, arm):
    """1 when the text follows a 577-token CLIP sequence (VisionZip's original positions), else 0."""
    return int(mode == "clip" or (mode in ("shuffle", "spread", "uniform", "anchors") and arm == "visionzip"))


def eager_attention(model):
    """transformers 4.40.2: the eager attention on the loaded weights, as the 2023 stack computed it.

    LlamaSdpaAttention inherits everything but forward() from LlamaAttention, so the eager forward runs
    on the very modules: weights, devices, hooks and RoPE are untouched. CLIP has only the eager attention
    in this version. The config switch makes the model build the 4D causal mask the eager path needs.
    """
    from types import MethodType
    from transformers.models.llama.modeling_llama import LlamaAttention, LlamaSdpaAttention

    layers = model.get_model().layers
    if model.config._attn_implementation != "sdpa" or any(type(layer.self_attn) is not LlamaSdpaAttention for layer in layers):
        raise ValueError("Expected the accepted SDPA attention on every layer")
    for layer in layers:
        layer.self_attn.forward = MethodType(LlamaAttention.forward, layer.self_attn)
    model.config._attn_implementation = "eager"


def visionzip_replay(attention, hidden, metric, dominant, contextual, dtype):
    """Lines 49-83 of VisionZip@8f86b55c visionzip/clip_encoder.py, on the captured intermediates."""
    cls_attention = attention[:, :, 0, 1:]
    topk = cls_attention.sum(dim=1).topk(dominant, dim=1).indices + 1
    all_indices = torch.cat([torch.zeros((hidden.shape[0], 1), dtype=topk.dtype, device=topk.device), topk], dim=1)
    mask = torch.ones_like(hidden[:, :, 0], dtype=torch.bool, device=metric.device).scatter_(1, all_indices, False)
    dominant_tokens = hidden.masked_select(~mask.unsqueeze(-1)).view(hidden.shape[0], dominant + 1, hidden.shape[2])
    metric_filtered = metric[mask].view(hidden.shape[0], hidden.shape[1] - (dominant + 1), metric.shape[2])
    hidden_filtered = hidden.masked_select(mask.unsqueeze(-1)).view(
        hidden.shape[0], hidden.shape[1] - (dominant + 1), hidden.shape[2])
    metric_normalized = metric_filtered / metric_filtered.norm(dim=-1, keepdim=True)
    step = max(1, metric_normalized.shape[1] // contextual)
    target_indices = torch.arange(0, metric_normalized.shape[1], step, device=metric_normalized.device)[:contextual]
    target_tokens = metric_normalized[:, target_indices, :]
    rest = ~torch.isin(torch.arange(metric_normalized.shape[1], device=metric_normalized.device), target_indices)
    tokens_to_merge = metric_normalized[:, rest, :]
    similarity = torch.bmm(tokens_to_merge, target_tokens.transpose(1, 2))
    one_hot = torch.zeros(tokens_to_merge.shape[0], tokens_to_merge.shape[1], contextual,
                          dtype=hidden_filtered.dtype, device=metric_normalized.device)
    one_hot.scatter_(2, similarity.argmax(dim=2).unsqueeze(-1), 1)
    counts = one_hot.sum(dim=1).clamp(min=1).unsqueeze(-1)
    hidden_to_merge = hidden_filtered[:, rest, :]
    aggregated_hidden = torch.bmm(one_hot.transpose(1, 2), hidden_to_merge) / counts
    contextual_tokens = hidden_filtered[:, target_indices, :] + aggregated_hidden
    return torch.cat([dominant_tokens, contextual_tokens], dim=1).to(dtype), mask, target_indices


def anchor_only(features, hidden, mask, target_indices, dominant, dtype):
    """Mode ``anchors``: each contextual token reduced to its anchor's own feature.

    VisionZip@8f86b55c visionzip/clip_encoder.py L78-L83 writes every contextual token as the anchor's
    hidden state at layer -2 plus the mean hidden state of the patches assigned to it. The first
    ``dominant`` tokens of ``features`` (the tower output: CLS and the dominant ones) are returned as
    they are; each of the others is replaced by the first term alone.
    """
    anchors = hidden.masked_select(mask.unsqueeze(-1)).view(
        hidden.shape[0], hidden.shape[1] - dominant, hidden.shape[2])[:, target_indices, :]
    return torch.cat([features[:, :dominant], anchors.to(dtype)], dim=1)


def apply_split():
    """Optional co-tenancy placement, enabled by DIAG_SPLIT="a,b,c,d" (LLM layers per card).

    The accepted 16/16 two-card split needs about 9 GiB free on each card. When no pair is that free,
    the same FP16 weights can be spread over four cards: every tensor, kernel and precision stays the
    same, only the card that holds each layer differs. Nothing here is active without the variable.
    """
    spec = os.environ.get("DIAG_SPLIT")
    if not spec:
        return None
    counts = [int(x) for x in spec.split(",")]
    if len(counts) == 2 or sum(counts) != 32 or any(c < 1 for c in counts):
        raise ValueError(f"DIAG_SPLIT must partition 32 layers over more than two cards: {spec}")
    devices = [card for card, count in enumerate(counts) for _ in range(count)]

    def layer_map():
        return {"model.embed_tokens": 0, "model.vision_tower": 0, "model.mm_projector": 0,
                **{f"model.layers.{i}": devices[i] for i in range(32)}, "model.norm": 0, "lm_head": 0}

    def visible_uuids():
        import ctypes
        import uuid
        lib = ctypes.CDLL("libcuda.so.1")
        result = []
        for ordinal in range(len(counts)):
            device = ctypes.c_int()
            raw = (ctypes.c_ubyte * 16)()
            if lib.cuDeviceGet(ctypes.byref(device), ordinal) or lib.cuDeviceGetUuid(ctypes.byref(raw), device):
                raise RuntimeError(f"Cannot resolve CUDA UUID for device {ordinal}")
            result.append("GPU-" + str(uuid.UUID(bytes=bytes(raw))))
        return result

    def verify_kv(cache, length, stage):
        if len(cache) != 32:
            raise ValueError(f"{stage}: expected 32 KV layers, got {len(cache)}")
        for i, pair in enumerate(cache):
            expected = torch.device("cuda", devices[i])
            if len(pair) != 2 or any(x.device != expected or x.dtype != torch.float16
                                     or x.shape[-2] != length for x in pair):
                raise ValueError(f"{stage}: layer {i} expected FP16 KV on {expected}, length {length}")

    @contextmanager
    def split_loader():
        from transformers import CLIPVisionModel
        from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM

        if int(os.environ.get("WORLD_SIZE", "1")) != 1 or int(os.environ.get("LOCAL_RANK", "-1")) > 0:
            raise RuntimeError("This placement requires a single process")
        if torch.cuda.device_count() != len(counts) or any(
                torch.cuda.get_device_capability(i) != (7, 5) for i in range(len(counts))):
            raise RuntimeError("This placement requires the requested number of visible sm_75 cards")
        llm = LlavaLlamaForCausalLM.from_pretrained
        clip = CLIPVisionModel.from_pretrained

        def load_llm(*args, **kwargs):
            kwargs.update(device_map=layer_map(), torch_dtype=torch.float16)
            return llm(*args, **kwargs)

        def load_clip(*args, **kwargs):
            kwargs.update(device_map={"": 0}, torch_dtype=torch.float16)
            return clip(*args, **kwargs)

        with ExitStack() as hooks:
            hooks.enter_context(patch.object(LlavaLlamaForCausalLM, "from_pretrained", load_llm))
            hooks.enter_context(patch.object(CLIPVisionModel, "from_pretrained", load_clip))
            yield

    placement.layer_map = layer_map
    placement.visible_uuids = visible_uuids
    placement.verify_kv = verify_kv
    placement.paired_loader = split_loader
    return counts


def patched_cache_update(cache, key_states, value_states, layer_idx, cache_kwargs=None):
    """Observational: DynamicCache.update in transformers 4.40.2 appends along the token axis."""
    before = cache.get_seq_length(layer_idx)
    out = ORIGINAL_CACHE_UPDATE(cache, key_states, value_states, layer_idx, cache_kwargs)
    rec = REC.get()
    if rec is not None and layer_idx in KV_LAYERS and cache_kwargs and "cache_position" in cache_kwargs:
        rec.note_kv(layer_idx, [before, before + key_states.shape[-2]], int(cache_kwargs["cache_position"][0]))
    return out


class Recorder:
    """One generate() call: per-pass evidence of features, RoPE positions and KV write indices."""

    def __init__(self, owner, plan, ids, kwargs):
        self.owner, self.plan = owner, plan
        self.p = int((ids[0] == IMAGE_TOKEN_INDEX).nonzero()[0])
        if int((ids[0] == IMAGE_TOKEN_INDEX).sum()) != 1:
            raise ValueError("Expected exactly one image token")
        self.k = owner.budget
        self.n_ids = int(ids.shape[1])
        self.mask = kwargs["attention_mask"]
        if self.mask.shape != ids.shape or not bool(self.mask.all()):
            raise ValueError("Unexpected attention mask")
        self.common = dict(
            prompt=digest(ids), mask=digest(self.mask), source_rgb=plan["source_rgb"], size=list(plan["source_size"]),
            selector_text=PROMPT.get(), max_new_tokens=int(kwargs["max_new_tokens"]),
            image_sizes=kwargs.get("image_sizes"),
            generation={name: kwargs.get(name) for name in
                        ("do_sample", "temperature", "top_p", "num_beams", "use_cache", "pad_token_id")})

    def begin(self, name, images):
        self.name = name
        self.inputs = dict(self.common, pixels=digest(images))
        self.active = name in ACTIVE_MODES
        self.steps, self.rope_prefill, self.kv_prefill, self.forwards = [], {}, {}, 0
        self.length = self.base = self.planned_prefill = None
        self.clip = self.tower = self.anchors = self.parts = None
        return self

    @staticmethod
    def values(tensor):
        return None if tensor is None else [int(x) for x in tensor.flatten().cpu()]

    def note_kv(self, layer, write, cache_position):
        row = self.kv_prefill if not self.steps else self.steps[-1]["kv"]
        row[layer] = dict(write=write, cache_position=cache_position)

    def language_step(self, previous, args, kwargs):
        embeds = kwargs.get("inputs_embeds")
        past = kwargs.get("past_key_values")
        if past is None:
            past_len = 0
        elif isinstance(past, tuple):  # LlamaModel returns the cache in the legacy tuple format
            past_len = int(past[0][0].shape[-2])
        else:
            past_len = int(past.get_seq_length())
        # The prefill arrives as inputs_embeds; every decode step arrives as a single input id.
        if embeds is None or embeds.shape[1] == 1:
            token = kwargs["input_ids"]
            step = past_len - self.length
            if step < 0 or step != len(self.steps):
                raise ValueError("Decode step does not follow the recorded prefill")
            self.steps.append(dict(step=step, incoming=self.values(kwargs.get("position_ids")),
                                   cache_position=self.values(kwargs.get("cache_position")), rope={}, kv={}))
            if self.active:
                kwargs["position_ids"] = torch.tensor([[self.base + step]], dtype=torch.long, device=token.device)
            return previous(*args, **kwargs)
        if past_len:
            raise ValueError("Prefill with a non-empty cache")
        self.length = int(embeds.shape[1])
        if self.length != self.n_ids - 1 + self.k:
            raise ValueError(f"Prefill length {self.length} != {self.n_ids - 1 + self.k}")
        self.embeds_sha256 = digest(embeds[0])
        self.visual_sha256 = digest(embeds[0, self.p:self.p + self.k])
        if self.owner.arm == "visionzip":  # the 120 dominant and the 24 contextual tokens, apart
            d = self.owner.diag_dominant
            self.parts = (digest(embeds[0, self.p:self.p + d]), digest(embeds[0, self.p + d:self.p + self.k]))
        self.selected = (None if self.owner.model.vtc_selected is None
                         else [int(x) for x in self.owner.model.vtc_selected[0]])
        self.indices, self.targets = sequence_indices(
            self.plan["arm"], self.owner.model.vtc_selected, self.owner.diag_dominant, self.owner.diag_contextual)
        text = self.length - self.p - self.k
        if text < 1:
            raise ValueError("No text after the image")
        # sparse and rpme keep the Vanilla numbering after the image; the positions of a 577-token CLIP
        # sequence leave no gap before the text.
        self.base = self.p + GRID + text + after_image(self.name, self.plan["arm"])
        self.cache_prefill = self.values(kwargs.get("cache_position"))
        if self.cache_prefill != list(range(self.length)):
            raise ValueError(f"Prefill cache positions {self.cache_prefill[:4]}...")
        self.incoming_prefill = self.values(kwargs.get("position_ids"))
        if self.active:
            if self.name == "rpme":
                visual = rpme(self.indices, self.p, self.p + GRID - 1)
            elif self.name in ("gap", "tail"):
                first = self.p if self.name == "gap" else self.p + GRID - self.k
                visual = list(range(first, first + self.k))
            elif self.name == "shuffle":
                visual = shuffled(self.indices, int(self.plan.get("origin", self.plan["doc_id"])), self.p)
            elif self.name == "spread":
                visual = spread(self.k, int(self.plan.get("origin", self.plan["doc_id"])), self.p,
                                GRID + after_image(self.name, self.plan["arm"]))
            elif self.name == "uniform":
                visual = uniform(self.k, self.p, GRID + after_image(self.name, self.plan["arm"]))
            else:
                visual = [self.p + i for i in self.indices]
            start = self.p + GRID + after_image(self.name, self.plan["arm"])  # the text follows the largest position
            self.planned_prefill = list(range(self.p)) + visual + list(range(start, self.base))
            if len(self.planned_prefill) != self.length:
                raise ValueError("Planned positions do not cover the prefill")
            kwargs["position_ids"] = torch.tensor([self.planned_prefill], dtype=torch.long, device=embeds.device)
        elif self.incoming_prefill != list(range(self.length)):
            raise ValueError("Original prefill positions are not contiguous")
        return previous(*args, **kwargs)

    def rope(self, layer, positions):
        seen = (self.steps[-1]["rope"] if self.steps else self.rope_prefill).setdefault(layer, self.values(positions))
        if seen != self.values(positions):
            raise ValueError(f"RoPE layer {layer} saw different positions within one forward")

    def model_forward(self, outputs):
        if self.length is None:
            raise ValueError("Model forward before the language prefill")
        if self.forwards < 2:
            placement.verify_kv(outputs.past_key_values, self.length + self.forwards,
                                f"{self.plan['task']}/{self.plan['doc_id']} {self.name} forward {self.forwards}")
        if not torch.isfinite(outputs.logits[:, -1]).all():
            raise ValueError("Nonfinite logits")
        self.forwards += 1

    def anchor_only(self, output, dominant, contextual):
        """Mode ``anchors`` at the output of the vision tower: the 24 contextual tokens become their
        anchors' own features. The tower output of this run and the replaced features are both passed
        through the projector here, so that the trace can tie the original features to the accepted
        true-position run and the replaced ones to the embeddings the LLM is fed."""
        rebuilt, mask, target_indices = visionzip_replay(*self.clip, dominant - 1, contextual, output[0].dtype)
        if not torch.equal(rebuilt, output[0]):
            raise ValueError(f"{self.plan['task']}/{self.plan['doc_id']}: VisionZip replay disagrees with the tower output")
        fed = anchor_only(output[0], self.clip[1], mask, target_indices, dominant, output[0].dtype)
        original, replaced = (self.owner.model.get_model().mm_projector(x)[0] for x in (output[0], fed))
        old, anchor = output[0][:, dominant:].float(), fed[:, dominant:].float()  # the original tokens and their anchors
        norm = old.norm(dim=-1)
        cosine = (old * anchor).sum(dim=-1) / (norm * anchor.norm(dim=-1))
        self.anchors = dict(
            original_visual_sha256=digest(original), fed_visual_sha256=digest(replaced),
            original_dominant_sha256=digest(original[:dominant]), fed_dominant_sha256=digest(replaced[:dominant]),
            dominant_kept_bitwise_equal=bool(torch.equal(fed[:, :dominant], output[0][:, :dominant])),
            contextual_tokens=int(fed.shape[1] - dominant),
            contextual_changed=int((fed[:, dominant:] != output[0][:, dominant:]).any(dim=-1).sum()),
            removed_term=dict(norm_ratio_to_original=round(float((old - anchor).norm(dim=-1).sum() / norm.sum()), 6),
                              cosine_mean=round(float(cosine.mean()), 6), cosine_min=round(float(cosine.min()), 6)))
        return (fed,) + tuple(output[1:])

    def finish(self, output):
        used = self.planned_prefill if self.planned_prefill is not None else self.incoming_prefill
        if self.forwards != len(self.steps) + 1 or len(self.steps) != output.shape[-1] - 1:
            raise ValueError("Model forwards, decode steps and generated tokens disagree")
        record = dict(
            task=self.plan["task"], subset_doc=self.plan["doc_id"], origin=self.plan.get("origin", self.plan["doc_id"]),
            source=dict(chunk=self.plan.get("chunk"), doc=self.plan.get("source_doc", self.plan.get("doc"))),
            arm=self.plan["arm"], pass_name=self.name, attention=self.owner.diag_attention,
            crop_mode=self.plan.get("crop_mode"), inputs=self.inputs, p=self.p, k=self.k, n_ids=self.n_ids,
            length=self.length, selected=self.selected, sequence_indices=self.indices, contextual_targets=self.targets,
            embeds_sha256=self.embeds_sha256, visual_features_sha256=self.visual_sha256,
            **({} if self.parts is None else dict(
                dominant_embeds_sha256=self.parts[0], contextual_embeds_sha256=self.parts[1])),
            cache_position_prefill=self.cache_prefill, prefill_positions=used,
            rope_prefill_equal={layer: self.rope_prefill.get(layer) == used for layer in ROPE_LAYERS},
            kv_write_prefill={layer: self.kv_prefill.get(layer) for layer in KV_LAYERS},
            generation_seconds=round(self.seconds, 3))
        if self.owner.arm == "visionzip":
            rebuilt, mask, target_indices = visionzip_replay(
                *self.clip, self.owner.diag_dominant - 1, self.owner.diag_contextual, self.tower.dtype)
            replay = dict(output_bitwise_equal=bool(torch.equal(rebuilt, self.tower)),
                          dominant_sorted=[int(x) for x in torch.where(~mask[0])[0]],
                          contextual_targets=[int(x) for x in torch.where(mask[0])[0][target_indices]])
            replay["indices_equal"] = (replay["contextual_targets"] == self.targets
                                       and replay["dominant_sorted"] == self.indices[:self.owner.diag_dominant])
            if not replay["output_bitwise_equal"] or not replay["indices_equal"]:
                raise ValueError(f"{self.plan['task']}/{self.plan['doc_id']}: VisionZip index derivation disagrees "
                                 "with the pinned forward")
            if self.anchors is not None:
                if not (self.anchors["dominant_kept_bitwise_equal"]
                        and self.anchors["fed_visual_sha256"] == self.visual_sha256
                        and self.anchors["fed_dominant_sha256"] == self.parts[0]):
                    raise ValueError(f"{self.plan['task']}/{self.plan['doc_id']}: the LLM was not fed the "
                                     "anchor-only features")
                replay["anchors"] = self.anchors
            record["visionzip_replay"] = replay
        decode = []
        for row in self.steps:
            want = self.base + row["step"] if self.active else self.length + row["step"]
            decode.append(dict(
                step=row["step"], position=row["rope"].get(0),
                rope_layers_equal={layer: row["rope"].get(layer) == [want] for layer in ROPE_LAYERS},
                position_as_planned=row["rope"].get(0) == [want], incoming=row["incoming"],
                cache_position=row["cache_position"], kv_write=row["kv"]))
        record["decode"] = decode
        record["output_tokens"] = [int(x) for x in output[0].cpu()]
        record["raw_text"] = self.owner.tokenizer.batch_decode(output, skip_special_tokens=True)[0]
        return record


class DiagLlava(base.BaselineLlava):
    def __init__(self, arm="vanilla", budget="144", dominant=None, contextual=None, **kwargs):
        self.diag_plan = json.loads(Path(os.environ["DIAG_PLAN"]).read_text())
        self.diag_mode = self.diag_plan["mode"]
        if self.diag_mode not in ACTIVE_MODES + ("crop", "control"):
            raise ValueError(f"Unknown plan mode {self.diag_mode}")
        super().__init__(arm=arm, budget=budget, dominant=dominant, contextual=contextual, **kwargs)
        if self.arm != self.diag_plan["arm"]:
            raise ValueError("Plan and model arm disagree")
        if self.diag_mode == "anchors" and self.arm != "visionzip":
            raise ValueError("Mode anchors is defined for VisionZip's contextual tokens only")
        self.diag_dominant, self.diag_contextual = (None, None)
        if self.arm == "visionzip":
            self.diag_dominant, self.diag_contextual = (dominant, contextual) if dominant else SPLITS[self.budget]
        self.diag_trace = Path(os.environ["DIAG_TRACE"])
        model = self.model
        self.diag_original_generate = model.generate
        self.diag_previous = model.get_model().forward
        self.diag_attention = self.diag_plan.get("attention", "sdpa")
        if self.diag_attention not in ("sdpa", "eager"):
            raise ValueError(f"Unknown attention {self.diag_attention}")
        if self.diag_attention == "eager":
            placement.phase("attention", **self.diag_eager_attention())
        tower = model.get_vision_tower()
        for layer in ROPE_LAYERS:
            model.get_model().layers[layer].self_attn.rotary_emb.register_forward_pre_hook(
                self.diag_rope(layer), with_kwargs=True)
        model.register_forward_hook(self.diag_model_forward)
        tower.register_forward_hook(self.diag_tower)
        tower.vision_tower.register_forward_hook(self.diag_clip)
        model.get_model().forward = self.diag_language
        model.generate = self.diag_generate
        DynamicCache.update = patched_cache_update

    def diag_eager_attention(self):
        """Switch to the eager attention and measure how far it moves one text-only forward."""
        ids = self.tokenizer(["The capital of France is"], return_tensors="pt").input_ids.to(self.device)
        mask = torch.ones_like(ids)

        def probe():
            with torch.inference_mode():
                return self.model(input_ids=ids, attention_mask=mask, use_cache=False).logits[0].float()

        before = probe()
        eager_attention(self.model)
        after = probe()
        first = before[-1].topk(2)
        check = dict(
            implementation="eager", probe_tokens=int(ids.shape[1]),
            max_abs_diff_all_positions=round(float((before - after).abs().max()), 6),
            max_abs_diff_last_token=round(float((before[-1] - after[-1]).abs().max()), 6),
            mean_abs_diff_all_positions=round(float((before - after).abs().mean()), 8),
            last_token_before=int(first.indices[0]), last_token_after=int(after[-1].argmax()),
            top2_gap_before=round(float(first.values[0] - first.values[1]), 4))
        if (not torch.isfinite(after).all() or check["last_token_before"] != check["last_token_after"]
                or check["max_abs_diff_all_positions"] > 10):
            raise ValueError(f"The eager attention does not reproduce the SDPA forward: {check}")
        return check

    def diag_rope(self, layer):
        def hook(module, args, kwargs):
            rec = REC.get()
            if rec is not None:
                rec.rope(layer, args[1] if len(args) > 1 else kwargs["position_ids"])
        return hook

    def diag_model_forward(self, module, args, output):
        rec = REC.get()
        if rec is not None:
            rec.model_forward(output)

    def diag_tower(self, module, args, output):
        rec = REC.get()
        if rec is not None and isinstance(output, tuple):
            rec.tower = output[0]
            if self.diag_mode == "anchors" and rec.name == "anchors":
                return rec.anchor_only(output, self.diag_dominant, self.diag_contextual)

    def diag_clip(self, module, args, output):
        rec = REC.get()
        if rec is not None and self.arm == "visionzip":
            encoder = self.model.get_vision_tower().vision_tower.vision_model.encoder
            rec.clip = (output.attentions[VISIONZIP_LAYER], output.hidden_states[VISIONZIP_LAYER],
                        encoder.layers[VISIONZIP_LAYER].metric)

    def diag_language(self, *args, **kwargs):
        rec = REC.get()
        if rec is None:
            return self.diag_previous(*args, **kwargs)
        return rec.language_step(self.diag_previous, args, kwargs)

    def diag_generate(self, ids, **kwargs):
        plan = PLAN.get()
        if plan is None or not plan["armed"]:
            return self.diag_original_generate(ids, **kwargs)
        plan["armed"] = False
        rgb = plan["raw_image"].convert("RGB")
        plan["source_rgb"] = hashlib.sha256(rgb.tobytes()).hexdigest()
        plan["source_size"] = rgb.size
        expected = plan["expect"]
        rec = Recorder(self, plan, ids, kwargs)
        if self.diag_mode == "control":  # the original method again, whatever the replay flag says
            passes = ["continuous"]
        else:
            passes = (["continuous"] if plan["replay"] else []) + ["crop" if self.diag_mode == "crop" else self.diag_mode]
        images = {name: kwargs["images"] for name in passes}
        if self.diag_mode == "crop" and plan["replay"]:
            # The original configuration of this round: the padding path on the same image, converted
            # exactly as the wrapper converts its image tensor.
            padded = self.diag_pad_images([rgb], self._image_processor, self._config)
            images["continuous"] = ([x.to(dtype=torch.float16, device=self.device) for x in padded]
                                    if isinstance(padded, list) else padded.to(dtype=torch.float16, device=self.device))
        outputs, records = {}, []
        for name in passes:
            want_pixels = expected.get("crop_pixels", expected["pixels"]) if name == "crop" else expected["pixels"]
            for field, got, want in (("prompt", rec.common["prompt"], expected["prompt"]),
                                     ("mask", rec.common["mask"], expected["mask"]),
                                     ("pixels", digest(images[name]), want_pixels),
                                     ("source_rgb", rec.common["source_rgb"], expected["source_rgb"]),
                                     ("size", rec.common["size"], list(expected["size"])),
                                     ("selector_text", rec.common["selector_text"], expected["selector_text"]),
                                     ("max_new_tokens", rec.common["max_new_tokens"], expected["max_new_tokens"]),
                                     ("generation", rec.common["generation"], self.diag_plan["generation"])):
                if got != want:
                    raise ValueError(f"{plan['task']}/{plan['doc_id']} {name}: {field} differs from the archived "
                                     f"input: {got!r} != {want!r}")
            plan["active"] = name in ACTIVE_MODES
            REC.set(rec.begin(name, images[name]))
            started = time.monotonic()
            try:
                outputs[name] = self.diag_original_generate(ids, **dict(kwargs, images=images[name]))
            finally:
                REC.set(None)
                plan["active"] = False
            rec.seconds = time.monotonic() - started
            records.append(rec.finish(outputs[name]))
        if len(records) == 2:
            first, second = records
            shared = {k: v for k, v in first["inputs"].items() if k != "pixels"}
            # Padding and crop change the visual features by design; ``anchors`` changes the 24 contextual
            # tokens: only the selection has to agree, and with ``anchors`` the 120 dominant tokens too.
            same = SAME[:2] if self.diag_mode in ("crop", "anchors") else SAME
            if self.diag_mode == "anchors" and first["dominant_embeds_sha256"] != second["dominant_embeds_sha256"]:
                raise ValueError(f"{plan['task']}/{plan['doc_id']}: replay and intervention differ in the dominant tokens")
            if (any(first[key] != second[key] for key in same)
                    or shared != {k: v for k, v in second["inputs"].items() if k != "pixels"}
                    or (self.diag_mode != "crop" and first["inputs"]["pixels"] != second["inputs"]["pixels"])):
                raise ValueError(f"{plan['task']}/{plan['doc_id']}: replay and intervention inputs differ")
        with self.diag_trace.open("a", buffering=1) as stream:
            for item in records:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        return outputs[passes[-1]]

    def diag_crop_images(self, images, image_processor, model_cfg):
        plan = PLAN.get()
        raw = plan["raw_image"]
        if len(images) != 1 or images[0].size != raw.size or images[0].tobytes() != raw.convert("RGB").tobytes():
            raise ValueError("The visual is not the document image")
        plan["crop_mode"] = raw.mode
        return torch.stack([image_processor.preprocess(raw, return_tensors="pt")["pixel_values"][0]], dim=0)

    def generate_until(self, requests):
        from lmms_eval.models.simple import llava as simple

        docs = self.diag_plan["docs"]

        def planned(doc, visual, idx):
            PLAN.set(dict(docs[str(idx)], doc_id=int(idx), armed=True, active=False, raw_image=doc["image"],
                          task=self.diag_plan["task"], arm=self.arm))
            return visual(doc)

        wrapped = []
        for request in requests:
            context, params, visual, idx, task, split = request.args
            instance = copy(request)
            instance.arguments = (context, dict(params),
                                  lambda doc, visual=visual, idx=idx: planned(doc, visual, idx), idx, task, split)
            wrapped.append(instance)
        with ExitStack() as stack:
            if self.diag_mode == "crop":
                self.diag_pad_images = simple.process_images  # the padding path of this round
                stack.enter_context(patch.object(simple, "process_images", self.diag_crop_images))
            PLAN.set(None)
            return base.BaselineLlava.generate_until(self, wrapped)


if __name__ == "__main__":
    from lmms_eval.models import AVAILABLE_SIMPLE_MODELS
    from lmms_eval.__main__ import cli_evaluate

    AVAILABLE_SIMPLE_MODELS["diag"] = "diag_entry.DiagLlava"
    print(json.dumps(dict(stage="diagnostics", split=apply_split(), mode=os.environ.get("DIAG_MODE", ""))), flush=True)
    cli_evaluate()

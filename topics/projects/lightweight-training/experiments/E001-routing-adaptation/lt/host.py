"""Qwen2.5-VL-7B, frozen vision and decoder, original dense M-RoPE after routing."""
from functools import lru_cache
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import PIL
from PIL import Image
import torch
from torch import nn
import transformers
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from .locks import ROOT, MODEL, REVISION, disk, verify
from .routes import Routes, route

WIDTH = 3584
BF = torch.bfloat16


def tensor_hash(t):
    return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def freeze_key(side, vid, sha, taps):
    return dict(view=vid, sha256=sha, model=REVISION, image_processor='RGB+PIL-bicubic-square-v1',
                side=side, precision='bf16', backend='sdpa', batch=1, taps=list(taps),
                merger='native', layout='window-inverse-once-v1', pillow=PIL.__version__,
                transformers=transformers.__version__, torch=str(torch.__version__))


class Adapter(nn.Module):
    """One real inspection image at a time. No attention across prompts or images."""
    def __init__(self, name):
        super().__init__()
        self.name = name
        if name == 't320':
            d = 320
            self.middle = nn.TransformerEncoderLayer(d, 5, dim_feedforward=1536, dropout=0.,
                                                     activation='gelu', batch_first=True, norm_first=True)
        else:
            assert name in ('m128', 'm512', 'm1536')
            d = int(name[1:])
            self.middle = nn.GELU()
        self.down = nn.Linear(WIDTH, d)
        self.up = nn.Linear(d, WIDTH)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, z):
        assert z.ndim == 2 and z.shape[-1] == WIDTH
        raw = z.float()
        hidden = self.middle(self.down(raw).unsqueeze(0)).squeeze(0)
        return (raw + self.up(hidden)).to(z.dtype)


def template(proc, prompt, shot):
    assert shot in (1, 2)
    content = []
    for i in range(shot):
        title = 'Normal reference' if shot == 1 else ('\n' if i else '') + f'Normal reference {i+1}'
        content.extend([dict(type='text', text=title + ':\n'), dict(type='image')])
    content.extend([dict(type='text', text='\nInspection image:\n'), dict(type='image'),
                    dict(type='text', text='\n' + prompt)])
    return proc.apply_chat_template([dict(role='user', content=content)],
                                    tokenize=False, add_generation_prompt=True)


class Text:
    def __init__(self, proc, model, side):
        self.proc, self.model, self.side = proc, model, side
        self.tok = proc.tokenizer
        self.n = (side // 28)**2

    @lru_cache(maxsize=4096)
    def encode(self, prompt, letters, shot):
        raw = template(self.proc, prompt, shot)
        bare = self.tok.encode(raw, add_special_tokens=False)
        assert bare.count(151655) == shot + 1
        opts = []
        for letter in letters:
            seq = self.tok.encode(raw + letter, add_special_tokens=False)
            assert seq[:-1] == bare, 'answer letter must be exactly one new token'
            opts.append(seq[-1])
        assert len(opts) == len(set(opts))
        # Same expansion as Qwen2_5_VLProcessor, checked against the processor during smoke.
        full = [v for v in bare for _ in range(self.n if v == 151655 else 1)]
        ids = torch.tensor([full])
        grid = torch.tensor([[1, self.side//14, self.side//14]] * (shot+1))
        pos, _ = self.model.get_rope_index(ids, grid, attention_mask=torch.ones_like(ids))
        spans = []
        start = 0
        for _ in range(shot + 1):
            pre = full.index(151655, start)
            assert full[pre-1] == 151652 and full[pre+self.n] == 151653
            spans.append((start, pre))
            start = pre + self.n
        spans.append((start, len(full)))
        return ids[0], pos[:, 0], tuple(spans), opts, raw


class Host:
    def __init__(self, side=448, taps=(16,)):
        assert side % 28 == 0 and 112 <= side <= 1120
        assert len(set(taps)) == len(taps) and all(1 <= i <= 32 for i in taps)
        self.side, self.n, self.taps = side, (side//28)**2, tuple(taps)
        self.lock = verify()
        assert __debug__ and torch.cuda.device_count() == 1
        assert torch.__version__ == '2.4.1+cu121' and transformers.__version__ == '4.49.0'
        self.device = torch.device('cuda:0')
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        self.proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True, use_fast=False)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL, local_files_only=True, torch_dtype=BF, attn_implementation='sdpa',
            device_map={'': self.device}).eval().requires_grad_(False)
        self.lm, self.vi = self.model.model, self.model.visual
        self.text = Text(self.proc, self.model, side)
        weights = json.loads((MODEL / 'model.safetensors.index.json').read_text())['weight_map']
        assert len(weights) == 729 and set(weights) == set(self.model.state_dict())
        assert all(p.dtype == BF and p.device == self.device and not p.requires_grad for p in self.model.parameters())
        assert len(self.vi.blocks) == 32 and len(self.lm.layers) == 28
        assert all(type(b.attn).__name__ == 'Qwen2_5_VLVisionSdpaAttention' for b in self.vi.blocks)
        assert all(type(b.self_attn).__name__ == 'Qwen2_5_VLSdpaAttention' for b in self.lm.layers)
        assert self.model.config.image_token_id == 151655
        self.grid = torch.tensor([[1, self.side//14, self.side//14]])
        perm, _ = self.vi.get_window_index(self.grid)
        assert sorted(perm.tolist()) == list(range(self.n))
        self.inverse = perm.argsort().to(self.device)
        self.cache_dir = ROOT / 'cache' / f'vision-{side}'
        self.cache_dir.mkdir(exist_ok=True)
        self.hits = self.writes = 0
        print('Frozen BF16 SDPA host ready', self.lock, 'side', side, 'taps', self.taps, flush=True)

    def rgb(self, uri):
        from .data import load_image
        return load_image(uri).convert('RGB').resize((self.side, self.side), Image.Resampling.BICUBIC)

    @torch.no_grad()
    def visual(self, im):
        inp = self.proc.image_processor(images=[im], return_tensors='pt')
        assert torch.equal(inp['image_grid_thw'], self.grid)
        px = inp['pixel_values'].to(self.device, BF)
        assert px.shape == (4*self.n, 1176)
        found = {}
        def hook(k):
            def capture(mod, args, out):
                found[k] = out
            return capture
        hooks = [self.vi.blocks[k-1].register_forward_hook(hook(k)) for k in self.taps]
        try:
            z = self.vi(px, self.grid.to(self.device))
        finally:
            for handle in hooks:
                handle.remove()
        assert z.shape == (self.n, WIDTH) and z.dtype == BF
        # The native merger already restores raster order. Only intermediate taps need inversion.
        feats = {f'h{k}': found[k].reshape(self.n, 4, 1280).index_select(0, self.inverse) for k in self.taps}
        feats['z'] = z
        assert torch.stack([torch.isfinite(t).all() for t in feats.values()]).all()
        return dict(**feats, hw=(self.side//28, self.side//28))

    @torch.no_grad()
    def features(self, uri, vid, sha, *, cache=True, must_hit=False):
        key = freeze_key(self.side, vid, sha, self.taps)
        ident = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / (ident + '.pt')
        if cache and path.exists():
            d = torch.load(path, weights_only=True, map_location='cpu')
            assert d['key'] == key and d['id'] == ident
            self.hits += 1
            return {k: t.to(self.device) if isinstance(t, torch.Tensor) else t for k, t in d['data'].items()}
        if must_hit:
            raise FileNotFoundError(path)
        feat = self.visual(self.rgb(uri))
        if cache:
            disk(4 << 30)
            tmp = path.with_suffix('.' + uuid.uuid4().hex + '.tmp')
            cpu = {k: t.cpu() if isinstance(t, torch.Tensor) else t for k, t in feat.items()}
            torch.save(dict(key=key, id=ident, data=cpu), tmp)
            try:
                os.link(tmp, path)  # parallel requests may share a fixed support
                self.writes += 1
            except FileExistsError:
                other = torch.load(path, map_location='cpu', weights_only=True)
                assert other['key'] == key
                assert all(torch.equal(t, other['data'][k]) for k, t in cpu.items() if isinstance(t, torch.Tensor))
            finally:
                tmp.unlink()
        return feat

    def images(self, row, slots=(0,), **kwargs):
        assert len(slots) in (1, 2) and all(i in (0, 1) for i in slots)
        query = self.features(row['image'], row['view_id'], row['image_sha256'], **kwargs)
        supports = [self.features(row['supports'][i], row['support_view_ids'][i],
                                  row['support_sha256s'][i], **kwargs) for i in slots]
        return Routes(query, supports)

    def pack(self, slots, question, adapter=None):
        """Preserve every non-visual token and the original coordinates of each anchor."""
        ids, pos, spans, opts, _ = self.text.encode(question['prompt'], tuple(question['letters']), len(slots)-1)
        ids, pos = ids.to(self.device), pos.to(self.device)
        emb = self.model.get_input_embeddings()(ids)
        parts, coords, vis = [], [], []
        cursor = 0
        for i, (start, pre) in enumerate(spans):
            parts.append(emb[start:pre])
            coords.append(pos[:, start:pre])
            cursor += pre - start
            if i == len(slots):
                break
            z, idx = slots[i]['z'], slots[i]['idx']
            assert z.shape == (len(idx), WIDTH) and z.dtype == BF and idx.dtype == torch.long
            if adapter is not None and i == len(slots)-1:
                z = adapter(z, slots[i]["extra"]) if "extra" in slots[i] else adapter(z)
                if 'extra' in slots[i]:
                    slots[i]['adapted'] = z.detach()
            parts.append(z)
            coords.append(pos.index_select(1, pre + idx))
            vis.append((cursor, cursor+len(z)))
            cursor += len(z)
        x, p = torch.cat(parts), torch.cat(coords, 1)
        assert x.size(0) == p.size(1) == len(ids) - len(slots)*self.n + sum(len(d['z']) for d in slots)
        return x, p, opts, vis

    def logits(self, batch, *, mass=None):
        # Causality makes right padding invisible to all scored positions, including the last valid token.
        lengths = [len(b[0]) for b in batch]
        x = nn.utils.rnn.pad_sequence([b[0] for b in batch], batch_first=True)
        pos = nn.utils.rnn.pad_sequence([b[1].T for b in batch], batch_first=True).permute(2, 0, 1)
        scope = (torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
                 if getattr(self, 'math_lm', False) and torch.is_grad_enabled() else nullcontext())
        kwargs={}
        if mass is not None:
            from .mass import mask
            # L3 permits gradients through image embeddings, never through the fixed bias.
            assert not mass[0].requires_grad
            kwargs['attention_mask']=mask(batch,mass)
            assert not kwargs['attention_mask'].requires_grad
        with scope:
            hidden = self.lm(inputs_embeds=x, position_ids=pos, use_cache=False, return_dict=True, **kwargs).last_hidden_state
        last = hidden[torch.arange(len(batch), device=x.device), torch.tensor(lengths, device=x.device)-1]
        return self.model.lm_head(last).float()

    def native(self, images, question):
        """Native reference path for the two fully retained images. No routing / caching."""
        raw = template(self.proc, question['prompt'], len(images)-1)
        b = self.proc(text=[raw], images=images, return_tensors='pt')
        ids, pos, _, _, _ = self.text.encode(question['prompt'], tuple(question['letters']), len(images)-1)
        assert torch.equal(ids, b['input_ids'][0]) and b['attention_mask'].all()
        p, _ = self.model.get_rope_index(b.input_ids, b.image_grid_thw, attention_mask=b.attention_mask)
        assert torch.equal(p[:, 0], pos)
        values = {}
        def save_first(mod, args, kwargs):
            values['x'] = kwargs['inputs_embeds'][0].clone()
            values['pos'] = kwargs['position_ids'][:, 0].clone()
        handle = self.lm.register_forward_pre_hook(save_first, with_kwargs=True)
        try:
            logits = self.model(**b.to(self.device), use_cache=False).logits[0, -1].float().clone()
        finally:
            handle.remove()
        return logits, values


def make_slots(routes, name, k, ref_k):
    return [route('full' if count == 'full' else 'pool', ref, [], count)
            for ref, count in zip(routes.refs, ref_k, strict=True)] + [routes.route(name, k)]


def slot_info(slots):
    return [dict(idx=s['idx'].tolist(), sources=s['sources'], meta=s['meta'],
                 feature_sha256=tensor_hash(s['z']),
                 **(dict(extra_sha256=tensor_hash(s['extra'])) if 'extra' in s else {}),
                 **(dict(map_sha256=tensor_hash(s['extra'][:,:8]),
                         signal_sha256=tensor_hash(s['extra'][:,8:]))
                    if 'quadrant_signal' in s['meta'] and 'extra' in s else {}),
                 **(dict(adapted_sha256=tensor_hash(s['adapted'])) if 'adapted' in s else {})) for s in slots]

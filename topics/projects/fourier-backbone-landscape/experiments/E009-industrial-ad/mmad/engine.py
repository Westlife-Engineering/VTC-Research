"""Image-local visual paths and E001-style independent last-position decoding."""
import hashlib
import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spectral import tensor_hash, load_upstream
from routing import normalize, ordered_indices, select
from e007.vision import import_qwen, masked_forward
# Legacy code prepends its own experiment. Keep local run, data and selector first.
sys.path.insert(0, str(Path(__file__).resolve().parent))

IMAGE = 151655
EOS = {151645, 151643}
ARMS = {'base': ['Z-V', 'O-V', 'Z-D', 'O-D', 'C-D', 'Z-S', 'O-S', 'C-S'],
        'fourier': ['Z-F', 'O-F', 'C-F']}


def modes(arm):
    zoc, method = arm.split('-')
    return ([] if zoc == 'Z' else ['V' if zoc == 'O' else method]) + [method]


def load_rgb(path, sha):
    raw = Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sha
    with Image.open(io.BytesIO(raw)) as img:
        return img.convert('RGB').resize((672, 672), Image.Resampling.BICUBIC)


def divprune(rows):
    x = normalize(rows)
    gram = (x @ x.T).cpu().numpy()
    order, _ = select.trajectory(24, 24, np.float32(1) - gram, gram,
                                 np.zeros(576, np.float32), k=256, lam=0.0)
    return ordered_indices(order).tolist()


def layout(tokens, paths, indices):
    """Expand one pad per image. Preserve dense text positions for dropped raster cells."""
    assert tokens.count(IMAGE) == len(paths) == len(indices)
    ids, pos, spans, dense, kept = [], [], [], [], []
    offset = seg = 0
    for i, tok in enumerate(tokens):
        if tok != IMAGE:
            kept.append(len(dense))
            dense.append(tok)
            ids.append(tok)
            pos.append((offset,) * 3)
            offset += 1
            continue
        assert tokens[i-1] == 151652 and tokens[i+1] == 151653
        side = 16 if paths[seg] == 'F' else 24
        expected = 576 if paths[seg] == 'V' else 256
        idx = indices[seg] if paths[seg] in ('D', 'S') else list(range(side**2))
        assert len(idx) == expected and idx == sorted(set(idx)) and 0 <= idx[0] <= idx[-1] < side**2
        kept.extend(len(dense) + j for j in idx)
        dense.extend([IMAGE] * side**2)
        spans.append([len(ids), len(ids) + expected])
        ids.extend([IMAGE] * expected)
        pos.extend((offset, offset + j // side, offset + j % side) for j in idx)
        offset += side
        seg += 1
    return ids, torch.tensor(pos, dtype=torch.long).T.contiguous().unsqueeze(1), spans, dense, kept


class Host:
    def __init__(self, cfg, group):
        assert __debug__ and torch.cuda.device_count() == 1
        assert transformers.__version__ == '4.49.0' and torch.__version__ == '2.4.1+cu121'
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        self.group = group
        self.q = import_qwen()
        path = cfg['fourier' if group == 'fourier' else 'vanilla']
        self.proc = transformers.AutoProcessor.from_pretrained(path, local_files_only=True)
        self.tok = self.proc.tokenizer
        self.device = torch.device('cuda:0')
        self.model = transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
            device_map={'': self.device}, local_files_only=True).eval()
        self.vi = self.model.visual
        self.lm = self.model.model
        assert len(self.lm.layers) == 36 and len(self.vi.blocks) == 32
        assert self.model.config.image_token_id == IMAGE and set(self.model.generation_config.eos_token_id) == EOS
        assert all(x.dtype == torch.bfloat16 and x.device == self.device for x in self.model.parameters())
        assert all(type(b.attn).__name__ == 'Qwen2_5_VLVisionSdpaAttention' for b in self.vi.blocks)
        assert all(type(b.self_attn).__name__ == 'Qwen2_5_VLSdpaAttention' for b in self.lm.layers)
        assert not getattr(type(self.proc), '_fourier_compressor_patched', False)
        if group == 'fourier':
            _, _, rev = load_upstream(cfg['upstream'])
            assert rev == cfg['revisions']['compressor']
            from fourier_compressor.integrations.qwen_vl.helpers import compress_one_image, compress_visual_output
            self.crop, self.official = compress_one_image, compress_visual_output
        else:
            from selector import VisionSelector
            self.head = VisionSelector(Path(cfg['head']), self.device)
            select.R = Path(cfg['root'])
        self.grid = torch.tensor([[1, 48, 48]], device=self.device)

    def encode(self, px):
        rows = self.vi(px, self.grid.clone())
        assert rows.shape == (576, 2048) and rows.dtype == torch.bfloat16
        variants = {'V': rows}
        picks = {'V': None}
        if self.group == 'fourier':
            variants['F'], shape = self.crop(rows, self.grid[0], ratio=2/3, norm='ortho')
            assert shape == (16, 16)
            picks['F'] = None
        else:
            picks['D'] = divprune(rows)
            picks['S'] = ordered_indices(self.head.select(px, self.grid.clone(), rows).cpu().numpy()).tolist()
            for m in ('D', 'S'):
                variants[m] = rows.index_select(0, torch.tensor(picks[m], device=self.device))
        return variants, picks

    def vision(self, im, smoke):
        batch = self.proc.image_processor(images=[im], return_tensors='pt')
        assert batch['image_grid_thw'].tolist() == [[1, 48, 48]]
        pixels = batch['pixel_values'].to(torch.bfloat16)
        px = pixels.to(self.device)
        variants, picks = self.encode(px)
        if smoke:
            fresh, direct = self.encode(px)
            assert direct == picks and all(torch.equal(fresh[m], x) for m, x in variants.items())
            assert all(torch.isfinite(x).all() for x in variants.values())
            if 'F' in variants:
                grid = self.grid.clone()
                output = self.official(fresh['V'], grid, ratio=2/3, norm='ortho')
                assert torch.equal(output, variants['F']) and grid.tolist() == [[1, 32, 32]]
        return dict(features=variants, picks=picks, pixels=tensor_hash(pixels),
                    hashes={m: tensor_hash(x) for m, x in variants.items()}, image=im)

    def template(self, images, prompt, smoke):
        from data import messages
        dual = len(images) == 2
        turns = messages(dual, images[0]['image'] if dual else None, images[-1]['image'], prompt)
        text = self.proc.apply_chat_template(turns, tokenize=False, add_generation_prompt=True,
                                             add_vision_id=dual)
        tokens = self.tok.encode(text, add_special_tokens=False)
        assert tokens.count(IMAGE) == len(images)
        if smoke:
            batch = self.proc(text=[text], images=[v['image'] for v in images], return_tensors='pt')
            assert batch['image_grid_thw'].tolist() == [[1,48,48]] * len(images)
            assert batch['input_ids'][0].tolist() == layout(tokens, ['V']*len(images), [None]*len(images))[0]
            px = batch['pixel_values'].to(torch.bfloat16).chunk(len(images))
            assert [tensor_hash(p) for p in px] == [v['pixels'] for v in images]
        return tokens, hashlib.sha256(text.encode()).hexdigest()

    def answer(self, images, template, arm, question, smoke):
        from data import parse
        start = time.monotonic()
        tokens, h = template
        paths = modes(arm)
        picks = [v['picks'][m] for v, m in zip(images, paths, strict=True)]
        ids, pos, spans, dense, kept = layout(tokens, paths, picks)
        visual = [v['features'][m] for v, m in zip(images, paths)]
        counts = [len(x) for x in visual]
        n = len(ids)
        assert n == len(tokens) - len(images) + sum(counts)
        if smoke:
            grid = torch.tensor([[1,32,32] if m=='F' else [1,48,48] for m in paths])
            original = torch.tensor([dense])
            expected, _ = self.model.get_rope_index(original, image_grid_thw=grid,
                                                     attention_mask=torch.ones_like(original))
            assert torch.equal(pos, expected[:, :, kept]) and original[0, kept].tolist() == ids
        x = self.model.get_input_embeddings()(torch.tensor([ids], device=self.device))
        for (a, b), rows in zip(spans, visual, strict=True):
            assert b-a == len(rows)
            x[0,a:b] = rows
        p = pos.to(self.device)
        mask = torch.ones((1,n), dtype=torch.long, device=self.device)
        cache = self.q._new_dynamic_cache(self.lm.config)
        seen = []
        def first(layer, args, kwargs):
            seen.append(args[0].shape[1])
            if smoke:
                assert all(torch.equal(args[0][0,a:b], r) for (a,b), r in zip(spans, visual))
                rot = self.lm.rotary_emb(x, expected[:, :, kept].to(self.device))
                assert all(torch.equal(u,v) for u,v in zip(rot, kwargs['position_embeddings']))
        handle = self.lm.layers[0].register_forward_pre_hook(first, with_kwargs=True)
        try:
            hidden = masked_forward(self.q, self.lm, x, p, mask, cache, 0, 36)
        finally:
            handle.remove()
        assert seen == [n] and len(cache.key_cache) == len(cache.value_cache) == 36
        assert all(k.shape == v.shape == (1,2,n,128) for k,v in zip(cache.key_cache,cache.value_cache))
        first_logits = self.model.lm_head(self.lm.norm(hidden[:, -1:, :]))[0,-1]
        token = first_logits.argmax()
        out = [int(token)]
        assert torch.isfinite(first_logits).all()
        while len(out) < 8 and out[-1] not in EOS:
            emb = self.model.get_input_embeddings()(token.view(1,1))
            mask = torch.cat([mask, mask.new_ones((1,1))], dim=1)
            dec = self.q._decode_step_position_ids(int(pos[0,0,-1]), len(out)-1, self.device)
            result = self.model(inputs_embeds=emb, attention_mask=mask, position_ids=dec,
                                past_key_values=cache, use_cache=True,
                                cache_position=torch.tensor([mask.shape[1]-1], device=self.device))
            token = result.logits[0,-1].argmax()
            out.append(int(token))
        end = n + len(out)-1
        assert all(k.size(-2) == v.size(-2) == end for k,v in zip(cache.key_cache,cache.value_cache))
        raw = self.tok.decode(out, skip_special_tokens=True)
        record = dict(id=question['id'], arm=arm, raw_response=raw, generated_ids=out,
                      parsed=parse(raw,question['options']), stop='eos' if out[-1] in EOS else 'limit',
                      status='ok', rows=counts, spans=spans, length=seen[0], text_n=len(tokens)-len(images),
                      cache_end=end, prompt_hash=h, position_hash=tensor_hash(pos),
                      pixels=[v['pixels'] for v in images], selected=picks,
                      visual_hashes=[v['hashes'][m] for v,m in zip(images,paths)],
                      seconds=time.monotonic()-start)
        if smoke:
            record.update(first_hash=tensor_hash(first_logits), inputs=ids, positions=pos[:,0].tolist())
        return record

    @torch.inference_mode()
    def run_image(self, row, smoke=False):
        start = time.monotonic()
        images = [self.vision(load_rgb(row[k],row[s]),smoke)
                  for k,s in [('reference','reference_sha256'),('image','sha256')]]
        visual_seconds = time.monotonic()-start
        records = []
        for qi, q in enumerate(row['questions']):
            templates = {j:self.template(images[-j:],q['prompt'],smoke) for j in (1,2)}
            for arm in ARMS[self.group]:
                j = len(modes(arm))
                r = self.answer(images[-j:],templates[j],arm,q,smoke)
                if smoke and qi == 0:
                    direct = [self.vision(v['image'],False) for v in images[-j:]]
                    check = self.answer(direct,self.template(direct,q['prompt'],True),arm,q,True)
                    assert all(r[k]==check[k] for k in r if k!='seconds')
                    r['direct_exact'] = True
                r.update(image_id=row['id'], visual_seconds_shared=visual_seconds)
                records.append(r)
        return records

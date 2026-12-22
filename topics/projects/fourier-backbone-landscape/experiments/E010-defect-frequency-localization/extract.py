"""One frozen vision model per process. First two images double as the smoke test."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, CLIPVisionModel, Dinov2Model

from frequency import basis, response
from prepare import digest


def load(name, path, device='cuda'):
    cls = Dinov2Model if name == 'DINO' else CLIPVisionModel
    model, info = cls.from_pretrained(path, local_files_only=True, output_loading_info=True,
                                      attn_implementation='eager', torch_dtype=torch.float32)
    assert not any(info[k] for k in ('missing_keys', 'mismatched_keys', 'error_msgs')), info
    assert not any('vision_model.' in k for k in info['unexpected_keys'])
    print(cls.__name__, 'unused keys', len(info['unexpected_keys']), 'missing/mismatched=0')
    model.eval().requires_grad_(False).to(device)
    processor = AutoImageProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
    print(processor)
    return model, processor


def trace(model, dino, saved):
    trunk = model if dino else model.vision_model
    layers = trunk.encoder.layer if dino else trunk.encoder.layers
    assert len(layers) == 24
    emb = trunk.embeddings
    conv = emb.patch_embeddings.projection if dino else emb.patch_embedding
    assert conv.stride == conv.kernel_size == (14, 14)
    def capture(key):
        def hook(module, args, out):
            saved[key] = out
        return hook
    layers[23].register_forward_hook(capture('last'))
    return [conv.register_forward_hook(capture('conv')), emb.register_forward_hook(capture('emb'))]


def verify(model, dino, saved, result):
    conv, embedded, last = saved['conv'], saved['emb'], saved['last'][0]
    assert conv.shape[1:] == (1024, 24, 24)
    patches = conv.permute(0, 2, 3, 1).reshape(-1, 576, 1024)
    if dino:
        pos = model.embeddings.position_embeddings[:, 1:]
        assert pos.shape[1] == 37**2
        pos = torch.nn.functional.interpolate(pos.transpose(1, 2).reshape(1, 1024, 37, 37),
                                              size=(24, 24), mode='bicubic', align_corners=False)
        pos = pos.flatten(2).transpose(1, 2)
        torch.testing.assert_close(model.layernorm(last), result.last_hidden_state)
    else:
        pos = model.vision_model.embeddings.position_embedding.weight[None, 1:]
        assert pos.shape[1] == 24**2
        assert torch.equal(last, result.last_hidden_state)
    torch.testing.assert_close(patches + pos, embedded[:, 1:])
    print('position and row order passed', tuple(conv.shape), tuple(last.shape), last.dtype)


def read_image(row):
    with Image.open(row['image_path']) as im:
        return im.convert('RGB').resize((336, 336), Image.Resampling.BICUBIC)


def validate(file, ids):
    with np.load(file) as data:
        assert data['ids'].tolist() == ids
        maps = data['maps']
        assert maps.shape == (len(ids), 5, 24, 24) and maps.dtype == np.float32
        assert np.isfinite(maps).all() and (maps >= 0).all()


@torch.inference_mode()
def run(root, rank, world):
    assert world % 2 == 0 and 0 <= rank < world
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print('rank, device', rank, os.environ.get('CUDA_VISIBLE_DEVICES'), torch.cuda.get_device_name())
    cfg = json.loads((root / 'config.json').read_text())
    assert digest(root / 'inputs.json') == cfg['inputs_sha256']
    rows = json.loads((root / 'inputs.json').read_text())
    name = ('DINO', 'CLIP')[rank % 2]
    samples = rows[rank//2::world//2]
    smoke = [next(s for s in samples if s['dataset'] == ds) for ds in ('VisA', 'MVTec')]
    main = [s for s in samples if s not in smoke]
    batch = cfg['batch']
    groups = [smoke] + [main[i:i+batch] for i in range(0, len(main), batch)]
    model, processor = load(name, cfg['assets'][name]['path'])
    saved = {}
    hooks = trace(model, name == 'DINO', saved)
    c, masks = basis('cuda')
    folder = root / 'output'
    files = {}
    for i, chunk in enumerate(groups):
        assert not (root / 'abort').exists()
        ids = [s['id'] for s in chunk]
        file = folder / f'{name}-{rank}-{i:03d}.npz'
        if not file.exists():
            images = [read_image(s) for s in chunk]
            pixels = processor(images=images, do_center_crop=False, do_resize=False,
                               return_tensors='pt').pixel_values
            assert pixels.shape == (len(ids), 3, 336, 336)
            if i == 0:
                rgb = np.asarray(images[0]) / 255.
                ref = (rgb - processor.image_mean) / processor.image_std
                np.testing.assert_allclose(pixels[0].numpy(), ref.transpose(2, 0, 1), atol=1e-6)
            saved.clear()
            result = model(pixel_values=pixels.cuda())
            last = saved['last'][0]
            assert last.shape == (len(ids), 577, 1024) and last.dtype == torch.float32
            if i == 0:
                verify(model, name == 'DINO', saved, result)
            x = last[:, 1:].transpose(1, 2).reshape(len(ids), 1024, 24, 24).contiguous()
            maps = response(x, c, masks, check=(i == 0)).cpu().numpy()
            tmp = file.with_suffix('.part.npz')
            np.savez(tmp, ids=ids, maps=maps, **({'features': x.cpu().numpy()} if i == 0 else {}))
            validate(tmp, ids)
            tmp.replace(file)
        validate(file, ids)
        files[file.name] = digest(file)
        if i == 0:
            for h in hooks:
                h.remove()
            subprocess.run([os.environ['E010_ANALYSIS'], str(Path(__file__).with_name('preflight.py')),
                            str(file)], check=True)
            print('smoke passed', ids)
            (folder / f'ready{rank}').touch()
            deadline = time.monotonic() + 900
            while not all((folder / f'ready{j}').exists() for j in range(world)):
                assert time.monotonic() < deadline and not (root / 'abort').exists()
                time.sleep(.25)
        if i % 5 == 0:
            print(time.time(), 'verified batches', i+1, '/', len(groups))
    print('complete', len(samples), 'peak bytes allocated', torch.cuda.max_memory_allocated())
    (folder / f'done{rank}').write_text(json.dumps(files, indent=2))


if __name__ == '__main__':
    run(Path(os.environ['R']), int(sys.argv[1]), int(sys.argv[2]))

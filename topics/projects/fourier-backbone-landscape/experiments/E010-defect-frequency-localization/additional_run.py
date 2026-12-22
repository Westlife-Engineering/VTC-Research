"""Work-stealing batch queue for the local extension, shared by idle GPU and CPU workers."""
import fcntl
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch

from extract import load, trace, verify, validate
from extension import DS, read
from prepare import digest
from frequency import basis, response


def image(row):
    data = read(row['image_path'])
    assert sha256(data).hexdigest() == row['sha256']
    with Image.open(BytesIO(data)) as im:
        return im.convert('RGB').resize((336, 336), Image.Resampling.BICUBIC)


def batches(rows, batch):
    first = [next(i for i, r in enumerate(rows) if r['dataset'] == ds) for ds in DS]
    remaining = [r for i, r in enumerate(rows) if i not in first]
    return [[rows[i] for i in first]] + [remaining[i:i+batch] for i in range(0, len(remaining), batch)]


def forward(model, processor, saved, images, name, device, c, masks, check):
    pixels = processor(images=images, do_center_crop=False, do_resize=False,
                       return_tensors='pt').pixel_values
    assert pixels.shape == (len(images), 3, 336, 336)
    saved.clear()
    result = model(pixel_values=pixels.to(device))
    if check:
        verify(model, name == 'DINO', saved, result)
    last = saved['last'][0]
    assert last.shape == (len(images), 577, 1024) and last.dtype == torch.float32
    x = last[:, 1:].transpose(1, 2).reshape(len(images), 1024, 24, 24).contiguous()
    maps = response(x, c, masks, check=check).cpu().numpy()
    return maps, x.cpu().numpy() if check else None


@torch.inference_mode()
def worker(root, device, worker_id):
    print(time.time(), worker_id, os.getpid(), device, os.environ.get('CUDA_VISIBLE_DEVICES'),
          torch.get_num_threads())
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = json.loads((root / 'config.json').read_text())
    assert digest(root / 'inputs.json') == cfg['inputs_sha256']
    rows = json.loads((root / 'inputs.json').read_text())
    queue = batches(rows, cfg['batch'])
    folder = root / 'output'
    c, masks = basis(device)
    models = {}
    checked = set()
    visited = set()
    while not (root / 'finished').exists():
        assert not (root / 'abort').exists()
        pending = False
        for i, chunk in enumerate(queue):
            if i in visited:
                continue
            done = folder / f'batch-{i:05d}.json'
            if done.exists():
                visited.add(i)
                continue
            pending = True
            with (root / 'locks' / str(i)).open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    if i == 0:
                        break
                    continue
                if done.exists():
                    continue
                print(time.time(), 'claim', i)
                images = [image(s) for s in chunk]
                ids = [s['id'] for s in chunk]
                files = {}
                for name in ('DINO', 'CLIP'):
                    path = folder / f'{name}-{i:05d}.npz'
                    if not path.exists():
                        if name not in models:
                            model, proc = load(name, cfg['assets'][name]['path'], device)
                            saved = {}
                            models[name] = (model, proc, saved, trace(model, name == 'DINO', saved))
                        model, proc, saved, hooks = models[name]
                        check = name not in checked
                        maps, features = forward(model, proc, saved, images, name, device, c, masks, check)
                        temp = path.with_suffix('.part.npz')
                        np.savez(temp, ids=ids, maps=maps, worker=worker_id,
                                 **({'features': features} if check else {}))
                        validate(temp, ids)
                        if check:
                            subprocess.run([os.environ['E010_ANALYSIS'],
                                            str(Path(__file__).with_name('preflight.py')), str(temp)], check=True)
                            for h in hooks:
                                h.remove()
                            checked.add(name)
                        temp.replace(path)
                    validate(path, ids)
                    files[path.name] = digest(path)
                tmp = done.with_suffix('.tmp')
                tmp.write_text(json.dumps(dict(worker=worker_id, files=files)))
                tmp.replace(done)
                visited.add(i)
                print(time.time(), 'done', i)
            if (root / 'abort').exists():
                raise RuntimeError('aborted')
        if not pending:
            (root / 'finished').touch()
            break
        time.sleep(.5)
    print(time.time(), 'complete', len(queue))


if __name__ == '__main__':
    worker(Path(os.environ['R']), *sys.argv[1:])

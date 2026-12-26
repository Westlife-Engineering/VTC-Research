"""Compare the real pinned BF16 vision tower with and without its batch axis."""
import json
import os

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from fad.assets import MODEL
from fad.model import Vision, match
from fad.protocol import LAYERS
from fad.sdpa import enable_batch_axis


if __name__ == '__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU only')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    rng = np.random.default_rng(42)
    query = rng.integers(0, 256, (85, 141, 3), dtype=np.uint8)
    support = rng.integers(0, 256, (53, 117, 3), dtype=np.uint8)
    vision = Vision(MODEL, device='cpu')
    with sdpa_kernel(SDPBackend.MATH):
        normal = vision.encode(support, 'N', LAYERS)
        before = vision.encode(query, 'N', LAYERS)
        assert enable_batch_axis(vision.tower) == 32
        after = vision.encode(query, 'N', LAYERS)
        ref_after = vision.encode(support, 'N', LAYERS)
    for a,b in ((normal,ref_after),(before,after)):
        for k in LAYERS:
            torch.testing.assert_close(a.layers[k],b.layers[k],atol=0,rtol=0)
    scores = match(before,normal)
    for k,(grid,score,peak) in match(after,ref_after).items():
        np.testing.assert_array_equal(grid, scores[k][0])
        assert 0 <= score <= peak <= 2 and (score,peak) == scores[k][1:]
        print(json.dumps(dict(layer=k,shape=grid.shape,abs_diff=0)), flush=True)
    assert not torch.cuda.is_initialized()

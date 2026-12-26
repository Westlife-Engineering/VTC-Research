"""Optional installation check. Random RGB only, no experiment data or CUDA."""
import json
import os
import resource
import time
from contextlib import contextmanager

import numpy as np
import torch

from fad.assets import MODEL
from fad.model import Language


if __name__ == '__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Hide all GPUs before running')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    rng = np.random.default_rng(42)
    query = rng.integers(0, 256, (240, 960, 3), dtype=np.uint8)
    reference = rng.integers(0, 256, query.shape, dtype=np.uint8)
    # CPU FP32 avoids BF16 emulation on the Rome host. This check has no quality or timing interpretation.
    model = Language(MODEL, device='cpu', dtype=torch.float32)
    print('loaded', MODEL, model.device, model.dtype, flush=True)
    pre = model.precheck(query, reference, 'L')
    assert pre['image_rows'] == [576, 256]

    @contextmanager
    def stage(key):
        t = time.monotonic()
        yield
        print(key, round(time.monotonic() - t, 3), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)

    first = model.first(query, reference, 'L', stage=stage)
    print(json.dumps(first, allow_nan=False), flush=True)
    answer = model.generate(query, reference, 'L', stage=stage)
    print(json.dumps(answer, allow_nan=False), flush=True)
    assert first['prompt_tokens'] == answer['prompt_tokens'] == len(pre['input_ids'])
    assert not torch.cuda.is_initialized()
    print('CPU synthetic language integration passed')

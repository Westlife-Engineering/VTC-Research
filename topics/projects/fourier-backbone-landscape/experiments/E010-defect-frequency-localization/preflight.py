import os
from pathlib import Path
import sys

import numpy as np


def geometry():
    from prepare import project
    for h, w in [(48, 72), (49, 97), (11, 23), (1168, 1284)]:
        for yy, xx in [(0, 0), (h-1, w-1), (h//2, w//3), (slice(None), w//2),
                       (h//2, slice(None)), (slice(6, 8), slice(15, 18))]:
            m = np.zeros((h, w), bool)
            m[yy, xx] = True
            expected = np.zeros((24, 24), bool)
            for y, x in zip(*m.nonzero()):
                rows = [i for i in range(24) if y*24 < (i+1)*h and (y+1)*24 > i*h]
                cols = [i for i in range(24) if x*24 < (i+1)*w and (x+1)*24 > i*w]
                expected[np.ix_(rows, cols)] = True
            np.testing.assert_array_equal(project(m), expected)
    print('geometry passed')


def synthetic():
    import torch
    from frequency import basis, components, response
    c, masks = basis('cpu')
    counts = masks.sum((1, 2)).tolist()
    assert counts == [24, 75, 125, 175, 176]
    assert masks.sum(0).max() == 1 and not masks[:, 0, 0].any()
    torch.testing.assert_close(c @ c.T, torch.eye(24), atol=5e-7, rtol=0)
    dc = response(torch.ones(1, 3, 24, 24), c, masks).abs().max()
    assert dc < 1e-6
    bases = torch.einsum('uy,vx->uvyx', c, c).reshape(576, 1, 24, 24)
    err = max((y - bases*m.reshape(-1, 1, 1, 1)).abs().max().item()
              for y, m in zip(components(bases, c, masks), masks))
    assert err < 1e-6
    print('counts', counts, 'DC max', float(dc), 'all 576 bases max error', err)
    torch.manual_seed(42)
    response(torch.randn(2, 1024, 24, 24), c, masks, True)


def reference(path):
    from scipy.fft import dctn, idctn
    with np.load(path) as f:
        coeff = dctn(f['features'].astype(float), axes=(-2, -1), norm='ortho')
        ref = []
        for lo, hi in [(1, 5), (5, 10), (10, 15), (15, 20), (20, 24)]:
            band = np.zeros_like(coeff)
            band[..., :hi, :hi] = coeff[..., :hi, :hi]
            band[..., :lo, :lo] = 0
            y = idctn(band, axes=(-2, -1), norm='ortho')
            ref.append(np.sqrt(np.mean(y*y, axis=1)))
        ref = np.stack(ref, axis=1)
        diff = np.abs(f['maps'] - ref)
        print(path.name, 'scipy f64 max abs, relative', diff.max(), (diff / ref).max())
        np.testing.assert_allclose(f['maps'], ref, atol=2e-6, rtol=2e-5)


if __name__ == '__main__':
    if sys.argv[1] == 'geometry':
        geometry()
    elif sys.argv[1] == 'synthetic':
        synthetic()
    else:
        reference(Path(sys.argv[1]))

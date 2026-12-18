"""Reversible P16 diagnostics for D1. Rebuild all 192 decisions without GPU features."""
import base64
from hashlib import sha256

import numpy as np
import routes
from common6 import require
from contract6 import unpack

COUNTS = (5, 10)
SIZES = {'gram': ('<f4', (576, 576)), 'indices': ('<i8', (576, 20)),
         'nearest': ('<f4', (576, 20)),
         **{f'residual_{k}': ('<f4', (576, 576)) for k in COUNTS}}


def encode(key, matrix):
    array = np.ascontiguousarray(matrix)
    require((array.dtype.str, array.shape) == SIZES[key] and np.isfinite(array).all(),
            f'invalid D1 matrix {key}')
    return dict(data=base64.b64encode(memoryview(array)).decode('ascii'),
                sha256=sha256(memoryview(array)).hexdigest())


def decode(key, record):
    raw = base64.b64decode(record['data'], validate=True)
    kind, shape = SIZES[key]
    require(sha256(raw).hexdigest() == record['sha256'] and
            len(raw) == np.prod(shape) * np.dtype(kind).itemsize, f'D1 payload {key}')
    array = np.frombuffer(raw, dtype=kind).reshape(shape)
    require(np.isfinite(array).all(), f'nonfinite D1 payload {key}')
    return array


def capture(unit, bank, gram, idx, dist):
    # Recompute on the same device. Prefixes are gathered from the exact stable 1024-NN result.
    nearest = dist[:, :20].cpu().numpy()
    ids = idx[:, :20].cpu().numpy()
    mats = dict(gram=gram.cpu().numpy(), indices=ids, nearest=nearest)
    res = routes._d1_distances(unit, bank, ids, set(COUNTS), nearest)
    mats.update({f'residual_{k}': res[k][0] for k in COUNTS})
    return {name: encode(name, mats[name]) for name in SIZES}


def arrays(evidence, n_images):
    data = evidence['d1']
    require(set(data) == set(SIZES) and data['gram']['sha256'] == evidence['gram'],
            'D1 evidence or Gram hash')
    tables = {name: decode(name, data[name]) for name in SIZES}
    ids, values = tables['indices'], tables['nearest']
    ties = values[:, 1:] == values[:, :-1]
    a0 = unpack(evidence['maps']['a0'])
    require(n_images in (11, 31) and ids.min() >= 0 and ids.max() < 576 * n_images
            and np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
            and np.all((values >= 0) & (values <= 2))
            and np.all(np.diff(values, axis=1) >= 0)
            and not np.any(ties & (ids[:, 1:] < ids[:, :-1]))
            and np.array_equal(a0, values[:, 0]), 'D1 neighbor identity, sort or A0')
    require(float(np.max(np.abs(tables['gram']))) <= 1.0001 and
            all(np.min(tables[f'residual_{k}']) >= -.0001 and
                np.max(tables[f'residual_{k}']) <= 2.0001 for k in COUNTS), 'D1 cosine range')
    return tables


def verify(evidence, n_images, orders, checks):
    tables = arrays(evidence, n_images)
    gram = tables['gram']
    distance = np.float32(1) - gram
    a0 = unpack(evidence['maps']['a0'])
    require(a0.dtype == np.float32, 'D1 requires original FP32 anomaly')
    for k in (0, *COUNTS):
        arm = f'D1_neighbors_{k}' if k else 'ST'
        residual = tables[f'residual_{k}'] if k else None
        order, _, count, _ = routes._trajectory(gram, distance, a0, k=192, residual=residual)
        require(order.tolist() == orders[arm] and
                (not k or checks[arm]['rank_scale_fallback_steps'] == count),
                f'D1 reconstruction {arm}')

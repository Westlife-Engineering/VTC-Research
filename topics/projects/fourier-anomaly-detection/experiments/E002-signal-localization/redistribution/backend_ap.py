"""Independent, native-resolution FP32 AP replay before scratch deletion."""
from __future__ import annotations

import hashlib
import math

import numpy as np


def exact_ap(scores, positives):
    """Sort one category in-place and count every pixel at each positive score.

    No CUB keys, score quantization or per-image averaging. NumPy compares
    floating-point values directly, including both signs of zero as one tie.
    """
    if not 0 < positives.size < scores.size:
        raise ValueError('AP requires both foreground and background')
    levels, count = np.unique(positives, return_counts=True)
    scores.sort()
    recalled = count[::-1].cumsum(dtype=np.int64)[::-1]
    retrieved = scores.size - scores.searchsorted(levels, side='left')
    if np.any(retrieved < recalled):
        raise ValueError('positive ranks exceed all-pixel ranks')
    terms = (count.astype(np.float64) * recalled) / retrieved
    return dict(ap=math.fsum(terms) / positives.size, positive_levels=len(levels),
                tied_positive_levels=int((count > 1).sum()))


def native_maps(path, predictions, source, load_mask, size, name):
    """Rehash each sealed FP32 raster as read, retaining only one full CPU buffer."""
    w, h = size
    n = len(predictions) * w * h
    if path.stat().st_size != n * 4:
        raise ValueError('unexpected native map file length')
    scores = np.empty((len(predictions), h, w), dtype=np.float32)
    gt = hashlib.sha256()
    positives = []
    with path.open('rb') as stream:
        for image, pred in zip(scores, predictions, strict=True):
            uid = pred['uid']
            buf = memoryview(image).cast('B')
            if (stream.readinto(buf) != len(buf) or
                    hashlib.sha256(buf).hexdigest() != pred['methods'][name]['map_sha256']):
                raise ValueError(f'native map differs from seal: {uid}')
            if not np.isfinite(image).all() or image.min() < 0:
                raise ValueError('invalid score raster')
            row = source[uid]
            gt.update(f"{uid}/{row['mask_sha256']}/{row['mask_pixels']}\n".encode())
            if row['label']:
                mask = load_mask(row)
                assert mask.dtype == np.bool_ and mask.shape == image.shape
                assert mask.sum() == row['mask_pixels']
                positives.append(image[mask])
            else:
                assert row['mask_pixels'] == 0
    truth = np.concatenate(positives)
    return dict(n=len(scores), pixels=n, positive=len(truth), gt=gt.hexdigest(),
                **exact_ap(scores.ravel(), truth))

"""Offline §4.1 analysis only. This module is never imported by inference workers."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .geometry import geometry, prepare


def component_masks(mask):
    if mask.ndim != 2 or mask.dtype != bool:
        raise ValueError('expected a native binary mask')
    labels, n = ndi.label(mask, structure=np.ones((3, 3), bool))
    dy, dx = np.ogrid[-5:6, -5:6]
    disk = dx ** 2 + dy ** 2 <= 25
    regions = []
    h, w = mask.shape
    for i, (y, x) in enumerate(ndi.find_objects(labels), 1):
        box = (slice(max(0, y.start-5), min(h, y.stop+5)), slice(max(0, x.start-5), min(w, x.stop+5)))
        obj = labels[box] == i
        ring = ndi.binary_dilation(obj, structure=disk) & ~mask[box]
        info = dict(component=i, area=int(obj.sum()), short_side=min(x.stop-x.start, y.stop-y.start),
                    bbox_xyxy=[x.start, y.start, x.stop, y.stop], ring_pixels=int(ring.sum()),
                    touches_edge=bool(x.start == 0 or y.start == 0 or x.stop == w or y.stop == h))
        regions.append((box, obj, ring, info))
    if len(regions) != n:
        raise ValueError('Missing component')
    return Image.fromarray(labels.astype(np.int32, copy=False)), regions


def contrast(rgb, region):
    box, obj, ring, info = region
    if not info['ring_pixels']:
        return None
    crop = rgb[box]
    return float(np.linalg.norm(crop[obj].mean(axis=0) - crop[ring].mean(axis=0)))


def inspect(rgb, mask, arms):
    if mask.shape != rgb.size[::-1]:
        raise ValueError('Label and image must share source coordinates')
    ids, regions = component_masks(mask)
    source = np.asarray(rgb)
    result = [dict(**reg[-1], source_contrast=contrast(source, reg), arms={}) for reg in regions]
    for arm in arms:
        canvas, g = prepare(rgb, arm)
        size = g.effective_width, g.effective_height
        effective = canvas.crop((0, 0, *size))
        restored = np.asarray(effective.resize(rgb.size, Image.Resampling.BICUBIC))
        raster = ids
        if arm == 'U':
            m = geometry(*rgb.size, 'M')
            raster = raster.resize((m.effective_width, m.effective_height), Image.Resampling.NEAREST)
        raster = raster.resize(size, Image.Resampling.NEAREST)
        counts = np.bincount(np.asarray(raster).ravel(), minlength=len(regions)+1)
        for i, region in enumerate(regions, 1):
            after = contrast(restored, region)
            before = result[i-1]['source_contrast']
            result[i-1]['arms'][arm] = dict(pixels=int(counts[i]), vanished=bool(counts[i] == 0),
                                            contrast=after, delta=None if before is None else after-before)
    return result

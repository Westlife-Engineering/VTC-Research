"""Native-coordinate descriptors for post-seal analysis only."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def describe(mask: np.ndarray) -> list[dict]:
    """One record per component, indexed exactly as signalops.score.components.

    Caller selects the tiny stratum at image level. No per-component size cut.
    A native mask must have foreground and use Boolean H×W coordinates.
    """
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError("expected a two-dimensional boolean mask")
    if not mask.any():
        raise ValueError("expected nonempty foreground")
    h, w = mask.shape
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    records = []
    for component, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
        part = labels[ys, xs] == component
        short, long = sorted((ys.stop-ys.start, xs.stop-xs.start))
        distance = ndimage.distance_transform_edt(np.pad(part, 1))
        records.append(dict(component=component, pixels=int(part.sum()), aspect=long/short,
                            edge=int(xs.start == 0 or ys.start == 0 or xs.stop == w or ys.stop == h),
                            thickness=float(2*distance.max()-1),
                            shape="elongated" if long >= 3*short else "compact"))
    return records


def texture(image: np.ndarray) -> float:
    """Normalized squared luminance differences, in [0,1], on the full RGB grid.

    Each horizontal or vertical pair contributes once. There is no wrapping.
    The common factor 1/1000 in luminance cancels. FP64 integer coefficients
    keep exactly equal luminances equal even when the RGB tuples differ.
    """
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or not image.size):
        raise ValueError("expected a nonempty uint8 RGB array with shape H×W×3")
    y = np.multiply(image[..., 0], 299, dtype=np.float64)
    y += np.multiply(image[..., 1], 587, dtype=np.float64)
    y += np.multiply(image[..., 2], 114, dtype=np.float64)
    if y.max() == y.min():
        return 0.0
    energy = 0.0
    for axis in (0, 1):
        diff = np.diff(y, axis=axis)
        energy += np.square(diff, out=diff).sum()
        del diff
    y -= y.mean()
    variation = np.square(y, out=y).sum()
    return float(energy / (8*variation))

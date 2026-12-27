"""OW. FP16 payloads for a 14 x 14 grid of merger outputs."""
import numpy as np

GRID = np.arange(196).reshape(7, 2, 7, 2).transpose(0, 2, 1, 3).reshape(49, 4)
EXPAND = np.argsort(GRID.ravel()) // 4
ARMS = ("full", "mean", "repeat", "dct", "rank")


def fixed_basis():
    """Lowest 7 x 7 orthonormal cosine modes, generated without the image."""
    a = np.cos(np.pi / 14 * (np.arange(14)[:, None] + .5) * np.arange(7)) / np.sqrt(7)
    a[:, 0] /= np.sqrt(2)
    return np.kron(a, a)


def encode(x):
    assert x.ndim == 2 and len(x) == 196 and x.dtype == np.float16 and np.isfinite(x).all()
    y = x.astype(np.float64)
    r = 49 * x.shape[1] // sum(x.shape)
    energy, u = np.linalg.eigh(y @ y.T)
    spatial = u[:, -r:]
    channels = spatial.T @ y
    mean = x[GRID].mean(1, dtype=np.float32).astype(np.float16)
    code = dict(full=(x,), mean=(mean,), repeat=(mean,),
                dct=((fixed_basis().T @ y).astype(np.float16),),
                rank=(spatial.astype(np.float16), channels.astype(np.float16)))
    return code, float(energy[:-r].sum() / energy.sum())


def decode(arm, payload):
    assert all(a.dtype == np.float16 and np.isfinite(a).all() for a in payload)
    if arm in ("mean", "full"):
        x, = payload
        return x
    if arm == "repeat":
        x, = payload
        return x[EXPAND]
    if arm == "dct":
        x, = payload
        return (fixed_basis() @ x.astype(np.float64)).astype(np.float16)
    assert arm == "rank"
    u, v = payload
    return (u.astype(np.float64) @ v.astype(np.float64)).astype(np.float16)


def distortion(x, z):
    """Squared relative Frobenius error, measured on the original spatial grid."""
    if len(z) == 49:
        z = z[EXPAND]
    assert x.shape == z.shape and np.isfinite(z).all()
    y = x.astype(np.float64)
    return float(np.square(y - z).sum() / np.square(y).sum())

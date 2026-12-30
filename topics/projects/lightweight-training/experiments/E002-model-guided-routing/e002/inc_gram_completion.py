"""B10 minimum-norm centered PSD completion from just 12 squared lengths.

For C = {G PSD, G 1 = 0}, minimize ||G||_F^2 / 2 over C with diag(G)=d.
The Lagrangian with multiplier y for d - diag(G) has the unique minimizer
P_C(diag(y)). Matching its diagonal therefore certifies global optimality.
"""
import numpy as np


_N = 12
_H = np.eye(_N) - 1. / _N
# Remove the fixed zero mode before differentiating the PSD projection.
_B = np.linalg.qr(_H[:, :-1])[0]
_MAX_ITER = 100
_TOL = 1e-9


def _real(x, shape):
    a = np.asarray(x)
    if a.shape != shape or a.dtype.kind not in "iuf":
        raise ValueError(f"expected real array of shape {shape}")
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite input")
    return a


def _diagonal(d):
    d = _real(d, (_N,))
    if np.any(d <= 0.):
        raise ValueError("expected positive squared lengths")
    # A centered realization is a closed polygon of the given side lengths.
    sides = np.sqrt(d / d.max())
    others = np.delete(sides, sides.argmax()).sum()
    if others < 1. - 8 * np.finfo(float).eps:
        raise ValueError("infeasible lengths: longest exceeds sum of others")
    return d


def certify(d, G, y):
    """Return dimensionless residuals. Accept iff all are <= 1e-9.

    Recompute the projection in full coordinates independently of the
    solver's reduced basis. Linear errors use ||d||_2, the absolute primal
    minus dual objective uses ||d||_2^2. Scale first for FP64 range.
    """
    d = _diagonal(d)
    scale = d.max()
    d = d / scale
    norm = np.linalg.norm(d)
    g = _real(G, (_N, _N)) / scale
    u = _real(y, (_N,)) / scale
    try:
        w, v = np.linalg.eigh(_H @ np.diag(u) @ _H)
        projected = (v * w.clip(min=0.)) @ v.T
        minimum = np.linalg.eigvalsh((g + g.T) * .5)[0]
    except np.linalg.LinAlgError as exc:
        raise ValueError("completion certification failed") from exc
    dual = u @ d - .5 * np.sum(projected ** 2)
    errors = dict(
        diag_rel=float(np.linalg.norm(g.diagonal() - d) / norm),
        center_rel=float(np.linalg.norm(g.sum(axis=1)) / norm),
        symmetry_rel=float(np.linalg.norm(g - g.T) / norm),
        psd_rel=float(max(0., -minimum) / norm),
        projection_rel=float(np.linalg.norm(g - projected) / norm),
        gap_rel=float(abs(.5 * np.sum(g ** 2) - dual) / (norm ** 2)),
    )
    if not np.isfinite(list(errors.values())).all():
        raise ValueError("nonfinite completion certificate")
    return errors


def _project(y):
    w, v = np.linalg.eigh(_B.T @ (y[:, None] * _B))
    q = _B @ v
    g = (q * w.clip(min=0.)) @ q.T
    return (g + g.T) * .5, w, q


def _jacobian(w, q):
    # Spectral derivative of t -> max(t, 0). The mixed-sign divided
    # difference is positive / (positive + |negative|).
    pos = w.clip(min=0.)
    neg = (-w).clip(min=0.)
    a = pos[:, None] + pos
    b = neg[:, None] + neg
    weights = np.divide(a, a + b, out=np.zeros_like(a), where=a + b > 0.)
    products = (q[:, :, None] * q[:, None, :]).reshape(_N, -1)
    return (products * weights.ravel()) @ products.T


def solve(d):
    """Return (FP64 Gram, FP64 dual, number of dual updates) or raise ValueError."""
    d = _diagonal(d)
    scale = d.max()
    target = d / scale
    # B9 linear inverse. Keep its matrix if already PSD to roundoff.
    y = (target - target.sum() / (_N * (_N - 1))) / (1. - 2. / _N)
    try:
        g, w, q = _project(y)
        if w[0] >= -32 * np.finfo(float).eps:
            g = _H @ np.diag(y) @ _H
            g = (g + g.T) * .5
        for step in range(_MAX_ITER + 1):
            residual = target - g.diagonal()
            error = np.linalg.norm(residual)
            if error <= 1e-12 or step == _MAX_ITER:
                gram, dual = g * scale, y * scale
                errors = certify(d, gram, dual)
                if max(errors.values()) <= _TOL:
                    return gram, dual, step
                if step == _MAX_ITER:
                    raise ValueError(f"completion did not converge: {errors}")

            # Damped semismooth Newton for diag(P_C(diag(y))) = target.
            # A small ridge permits steps across changes in active rank.
            direction = np.linalg.solve(_jacobian(w, q) + 1e-10 * np.eye(_N), residual)
            for _ in range(40):
                candidate = _project(y + direction)
                if np.linalg.norm(target - candidate[0].diagonal()) < error:
                    y = y + direction
                    g, w, q = candidate
                    break
                direction *= .5
            else:
                # The negative dual objective has 1-Lipschitz gradient.
                y = y + residual
                g, w, q = _project(y)
    except np.linalg.LinAlgError as exc:
        raise ValueError("completion linear algebra failed") from exc

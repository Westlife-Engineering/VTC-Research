"""B9 fixed-size residual Gram packets for 12 query rows and 16 shared supports.

Only the support and the transmitted float32 mean determine the projection
basis. The complement used by the receiver is independent of the sender.
"""
import numpy as np
import torch


_N, _S, _D = 12, 16, 3584
_K = _S + 1
_PREFIX = _D + _N * _K
_TRI = np.tril_indices(_N)
_H = np.eye(_N) - 1. / _N


class Infeasible(ValueError):
    """The prescribed reconstruction is undefined. Do not replace the arm."""


def _rows(x, n):
    if (not isinstance(x, torch.Tensor) or x.device.type != "cpu"
            or x.dtype != torch.bfloat16 or x.shape != (n, _D)):
        raise ValueError(f"expected CPU BF16 [{n}, {_D}]")
    rows = x.detach().double().numpy()
    if not np.isfinite(rows).all():
        raise ValueError("nonfinite rows")
    return rows


def _basis(s, mean):
    vectors = np.vstack((_rows(s, _S), mean))
    basis, r = np.linalg.qr(vectors.T, mode="reduced")
    sv = np.linalg.svd(r, compute_uv=False)
    rank = int((sv > sv[0] * _D * np.finfo(np.float64).eps).sum())
    if rank != _K:
        raise Infeasible(f"shared rank {rank}, expected {_K}")
    return basis, float(sv[0] / sv[-1])


def encode(q, s, full=True):
    """Send little-endian float32 mean, row-major projection and triangle or diagonal."""
    rows = _rows(q, _N)
    mean = rows.mean(axis=0)
    basis, _ = _basis(s, mean.astype("<f4"))
    centered = rows - mean
    p = centered @ basis
    u = centered - p @ basis.T
    gram = u @ u.T
    tail = gram[_TRI] if full else gram.diagonal()
    with np.errstate(over="ignore"):
        data = np.concatenate((mean, p.ravel(), tail)).astype("<f4")
    if not np.isfinite(data).all():
        raise Infeasible("float32 packet overflow")
    return data.tobytes()


def _root(tail, full, complete=False):
    cert = {}
    if full:
        raw = np.empty((_N, _N))
        raw[_TRI] = raw[_TRI[::-1]] = tail
        scale = np.linalg.norm(raw)
    elif complete:
        from .inc_gram_completion import solve, certify
        raw, dual, it = solve(tail)
        errors = certify(tail,raw,dual)
        if max(errors.values())>1.e-9 or not np.isfinite(list(errors.values())).all():
            raise Infeasible("unsatisfied B10 optimality conditions")
        scale = np.linalg.norm(tail)
        cert = dict(iterations=it, **{"certificate_"+k:v for k,v in errors.items()})
    else:
        # Invert diag(H diag(x) H) = (1 - 2/n)x + sum(x)/n².
        raw = np.diag((tail - tail.sum() / (_N * (_N - 1))) / (1 - 2 / _N))
        scale = np.linalg.norm(tail)
    gram = _H @ raw @ _H
    gram = (gram + gram.T) * .5
    w, v = np.linalg.eigh(gram)
    # A float32 relative rounding error per entry is bounded in Frobenius
    # norm by eps32 * scale. H is contractive. Keep this bound scale-free.
    tol = float(np.finfo(np.float32).eps * scale)
    if w[0] < -tol:
        raise Infeasible(f"non-PSD residual Gram, min_eig={w[0]}, psd_tol={tol}")
    root = (v * np.sqrt(np.maximum(w, 0.))) @ v.T
    return root, gram, float(w[0]), tol, cert


def decode(packet, s, full=True, seed=42, complete=False):
    """Return CPU BF16 rows and JSON diagnostics, without access to original q.

    orth_error is the maximum absolute orthogonality defect of the combined
    basis. center_error and gram_error are maximum absolute defects before
    BF16 rounding for the query mean and the centered residual Gram.
    """
    size = 4 * (_PREFIX + (len(_TRI[0]) if full else _N))
    if not isinstance(packet, bytes) or len(packet) != size:
        raise ValueError(f"expected {size} bytes")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("expected a nonnegative integer seed")
    data = np.frombuffer(packet, dtype="<f4").astype(np.float64)
    if not np.isfinite(data).all():
        raise ValueError("nonfinite packet")
    mean = data[:_D]
    basis, condition = _basis(s, mean)
    p = data[_D:_PREFIX].reshape(_N, _K)
    p -= p.mean(axis=0)
    root, gram, minimum, tol, cert = _root(data[_PREFIX:], full, complete)

    r = np.random.default_rng(int(seed)).standard_normal((_N, _D))
    z = np.linalg.qr((r - (r @ basis) @ basis.T).T, mode="reduced")[0].T
    combined = np.vstack((basis.T, z))
    orth = np.abs(combined @ combined.T - np.eye(_K + _N)).max()
    if orth > 1e-10:
        raise Infeasible(f"orthogonality defect {orth}")
    residual = root @ z
    centered = p @ basis.T + residual
    centered -= centered.mean(axis=0)
    rows = centered + mean
    rounded = torch.from_numpy(rows).bfloat16()
    if not torch.isfinite(rounded).all():
        raise Infeasible("BF16 reconstruction overflow")
    residual -= residual.mean(axis=0)
    info = dict(**cert, bytes=size, seed=int(seed), full=bool(full), min_eig=minimum,
                psd_tol=tol, rank=_K, condition=condition, orth_error=float(orth),
                center_error=float(np.abs(rows.mean(axis=0) - mean).max()),
                gram_error=float(np.abs(residual @ residual.T - gram).max()))
    return rounded, info

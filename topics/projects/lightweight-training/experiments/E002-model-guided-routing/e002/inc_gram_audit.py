"""B9 CPU audit. Recover physical targets independently of the packet decoder."""
from collections.abc import Mapping

import numpy as np
from numpy.linalg import norm
import torch


_N, _W = 12, 3584
_PREFIX = _W + _N * 17
_LOWER = np.tril_indices(_N)
_OFF = ~np.eye(_N, dtype=bool)
_H = np.eye(_N) - 1 / _N


def _rows(x, n):
    if (not isinstance(x, torch.Tensor) or x.layout != torch.strided
            or x.dtype != torch.bfloat16 or x.device.type != "cpu" or x.shape != (n, _W)):
        raise ValueError(f"expected CPU BF16 [{n}, {_W}]")
    a = x.detach().double().numpy()
    if not np.isfinite(a).all() or not norm(a, axis=1).all():
        raise ValueError("nonfinite or zero row")
    return a


def _targets(x, support, full, diag, complete=False):
    if (not isinstance(full, bytes) or len(full) != 15464
            or not isinstance(diag, bytes) or len(diag) != 15200):
        raise ValueError("incorrect B9 packet length or type")
    if full[:4*_PREFIX] != diag[:4*_PREFIX]:
        raise ValueError("full and diagonal prefixes differ")
    f, d = (np.frombuffer(b, dtype="<f4").astype(float) for b in (full, diag))
    if not np.isfinite(f).all() or not np.isfinite(d).all():
        raise ValueError("nonfinite packet")

    mu = x.mean(0)
    centered = x - mu
    space = np.vstack((support, mu.astype("<f4"))).T
    # SVD projection. No signs, column order or packet coefficients enter G.
    coeff, _, rank, _ = np.linalg.lstsq(space, centered.T, rcond=None)
    if rank != 17:
        raise ValueError("rank deficient support and mean")
    fitted = (space @ coeff).T
    residual = centered - fitted
    g = residual @ residual.T
    # Symmetric minimum-norm off-diagonals under row-sum constraints.
    # Each edge ij is a sum of two vertex multipliers.
    v = g.diagonal()
    b = (v.sum() / (2 * (_N - 1)) - v) / (_N - 2)
    g0 = b[:, None] + b[None, :]
    np.fill_diagonal(g0, v)

    # Check the exact QR wire convention as well, including every low bit.
    basis = np.linalg.qr(space, mode="reduced")[0]
    p = centered @ basis
    u = centered - p @ basis.T
    wire = u @ u.T
    if full[:4*_PREFIX] != np.r_[mu, p.ravel()].astype("<f4").tobytes():
        raise ValueError("incorrect mean or QR projection")
    if full[4*_PREFIX:] != wire[_LOWER].astype("<f4").tobytes():
        raise ValueError("incorrect residual lower triangle")
    if diag[4*_PREFIX:] != wire.diagonal().astype("<f4").tobytes():
        raise ValueError("incorrect residual diagonal")

    # Replay the packet precision for the seed check. Separately compare both
    # Gram matrices against the original-row SVD and edge solution above.
    lower = np.zeros_like(g)
    lower[_LOWER] = f[_PREFIX:]
    raw = lower + np.tril(lower, -1).T
    tail = d[_PREFIX:]
    control = np.diag((tail - tail.sum() / (_N * (_N - 1))) / (1 - 2 / _N))
    if complete:
        from .inc_gram_completion import solve, certify
        # Independent SVD diagonal and wire diagonal. Do not pass residual
        # inner products to the optimization.
        g0, dual, _ = solve(v)
        control, wire_dual, _ = solve(tail)
        for d0, matrix, witness in ((v,g0,dual), (tail,control,wire_dual)):
            cert = certify(d0,matrix,witness)
            if not np.isfinite(list(cert.values())).all() or max(cert.values())>1.e-9:
                raise ValueError("B10 Gram KKT check failed")
    p32 = f[_W:_PREFIX].reshape(_N, 17)
    common = (p32 - p32.mean(0)) @ basis.T
    eps = np.finfo(np.float32).eps
    if norm(common - fitted) > 2 * eps * norm(x):
        raise ValueError("projection disagrees with least squares")
    roots = {}
    for key, matrix, target, scale in ((True, raw, g, norm(raw)), (False, control, g0, norm(tail))):
        projected = _H @ matrix @ _H
        projected = (projected + projected.T) / 2
        if norm(projected - target) > 2 * eps * norm(g) + 1e-12 * norm(x)**2:
            raise ValueError("residual Gram disagrees with independent target")
        w, vectors = np.linalg.eigh(projected)
        if w.min() < -eps * scale:
            raise ValueError("indefinite residual target")
        roots[key] = (vectors * np.sqrt(w.clip(min=0))) @ vectors.T
    return g, g0, basis, common, f[:_W], roots


def _unit(a):
    return a / norm(a, axis=1, keepdims=True)


def _angle(a, b):
    return 2 * np.arctan2(norm(a-b, axis=1), norm(a+b, axis=1))


def audit(q, s, full_packet, diag_packet, arms, complete=False):
    """Check raw packets, both fixed random frames and the actual BF16 rows.

    Relative errors use Frobenius norms unless labeled max. support_max is
    maximum absolute cosine drift. support_dot_max, gram_max and
    expected_gram_max scale each dot error by the original norm product.
    Angles are rowwise radians. gram_rel uses
    QQ' as reference, expected_gram_rel uses each arm's physical target.
    Both pair doses divide off-diagonal change by ||QQ'||, including diagonal.
    target_residual_rel instead divides by ||G|| (0 for no residual).
    quant_rel is the BF16 rounding distance relative to the decoded FP64 rows.
    No gate depends on dividing by the intended change, which can be zero.
    """
    if not isinstance(arms, Mapping) or set(arms) != set("gdhe"):
        raise ValueError("expected both fixed seeds and both arms")
    x, support = _rows(q, _N), _rows(s, 16)
    outputs = {k: _rows(a, _N) for k, a in arms.items()}
    g, g0, basis, common, mean, roots = _targets(x, support, full_packet, diag_packet, complete)
    original = x @ x.T
    mu = x.mean(0)
    diff = g0 - g
    dose = norm(diff[_OFF])
    support_unit = _unit(support)
    ux = _unit(x)
    nx = norm(x, axis=1)
    products = np.outer(nx, nx)
    answer = {}
    for seed, a, b in ((42, "g", "d"), (43, "h", "e")):
        r = np.random.default_rng(seed).standard_normal(x.shape)
        z = np.linalg.qr((r - (r @ basis) @ basis.T).T, mode="reduced")[0].T
        left, right = outputs[a], outputs[b]
        observed = right @ right.T - left @ left.T
        gap = np.abs(_angle(ux, _unit(left)) - _angle(ux, _unit(right)))
        for k in (a, b):
            y = outputs[k]
            target = original if k == a else original + diff
            rebuilt = common + roots[k == a] @ z
            rebuilt = rebuilt - rebuilt.mean(0) + mean
            if not torch.equal(torch.from_numpy(rebuilt).bfloat16(), arms[k]):
                raise ValueError(f"{k} does not match packet and seed {seed}")
            angles = _angle(ux, _unit(y))
            gram = y @ y.T
            stats = dict(
                packet_bytes=len(full_packet if k == a else diag_packet),
                mean_rel=norm(y.mean(0) - mu) / norm(mu),
                support_max=np.abs((_unit(y) - ux) @ support_unit.T).max(),
                support_dot_max=np.abs(((y-x) / nx[:, None]) @ support_unit.T).max(),
                norm_rel_max=np.abs(norm(y, axis=1) / nx - 1).max(),
                gram_rel=norm(gram - original) / norm(original),
                gram_max=np.abs((gram - original) / products).max(),
                expected_gram_rel=norm(gram - target) / norm(target),
                expected_gram_max=np.abs((gram - target) / products).max(),
                angle_mean=angles.mean(), angle_max=angles.max(),
                pair_angle_gap_mean=gap.mean(), pair_angle_gap_max=gap.max(),
                pair_angle_mean=_angle(_unit(left), _unit(right)).mean(),
                changed_rows=(y != x).any(1).sum(), delta_rel=norm(y-x) / norm(x),
                quant_rel=norm(y - rebuilt) / norm(rebuilt),
                target_offdiag_rel=dose / norm(original),
                actual_offdiag_rel=norm(observed[_OFF]) / norm(original),
                pair_offdiag_error=norm((observed - diff)[_OFF]) / norm(original),
                target_residual_rel=dose / norm(g) if norm(g) else 0.,
                pair_changed_rows=(left != right).any(1).sum())
            if not np.isfinite(list(stats.values())).all():
                raise ValueError("nonfinite physical audit")
            answer[k] = {name: v.item() if isinstance(v, np.generic) else v for name, v in stats.items()}
    return answer

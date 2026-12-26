"""Query-only S3/S4 extensions for E002 §2.6. See BACKGROUND.md for the lock."""

from __future__ import annotations

import math
from functools import lru_cache

import torch
import torch.nn.functional as F

from signalops.relational import BLOCK, _block_grid, _center, _cfar, _pad_blocks
from signalops.spectral import EPS, Spectral, _dct_matrix, gauss, mirror_pad


_RING_CELLS = 25**2 - 7**2
_ORDER = 3 * _RING_CELLS // 4
_STRIPE_PIXELS = 65536
_RANK = 4
_SPARSE_DENOM = 100
_GODEC_MAX = 96
_RPCA_MAX = 192
_MCA_MAX = 160
_STEP_TOL = 1e-4
_DUAL_TOL = 5e-4
_MCA_PENALTY = 4 / 255


def _spec(controls, outputs, solver, **params):
    return {
        "controls": controls,
        "outputs": outputs,
        "setup": {
            "version": "background_v1",
            "torch": str(torch.__version__),
            "precision": "FP32",
            "solver": solver,
            "eps": EPS,
            **params,
        },
    }


_RING = dict(residual_sigma=3, outer=25, guard=7, boundary="reflect", floor=1 / 255)
_MATRIX = dict(
    matrix="Q18 Y, reflect bottom/right, row-major nonoverlapping blocks, column-centered",
    block=BLOCK,
    init="all components and multipliers zero",
    zero_input="return zero without iterations",
)

SPECS = {
    "OSCFAR": _spec(
        ["Q16"], ["OSCFAR", "OSCFAR_ring"], "exact ascending kthvalue", **_RING,
        center="Q04", order_1based=_ORDER, stripe_pixels=_STRIPE_PIXELS,
        response="positive excess over order statistic divided by floored statistic",
    ),
    "TV": _spec(
        ["Q16", "Q04"],
        ["TV", "TV_texture", "TV_texture_pos", "TV_texture_neg", "TV_contour",
         "TV_contour_pos", "TV_contour_neg", "TV_weight"],
        "closed-form local TV drop, then Q16 on absolute texture", **_RING,
        center="absolute gated Q04", gradient="forward L2", local_sigma=3, ramp=[0.25, 0.5],
        contour_origin="query mean", texture="signed Q04 times ramp weight",
    ),
    "GoDec": _spec(
        ["Q18"],
        ["GoDec", "GoDec_pos", "GoDec_neg", "GoDec_lowrank", "GoDec_error",
         "GoDec_error_pos", "GoDec_error_neg", "GoDec_detail"],
        "alternating rank and cardinality projections", **_MATRIX,
        rank=_RANK, projection="Gram eigh, top four right vectors",
        sparse_cap=f"ceil(numel/{_SPARSE_DENOM})", tie_break="row-major", sparse_floor=EPS,
        max_iterations=_GODEC_MAX, relative_step_tol=_STEP_TOL, relative_fit_tol=EPS,
    ),
    "RPCA": _spec(
        ["Q18"],
        ["RPCA", "RPCA_pos", "RPCA_neg", "RPCA_lowrank", "RPCA_error",
         "RPCA_error_pos", "RPCA_error_neg", "RPCA_detail"],
        "PCP, ADMM with unscaled dual and residual balancing", **_MATRIX,
        svt="reduced QR of taller orientation then SVD of R (CUDA gesvd, CPU LAPACK)",
        penalty="1/sqrt(max(rows,columns))", initial_mu="1.25/max(sigma1,eps)",
        mu_balance="double/halve if tolerance-normalized ratio >5/<0.2, mu / initial_mu in [2^-16, 2^16]",
        max_iterations=_RPCA_MAX, relative_fit_tol=_STEP_TOL, relative_dual_tol=_DUAL_TOL,
    ),
    "MCA": _spec(
        ["Q18"],
        ["MCA", "MCA_pos", "MCA_neg", "MCA_contour", "MCA_texture",
         "MCA_texture_pos", "MCA_texture_neg", "MCA_detail"],
        "two-dictionary synthesis lasso by FISTA", **_MATRIX,
        contour="separable orthonormal dyadic Haar", texture="orthonormal DCT-II, AC only",
        l1_penalty_both=_MCA_PENALTY, step_size=0.5, initial_momentum=1.0,
        max_iterations=_MCA_MAX, relative_prox_step_tol=_STEP_TOL,
    ),
}


def _diagnostics(iterations, converged, stop, **extra):
    return dict(
        iterations=iterations, converged=converged, stop=stop,
        failed=False, degenerate=(stop == "zero_input"), **extra,
    )


@lru_cache(maxsize=8)
def _ring_indices(device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [25*i+j for i in range(25) for j in range(25) if max(abs(i-12), abs(j-12)) > 3],
        dtype=torch.long, device=device,
    )


def _ring_order(x: torch.Tensor) -> torch.Tensor:
    # Unfold is a view. Only one bounded stripe of its windows is materialized.
    h, w = x.shape
    windows = mirror_pad(x, 12, 12, 12, 12).unfold(0, 25, 1).unfold(1, 25, 1)
    positions = _ring_indices(x.device)
    stripe = max(1, _STRIPE_PIXELS // w)
    out = torch.empty_like(x)
    for start in range(0, h, stripe):
        cells = windows[start:start+stripe].reshape(-1, 625).index_select(1, positions)
        out[start:start+stripe] = cells.kthvalue(_ORDER, dim=1).values.view(-1, w)
        del cells
    return out


def _oscfar(query: Spectral):
    x = query.q04()
    estimate = _ring_order(x)
    response = (x - estimate).clamp_min_(0) / estimate.clamp_min(1 / 255)
    info = _diagnostics(0, None, "closed_form", floor_count=int((estimate < 1 / 255).sum()))
    info["degenerate"] = not bool(x.any())
    return {"OSCFAR": response, "OSCFAR_ring": estimate}, info


def _local_tv(x: torch.Tensor) -> torch.Tensor:
    p = mirror_pad(x, 0, 1, 0, 1)
    return gauss(torch.hypot(p[:-1, 1:] - x, p[1:, :-1] - x), 3)


def _polar(name, x):
    return {
        name: x.abs(), name + "_pos": torch.where(x > 0, x, 0),
        name + "_neg": torch.where(x < 0, -x, 0),
    }


def _tv(query: Spectral):
    x = query._centered_y
    smooth = query._blur(3)
    before = _local_tv(x)
    drop = (before - _local_tv(smooth)) / before.clamp_min(EPS)
    weight = ((drop - 0.25) / 0.25).clamp_(0, 1)
    texture = weight * (x - smooth)
    centered = x - x.mean()
    contour = centered - texture
    maps = {
        "TV": _cfar(texture.abs()), **_polar("TV_texture", texture),
        **_polar("TV_contour", contour), "TV_weight": weight,
    }
    info = _diagnostics(
        0, None, "closed_form", weight_mean=float(weight.mean()),
        contour_origin=float(query.y[0, 0] + x.mean()),
        reconstruction_linf=float((centered - (contour + texture)).abs().max()),
        relative_fit=float((centered - contour - texture).norm() / centered.norm().clamp_min(EPS)),
    )
    info["degenerate"] = not bool(before.any())
    return maps, info


def _matrix(y: torch.Tensor) -> torch.Tensor:
    return _center(_block_grid(_pad_blocks(y)).reshape(-1, BLOCK**2), (0,))


def _image(x: torch.Tensor, shape) -> torch.Tensor:
    h, w = shape
    nh, nw = math.ceil(h / BLOCK), math.ceil(w / BLOCK)
    return x.reshape(nh, nw, BLOCK, BLOCK).permute(0, 2, 1, 3).reshape(
        nh * BLOCK, nw * BLOCK
    )[:h, :w].contiguous()


def _hard_sparse(x: torch.Tensor, k: int) -> torch.Tensor:
    # topk may choose arbitrary tied indices. Use its cutoff value only.
    magnitude = x.abs().flatten()
    cutoff = magnitude.topk(k, sorted=False).values.min()
    larger = magnitude > cutoff
    tied = magnitude == cutoff
    tie_order = tied.cumsum(0, dtype=torch.int32)
    selected = larger | (tied & (tie_order <= k - larger.sum()))
    return torch.where((selected & (magnitude > EPS)).view_as(x), x, 0)


def _godec(x: torch.Tensor, norm: torch.Tensor):
    k = math.ceil(x.numel() / _SPARSE_DENOM)
    base = sparse = torch.zeros_like(x)
    for iteration in range(1, _GODEC_MAX + 1):
        previous_base, previous_sparse = base, sparse
        a = x - sparse
        if a.shape[0] <= _RANK + 1:
            # The first iterate is column-centered with rank <= rows - 1.
            base = a
        else:
            _, vectors = torch.linalg.eigh(a.T @ a)
            basis = vectors[:, -_RANK:].contiguous()
            base = (a @ basis) @ basis.T
        sparse = _hard_sparse(x - base, k)
        step = torch.maximum((base - previous_base).norm(), (sparse - previous_sparse).norm())
        fit, delta = (torch.stack(((x - base - sparse).norm(), step)) / norm).tolist()
        if fit <= EPS or delta <= _STEP_TOL:
            break
    stop = "fit" if fit <= EPS else ("step" if delta <= _STEP_TOL else "iteration_limit")
    info = _diagnostics(
        iteration, stop != "iteration_limit", stop, relative_step=delta,
        sparse_cap=k, sparse_nnz=int(sparse.count_nonzero()), rank_cap=_RANK,
    )
    return base, sparse, info


def _right_svd(a: torch.Tensor):
    """Right singular vectors of the tall orientation, without squaring condition numbers."""
    tall = a if a.shape[0] >= a.shape[1] else a.T
    r = torch.linalg.qr(tall, mode="r").R
    driver = "gesvd" if a.is_cuda else None
    _, values, vh = torch.linalg.svd(r, full_matrices=False, driver=driver)
    return values, vh


def _svt(a: torch.Tensor, values: torch.Tensor, vh: torch.Tensor, threshold: float):
    # U soft(Sigma) V' = A V diag(soft(s)/s) V'.
    shrunk = (values - threshold).clamp_min_(0)
    gain = shrunk / values.clamp_min(EPS)
    right = vh.T @ (gain[:, None] * vh)
    base = a @ right if a.shape[0] >= a.shape[1] else (a.T @ right).T.contiguous()
    return base, shrunk


def _rpca(x: torch.Tensor, norm: torch.Tensor):
    lam = 1 / math.sqrt(max(x.shape))
    sparse = dual = torch.zeros_like(x)
    a = x
    values, vh = _right_svd(a)
    mu = initial = 1.25 / max(float(values[0]), EPS)
    for iteration in range(1, _RPCA_MAX + 1):
        previous = sparse
        if iteration > 1:
            a = x - sparse + dual / mu
            values, vh = _right_svd(a)
        base, shrunk = _svt(a, values, vh, 1 / mu)
        sparse = F.softshrink(x - base + dual / mu, lambd=lam / mu)
        residual = x - base - sparse
        dual = dual.add(residual, alpha=mu)
        fit, gap = torch.stack((
            residual.norm() / norm,
            mu * (sparse - previous).norm() / dual.norm().clamp_min(EPS),
        )).tolist()
        primal, dual_gap = fit / _STEP_TOL, gap / _DUAL_TOL
        if max(primal, dual_gap) <= 1 or iteration == _RPCA_MAX:
            break
        if primal > 5 * dual_gap:
            mu = min(2 * mu, initial * 2**16)
        elif dual_gap > 5 * primal:
            mu = max(0.5 * mu, initial / 2**16)
    converged = max(primal, dual_gap) <= 1
    info = _diagnostics(
        iteration, converged, "primal_and_dual" if converged else "iteration_limit",
        relative_dual=gap, mu=mu, penalty=lam, rank=int(shrunk.count_nonzero()),
        sparse_nnz=int(sparse.count_nonzero()),
        objective=float(shrunk.sum() + lam * sparse.abs().sum()),
    )
    return base, sparse, info


@lru_cache(maxsize=8)
def _haar(device: torch.device) -> torch.Tensor:
    """1D orthonormal Haar basis, from one DC row to the finest scale."""
    rows = [[1 / math.sqrt(BLOCK)] * BLOCK]
    width = BLOCK
    while width >= 2:
        half = width // 2
        v = 1 / math.sqrt(width)
        for start in range(0, BLOCK, width):
            rows.append([0.] * start + [v] * half + [-v] * half + [0.] * (BLOCK-start-width))
        width //= 2
    return torch.tensor(rows, device=device, dtype=torch.float32)


def _prox(x: torch.Tensor, basis: torch.Tensor, ac_only: bool) -> torch.Tensor:
    blocks = x.view(-1, BLOCK, BLOCK)
    coefficients = F.softshrink(basis @ blocks @ basis.T, lambd=_MCA_PENALTY * 0.5)
    if ac_only:
        coefficients[:, 0, 0] = 0
    return (basis.T @ coefficients @ basis).reshape_as(x)


def _mca(x: torch.Tensor, norm: torch.Tensor):
    haar = _haar(x.device)
    dct = _dct_matrix(BLOCK, x.device, x.dtype)
    contour = texture = zc = zt = torch.zeros_like(x)
    t = 1.0
    for iteration in range(1, _MCA_MAX + 1):
        previous_c, previous_t = contour, texture
        correction = (x - zc - zt) * 0.5
        contour = _prox(zc + correction, haar, False)
        texture = _prox(zt + correction, dct, True)
        delta = float(torch.maximum((contour - zc).norm(), (texture - zt).norm()) / norm)
        if delta <= _STEP_TOL or iteration == _MCA_MAX:
            break
        next_t = (1 + math.sqrt(1 + 4 * t*t)) / 2
        momentum = (t - 1) / next_t
        zc = contour + momentum * (contour - previous_c)
        zt = texture + momentum * (texture - previous_t)
        t = next_t
    converged = delta <= _STEP_TOL
    info = _diagnostics(
        iteration, converged, "prox_step" if converged else "iteration_limit",
        relative_prox_step=delta,
    )
    return contour, texture, info


def _decompose(name: str, y: torch.Tensor):
    x = _matrix(y)
    norm = x.norm()
    if not bool(norm):
        base = detail = torch.zeros_like(x)
        info = _diagnostics(0, True, "zero_input")
    else:
        solver = {"GoDec": _godec, "RPCA": _rpca, "MCA": _mca}[name]
        base, detail, info = solver(x, norm.clamp_min(EPS))
    error = x - base - detail
    info.update(
        matrix_shape=list(x.shape), input_l2=float(norm), base_l2=float(base.norm()),
        detail_l2=float(detail.norm()), error_l2=float(error.norm()),
        relative_fit=float(error.norm() / norm.clamp_min(EPS)),
        reconstruction_linf=float((x - (base + detail + error)).abs().max()),
    )
    fitted = _image(base, y.shape)
    other = _image(detail, y.shape)
    remainder = _image(error, y.shape)
    combined = _image(x - base, y.shape).abs()
    if name == "MCA":
        maps = {
            **_polar(name, remainder), name + "_contour": fitted.abs(),
            **_polar(name + "_texture", other), name + "_detail": combined,
        }
    else:
        maps = {
            **_polar(name, other), name + "_lowrank": fitted.abs(),
            **_polar(name + "_error", remainder), name + "_detail": combined,
        }
    return maps, info


@torch.no_grad()
def compute(name: str, query: Spectral, ref=None):
    """Return same-device effective-HW maps and deterministic JSON diagnostics."""
    if ref is not None:
        raise ValueError("The S3/S4 single-image methods accept only the query")
    if name not in SPECS:
        raise KeyError(name)
    if query.rgb.dtype != torch.float32 or query.rgb.ndim != 3 or query.rgb.shape[0] != 3:
        raise ValueError("Expected FP32 RGB [3,H,W]")
    if not bool(torch.isfinite(query.y).all()):
        raise ValueError("Nonfinite query luminance")
    if name == "OSCFAR":
        maps, info = _oscfar(query)
    elif name == "TV":
        maps, info = _tv(query)
    else:
        maps, info = _decompose(name, query.y)
    return {key: value.contiguous() for key, value in maps.items()}, info

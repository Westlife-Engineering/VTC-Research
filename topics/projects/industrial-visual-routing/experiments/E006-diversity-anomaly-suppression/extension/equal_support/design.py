"""P15 dose construction and independent U53 linear-program diagnostics."""

import numpy as np

GROUP = ('count', 'mean', 'moments', 'cdf')
DOSES = (0., 1/16, 1/8, 1/4, 1/2, 3/4, 1.)
LP_KINDS = ('free_center', 'uniform_center')
WIDTHS = (1, 2, 4, 12)
RANK_RTOL = 1.e-11
DEGENERACY_RTOL = 1.e-9
PROB_TOL = 1.e-10
BALANCE_TOL = 1.e-7
LP_SOLVER_TOL = 1.e-9


def replacement_cost(choices, anchor):
    """Count cells outside each image's AP192 set and divide by 192."""
    choices, anchor = np.asarray(choices), np.asarray(anchor)
    if (choices.ndim != 3 or choices.shape[-1] != 192
            or anchor.shape != (len(choices), 192)):
        raise ValueError('expected (images, choices, 192) and (images, 192) cell indices')
    for cells in (choices, anchor):
        if (not np.issubdtype(cells.dtype, np.integer)
                or (cells < 0).any() or (cells >= 576).any()
                or (np.diff(np.sort(cells, axis=-1), axis=-1) == 0).any()):
            raise ValueError('invalid cell set')
    membership = np.zeros((len(choices), 576), dtype=bool)
    np.put_along_axis(membership, anchor, True, axis=1)
    common = membership[np.arange(len(choices))[:, None, None], choices]
    return np.count_nonzero(~common, axis=-1) / 192


def _inputs(u, c, h):
    u, c, h = (np.asarray(a, dtype=np.float64) for a in (u, c, h))
    if (u.ndim != 2 or not u.shape[0] or u.shape[1] < 2 or c.shape != u.shape
            or h.shape != (u.shape[1], WIDTHS[-1])):
        raise ValueError('expected u and c as (images, choices) and h as (choices, 12)')
    if (not all(np.isfinite(a).all() for a in (u, c, h))
            or np.any((u < 0) | (u > 1) | (c < 0) | (c > 1)) or not (h[:, 0] == 1).all()):
        raise ValueError('expected unit-range utility and cost, finite H and an intercept')
    return u, c, h


def _direction(u, c, h):
    """Project onto the orthogonal complement of each image's augmented columns."""
    repeated = np.broadcast_to(h, (len(u), *h.shape))
    constraints = np.concatenate((repeated, c[..., None]), axis=-1)
    norm = np.linalg.norm(constraints, axis=1, keepdims=True)
    scaled = constraints / np.where(norm > 0., norm, 1.)
    left, singular, _ = np.linalg.svd(scaled, full_matrices=True)
    rank = np.sum(singular > RANK_RTOL * singular[:, :1], axis=1)
    coordinates = np.einsum('nij,ni->nj', left, u - u.mean(axis=1, keepdims=True))
    coordinates[np.arange(u.shape[1]) < rank[:, None]] = 0.
    residual = np.einsum('nij,nj->ni', left, coordinates)

    # In exact arithmetic u @ residual equals the squared norm of these coordinates.
    squared = np.sum(coordinates**2, axis=1)
    residual_norm = np.sqrt(squared)
    degenerate = residual_norm <= DEGENERACY_RTOL * np.maximum(1., np.linalg.norm(u, axis=1))
    peak = np.max(np.abs(residual), axis=1)
    group_delta = np.divide(squared, u.shape[1] * peak, out=np.zeros(len(u)), where=~degenerate)
    unit = np.divide(residual, peak[:, None], out=np.zeros_like(residual), where=~degenerate[:, None])
    projection_error = np.abs(np.sum(u * residual, axis=1) - squared)
    return unit, group_delta, rank, residual_norm, degenerate, projection_error


def distribution(u, c, h):
    """Return probabilities (image, group, dose, high/low, choice) and image diagnostics.

    Use one call per reference product. The caller supplies H from P12 nuisance()
    and the endpoint rows in P12 order with AP192 removed.
    """
    u, c, h = _inputs(u, c, h)
    direction, group_delta, rank, residual_norm, degenerate, projection_error = (
        np.stack(fields, axis=1) for fields in zip(
            *(_direction(u, c, h[:, :width]) for width in WIDTHS)
        )
    )
    delta = group_delta.min(axis=1)
    ratio = np.divide(delta[:, None], group_delta, out=np.zeros_like(group_delta), where=group_delta > 0.)
    signed_dose = np.asarray(DOSES)[:, None] * np.array([1., -1.])
    fraction = ratio[:, :, None, None, None] * signed_dose[None, None, :, :, None]
    center = 1. / u.shape[1]
    probability = center * (1. + fraction * direction[:, :, None, None, :])

    offset = probability - center
    expected_shift = delta[:, None, None, None] * signed_dose[None, None]
    cost_shift = np.einsum('ngdse,ne->ngds', offset, c)
    utility_shift = np.einsum('ngdse,ne->ngds', offset, u)
    mass_error = np.max(np.abs(probability.sum(axis=-1) - 1.), axis=-1)
    center_error = np.max(np.abs(offset.mean(axis=-2)), axis=-1)
    cost_error = np.max(np.abs(cost_shift), axis=-1)
    utility_error = np.max(np.abs(utility_shift - expected_shift), axis=-1)
    difference = probability[..., 0, :] - probability[..., 1, :]
    nuisance_error = np.stack([
        np.max(np.abs(difference[:, index] @ h[:, :width]), axis=-1)
        for index, width in enumerate(WIDTHS)
    ], axis=1)
    if (not np.isfinite(probability).all() or (probability < 0.).any()
            or max(mass_error.max(), center_error.max(), cost_error.max(), utility_error.max()) > PROB_TOL
            or nuisance_error.max() > BALANCE_TOL):
        raise ArithmeticError('dose construction failed probability, cost, utility or nuisance balance')

    return probability, dict(
        delta=delta, group_delta=group_delta, rank=rank, residual_norm=residual_norm,
        group_degenerate=degenerate, degenerate=degenerate.any(axis=1), projection_error=projection_error,
        mass_error=mass_error, center_error=center_error, cost_error=cost_error,
        utility_error=utility_error, nuisance_error=nuisance_error,
        cost_center=c.mean(axis=1), utility_center=u.mean(axis=1),
        cost_difference=cost_shift[..., 0] - cost_shift[..., 1],
        utility_gap=utility_shift[..., 0] - utility_shift[..., 1],
    )


def _lp_problem(u, c, h, centered):
    n = len(u)
    if centered:
        # x is the signed displacement as a fraction of the uniform atom.
        matrix = np.vstack((h.T, c))
        rhs = np.zeros(len(matrix), dtype=np.longdouble)
        objective = (2 * u.astype(np.longdouble)) / n
        bounds = (-1., 1.)
    else:
        # x concatenates p_high and p_low.
        nuisance = h[:, 1:].T
        separate = np.vstack((np.ones(n), c))
        zero = np.zeros_like(separate)
        matrix = np.vstack((np.hstack((nuisance, -nuisance)),
                            np.hstack((separate, zero)), np.hstack((zero, separate))))
        c_mean = c.mean(dtype=np.longdouble)
        rhs = np.zeros(len(matrix), dtype=np.longdouble)
        rhs[-4:] = (1., c_mean, 1., c_mean)
        objective = np.concatenate((u, -u)).astype(np.longdouble)
        bounds = (0., None)

    # Scaling by powers of two keeps the original equality rows (including ties).
    exponent = np.frexp(np.max(np.abs(matrix), axis=1))[1]
    return (objective, np.ldexp(matrix, -exponent[:, None]),
            np.ldexp(rhs, -exponent), bounds)


def _lp_audit(result, objective, matrix, rhs, u, c, h, centered):
    x = result.x
    lower, upper, dual = result.lower.marginals, result.upper.marginals, result.eqlin.marginals
    n = len(u)
    if centered:
        high, low = (1. + x) / n, (1. - x) / n
        bound_error = max(0., np.max(np.abs(x)) - 1.)
        dual_bound_error = max(0., -lower.min(), upper.max())
        complementarity_error = max(np.abs(lower * (x + 1.)).max(),
                                    np.abs(upper * (1. - x)).max())
        dual_value = -rhs @ dual + np.sum(lower, dtype=np.longdouble) - np.sum(upper, dtype=np.longdouble)
    else:
        high, low = x.reshape(2, n)
        bound_error = max(0., -x.min())
        dual_bound_error = max(0., -lower.min(), np.abs(upper).max())
        complementarity_error = np.abs(lower * x).max()
        dual_value = -rhs @ dual

    gap = np.dot(u.astype(np.longdouble), high.astype(np.longdouble) - low)
    primal_residual = np.abs(matrix @ x - rhs).max()
    dual_residual = np.abs(matrix.T @ dual + lower + upper + objective).max()

    # An equality price plus the maximum residual over the known variable domain
    # gives an upper bound even if the returned reduced costs have small residuals.
    precise_matrix = matrix.astype(np.longdouble)
    precise_dual = dual.astype(np.longdouble)
    reduced = objective + precise_matrix.T @ precise_dual
    if centered:
        correction = np.abs(reduced).sum()
    else:
        correction = reduced.reshape(2, n).max(axis=1).sum()
    scale = (1. + np.abs(rhs) @ np.abs(precise_dual) + np.abs(objective).sum()
             + (np.abs(precise_matrix).T @ np.abs(precise_dual)).sum())
    roundoff = 16 * (len(rhs) + len(x)) * np.finfo(np.longdouble).eps * scale
    upper_bound = np.nextafter(float(-rhs @ precise_dual + correction + roundoff), np.inf)
    cost_target = c.mean()
    nuisance_error = np.max(np.abs((high - low) @ h))
    center_error = np.max(np.abs(0.5 * (high + low) - 1. / n)) if centered else 0.
    return dict(
        primal_gap=float(gap), upper_bound=upper_bound,
        primal_equality_error=float(primal_residual), primal_bound_error=bound_error,
        mass_error=max(abs(high.sum() - 1.), abs(low.sum() - 1.)),
        cost_error=max(abs(high @ c - cost_target), abs(low @ c - cost_target)),
        nuisance_error=nuisance_error, center_error=center_error,
        dual_stationarity_error=float(dual_residual), dual_bound_error=dual_bound_error,
        complementarity_error=complementarity_error,
        objective_error=float(abs(gap + result.fun)),
        raw_duality_gap=float(abs(dual_value - gap)),
        certificate_gap=float(upper_bound - gap),
    )


def _solve_lp(u, c, h, centered):
    from scipy.optimize import linprog

    objective, matrix, rhs, bounds = _lp_problem(u, c, h, centered)
    last = ''
    for presolve in (True, False):
        result = linprog(-objective.astype(np.float64), A_eq=matrix, b_eq=rhs.astype(np.float64),
                         bounds=bounds, method='highs', options=dict(
                             presolve=presolve, primal_feasibility_tolerance=LP_SOLVER_TOL,
                             dual_feasibility_tolerance=LP_SOLVER_TOL, ipm_optimality_tolerance=1.e-10))
        if not result.success:
            last = result.message
            continue
        audit = _lp_audit(result, objective, matrix, rhs, u, c, h, centered)
        errors = [abs(v) for k, v in audit.items() if k not in ('primal_gap', 'upper_bound')]
        if (np.isfinite(list(audit.values())).all() and max(errors) <= BALANCE_TOL
                and min(audit['primal_gap'], audit['upper_bound']) >= -BALANCE_TOL):
            return dict(audit, iterations=result.nit, presolve_retry=not presolve)
        last = repr(audit)
    raise ArithmeticError(f'HiGHS failed LP validation ({LP_KINDS[int(centered)]}): {last}')


def lp_bounds(u, c, h, minimum_gap=None):
    """Return diagnostic LP optima, upper bounds and checks by image, group and LP_KINDS."""
    u, c, h = _inputs(u, c, h)
    if minimum_gap is not None:
        minimum_gap = np.asarray(minimum_gap, dtype=np.float64)
        if (minimum_gap.shape != (len(u),) or not np.isfinite(minimum_gap).all()
                or (minimum_gap < 0.).any()):
            raise ValueError('minimum_gap must be a finite nonnegative gap per image')
    audits = {}
    shape = (len(u), len(GROUP), len(LP_KINDS))
    for image, (utility, cost) in enumerate(zip(u, c)):
        for g, width in enumerate(WIDTHS):
            for kind in range(len(LP_KINDS)):
                try:
                    found = _solve_lp(utility, cost, h[:, :width], centered=bool(kind))
                except ArithmeticError as exc:
                    raise ArithmeticError(f'LP failed at image {image}, group {GROUP[g]}') from exc
                if not audits:
                    audits = {k: np.empty(shape, dtype=np.asarray(v).dtype) for k, v in found.items()}
                for key, value in found.items():
                    audits[key][image, g, kind] = value

    upper = audits['upper_bound']
    nesting_error = np.maximum(upper[:, :, 1] - upper[:, :, 0], 0.)
    if nesting_error.max() > BALANCE_TOL:
        raise ArithmeticError('uniform-center LP exceeds the free-center LP')
    audits['nesting_error'] = nesting_error
    if minimum_gap is not None:
        coverage_error = np.maximum(minimum_gap[:, None, None] - upper, 0.)
        if coverage_error.max() > BALANCE_TOL:
            raise ArithmeticError('LP bounds failed to cover the requested gap')
        audits['coverage_error'] = coverage_error
    return audits

"""Fixed-budget DPP routes for E006 merger rows."""

from types import SimpleNamespace

import numpy as np


CELLS = 576
BUDGET = 192
E006_QUESTION = "Does this image show a defective product or surface?"
RELEVANCE_SPAN_EPS = 1e-10
GEOMETRY_PIVOT_EPS = 8 * np.finfo(np.float32).eps
GRAM_TOL = 2e-5
MATERIAL_NEGATIVE_RESIDUAL = 5e-4


def _cosine_gram(gram):
    if not isinstance(gram, np.ndarray) or gram.dtype != np.float32 or gram.shape != (CELLS, CELLS):
        raise ValueError("gram must be a 576 × 576 NumPy float32 array")
    if not np.isfinite(gram).all():
        raise ValueError("gram must contain finite values")
    if (np.max(np.abs(gram - gram.T)) > GRAM_TOL
            or np.max(np.abs(gram.diagonal() - 1.0)) > GRAM_TOL
            or np.max(np.abs(gram)) > 1.0 + GRAM_TOL):
        raise ValueError("gram must be symmetric with unit merger rows")

    # Restore exact unit diagonals, so the plain first pivot is a real tie.
    symmetric = gram.astype(np.float64)
    symmetric = (symmetric + symmetric.T) * 0.5
    norm = np.sqrt(symmetric.diagonal())
    symmetric /= norm[:, None] * norm[None, :]
    np.fill_diagonal(symmetric, 1.0)
    return symmetric


def _relevance(scores, name):
    if (not isinstance(scores, np.ndarray) or scores.shape != (CELLS,)
            or scores.dtype.kind != "f" or not np.isfinite(scores).all()):
        raise ValueError(f"{name} must contain 576 finite NumPy floating-point values")
    work = scores.astype(np.float64)
    if not np.isfinite(work).all():
        raise ValueError(f"{name} must fit in float64")
    lo, hi = float(work.min()), float(work.max())
    span = hi - lo
    if not np.isfinite(span):
        raise ValueError(f"{name} range must fit in float64")
    flat = span <= RELEVANCE_SPAN_EPS
    weights = np.ones(CELLS, dtype=np.float64) if flat else (work - lo) / span
    return weights, dict(raw_min=lo, raw_max=hi, flat_relevance=flat)


def _greedy(gram, weights, budget):
    """Pivot K = diag(weights) @ gram @ diag(weights) in the gram coordinates.

    For positive weights on chosen rows, K's Schur diagonal is the
    corresponding Gram residual multiplied by the remaining weights squared.
    Keeping the unscaled Cholesky state avoids division by tiny relevance.
    """
    n = len(weights)
    order = np.empty(budget, dtype=np.int64)
    projections = np.empty((budget, n), dtype=np.float64)
    residual = gram.diagonal().copy()
    weight_sq = weights * weights
    positive_weight = weights > 0
    selected = np.zeros(n, dtype=bool)
    negative_residuals = 0
    minimum_residual = 0.0
    min_pivot = None
    fallback_reason = None
    fallback_steps = 0

    for step in range(budget):
        available = ~selected
        has_weight = available & positive_weight
        good = has_weight & (residual > GEOMETRY_PIVOT_EPS)
        if not np.any(good):
            # Remaining determinants are zero or unresolved at the input precision.
            remaining = np.flatnonzero(available)
            priority = np.argsort(-weights[remaining], kind="stable")
            order[step:] = remaining[priority[:budget - step]]
            fallback_reason = "unresolved_geometry" if np.any(has_weight) else "zero_relevance"
            fallback_steps = budget - step
            break

        scores = np.where(good, weight_sq * residual, -1.0)
        pivot = int(np.argmax(scores))
        order[step] = pivot
        diag = float(residual[pivot])
        min_pivot = diag if min_pivot is None else min(min_pivot, diag)
        selected[pivot] = True

        row = gram[pivot].copy()
        if step:
            row -= projections[:step, pivot] @ projections[:step]
        row /= np.sqrt(diag)
        row[selected] = 0.0
        projections[step] = row
        residual[pivot] = 0.0
        residual -= row * row
        negative_residuals += int(np.count_nonzero(residual < 0.0))
        minimum_residual = min(minimum_residual, float(residual.min()))
        if minimum_residual < -MATERIAL_NEGATIVE_RESIDUAL:
            raise ValueError("gram has a materially negative Cholesky residual")
        np.maximum(residual, 0.0, out=residual)

    return order, dict(
        first=int(order[0]), greedy_steps=budget - fallback_steps, fallback_steps=fallback_steps,
        fallback_reason=fallback_reason, min_geometry_pivot=min_pivot,
        negative_residuals=negative_residuals, min_unclipped_residual=minimum_residual,
        zero_relevance=int(np.count_nonzero(~positive_weight)),
    )


def select(gram, ap, question=None):
    """Return greedy 192-element int64 orders and per-arm JSON diagnostics.

    Arms share the E006 cosine Gram and greedy solver. AP and optional
    question vectors contain raw high-is-relevant scores in merger row order.
    Conditioned arms take each vector's within-image min-max. The plain arm
    and constant-signal fallback both have uniform relevance.
    """
    geometry = _cosine_gram(gram)
    configs = {"DP_plain": (np.ones(CELLS, dtype=np.float64), {})}
    configs["DP_ap"] = _relevance(ap, "ap")
    if question is not None:
        configs["DP_question"] = _relevance(question, "question")
    orders, trace = {}, {}
    for name, (weights, signal_trace) in configs.items():
        orders[name], diag = _greedy(geometry, weights, BUDGET)
        trace[name] = dict(signal_trace, **diag)
    return orders, trace


def question_relevance(engine, visual_tokens, question_text=E006_QUESTION):
    """Compute raw positive cosine using the original Qwen Engine.query path.

    Use the already loaded frozen E006 engine and its unmodified merger
    tensor before selecting rows. Pass the actual question without chat
    wrappers or answer-format suffixes. Return a CPU NumPy float32 vector.
    """
    import torch
    from torch.nn import functional as F

    if (not isinstance(visual_tokens, torch.Tensor) or visual_tokens.ndim != 2
            or visual_tokens.shape[0] != CELLS or not visual_tokens.is_floating_point()):
        raise ValueError("visual_tokens must be the 576 floating-point merger rows")
    if not isinstance(question_text, str) or not question_text.replace("<image>", "").strip():
        raise ValueError("question_text must contain the real question")
    with torch.inference_mode(), torch.autocast(device_type=visual_tokens.device.type, enabled=False):
        _, query = engine.query({"question": question_text}, SimpleNamespace(text="original"))
        if query.shape != visual_tokens.shape[1:] or query.device != visual_tokens.device:
            raise ValueError("question embeddings must share the merger dimension and device")
        visual_unit = F.normalize(visual_tokens.float(), dim=1, eps=1e-8)
        query_unit = F.normalize(query.float(), dim=0, eps=1e-8)
        scores = (visual_unit @ query_unit).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("question relevance must be finite")
    return scores

"""R68. One merger-only track, with signed or unsigned centered prefix inner products."""
from __future__ import annotations

from hashlib import sha256
import operator

import numpy as np
import torch


SIGNED, ABSOLUTE, SIGNED_FROZEN, ABSOLUTE_FROZEN, X, TEN = ARMS = [
    "r68_signed", "r68_absolute", "r68_signed_frozen", "r68_absolute_frozen", "r68_x", "r68_ten"]
SPECS = {
    SIGNED: ("one", "signed", True), ABSOLUTE: ("one", "absolute", True),
    SIGNED_FROZEN: ("one", "signed", False), ABSOLUTE_FROZEN: ("one", "absolute", False),
    X: ("x", "signed", True), TEN: ("ten", "signed", True),
}
NEIGHBORS = {"one": 1, "x": 0, "ten": 10}
K = 192


def needs(arm):
    if arm not in SPECS:
        raise KeyError(arm)
    return (), ("merger",)


def _sha(x):
    return sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def select(a, gram, k, arm):
    """CPU FP64 accumulation of the actual FP32 columns. Never normalize, clamp or symmetrize B."""
    _, rule, update = SPECS[arm]
    a, gram = np.asarray(a), np.asarray(gram)
    n = a.size
    if isinstance(k, (bool, np.bool_)):
        raise ValueError("invalid budget")
    k = operator.index(k)
    if not 1 <= k <= n or a.shape != (n,) or gram.shape != (n, n):
        raise ValueError("expected a nonempty vector, square Gram and valid budget")
    if a.dtype != np.float32 or gram.dtype != np.float32 or not 0 <= a.min() <= a.max() <= 2:
        raise ValueError("expected FP32 A in [0,2] and FP32 Gram")
    if not np.isfinite(gram).all():
        raise ValueError("nonfinite Gram")
    order = np.empty(k, dtype=np.int64)
    first = order[0] = int(a.argmax())
    dots = np.empty(k-1, dtype=np.float64)
    if not update:
        column = gram[:, first].astype(np.float64)
        rank = np.argsort(column if rule == "signed" else -np.abs(column), kind="stable")
        order[1:] = rank[rank != first][:k-1]
        dots[:] = column[order[1:]]
    else:
        used = np.zeros(n, dtype=bool)
        dot = np.zeros(n, dtype=np.float64)
        for j in range(1, k):
            last = order[j-1]
            used[last] = True
            dot += gram[:, last]
            cost = dot.copy() if rule == "signed" else -np.abs(dot)
            cost[used] = np.inf
            order[j] = cost.argmin()
            dots[j-1] = dot[order[j]]
    return order, dots


def vectors(source, query, bank=None, indices=None):
    """Use the actual unit features and stable R01 neighbor order, before residual normalization."""
    width = NEIGHBORS[source]
    if query.ndim != 2 or query.dtype != torch.float32:
        raise ValueError("expected unit FP32 query rows")
    if width == 0:
        return query
    if (bank is None or indices is None or bank.ndim != 2 or bank.dtype != torch.float32
            or bank.shape[1] != query.shape[1] or indices.dtype != torch.long
            or indices.shape != (len(query), 10) or not query.device == bank.device == indices.device):
        raise ValueError("expected matching FP32 bank and ten ordered indices per row")
    if width == 1:
        return query - bank.index_select(0, indices[:, 0])
    # Preserve bank.router._residual_gram's FP32 addition tree through the subtraction.
    total = torch.zeros_like(query)
    for j in range(10):
        total.add_(bank.index_select(0, indices[:, j]))
    return query - total/10


def material(e):
    """Use FP32 on the original device for the action. All audit arithmetic stays separate."""
    from balance_verify import verify_matrix
    if e.ndim != 2 or e.dtype != torch.float32 or min(e.shape) < 1:
        raise ValueError("expected FP32 vectors")
    if e.is_cuda and torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("TF32 is not supported")
    with torch.autocast(device_type=e.device.type, enabled=False):
        center = e.mean(dim=0, dtype=torch.float32)
        v = e - center
        b = (v @ v.T).cpu().numpy()
    rows, mu, centered = (x.detach().cpu().numpy() for x in (e, center, v))
    verify_matrix(rows, mu, centered, b)
    energy = np.einsum("ij,ij->i", rows, rows, dtype=np.float64)
    hashes = dict(e_sha=_sha(rows), center_sha=_sha(mu), direction_sha=_sha(centered), gram_sha=_sha(b))
    return dict(e=rows, mean=rows.mean(0, dtype=np.float64), energy=energy, b=b, hashes=hashes)


def _features(f, state, source):
    if source not in state["features"]:
        if source == "x":
            e = vectors(source, f.query)
            nn_sha = None
        else:
            if "nn" not in state:
                state["nn"] = f.indices
                ids = state["nn"].cpu().numpy()
                assert ids.shape == (576, 10) and ids.dtype == np.int64
                assert f.normal.shape == (f.bank.n*576, f.query.size(1))
                assert 0 <= ids.min() <= ids.max() < f.bank.n*576
                state["full_nn"] = _sha(ids)
                state["first_nn"] = _sha(ids[:, 0])
            e = vectors(source, f.query, f.normal, state["nn"])
            nn_sha = state["first_nn" if source == "one" else "full_nn"]
        state["features"][source] = dict(material(e), neighbors_sha=nn_sha)
    return state["features"][source]


def moments(features, order):
    """Direct squared mean mismatch and mean per-row energy, evaluated in FP64 on uncentered e."""
    sub = features["e"][order].mean(axis=0, dtype=np.float64)
    delta = sub - features["mean"]
    return float(np.sum(delta*delta)), float(features["energy"][order].mean())


def describe(features, one, order, dots):
    # The same LM input has the same geometric summary even if its priority order changed.
    keep = np.sort(order)
    mean_sq, selected = moments(features, keep)
    ref_sq, ref_energy = (mean_sq, selected) if one is features else moments(one, keep)
    gram = features["b"]
    diagonal = np.diag(gram)
    return dict(mean_sq=mean_sq, selected_energy=selected, all_energy=float(features["energy"].mean()),
                gram_mean_sq=float(gram[np.ix_(keep, keep)].mean(dtype=np.float64)),
                selected_centered_energy=float(diagonal[keep].mean(dtype=np.float64)),
                all_centered_energy=float(diagonal.mean(dtype=np.float64)),
                one_mean_sq=ref_sq, one_selected_energy=ref_energy,
                negative=int((dots < 0).sum()), zero=int((dots == 0).sum()), positive=int((dots > 0).sum()),
                last_dot=float(dots[-1]), dots_sha=_sha(dots), order_sha=_sha(order))


@torch.inference_mode()
def pick(f, arm, k=K):
    from balance_verify import confirm
    needs(arm)
    if k != K:
        raise ValueError("R68 requires 192 rows")
    if not hasattr(f, "_r68"):
        a = f.a.cpu().numpy()
        assert a.dtype == np.float32 and a.shape == (576,)
        f._r68 = dict(prompt=f.p, query=f.p.query, bank=f.bank, a=a, merger_sha=_sha(a), features={})
    state = f._r68
    if state["prompt"] is not f.p or state["query"] is not f.p.query or state["bank"] is not f.bank:
        raise ValueError("R68 state crossed query boundaries")
    source, rule, update = SPECS[arm]
    a = state["a"]
    active = _features(f, state, source)
    order, dots = select(a, active["b"], k, arm)
    # Only after selection, measure every arm on the same single-neighbor residuals.
    one = _features(f, state, "one")
    info = dict(action=arm, branch="single", steps=k if update else 2, x=None,
                source=source, rule=rule, update=update, neighbors=NEIGHBORS[source],
                first=int(order[0]), first_score=float(a[order[0]]), merger_sha=state["merger_sha"],
                bank_sha=f.bank.source_sha, references=f.bank.n, full_nn=state["full_nn"],
                neighbors_sha=active["neighbors_sha"], one_e_sha=one["hashes"]["e_sha"],
                **active["hashes"], **describe(active, one, order, dots))
    info["proof_sha"] = confirm(a, active, one, order, dots, info)
    return order, info


def audit(root, frozen):
    from balance_verify import audit as check
    return check(root, frozen)

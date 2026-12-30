"""V6. Single-block cross-window effects at the rotary Q/K, unprojected V boundary.

Physical 64-row windows, receiver Q always from the query image. Every endpoint
normalizes over all keys, including those in unscored windows. Head batches
only limit scratch space. Scores use the full concatenated-head norm per row.
"""
import torch


def window_influence(query, support, *, heads=16, window=64, head_batch=2):
    """One score per physical source window, using every other window as receiver.

    Inputs are BF16 dicts {q, k, v}, each tensor [rows, heads * head_dim].
    Returns (scores, checks), JSON-ready. k/v/kv replace the named source
    fields from support. Suffix _ind preserves both source-block marginals
    per head and endpoint. _roll offsets only the support V within each
    window by half a window. mass_* averages over receiving rows and heads.
    *_l2 averages full-width distances over the source rows.

    n_receivers is a row count per source. Errors are maxima over both
    endpoints and all heads and sources, in absolute row or column mass
    units (max_col_error_per_row additionally divides by n_receivers).
    zero_mass_heads counts zero blocks over endpoint x head x source.
    """
    return _run(query, support, heads, window, head_batch, None)


def joint_influence(query, support, source_windows, receiver_windows, *,
                    heads=16, window=64, head_batch=2):
    """Post hoc only. One joint source, a fixed disjoint receiver set, physical IDs.

    Each score is a length-one list. Marginals cover the joint source at once.
    Other windows still participate in the softmax and outside context.
    """
    return _run(query, support, heads, window, head_batch, (source_windows, receiver_windows))


def _layout(count, window, joint, device):
    rows = torch.arange(count * window, device=device).reshape(count, window)
    if joint is None:
        valid = ~torch.eye(count, dtype=torch.bool, device=device)
        return rows, rows.flatten(), valid.repeat_interleave(window, 1), None

    def ids(values):
        values = list(values)
        if (not values or any(type(x) is not int or not 0 <= x < count for x in values)
                or len(set(values)) != len(values)):
            raise ValueError("expected nonempty unique physical window IDs")
        return sorted(values)

    src, recv = map(ids, joint)
    if set(src).intersection(recv):
        raise ValueError("overlapping source and receiver windows")
    other = sorted(set(range(count)).difference(src))
    valid = torch.ones((1, len(recv)*window), dtype=torch.bool, device=device)
    return rows[src].reshape(1, -1), rows[recv].flatten(), valid, rows[other].reshape(1, -1)


def _conditional(q, k):
    """Per group, keep peak and scaled partition separate even for very large peaks."""
    h, groups, n, d = k.shape
    logits = (q @ k.reshape(h, groups*n, d).transpose(1, 2)).mul_(d**-0.5)
    high = torch.maximum(logits.amax(), -logits.amin())
    logits = logits.view(h, -1, groups, n).transpose(1, 2).contiguous()
    peak = logits.amax(-1, keepdim=True)
    weights = logits.sub_(peak).exp_()
    z = weights.sum(-1, keepdim=True)
    return weights.div_(z), peak, z, high


def _outside(peak, z, context, prob_sum):
    """All leave-one-window-out partitions without subtracting nearly equal sums.

    Rows of weights index excluded windows, columns index contributing windows.
    The exclusive peak rescales the partition even if the excluded window alone
    received all the numerically representable old softmax mass.
    """
    count = peak.shape[1]
    diag = torch.eye(count, device=peak.device, dtype=torch.bool)
    log_scale = peak.transpose(1, 2).transpose(2, 3).masked_fill(diag, -torch.inf)
    high = log_scale.amax(-1, keepdim=True)
    weights = log_scale.sub_(high).exp_().mul_(z.transpose(1, 2).transpose(2, 3))
    total = weights.sum(-1, keepdim=True)
    weights.div_(total)
    out = weights @ context.transpose(1, 2)
    norm = weights @ prob_sum.transpose(1, 2)
    return tuple(t.transpose(1, 2) for t in (out, high, total, norm))


def _masses(peak, z, out_peak, out_z, valid):
    high = torch.maximum(peak, out_peak)
    src = (peak-high).exp() * z
    ext = (out_peak-high).exp() * out_z
    denom = src+ext
    return (src/denom) * valid, (ext/denom) * valid


def _independent(prob, mass):
    """Conditional sending distribution and actual row/column sum residuals.

    prob [head, source, receiver, sender] is conditional on visiting the source.
    A zero-mass block is identically zero, also after redistribution.
    """
    actual = prob * mass
    col = actual.sum(-2, keepdim=True)
    total = col.sum(-1, keepdim=True)
    empty = total == 0
    fraction = col / total.masked_fill(empty, 1.)
    reassigned = mass * fraction
    row_error = (reassigned.sum(-1)-actual.sum(-1)).abs().amax()
    col_error = (reassigned.sum(-2, keepdim=True)-col).abs().amax()
    return fraction, row_error, col_error, empty.sum()


def _batch(q, k, v, ref_k, ref_v, outside, valid, window):
    p, peak, z, max_logit = _conditional(q, k)
    r, new_peak, new_z, high = _conditional(q, ref_k)
    max_logit = torch.maximum(max_logit, high)
    old_context = p @ v
    p_sum = p.sum(-1, keepdim=True)
    if outside is None:
        ext, ext_peak, ext_z, ext_sum = _outside(peak, z, old_context, p_sum)
    else:
        out_k, out_v = outside
        out_p, ext_peak, ext_z, high = _conditional(q, out_k)
        max_logit = torch.maximum(max_logit, high)
        ext = out_p @ out_v
        ext_sum = out_p.sum(-1, keepdim=True)

    old, old_ext = _masses(peak, z, ext_peak, ext_z, valid)
    new, new_ext = _masses(new_peak, new_z, ext_peak, ext_z, valid)
    # Near saturation, the difference of the small outside masses is safer.
    change = torch.where(old+new > 1., old_ext-new_ext, new-old)
    shared = torch.minimum(old, new)
    old_ind, row0, col0, zero0 = _independent(p, old)
    new_ind, row1, col1, zero1 = _independent(r, new)
    norm_error = torch.maximum(
        (old*p_sum + old_ext*ext_sum - valid).abs().amax(),
        (new*r.sum(-1, keepdim=True) + new_ext*ext_sum - valid).abs().amax())
    checks = torch.stack((torch.maximum(row0, row1), torch.maximum(col0, col1),
                          norm_error, max_logit, zero0 + zero1))
    doses = {}

    def save(name, delta):
        # Sum squared norms across heads now, take sqrt only after all batches.
        doses[name] = torch.linalg.vector_norm(delta, dim=-1).square_().sum(0)

    rolled = ref_v.unflatten(-2, (-1, window)).roll(window//2, -2).flatten(-3, -2)

    def swap(base, target):
        # Common mass changes conditional context. The gain/loss uses the
        # endpoint carrying more mass. This avoids adding and subtracting a
        # potentially huge old conditional when old mass vanishes (or vice versa).
        dominant = torch.where(change >= 0., target, base)
        transfer = change * (dominant-ext)
        return torch.addcmul(transfer, shared, target-base)

    for a, b, base, suffix in ((p, r, old_context, ""), (old_ind, new_ind, old_ind @ v, "_ind")):
        save("k"+suffix, swap(base, b @ v))
        save("v"+suffix, old * (a @ (ref_v-v)))
        save("kv"+suffix, swap(base, b @ ref_v))
        if not suffix:
            save("v_roll", old * (a @ (rolled-v)))
            save("kv_roll", swap(base, b @ rolled))
    doses["mass_old"] = old.squeeze(-1).sum(0)
    doses["mass_new"] = new.squeeze(-1).sum(0)
    return doses, checks


@torch.inference_mode()
def _run(query, support, heads, window, head_batch, joint):
    for item in (query, support):
        if not isinstance(item, dict) or set(item) != {"q", "k", "v"}:
            raise ValueError("expected exactly q, k, v")
    if any(type(n) is not int or n < 1 for n in (heads, window, head_batch)) or window % 2:
        raise ValueError("positive heads, head_batch and even window required")
    x = query["q"]
    tensors = [*query.values(), *support.values()]
    if any(not isinstance(t, torch.Tensor) or t.ndim != 2 or t.dtype != torch.bfloat16
           for t in tensors) or any(t.shape != x.shape or t.device != x.device for t in tensors):
        raise ValueError("expected aligned BF16 matrices on one device")
    n, width = x.shape
    if n % window or n < 2*window or not width or width % heads:
        raise ValueError("incomplete windows or heads")
    if x.is_cuda and torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("disable TF32 matmul for influence")
    if not torch.stack([torch.isfinite(t).all() for t in tensors]).all():
        raise ValueError("nonfinite Q/K/V")

    src, recv, valid, other = _layout(n//window, window, joint, x.device)
    n_receivers = len(recv) if joint else n-window
    valid = valid.unsqueeze(-1).float()
    checks, totals = [], {}
    with torch.autocast(x.device.type, enabled=False):
        def split(t):
            return t.view(n, heads, -1).transpose(0, 1)

        rows = split(x)[:, recv]
        keys, values = split(query["k"]), split(query["v"])
        fields = [a[:, src] for a in (keys, values, split(support["k"]), split(support["v"]))]
        for start in range(0, heads, head_batch):
            sl = slice(start, start+head_batch)
            outside = None if other is None else (keys[sl, other].float(), values[sl, other].float())
            doses, check = _batch(rows[sl].float(), *(t[sl].float() for t in fields),
                                  outside, valid, window)
            checks.append(check)
            for key, value in doses.items():
                if key in totals:
                    totals[key].add_(value)
                else:
                    totals[key] = value

        scores = {k: (v/heads if k.startswith("mass_") else v.sqrt()).sum(-1)/n_receivers
                  for k, v in totals.items()}
        for field in ("k", "v"):
            diff = query[field][src].float() - support[field][src].float()
            scores[field+"_l2"] = torch.linalg.vector_norm(diff, dim=-1).mean(-1)

    checks = torch.stack(checks)
    output = torch.stack(list(scores.values()))
    if not (checks.isfinite().all() & output.isfinite().all()):
        raise FloatingPointError("nonfinite attention or influence")
    row, col, norm, high = checks[:, :4].amax(0).tolist()
    audit = dict(n_sources=len(src), n_receivers=n_receivers,
                 max_row_error=row, max_col_error=col, max_col_error_per_row=col/n_receivers,
                 max_norm_error=norm, max_abs_logit=high,
                 zero_mass_heads=int(checks[:, 4].sum()))
    return dict(zip(scores, output.tolist())), audit

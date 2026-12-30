"""V7. Keep the query's own-window write and compete only for its outside mass.

The three input banks are post-RoPE SDPA operands in physical window order.
The actual BF16 pre-projection context, including its kernel rounding error,
is the anchor for all edits. No support Q participates in the calculation.
"""
import hashlib
import json
import math
import re

import torch

from .runlog import tensor_digest

ARMS = tuple("ymesqwd")
_N = 48
_TOL = 3e-5


def _require(ok, why):
    if not ok:
        raise ValueError("V7: " + why)


def _design(indices, heads, window, rows, width):
    _require(all(type(i) is int and i > 0 for i in (heads, window, rows, width))
             and rows >= 2 * window and rows % window == window % 4 == width % heads == 0,
             "incomplete heads or physical windows")
    if isinstance(indices, torch.Tensor):
        _require(indices.ndim == 1 and indices.dtype == torch.long, "expected long vector")
        indices = indices.tolist()
    _require(type(indices) is list and len(indices) == _N
             and all(type(i) is int and 0 <= i < rows for i in indices)
             and len(set(indices)) == _N
             and all(i % 4 == j % 4 and i == indices[j-j%4] + j%4 for j, i in enumerate(indices)),
             "expected twelve distinct cells, each in native subrow order")
    if rows == 2304 and window == 64:
        # Six by six windows of 4x4 merger cells. The slot shift acts on
        # the selected raster list, not on physical window numbers.
        cells = [96*(i//384) + 4*(i//64 % 6) + 24*(i//16 % 4) + i//4 % 4
                 for i in indices[::4]]
        _require(cells == sorted(cells), "selected cells not in raster order")
    return dict(schema="e002/compete-op-v1", indices=indices, heads=heads,
                window=window, rows=rows, width=width)


def _read(bank, q, local, stock=False):
    """Condition on leaving the receiver's window. No 1 - mass subtraction."""
    k, v = (bank[key].reshape(len(bank[key]), len(q), -1).transpose(0, 1).float()
            for key in "kv")
    logits = (q @ k.transpose(1, 2)) * (q.size(-1)**-.5)
    full = logits.softmax(-1) if stock else None
    logits.masked_fill_(local, -torch.inf)
    peak = logits.amax(-1)
    # Keep the peak apart until taking the LSE difference. Large equal
    # logits must not erase a difference in the number of tied senders.
    tail = (logits - peak.unsqueeze(-1)).logsumexp(-1)
    return logits, v, logits.softmax(-1) @ v, peak, tail, full


def _change(base, mass, direction):
    step = mass.unsqueeze(-1) * direction
    # Preserve signed zeros on exact no-ops, including self-replay.
    out = torch.where(step == 0, base, base + step).bfloat16()
    return out.transpose(0, 1).flatten(1).contiguous(), step


def _forward(query, ref, wrong, context, indices, heads, window):
    q, base = (x.index_select(0, indices).reshape(_N, heads, -1).transpose(0, 1).float()
               for x in (query["q"], context))
    local = indices[:, None] // window == torch.arange(len(context), device=q.device) // window
    a, x, u, aq, tq, full = _read(query, q, local, stock=True)
    b, z, v, ar, tr, _ = _read(ref, q, local)
    _, _, vw, aw, tw, _ = _read(wrong, q, local)
    p = full.masked_fill(local, 0.).sum(-1).clamp_max(1.)
    alpha = ((ar-aq) + (tr-tq)).sigmoid()
    diff, other = v-u, vw-u
    squared = (p.unsqueeze(-1)*diff).square().sum(-1)
    total = squared.sum(-1, keepdim=True)
    rms = ((alpha.square()*squared).sum(-1, keepdim=True)
           / total.masked_fill(total == 0, 1.)).sqrt()
    # Mean reference LSE for q, centered to avoid losing the log-count term.
    offset = ar[:, :1]
    q_only = ((offset-aq) + (ar-offset).mean(-1, True) + (tr.mean(-1, True)-tq)).sigmoid()
    gates = dict(y=alpha, m=alpha.mean(-1, True).expand_as(alpha), e=rms.expand_as(alpha),
                 s=alpha.roll(_N//2, 1), q=q_only,
                 w=((aw-aq) + (tw-tq)).sigmoid(), d=alpha)
    size, other_size = (t.norm(dim=-1, keepdim=True) for t in (diff, other))
    empty = (size == 0) | (other_size == 0)
    matched = other / other_size.masked_fill(empty, 1.) * size
    matched.masked_fill_(empty, 0.)
    outputs, steps = {}, {}
    for arm, gate in gates.items():
        outputs[arm], steps[arm] = _change(base, p*gate, matched if arm == "d" else diff)

    # Re-read the original bank through the support path (no full softmax).
    _, _, replica, ac, tc, _ = _read(query, q, local)
    replay, _ = _change(base, p*((ac-aq)+(tc-tq)).sigmoid(), replica-u)

    # Independent joint softmax, retaining exactly the original local weights.
    joint = torch.cat((a, b), -1).softmax(-1)
    left, right = joint.chunk(2, -1)
    inside = full.masked_fill(~local, 0.)
    direct = inside @ x + p.unsqueeze(-1)*(joint @ torch.cat((x, z), 1))
    stock = full @ x
    error = stock - base
    norm_error = (matched.norm(dim=-1, keepdim=True)-size).abs().masked_fill(empty, 0.)
    # Unmatchable rows retain base. Account for any missing y energy by head.
    lost = steps["y"].square().sum(-1).masked_fill(~empty.squeeze(-1), 0.).sum(-1)
    checks = dict(
        stock_max_abs=error.abs().amax(), stock_rmse=error.square().mean().sqrt(),
        joint_max_abs=(direct - (stock + steps["y"])).abs().amax(),
        joint_alpha_max_abs=(right.sum(-1)-alpha).abs().amax(),
        value_scale=torch.maximum(x.abs().amax(), z.abs().amax()).clamp_min(1.),
        local_leak_max=(left+right).masked_fill(~local, 0.).amax(),
        mass_max_abs=(inside.sum(-1)+p*joint.sum(-1)-1.).abs().amax(),
        d_norm_max_abs=norm_error.amax(),
        d_norm_max_rel=(norm_error / size.masked_fill(empty, 1.)).amax(),
        d_lost_energy=lost.sum())
    counts = dict(zero_p=(p == 0).sum(), zero_energy_heads=(total == 0).sum(),
                  d_skipped=empty.sum(), zero_true=(size == 0).sum(),
                  zero_wrong=(other_size == 0).sum())
    audit = dict(zip(checks, torch.stack(list(checks.values())).tolist()))
    audit.update(zip(counts, torch.stack(list(counts.values())).tolist()))
    audit.update(d_head_lost_energy=lost.tolist(), base_sha=tensor_digest(context.index_select(0, indices)),
                 self_sha=tensor_digest(replay), joint_bound=_TOL*audit["value_scale"])
    return outputs, audit, p, gates, steps


def _distribution(t):
    return dict(min=t.min().item(), mean=t.mean().item(), std=t.std(unbiased=False).item(),
                max=t.max().item(), cell_mean=t.view(len(t), 12, 4).mean((0, 2)).tolist())


def _summaries(outputs, base, p, gates, steps):
    # Small receiver-only reductions in FP64 on CPU. Pre- and post-rounding
    # doses use the exact same rows. Energy sums over rows and head channels.
    p = p.cpu().double()
    gates = torch.stack(list(gates.values())).cpu().double()
    steps = torch.stack(list(steps.values())).cpu().double()
    ys = torch.stack(list(outputs.values())).cpu()
    base = base.cpu()
    _require(ys.isfinite().all(), "nonfinite BF16 edit")
    changed = (ys.view(torch.int16) != base.view(torch.int16)).any(-1)
    delta = (ys.double()-base.double()).reshape(len(ys), _N, len(p), -1)
    l2 = delta.flatten(2).norm(dim=-1)
    dose = {}
    for j, arm in enumerate(ARMS):
        dose[arm] = dict(sha=tensor_digest(ys[j]), changed_rows=int(changed[j].sum()),
                         changed_cells=int(changed[j].view(12, 4).any(-1).sum()),
                         l2_mean=l2[j].mean().item(),
                         cell_l2=l2[j].view(12, 4).mean(1).tolist(),
                         head_alpha_sum=gates[j].sum(-1).tolist(),
                         head_mass=(p*gates[j]).sum(-1).tolist(),
                         head_energy=steps[j].square().sum((1, 2)).tolist(),
                         head_actual_energy=delta[j].square().sum((0, 2)).tolist())
    alpha = gates[0]
    return dict(dose=dose, p=_distribution(p), alpha=_distribution(alpha),
                head_p=p.mean(-1).tolist(), head_mean=alpha.mean(-1).tolist(),
                head_std=alpha.std(-1, unbiased=False).tolist())


def _checksum(fields):
    raw = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


@torch.inference_mode()
def build(query, ref, wrong, context, indices, *, heads=16, window=64):
    """Return ({y,m,e,s,q,w,d: BF16 [48,width]}, JSON witness) in indices order."""
    banks = (query, ref, wrong)
    _require(all(isinstance(b, dict) and set(b) == set("qkv") for b in banks), "expected q,k,v")
    tensors = [context, *(t for b in banks for t in b.values())]
    _require(all(isinstance(x, torch.Tensor) and x.ndim == 2 and x.dtype == torch.bfloat16
                 and x.shape == context.shape and x.device == context.device for x in tensors),
             "expected aligned BF16 matrices on one device")
    _require(isinstance(indices, torch.Tensor), "expected tensor indices")
    design = _design(indices, heads, window, *context.shape)
    indices = indices.to(context.device)
    if context.is_cuda and torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("disable TF32 matmul for V7")
    _require(torch.stack([t.isfinite().all() for t in tensors]).all(), "nonfinite inputs")
    with torch.autocast(context.device.type, enabled=False):
        outputs, audit, p, gates, steps = _forward(query, ref, wrong, context, indices, heads, window)
        summaries = _summaries(outputs, context.index_select(0, indices), p, gates, steps)
    witness = dict(**design, **audit, **summaries)
    witness["checksum"] = _checksum(witness)
    validate(witness, design["indices"], heads=heads, window=window,
             rows=len(context), width=context.size(1))
    return outputs, witness


def validate(witness, indices, *, heads=16, window=64, rows=2304, width=1280):
    """Offline checks. Return per-arm doses, including the selected output SHA.

    Callers compare those hashes to actual projection inputs. The checksum
    protects the record from corruption, not from substituting different banks.
    """
    design = _design(indices, heads, window, rows, width)
    _require(type(witness) is dict, "expected witness")
    w = witness.copy()
    checksum = w.pop("checksum", None)
    _require(checksum == _checksum(w) and all(w.get(k) == v for k, v in design.items()),
             "checksum or design mismatch")

    def sha(s):
        return type(s) is str and re.fullmatch("[0-9a-f]{64}", s)

    def scalar(x, limit=math.inf):
        return type(x) is float and math.isfinite(x) and 0 <= x <= limit

    def vector(v, n, limit=math.inf):
        return type(v) is list and len(v) == n and all(scalar(x, limit) for x in v)

    def close(x, y):
        return math.isclose(x, y, abs_tol=1e-12, rel_tol=_TOL)

    def count(n, limit):
        return type(n) is int and 0 <= n <= limit

    errors = {"stock_max_abs", "stock_rmse", "joint_max_abs", "joint_alpha_max_abs", "value_scale",
              "joint_bound", "local_leak_max", "mass_max_abs", "d_norm_max_abs", "d_norm_max_rel",
              "d_lost_energy"}
    counts = {"zero_p", "zero_energy_heads", "d_skipped", "zero_true", "zero_wrong"}
    _require(set(w) == set(design) | errors | counts | {"base_sha", "self_sha", "alpha", "p",
             "head_mean", "head_std", "head_p", "dose", "d_head_lost_energy"}, "witness fields")
    _require(sha(w["base_sha"]) and w["self_sha"] == w["base_sha"], "self-replay mismatch")
    _require(all(scalar(w[k]) for k in errors) and w["value_scale"] >= 1.
             and w["joint_bound"] == _TOL*w["value_scale"]
             and w["joint_max_abs"] <= w["joint_bound"]
             and w["joint_alpha_max_abs"] <= _TOL and w["mass_max_abs"] <= _TOL
             and w["local_leak_max"] == 0., "joint softmax, mass or window leakage")
    _require(all(count(w[k], heads*_N) for k in counts) and w["zero_energy_heads"] <= heads
             and max(w["zero_true"], w["zero_wrong"]) <= w["d_skipped"]
             <= w["zero_true"]+w["zero_wrong"], "degenerate counts")
    for name, means in (("alpha", "head_mean"), ("p", "head_p")):
        stats = w[name]
        _require(type(stats) is dict and set(stats) == {"min", "mean", "std", "max", "cell_mean"}
                 and all(scalar(stats[k], 1.) for k in ("min", "mean", "std", "max"))
                 and vector(stats["cell_mean"], 12, 1.) and vector(w[means], heads, 1.)
                 and stats["min"] <= stats["mean"]+1e-12 <= stats["max"]+2e-12
                 and close(stats["mean"], sum(stats["cell_mean"])/12)
                 and close(stats["mean"], sum(w[means])/heads), "distribution " + name)
    _require(vector(w["head_std"], heads, .5+1e-10), "alpha deviation")
    dose = w["dose"]
    _require(type(dose) is dict and set(dose) == set(ARMS), "arm coverage")
    for a, d in dose.items():
        _require(type(d) is dict and set(d) == {"sha", "changed_rows", "changed_cells", "l2_mean",
                 "cell_l2", "head_alpha_sum", "head_mass", "head_energy", "head_actual_energy"}
                 and sha(d["sha"]) and count(d["changed_rows"], _N) and count(d["changed_cells"], 12)
                 and d["changed_cells"] <= d["changed_rows"] <= 4*d["changed_cells"]
                 and (d["changed_rows"] == 0) == (d["sha"] == w["base_sha"])
                 and scalar(d["l2_mean"]) and vector(d["cell_l2"], 12)
                 and close(sum(d["cell_l2"])/12, d["l2_mean"])
                 and vector(d["head_energy"], heads) and vector(d["head_actual_energy"], heads)
                 and vector(d["head_alpha_sum"], heads, _N+_TOL)
                 and vector(d["head_mass"], heads, _N+_TOL), "dose " + a)
        for i, p in enumerate(w["head_p"]):
            mass, gate = d["head_mass"][i], d["head_alpha_sum"][i]
            _require(mass <= min(_N*p, gate)+_TOL, "outside mass " + a)
            if a in "ymsd":
                _require(close(gate, _N*w["head_mean"][i]), "alpha sum " + a)
            if a in "me":
                _require(close(mass, p*gate), "constant gate " + a)
    y, e, d = (dose[a]["head_energy"] for a in "yed")
    lost = w["d_head_lost_energy"]
    _require(vector(lost, heads) and close(sum(lost), w["d_lost_energy"])
             and (w["d_skipped"] > 0 or sum(lost) == 0.) and w["d_norm_max_rel"] <= _TOL
             and dose["d"]["head_mass"] == dose["y"]["head_mass"]
             and all(close(y[i], e[i]) and close(y[i], d[i]+lost[i]) for i in range(heads)),
             "direction or energy control")
    return dose

"""U1. Nominate a correction on one recipient question, then rotate all 12 query rows."""
import hashlib
import math

import torch

from .main_table import candidates
from .questions import NONE

SHAPE = (12, 3584)
ANGLE = 1 / 64
DIRECTIONS = ("b", "t", "l", "j", "bt", "bl", "db", "dt", "dl", "dj")
ARMS = ("a",) + tuple(d + sign for d in DIRECTIONS for sign in "+-")


def _contrast(q):
    target = q["truth_letter"]
    if q["kind"] == "binary":
        names = ["Yes", "No"]
        rivals = [n for n in names if n != target]
    elif q["kind"] in ("type", "location"):
        names = list(q["options"])
        menu = q["menu"]
        if (set(names) != set(menu) or NONE not in menu.values()
                or len(set(menu.values())) != len(names)
                or menu[target] != q["truth_semantic"]):
            raise ValueError("inconsistent recipient menu or truth")
        # For a visible defect, compare only concrete answers. For a normal item,
        # NONE is the target and every concrete answer competes with it.
        rivals = [n for n in names if n != target and menu[n] != NONE]
    else:
        raise ValueError("unknown question kind")
    if target not in names or not rivals:
        raise ValueError("invalid recipient contrast")
    return names, target, rivals


def nominate(lm, packed, q):
    """Return the raw query-only gradient in raster order. q always belongs to the recipient."""
    names, target, rivals = _contrast(q)
    ids = candidates(q)
    if (lm.text.config._attn_implementation != "sdpa" or lm.model.training
            or any(p.requires_grad for p in lm.model.parameters())):
        raise ValueError("need a frozen SDPA model in eval mode")
    x = packed.embeds
    if (x.dtype != torch.bfloat16 or x.ndim != 3 or x.size(0) != 1 or x.size(2) != SHAPE[1]
            or packed.pred_row != x.size(1) - 1 or packed.query_rows.shape != (SHAPE[0],)):
        raise ValueError("unexpected U1 packing")
    with torch.inference_mode(False), torch.enable_grad(), torch.autocast(x.device.type, enabled=False):
        # Packed tensors may have been built inside inference_mode. Only the
        # selected visual values are leaves, even for a donor forward.
        rows = packed.query_rows.clone()
        if not bool(((rows >= 0) & (rows < packed.pred_row)).all() & (rows.diff() > 0).all()):
            raise ValueError("invalid query rows")
        leaf = x.detach()[0, rows].float().requires_grad_(True)
        embeds = x.detach().index_copy(1, rows, leaf.bfloat16().unsqueeze(0))
        hidden = lm.text(inputs_embeds=embeds, position_ids=packed.pos.clone(),
                         use_cache=False, return_dict=True).last_hidden_state
        weight = lm.model.lm_head.weight[ids].float()
        scores = torch.log_softmax(weight @ hidden[0, -1].float(), -1)
        others = scores[[names.index(name) for name in rivals]]
        margin = scores[names.index(target)] - torch.logsumexp(others, 0)
        grad, = torch.autograd.grad(margin, leaf)
        grad = grad.detach().cpu().contiguous()
        scores, margin = scores.detach().cpu(), margin.detach().cpu()
    norms = grad.double().norm(dim=1)
    if not (scores.isfinite().all() and margin.isfinite() and norms.isfinite().all() and (norms > 0).all()):
        raise ValueError("nonfinite nomination or zero query gradient")
    meta = dict(scores=dict(zip(names, scores.tolist())), margin=float(margin), target=target, rivals=rivals,
                grad_sha256=hashlib.sha256(grad.numpy().tobytes()).hexdigest(),
                grad_norm=float(norms.norm()), grad_row_norm=norms.tolist(), grad_abs_max=float(grad.abs().max()))
    return grad, meta


def _matrix(x, dtype):
    if (x.shape != SHAPE or x.device.type != "cpu" or x.dtype != dtype or not x.isfinite().all()):
        raise ValueError(f"expected finite CPU {dtype} rows of shape {SHAPE}")
    return x.double()


def _unit(v, name, minimum=0.):
    size = v.norm(dim=1, keepdim=True)
    if not (size > minimum).all():
        raise ValueError(f"degenerate row in {name}")
    return v / size


def _tangent(v, radial, name):
    projected = v - (v * radial).sum(1, keepdim=True) * radial
    # Reject radial inputs even if FP64 projection leaves roundoff.
    return _unit(projected, name, 1e-12 * v.norm(dim=1, keepdim=True))


def _dose(base, radial, radius, y, arm):
    actual = _matrix(y, torch.bfloat16)
    unit = _unit(actual, arm)
    angle = 2 * torch.asin((unit - radial).norm(dim=1).clamp(max=2) / 2)
    error = (actual.norm(dim=1) / radius[:, 0] - 1).abs()
    delta = (actual - base).norm(dim=1)
    changed = int((delta > 0).sum())
    if arm != "a" and (changed != SHAPE[0] or not (angle > 0).all()):
        raise ValueError(f"ineffective BF16 rotation in {arm}")
    return dict(angle_min=float(angle.min()), angle_mean=float(angle.mean()), angle_max=float(angle.max()),
                norm_error_max=float(error.max()), changed_rows=changed,
                angle=angle.tolist(), norm_error=error.tolist(), delta_l2=delta.tolist())


@torch.no_grad()
def geometry(x, other, grads, donor_grads, order, donor_order):
    """Rotate in FP64, then measure each BF16 intervention against x in recipient raster order."""
    for ranks in (order, donor_order):
        if any(type(i) is not int for i in ranks) or sorted(ranks) != list(range(SHAPE[0])):
            raise ValueError("consensus order must permute all twelve local rows")
    if set(grads) != set("btl") or set(donor_grads) != set("btl"):
        raise ValueError("need b, t and l gradients from both items")
    base = _matrix(x, torch.bfloat16)
    radius = base.norm(dim=1, keepdim=True)
    radial = _unit(base, "recipient")
    donor = _unit(_matrix(other, torch.bfloat16), "donor")
    # Both order lists map rank to raster index. Invert only the recipient's.
    match = torch.tensor(donor_order)[torch.tensor(order).argsort()]
    directions = {}
    for k in "btl":
        directions[k] = _tangent(_matrix(grads[k], torch.float32), radial, k)
        source = _tangent(_matrix(donor_grads[k], torch.float32), donor, "source " + k)
        directions["d" + k] = _tangent(source[match], radial, "d" + k)
    for name, terms in (("j", ("b", "t", "l")), ("bt", ("b", "t")), ("bl", ("b", "l")),
                        ("dj", ("db", "dt", "dl"))):
        directions[name] = _unit(sum(directions[k] for k in terms), name, 1e-12)

    arms = {"a": x.clone()}
    for name in DIRECTIONS:
        step = math.sin(ANGLE) * radius * directions[name]
        center = math.cos(ANGLE) * base
        arms[name + "+"] = (center + step).bfloat16()
        arms[name + "-"] = (center - step).bfloat16()
    dose = {arm: _dose(base, radial, radius, y, arm) for arm, y in arms.items()}
    return arms, dose

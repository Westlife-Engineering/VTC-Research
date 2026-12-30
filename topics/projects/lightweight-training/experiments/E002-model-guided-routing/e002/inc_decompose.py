"""D6.5. Factor the normal contribution to each Q reader on its live trajectory.

S is the 64 original anchors, E the 512 extras, F their union. The first
letter selects the total normal probability, the second the conditional
normal value. roll/norm move only the conditional E value across Q rows.
Neither the keys nor the cached values are mutated. Run with FP32 matmul
(TF32 off) and without autocast.
"""
import math

import torch


ARMS = ("SS", "SF", "FS", "FF", "roll", "norm", "odds9")
METRICS = (
    "pS", "pF", "p", "sat_low", "sat_high", "mass_err", "mask_err",
    "direct_err", "norm_err", "tiny", "delta_S", "delta_F", "changed_S",
    "changed_F", "cast_err", "alpha", "alpha_low", "alpha_high", "min_E",
    "delta_uF", "uF_norm_delta", "uF_err",
)
SAT = 1e-5
TINY = 1e-12


def _relative(x, reference):
    return (x - reference).abs().amax() / reference.abs().amax().clamp_min(1.)


def _mix(a, b):
    # Compute both weights even when the larger one rounds to exactly one.
    return torch.cat((a, b), -1).softmax(-1).split(1, -1)


def _part(logits, values):
    probs = logits.softmax(-1)
    return logits.logsumexp(-1, keepdim=True), probs @ values, probs


def decompose(arm, q, k, v, groups, scale):
    """Return only the 24 Q outputs [1,24,H,D] and one FP32 METRICS vector.

    Errors and deltas are maxima. direct_err and uF_err use max(1, peak
    absolute reference) as divisor. norm_err uses the same convention for
    the E lengths. changed_* counts elements after the cast, as a fraction.
    tiny counts E rows at or below TINY. For norm, a tiny source or recipient
    leaves the recipient intact. alpha is the S share within F.
    """
    assert arm in ARMS and q.ndim == k.ndim == v.ndim == 4
    assert q.shape[0] == 1 and q.shape[2] == 65 and groups > 0
    assert k.shape == v.shape == (1, q.size(1) // groups, 656, q.size(-1))
    assert q.size(1) == k.size(1) * groups and q.dtype == k.dtype == v.dtype
    if scale is None:
        scale = q.size(-1) ** -.5
    key = k[0].repeat_interleave(groups, 0).float()
    val = v[0].repeat_interleave(groups, 0).float()
    logits = (q[0, :, 2:26].float() @ key.transpose(1, 2)) * scale
    # Full columns 593+i are the physical packed Q rows, including self.
    col = torch.arange(656, device=q.device)
    future = col[None, :] > col[593:617, None]
    logits.masked_fill_(future, -torch.inf)
    logits = logits - logits.amax(-1, keepdim=True)
    ref = col - 15
    extra = (ref >= 0) & (ref < 576) & ((ref % 3 != 0) | ((ref // 24) % 3 != 0))
    thin = logits.masked_fill(extra, -torch.inf)
    # Independent direct references include both the normal and the other keys.
    direct_s, direct_f = thin.softmax(-1), logits.softmax(-1)
    other_l = torch.cat((logits[..., :15], logits[..., 591:617]), -1)
    other_v = torch.cat((val[:, :15], val[:, 591:617]), 1)
    lw, w, aw = _part(other_l, other_v)
    normal_v = val[:, 15:591]
    ls, us, a_s = _part(thin[..., 15:591], normal_v)
    lf, uf, a_f = _part(logits[..., 15:591], normal_v)
    le, ue, a_e = _part(logits[..., 15:591].masked_fill(~extra[15:591], -torch.inf), normal_v)
    ps, ns = _mix(ls, lw)
    pf, nf = _mix(lf, lw)
    alpha, beta = _mix(ls, le)
    ss = ps * us + ns * w
    ff = pf * uf + nf * w
    length = ue.norm(dim=-1, keepdim=True)
    norm_err = length.new_zeros(())
    u = us if arm in ("SS", "FS", "odds9") else uf
    p, n = (ps, ns) if arm in ("SS", "SF") else (pf, nf)
    if arm == "odds9":
        p, n = _mix(ls + math.log(9.), lw)
    elif arm in ("roll", "norm"):
        donor = ue.roll(7, dims=1)
        if arm == "norm":
            src = length.roll(7, dims=1)
            valid = (length > TINY) & (src > TINY)
            donor = torch.where(valid, donor * (length / src.clamp_min(TINY)), ue)
            norm_err = _relative(donor.norm(dim=-1, keepdim=True), length)
        # Keep the untouched FF expression bitwise intact when the shift is zero.
        u = uf + beta * (donor - ue)
    out = p * u + n * w
    cast = out.to(q.dtype)
    mass_err = torch.stack((
        (a_s.sum(-1, True) - 1).abs(), (a_e.sum(-1, True) - 1).abs(),
        (a_f.sum(-1, True) - 1).abs(), (aw.sum(-1, True) - 1).abs(),
        (alpha + beta - 1).abs(), (p + n - 1).abs(),
        (direct_s[..., 15:591].sum(-1, True) - ps).abs(),
        (direct_f[..., 15:591].sum(-1, True) - pf).abs(),
    )).amax()
    mask_err = torch.stack((
        (direct_s * (future | extra)).amax(), (direct_f * future).amax(),
        (aw[..., 15:] * future[:, 591:617]).amax(),
        (a_s * extra[15:591]).amax(), (a_e * ~extra[15:591]).amax(),
    )).amax()
    direct_err = torch.maximum(_relative(ss, direct_s @ val), _relative(ff, direct_f @ val))
    stats = torch.stack((
        ps.mean(), pf.mean(), p.mean(), (p <= SAT).float().mean(), (n <= SAT).float().mean(),
        mass_err, mask_err, direct_err, norm_err, (length <= TINY).float().mean(),
        (out - ss).abs().amax(), (out - ff).abs().amax(),
        (cast != ss.to(q.dtype)).float().mean(), (cast != ff.to(q.dtype)).float().mean(),
        (out - cast.float()).abs().amax(), alpha.mean(), (alpha <= SAT).float().mean(),
        (beta <= SAT).float().mean(), length.amin(), (u - uf).abs().amax(),
        (u.norm(dim=-1) - uf.norm(dim=-1)).abs().amax(),
        _relative(alpha * us + beta * ue, uf),
    ))
    return cast.transpose(0, 1).unsqueeze(0).contiguous(), stats

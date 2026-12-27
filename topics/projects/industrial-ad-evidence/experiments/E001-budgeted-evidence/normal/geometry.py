"""NORMAL1. A two-dimensional, one-sided, geometrically bounded tangent approximation."""

import numpy as np
import torch
import torch.nn.functional as F
from common import sha, expired
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import read
from smalltower.score import load, TAPS
from smalltower.encoder import digest

SIDE = 280
R = 2
DIAG = ((1, 1), (-1, 1), (1, -1), (-1, -1))
MOVES = ((R, 0), (-R, 0), (0, R), (0, -R))


def shift(x, dx, dy):
    b = F.pad(x.float(), (R, R, R, R), mode="reflect").to(x.dtype)
    return b[:, :, R - dy : R - dy + SIDE, R - dx : R - dx + SIDE].contiguous()


def encode(net, x, move=None):
    if move is not None:
        x = shift(x, *move)
    return F.normalize(net.forward(x, SIDE, (12,))[12].float(), dim=-1).reshape(-1, 384)


def axes(d):
    a, b = d.unbind(-1)
    t = torch.linalg.vector_norm(a, dim=-1, keepdim=True)
    u = a / t
    r = (b * u).sum(-1, keepdim=True)
    z = b - u * r
    h = torch.linalg.vector_norm(z, dim=-1, keepdim=True)
    v = z / h
    assert torch.isfinite(v).all() and min(t.min(), h.min()) > 1e-6
    return u, v, t, r, h


def geometry(ref, p):
    a, b, c, d = ref[1:]
    raw = torch.stack(((a - b) * 0.5, (c - d) * 0.5), dim=-1)
    u, v, t, r, h = axes(raw)
    gen = torch.Generator(device=a.device).manual_seed(int(sha(("NORMAL/" + p).encode())[:12], 16))
    noise = torch.randn(raw.shape, device=a.device, generator=gen)
    x, y, *_ = axes(noise)

    def moved(u):
        z = u.reshape(10, 10, 8, 4, -1)
        return z.roll((3, 4), dims=(0, 1)).reshape_as(u)

    def other(u):
        return u.reshape(100, 8, 4, -1).roll(1, 1).reshape_as(u)

    banks = {}
    errors = {}
    for name, l, m in (
        ("geom", u, v),
        ("place", moved(u), moved(v)),
        ("reference", other(u), other(v)),
        ("random", x, y),
    ):
        bank = torch.stack((l * t, l * r + m * h), -1)
        if name == "geom":
            torch.testing.assert_close(bank, raw, atol=1e-6, rtol=0.0)
            bank = raw
        err = ((bank.transpose(1, 2) @ bank) - (raw.transpose(1, 2) @ raw)).abs().max().item()
        assert err < 1e-5
        errors[name] = err
        banks[name] = bank
    return banks, dict(gram_error=errors, minimum=float(min(t.min(), h.min())))


def solve(e, j):
    """Return explained squared norms. Exact 2D least squares over |a|+|b|<=1."""
    u, v = j.double().unbind(-1)
    x = e.double()
    a = (u * u).sum(-1)
    b = (v * v).sum(-1)
    c = (u * v).sum(-1)
    g = (u * x).sum(-1)
    h = (v * x).sum(-1)
    det = a * b - c * c
    alpha = (b * g - c * h) / det
    beta = (a * h - c * g) / det
    free = g * alpha + h * beta
    outside = alpha.abs() + beta.abs() > 1
    # Optimize on each face, including endpoints.
    edges = []
    for s, t in DIAG:
        d = a + b - 2 * s * t * c
        q = t * h - s * g + a - s * t * c
        z = (q / d).clip(0, 1)
        edges.append(2 * s * g - a + z * (2 * q - z * d))
    bounded = torch.where(outside, torch.stack(edges).amax(0), free)
    assert torch.all((bounded >= -1e-10) & (free >= bounded - 1e-10))
    return free, bounded, outside


class Setup:
    def __init__(self, model, p, curves, fit_only=False):
        self.net = model
        rows, h, g, ref = groups(p)
        job = read(curves)["index"][p][str(SIDE)]
        meta = read(job, "design.json")
        assert [r["id"] for r in rows + h] == meta["ids"] and [r["id"] for r in ref] == meta["refs"]
        self.rows = rows[:16] if fit_only else rows + h
        self.run = job
        self.ref = ref
        self.legacy = load(job, "half", SIDE)[: len(self.rows), TAPS.index(12), 2].reshape(
            len(self.rows), 400
        )
        px = [model.pixels(load_rgb(r), SIDE) for r in ref]
        self.aug = torch.stack([torch.cat([encode(model, x, m) for x in px]) for m in (None, *MOVES)])
        self.aug = self.aug.reshape(5, 8, 100, 4, 384).transpose(1, 2).reshape(5, -1, 384).contiguous()
        self.bank = self.aug[0]
        assert digest(self.bank) == read(job, "half.280.json")["ref_keys"]["12"]
        self.bases, self.diag = geometry(self.aug, p)

    def item(self, i):
        expired()
        px = self.net.pixels(load_rgb(self.rows[i]), SIDE)
        q = encode(self.net, px)
        match = (q @ self.bank.T).max(1)
        ix = match.indices
        s = 1 - match.values
        np.testing.assert_array_equal(s.cpu().numpy(), self.legacy[i])
        return px, q, s, ix

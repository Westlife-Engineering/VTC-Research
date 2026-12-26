"""Synthetic CPU tests of the three operator packets. No dataset or mask loading."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch

from expansion import modes
from sifting import operators as op
from signalops.spectral import Spectral, _zero_mean


PACKS = [
    ["BFull", "BFullAbs", "BFirst", "BPhase", "BFft"],
    ["BOne", "BOneAbs", "TentE", "TentAbs", "BLong"],
    ["BWhiteEach", "BWhiteSum", "BFullSmooth", "BHighSmooth", "TentWhite"],
]
NAMES = sum(PACKS, [])


def _gray(y):
    return Spectral(y.float().repeat(3, 1, 1))


def _noise(h, w):
    return Spectral(torch.rand((3, h, w), generator=torch.Generator().manual_seed(555)))


def _validate(q, maps, d):
    assert list(maps) == NAMES
    for x in maps.values():
        assert x.dtype == torch.float32 and x.shape == q.y.shape and x.is_contiguous()
        assert torch.isfinite(x).all() and (x >= 0).all()
    json.dumps(d, allow_nan=False)
    assert not any(isinstance(v, (dict, list, tuple)) for v in d.values())
    for key in ("full", "one", "long", "tent"):
        assert 0 <= d[f"b_{key}_reconstruction_max_abs"] <= 1e-5
    for key in ("full", "one", "long"):
        prefix = "b_" + key + "_"
        assert d[prefix+"iterations"] == sum(d[prefix+f"m{i}_sifts"] for i in range(1, 4))
        limits = sum(d[prefix+f"m{i}_stop"] == "sift_limit" for i in range(1, 4))
        assert limits == d[prefix+"limit_modes"] and bool(limits) == d[prefix+"sift_limit"]
    assert 0 <= d["b_fft_max_abs"] <= 1e-5
    assert 0 <= d["b_fft_response_max_abs"] <= 1e-5
    assert 0 <= d["b_phase_magnitude_max_rel"] <= 1e-5
    assert 0 <= d["b_phase_fallback_fraction"] <= 1.00001
    assert d["b_phase_total_bins"] == (q.y.shape[0]+64)*(q.y.shape[1]+64)


def test_specs_and_no_changes_to_original_solver():
    assert list(op.SPECS) == NAMES
    assert all(s["k"] == 0 and s["setup"] and name not in s["controls"]
               for name, s in op.SPECS.items())
    json.dumps(op.SPECS, allow_nan=False)
    original = copy.deepcopy(modes.SPECS)
    q = _noise(47, 73)
    op.compute(NAMES, q)
    assert modes.SPECS == original
    for bad in ([], ["BEMD"], ["BFull", "BFull"]):
        with pytest.raises(ValueError):
            op.compute(bad, q)
    for rgb in (q.rgb.double(), q.rgb[0], q.rgb[:2], q.rgb * float("nan")):
        with pytest.raises(ValueError):
            op.compute(["BFull"], Spectral(rgb))


def test_timing_path_only_runs_requested_dependencies(monkeypatch):
    calls = []

    def track(module, key):
        original = getattr(module, key)

        def counted(*args, **kwargs):
            calls.append(key)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, key, counted)

    track(modes, "_bemd_fit")
    for key in ("_variant", "_tents", "_first", "_spectrum", "_white", "_fit_audit"):
        track(op, key)
    for name in NAMES:
        calls.clear()
        q = _noise(47, 73)
        _, diag = op.compute([name], q, diagnostics=False)
        family = op.SPECS[name]["setup"]["family"]
        assert not diag and "_fit_audit" not in calls
        assert calls.count("_bemd_fit") == int(family == "full")
        assert calls.count("_variant") == int(family in ("one", "long"))
        assert calls.count("_tents") == int(family == "tent")
        assert calls.count("_first") == int(name == "BFirst")
        nwhite = {"BWhiteEach": 3, "BWhiteSum": 1, "TentWhite": 3}.get(name, 0)
        assert calls.count("_white") == nwhite
        assert calls.count("_spectrum") == (3 if name in ("BFft", "BPhase") else nwhite)
        assert ("_spectrum" in vars(q)) == (name == "BPhase")


@pytest.mark.parametrize("shape", [(1, 1), (5, 31), (65, 64)])
def test_constant(shape):
    q = Spectral(torch.tensor([.2, .3, .7])[:, None, None].expand(3, *shape))
    maps, d = op.compute(NAMES, q)
    _validate(q, maps, d)
    assert not any(v.any() for v in maps.values())
    assert d["b_full_converged"] is None and d["b_full_stop"] == "constant"
    assert d["b_phase_fallback_bins"] == d["b_phase_total_bins"]
    assert d["b_phase_total_energy"] == 0 and d["b_phase_fallback_fraction"] == 0


@pytest.mark.parametrize("shape", [(1, 65), (47, 1), (61, 82), (72, 95)])
def test_original_reproduction_and_packet_isolation(shape):
    q = _noise(*shape)
    full, d = op.compute(NAMES, q)
    _validate(q, full, d)
    reference, history = modes.compute("BEMD", q)
    assert torch.equal(full["BFull"], reference["BEMD"])
    for key in ("converged", "degenerate", "iterations", "extracted", "stop",
                "reconstruction_max_abs", "residual_energy_fraction"):
        assert d["b_full_"+key] == history[key]
    for j, stage in enumerate(history["stages"], 1):
        assert d[f"b_full_m{j}_stop"] == stage["stop"]
        assert d[f"b_full_m{j}_sifts"] == stage["sifts"]
        assert d[f"b_full_m{j}_ratio"] == stage["update_energy_ratio"]
    packets = []
    for pack in PACKS:
        batch, audit = op.compute(pack, Spectral(q.rgb.clone()))
        packets.append(audit)
        assert list(batch) == pack and audit.items() <= d.items()
        for name in pack:
            isolated, empty = op.compute([name], Spectral(q.rgb.clone()), diagnostics=False)
            assert not empty and torch.equal(isolated[name], batch[name])
            assert torch.equal(full[name], batch[name])
    for prefix, a, b in (("b_full_", 0, 2), ("b_tent_", 1, 2)):
        left, right = [{k: v for k, v in packets[i].items() if k.startswith(prefix)} for i in (a, b)]
        assert left and left == right


def _first(x):
    mask, counts = modes._extrema(x)
    hi, lo, _ = modes._envelopes(x, mask, counts)
    return x - .5*(hi+lo)


def test_different_residual_paths_and_cap_extension():
    t = torch.arange(64).float() - 32
    rings = torch.hypot(t[:, None], t[None, :]).sin()
    q = _gray((rings-rings.min())/(rings.max()-rings.min()))
    x = _zero_mean(q.y)
    extracted, _, _ = modes._bemd_fit(x)
    first, one = [], []
    full_input = one_input = x
    for mode in extracted:
        first.append(_first(full_input))
        one.append(_first(one_input))
        full_input = full_input-mode
        one_input = one_input-one[-1]
    maps, d = op.compute(NAMES, q)
    _validate(q, maps, d)
    for name, details in (("BFirst", first), ("BOne", one), ("BFull", extracted)):
        torch.testing.assert_close(maps[name], torch.stack(details).norm(dim=0))
    assert torch.equal(maps["BFullAbs"], sum(extracted).abs())
    assert torch.equal(maps["BOneAbs"], sum(one).abs())
    assert not torch.equal(maps["BOne"], maps["BFirst"])
    assert d["b_full_stop"] == "mode_limit" and d["b_full_m2_stop"] == "sift_limit"
    assert d["b_full_sift_limit"] and not d["b_full_converged"]
    assert d["b_long_m2_sifts"] == 9 and d["b_long_converged"]
    assert not torch.equal(maps["BFull"], maps["BLong"])
    # Hitting tolerance at exactly the eighth iteration does not count as a limit.
    gradient = torch.arange(64) + .5*torch.rand(64, 64, generator=torch.Generator().manual_seed(1))
    q = _gray((gradient-gradient.min()) / (gradient.max()-gradient.min()))
    maps, d = op.compute(["BFull", "BLong"], q)
    assert d["b_full_m2_sifts"] == 8 and d["b_full_m2_stop"] == "tolerance"
    assert not d["b_full_sift_limit"] and torch.equal(maps["BLong"], maps["BFull"])


def _smooth(x, kernel):
    for axis in [1, 0]:
        pad = [(0, 0), (0, 0)]
        pad[axis] = (len(kernel)//2, len(kernel)//2)
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(x, pad, mode="reflect"), len(kernel), axis=axis
        )
        x = np.einsum("hwk,k->hw", windows, kernel)
    return x


def _tent_reference(y):
    details = []
    for r in (4, 8, 16):
        kernel = (r-np.abs(np.arange(1-r, r))) / r**2
        low = _smooth(y, kernel)
        details.append(y-low)
        y = low
    return np.stack(details)


def _fft(x):
    return np.fft.fft2(np.pad(x, 32, mode="reflect"), norm="ortho")


def _inverse(f):
    return np.fft.ifft2(f, norm="ortho").real[32:-32, 32:-32]


def _white(x):
    f = _fft(x-x.mean())
    return _inverse(np.where(abs(f)>1e-6, np.exp(1j*np.angle(f)), 0))


@pytest.mark.parametrize("shape", [(7, 11), (63, 98), (114, 73)])
def test_tent_and_its_white_branch(shape):
    q = _noise(*shape)
    details = _tent_reference(_zero_mean(q.y).numpy().astype(np.float64))
    maps, _ = op.compute(["TentE", "TentAbs", "TentWhite"], q)
    np.testing.assert_allclose(maps["TentE"], np.linalg.norm(details, axis=0), atol=3e-7)
    np.testing.assert_allclose(maps["TentAbs"], np.abs(details.sum(0)), atol=3e-7)
    # The white path intentionally sees the actual FP32 details near the threshold.
    parts = op._tents(_zero_mean(q.y))[0]
    references = [_white(p.numpy().astype(np.float64)) for p in parts]
    kernel = np.exp(-np.arange(-6, 7)**2/8)
    expected = _smooth(np.square(references).mean(axis=0), kernel/kernel.sum())
    np.testing.assert_allclose(maps["TentWhite"], expected, atol=1e-4, rtol=1e-4)


def test_phase_swap_energy_fallback_and_matched_fft():
    t = torch.arange(64)
    q = _gray((t[:, None] % 16 == 0) & (t[None, :] % 16 == 0))
    maps, d = op.compute(NAMES, q)
    _validate(q, maps, d)
    y = _zero_mean(q.y)
    components = modes._bemd_fit(y)[0]
    source = _fft(y.numpy().astype(np.float64))
    weak = abs(source) <= 1e-6
    originals, replaced = [], []
    for v in components:
        f = _fft(v.numpy().astype(np.float64))
        originals.append(f)
        replaced.append(_inverse(np.where(weak, f, abs(f)*np.exp(1j*np.angle(source)))))
    np.testing.assert_allclose(maps["BPhase"], np.linalg.norm(replaced, axis=0), atol=1e-6)
    np.testing.assert_allclose(maps["BFft"], maps["BFull"], atol=1e-6)
    powers = np.sum(np.abs(originals)**2, axis=0)
    assert d["b_phase_fallback_bins"] == weak.sum()
    assert d["b_phase_fallback_energy"] == pytest.approx(powers[weak].sum(), rel=1e-5)
    assert d["b_phase_total_energy"] == pytest.approx(powers.sum(), rel=1e-5)
    assert 0 < d["b_phase_fallback_fraction"] < 1


def test_whitening_each_vs_sum_with_real_signed_components():
    q = _noise(65, 78)
    parts = modes._bemd_fit(_zero_mean(q.y))[0]
    raw = np.stack([p.numpy().astype(np.float64) for p in parts])
    maps, _ = op.compute(PACKS[2], q)
    references = {
        "BWhiteEach": sum(_white(u)**2 for u in raw) / 3,
        "BWhiteSum": _white(sum(parts).numpy().astype(np.float64))**2,
        "BFullSmooth": (raw**2).sum(0) / 3,
        "BHighSmooth": raw.sum(0)**2,
    }
    kernel = np.exp(-np.arange(-6, 7)**2/8)
    for name, ref in references.items():
        np.testing.assert_allclose(maps[name], _smooth(ref, kernel/kernel.sum()), rtol=3e-5, atol=1e-5)
    assert not torch.equal(maps["BWhiteEach"], maps["BWhiteSum"])


def test_missing_modes_have_fixed_denominator():
    t = torch.arange(64)
    q = _gray((t[:, None]+t[None, :]) % 2)
    maps, d = op.compute(NAMES, q)
    assert d["b_full_extracted"] == 1 and d["b_full_degenerate"]
    torch.testing.assert_close(maps["BFullSmooth"]*3, maps["BHighSmooth"])
    torch.testing.assert_close(maps["BWhiteEach"]*3, maps["BWhiteSum"])
    q = _gray((t[:, None]+t[None, :])/128)
    maps, d = op.compute(NAMES, q)
    assert d["b_full_extracted"] == 0 and d["b_full_stop"] == "insufficient_extrema"
    assert all(not maps[m].any() for m in NAMES if not m.startswith("Tent"))


def test_native_2448_by_2048():
    y = (torch.arange(2048)[:, None] + torch.arange(2448)[None, :]) % 2
    q = _gray(y)
    maps, d = op.compute(NAMES, q)
    _validate(q, maps, d)
    assert d["b_full_extracted"] == 1 and d["b_full_iterations"] == 2

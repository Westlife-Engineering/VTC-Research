"""CPU algebra and memory-shape checks for the S3/S4 query-only extensions."""

import json
import math
import re

import pytest
import torch
import torch.nn.functional as F

from expansion import background as bg
from signalops.relational import _cfar
from signalops.spectral import Spectral


def _image(h=47, w=63):
    rgb = torch.rand((3, w, h), generator=torch.Generator().manual_seed(42))
    return Spectral(rgb.transpose(1, 2))  # Deliberately non-contiguous input.


def _mono(y):
    return Spectral(y.expand(3, *y.shape).contiguous())


def _check_maps(q, name, maps, info):
    assert list(maps) == bg.SPECS[name]["outputs"]
    assert not info["failed"]
    assert info["iterations"] >= 0
    json.dumps(info, allow_nan=False)
    for result in maps.values():
        assert result.dtype == torch.float32 and result.is_contiguous()
        assert result.shape == q.y.shape and result.device == q.y.device
        assert torch.isfinite(result).all() and result.min() >= 0


def _signed(maps, name):
    result = maps[name + "_pos"] - maps[name + "_neg"]
    assert torch.equal(result.abs(), maps[name])
    return result


def test_catalog_and_odd_even_repeatability():
    assert set(bg.SPECS) == {"OSCFAR", "TV", "GoDec", "RPCA", "MCA"}
    json.dumps(bg.SPECS, allow_nan=False)
    ids = [key for spec in bg.SPECS.values() for key in spec["outputs"]]
    assert len(set(ids)) == len(ids) and all(re.fullmatch(r"\w+", key, re.ASCII) for key in ids)
    for h, w in ((47, 57), (64, 80)):
        q = _image(h, w)
        for name, spec in bg.SPECS.items():
            assert name == spec["outputs"][0] and spec["setup"]["precision"] == "FP32"
            assert {"Q16", "Q18"}.intersection(spec["controls"])
            maps, info = bg.compute(name, q)
            _check_maps(q, name, maps, info)
            again, repeat = bg.compute(name, _image(h, w))
            assert info == repeat
            assert all(torch.equal(maps[k], again[k]) for k in maps)


@pytest.mark.parametrize("h,w", [(1, 1), (7, 20), (47, 57)])
def test_no_false_structure_on_non_dyadic_constant(h, w):
    q = _mono(torch.full((h, w), 0.173))
    for name in bg.SPECS:
        maps, info = bg.compute(name, q)
        _check_maps(q, name, maps, info)
        assert info["degenerate"] and info["iterations"] == 0
        assert all(not v.any() for v in maps.values())


def test_ring_matches_independent_sort_including_seams_and_borders(monkeypatch):
    q = _image(33, 47)
    monkeypatch.setattr(bg, "_STRIPE_PIXELS", 3 * 47)
    maps, _ = bg.compute("OSCFAR", q)
    x = q.q04()
    padded = F.pad(x[None, None], (12,) * 4, mode="reflect")[0, 0]
    for y, col in [(0, 0), (2, 7), (3, 7), (17, 25), (32, 46)]:
        patch = padded[y:y+25, col:col+25]
        ring = torch.cat((patch[:9].flatten(), patch[-9:].flatten(),
                          patch[9:16, :9].flatten(), patch[9:16, -9:].flatten()))
        assert ring.numel() == 576
        expected = ring.sort().values[431]
        assert maps["OSCFAR_ring"][y, col] == expected
        score = (x[y, col] - expected).clamp_min(0) / expected.clamp_min(1/255)
        assert maps["OSCFAR"][y, col] == score
    # Change all 49 guarded cells. The central training statistic stays fixed.
    edited = x.clone()
    edited[14:21, 22:29] = 100
    assert bg._ring_order(edited)[17, 25] == maps["OSCFAR_ring"][17, 25]


@pytest.mark.parametrize("dark", [False, True])
def test_impulse_polarity_and_rank_one_absorption(dark):
    y = torch.zeros(64, 96)
    row, col = 23, 45
    y[row, col] = 1.
    q = _mono(1-y if dark else y)
    for name in bg.SPECS:
        maps, info = bg.compute(name, q)
        _check_maps(q, name, maps, info)
        response = maps[name]
        if name == "GoDec":  # This impulse itself has rank one on the Q18 matrix.
            assert response.max() <= 1e-6
            assert maps["GoDec_lowrank"][row, col] > 0.9
            continue
        assert response.argmax() == row * y.shape[1] + col and response.max() > 0
        if name in ("TV", "RPCA", "MCA"):
            signal = _signed(maps, "TV_texture" if name == "TV" else name)
            assert bool(signal[row, col] < 0) == dark


def test_tv_preserves_contour_and_uses_q16_on_texture():
    step = torch.zeros(64, 128)
    step[:, 64:] = 0.5
    q = _mono(step)
    maps, info = bg.compute("TV", q)
    texture, contour = _signed(maps, "TV_texture"), _signed(maps, "TV_contour")
    assert (maps["TV_weight"] <= 1).all() and texture.abs().max() < 0.05
    assert torch.equal(maps["TV"], _cfar(texture.abs()))
    torch.testing.assert_close(contour + texture + info["contour_origin"], q.y, atol=1e-7, rtol=0)
    stripes = (torch.arange(128) % 2).float().expand(64, -1)
    maps, _ = bg.compute("TV", _mono(stripes))
    assert maps["TV_weight"].min() == 1 and maps["TV_texture"].mean() > 0.49


def test_matrix_layout_matches_direct_q18_formula_and_components_reconstruct():
    h, w = 47, 57
    q = _image(h, w)
    padded = F.pad(q.y[None, None], (0, 7, 0, 1), mode="reflect")[0, 0]
    rows = torch.stack([padded[i:i+16, j:j+16].flatten()
                        for i in range(0, 48, 16) for j in range(0, 64, 16)])
    x = bg._matrix(q.y)
    torch.testing.assert_close(x, rows - rows.mean(0), rtol=0, atol=2e-7)
    assert torch.equal(bg._image(rows, (h, w)), q.y)
    centered = bg._image(x, (h, w))
    for name in ("GoDec", "RPCA", "MCA"):
        maps, info = bg.compute(name, q)
        assert info["matrix_shape"] == [12, 256] and info["reconstruction_linf"] < 2e-7
        if name == "MCA":
            base = maps["MCA_contour"]
            extra = _signed(maps, "MCA_texture") + _signed(maps, "MCA")
        else:
            base = maps[name + "_lowrank"]
            extra = _signed(maps, name) + _signed(maps, name + "_error")
        torch.testing.assert_close((centered - extra).abs(), base, rtol=0, atol=2e-7)
        torch.testing.assert_close(extra.abs(), maps[name + "_detail"], rtol=0, atol=2e-7)


def test_godec_hard_cardinality_tie_order_and_zero_floor():
    x = torch.tensor([[0.5, -0.7, 0.5], [1e-7, 0.5, -0.9]])
    expected = torch.tensor([[0.5, -0.7, 0.], [0., 0., -0.9]])
    assert torch.equal(bg._hard_sparse(x, 3), expected)
    assert bg._hard_sparse(x, 6).count_nonzero() == 5


@pytest.mark.parametrize("shape", [(11, 35), (35, 11), (12, 12)])
def test_qr_shrink_matches_direct_svd_with_null_modes(shape):
    a = torch.randn(shape, generator=torch.Generator().manual_seed(20))
    a[:, 0] = 0
    a[1] = a[0]
    actual, _ = bg._svt(a, *bg._right_svd(a), 0.56)
    u, s, vh = torch.linalg.svd(a, full_matrices=False)
    expected = (u * (s - 0.56).clamp_min(0)) @ vh
    torch.testing.assert_close(actual, expected, atol=8e-6, rtol=1e-5)


def test_rank_four_plus_sparse_recovery():
    def signs(n):
        row = torch.arange(n)[:, None]
        return torch.cat([1-2*((row >> k) % 2) for k in range(4)], dim=1).float()

    low = (signs(96) * torch.tensor([0.125, 0.10, 0.08, 0.06])) @ signs(256).T
    sparse = torch.zeros_like(low)
    g = torch.Generator().manual_seed(11)
    count = math.ceil(low.numel() / 100)
    support = torch.randperm(low.numel(), generator=g)[:count]
    sparse.flatten()[support] = 0.4 * (torch.randint(2, (count,), generator=g)*2 - 1)
    x = low + sparse
    for solver in (bg._godec, bg._rpca):
        result, estimated, info = solver(x, x.norm())
        assert info["converged"] and info["sparse_nnz"] == count
        assert (result - low).norm() / low.norm() < 3e-4
        assert (estimated - sparse).norm() / sparse.norm() < 3e-4


def test_mca_assigns_haar_step_dct_tone_and_dc_to_expected_components():
    cpu = torch.device("cpu")
    haar = bg._haar(cpu)
    dct = bg._dct_matrix(16, cpu, torch.float32)
    torch.testing.assert_close(haar @ haar.T, torch.eye(16), atol=2e-7, rtol=0)
    for basis, i, j, is_texture in ((haar, 1, 0, False), (dct, 7, 9, True), (dct, 0, 0, False)):
        atom = basis[i, :, None] * basis[None, j, :]
        x = 2 * torch.stack([atom, -atom]).flatten(1)
        contour, texture, info = bg._mca(x, x.norm())
        assert info["converged"]
        wanted, leakage = (texture, contour) if is_texture else (contour, texture)
        assert (x - wanted).norm() / x.norm() < 0.01 and leakage.norm() < 0.001


@pytest.mark.parametrize("name", ["GoDec", "RPCA", "MCA"])
def test_iteration_cap_preserves_last_maps_and_reports_nonconvergence(monkeypatch, name):
    monkeypatch.setattr(bg, "_" + name.upper() + "_MAX", 1)
    q = _image()
    maps, info = bg.compute(name, q)
    _check_maps(q, name, maps, info)
    assert not info["converged"] and info["stop"] == "iteration_limit" and info["iterations"] == 1


def test_query_contract():
    q = _image()
    with pytest.raises(ValueError):
        bg.compute("RPCA", q, ref=q)
    with pytest.raises(KeyError):
        bg.compute("unknown", q)
    with pytest.raises(ValueError):
        bg.compute("TV", Spectral(q.rgb.double()))
    with pytest.raises(ValueError):
        bg.compute("TV", _mono(torch.full((31, 35), torch.nan)))


if __name__ == "__main__":
    # Opt-in full-size CPU stress test. No images, labels, or GPU required.
    import gc
    import resource

    h, w = 1056, 4224
    y, x = torch.arange(h)[:, None], torch.arange(w)[None, :]
    g = torch.Generator().manual_seed(42)
    raw = (0.45 + 0.15 * torch.sin(0.41 * (x + 0.1*y)) + 0.2 * torch.cos(0.014*x)
           + 0.08 * torch.rand((h, w), generator=g))
    raw = raw + 0.1 * ((x-1533)**2 + (y-222)**2 < 145**2)
    rgb = (raw * 255).round().expand(3, h, w).contiguous() / 255
    for name in ("TV", "GoDec", "MCA", "RPCA", "OSCFAR"):
        q = Spectral(rgb)
        maps, info = bg.compute(name, q)
        _check_maps(q, name, maps, info)
        print(name, "peak RSS KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              json.dumps(info, allow_nan=False))
        del q, maps
        gc.collect()

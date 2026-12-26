"""Single-thread CPU checks using only synthetic RGB and response maps."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from dispersion import operators as op
from explore import bands, placement
from signalops.relational import Relational
from signalops.spectral import Spectral
from signalops.windows import AREAS, cpu_select, image_score


GATES = ["PhiD", "Q11", "PhiNegTop", "PhiMeanTop", "PhiNegD", "RawD", "LapD"]
LOCATIONS = ["PhiDLocRaw", "PhiDLocQ19"]
NAMES = GATES + LOCATIONS


def _random(h, w, seed=42):
    return torch.rand(3, h, w, generator=torch.Generator().manual_seed(seed))


def _independent_d(x):
    h = x.numpy().astype(np.float64)
    if not h.any():
        return 0.
    spectrum = np.fft.fft2(h, norm="ortho")
    dc_fraction = abs(spectrum[0, 0])**2 / np.square(abs(spectrum)).sum()
    expected = h.mean()**2 / np.square(h).mean()
    assert dc_fraction == pytest.approx(expected, abs=1e-12)
    return expected


def test_registry_and_contract():
    assert list(op.SPECS) == NAMES
    for name, spec in op.SPECS.items():
        assert spec["k"] == 0 and spec["setup"]
        assert set(spec["controls"]) <= set(NAMES) - {name}
    json.dumps(op.SPECS, allow_nan=False)
    rgb = _random(66, 81)
    for bad in ([], ["PhiD", "PhiD"], ["NotAnArm"]):
        with pytest.raises(ValueError):
            op.measurements(bad, Spectral(rgb))
    for bad in (rgb.double(), rgb[0], rgb[:2], rgb * float("nan")):
        with pytest.raises(ValueError):
            op.measurements(NAMES, Spectral(bad))


@pytest.mark.parametrize("shape", [(1, 65), (43, 1), (7, 11), (52, 63), (73, 80), (110, 138)])
def test_parseval_absolute_reproduction_and_packet_isolation(shape):
    rgb = _random(*shape)
    maps, scores, diag = op.measurements(NAMES, Spectral(rgb))
    assert list(maps) == list(scores) == NAMES
    json.dumps([scores, diag], allow_nan=False)
    assert all(type(x) is float and x >= 0 for x in scores.values())
    assert all(v <= 1 for m, v in scores.items() if m != "Q11")
    assert all(type(x) in (float, bool) for x in diag.values())
    q = Spectral(rgb.clone())
    phi = q.maps({"Q11"})["Q11"]
    raw = bands.compute(["FRawMasked"], q)[0]["FRawMasked"]
    lap = placement.compute(["FLapEnergy"], q)[0]["FLapEnergy"]
    graph = Relational(q, None).maps({"Q19"})["Q19"]
    assert torch.equal(maps["PhiDLocRaw"], raw)
    assert torch.equal(maps["PhiDLocQ19"], graph)
    assert all(torch.equal(maps[name], phi) for name in GATES)
    assert all(scores[name] == scores["PhiD"] for name in LOCATIONS)
    top = float(image_score(phi))
    assert scores["Q11"] == top == diag["d_phi_top"]
    k = math.ceil(phi.numel() / 1000)
    assert top == pytest.approx(np.sort(phi.numpy().astype(np.float64), axis=None)[-k:].mean(), rel=2e-6)
    assert scores["PhiNegTop"] == 1 / (1 + top)
    assert scores["PhiNegD"] == 1 / (1 + scores["PhiD"])
    assert scores["PhiMeanTop"] == pytest.approx(float(phi.double().mean())/top, rel=2e-6)
    for source, name, signal in (("phi", "PhiD", phi), ("raw", "RawD", raw), ("lap", "LapD", lap)):
        prefix = "d_" + source + "_"
        assert scores[name] == diag[prefix+"dispersion"]
        assert scores[name] == pytest.approx(_independent_d(signal), rel=2e-6)
        assert diag[prefix+"zero"] == bool(signal.amax() == 0)
        assert diag[prefix+"constant"] == bool(signal.amax() == signal.amin())
        assert diag[prefix+"peak"] == float(signal.amax())
        assert diag[prefix+"mean"] == float(signal.mean())
    for packet in [GATES, LOCATIONS, NAMES[::-1], *([m] for m in NAMES)]:
        batch, values, audit = op.measurements(packet, Spectral(rgb.clone()), diagnostics=False)
        assert not audit and list(batch) == list(values) == packet
        for name in packet:
            heat = batch[name]
            assert heat.dtype == torch.float32 and heat.shape == shape and heat.is_contiguous()
            assert torch.isfinite(heat).all() and heat.min() >= 0
            assert torch.equal(maps[name], heat) and values[name] == scores[name]
    if min(shape) >= 50:
        expected = cpu_select(phi.numpy(), "pair", AREAS)
        assert all(cpu_select(maps[m].numpy(), "pair", AREAS) == expected for m in GATES)


@pytest.mark.parametrize("shape", [(1, 1), (7, 13), (78, 57)])
def test_zero_gate_source_can_never_open(shape):
    rgb = torch.tensor([.2, .4, .3])[:, None, None].expand(3, *shape)
    maps, scores, diag = op.measurements(NAMES, Spectral(rgb))
    assert all(diag["d_"+key+"_zero"] for key in ("phi", "raw", "lap"))
    assert all(v == 0 for v in scores.values())
    assert not any(v > min(scores.values()) for v in scores.values())
    assert all(not maps[m].any() for m in GATES)
    # Q19 may have a small residual from averaging identical descriptors in FP32.
    assert torch.equal(maps["PhiDLocQ19"], Relational(Spectral(rgb), None).maps({"Q19"})["Q19"])


def test_constant_positive_source_and_empty_locator_have_separate_flags():
    index = torch.arange(64)
    checker = ((index[:, None]+index[None, :]) % 2).float()
    _, scores, diag = op.measurements(NAMES, Spectral(checker.repeat(3, 1, 1)))
    assert diag["d_phi_constant"] and not diag["d_phi_zero"]
    assert diag["d_q19_zero"] and diag["d_q19_constant"]
    assert scores["PhiDLocQ19"] == scores["PhiD"] == 1
    assert scores["Q11"] > 0 and scores["PhiNegD"] == .5
    _, scores, diag = op.measurements(NAMES, Spectral(_random(7, 11)))
    assert not diag["d_phi_constant"] and diag["d_q19_zero"]
    assert scores["PhiDLocQ19"] == scores["PhiD"] > 0


def test_concentration_and_scaling_without_a_low_energy_floor():
    base = torch.zeros(25, 40)
    base[:5, :10] = 1
    for exponent in (-90, -10, 0, 90):
        x = base * 2.**exponent
        d = op._measure("Q11", x, {"dispersion"}, False)
        assert float(d["dispersion"]) == pytest.approx(50 / 1000, abs=1e-7)
        assert float(d["dispersion"]) == pytest.approx(_independent_d(x), rel=1e-6)


def test_phase_matched_pair_on_the_reflected_grid():
    # 66 + 64 is exactly one reflected period, 2*(66-1). Odd DCT-I
    # frequencies have zero mean here. Changing signs changes only phase.
    basis = np.cos(np.pi*np.outer(np.arange(66), np.arange(1, 64, 2))/65)
    amplitudes, observations = [], []
    rng = np.random.default_rng(42)
    for signs in (np.ones((32, 32)), rng.choice([-1, 1], (32, 32))):
        y = torch.tensor(.5 + .375*(basis @ signs @ basis.T)/1024, dtype=torch.float32)
        query = Spectral(y.repeat(3, 1, 1))
        amplitudes.append(query._spectrum.abs())
        _, scores, _ = op.measurements(["PhiD", "Q11", "RawD"], query)
        assert scores["PhiD"] == pytest.approx(scores["RawD"], abs=2e-6)
        observations.append(scores)
    torch.testing.assert_close(amplitudes[0], amplitudes[1], atol=1e-6, rtol=0)
    assert torch.equal(amplitudes[0] > 1e-6, amplitudes[1] > 1e-6)
    assert int((amplitudes[0] > 1e-6).sum()) == 2048
    coherent, dispersed = observations
    assert coherent["PhiD"] < .1 and dispersed["PhiD"] > .9
    assert coherent["Q11"] > dispersed["Q11"]


def test_reverse_directions_do_not_add_ties_or_promote_empty_scores():
    records = [op.measurements(["Q11", "PhiNegTop", "PhiD", "PhiNegD"],
                               Spectral(_random(65, 78, i)))[1] for i in range(43)]
    for first, second in (("Q11", "PhiNegTop"), ("PhiD", "PhiNegD")):
        pairs = sorted({(r[first], r[second]) for r in records})
        assert all(x > 0 and y == 1/(1+x) for x, y in pairs)
        assert all(a < c and b > d for (a, b), (c, d) in zip(pairs, pairs[1:]))
        for n in (19, 32, 43):
            scores = sorted(r[first] for r in records[:n])
            rank = math.ceil(.95 * (n+1))
            threshold = sorted(r[second] for r in records[:n])[rank-1]
            assert threshold == 1 / (1 + scores[-rank])
            assert not op._reverse(0.) > threshold
            for r in records:
                assert (r[second] > threshold) == (r[first] < scores[-rank])
    for v in (2.**-23, .1, .99, 1., 10., 1e5):
        x = np.float32(v)
        larger = np.nextafter(x, np.float32(np.inf))
        assert op._reverse(float(x)) > op._reverse(float(larger)) > 0


def test_timing_calls_each_required_operator_once(monkeypatch):
    calls = []

    def track(module, key, label):
        original = getattr(module, key)

        def counted(*args, **kwargs):
            calls.append(label)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, key, counted)

    track(op.bands, "compute", "raw")
    track(op.placement, "compute", "lap")
    track(op.Relational, "maps", "graph")
    track(op, "image_score", "top")
    track(Spectral, "_q11_q12", "phi")
    for name in NAMES:
        calls.clear()
        op.measurements([name], Spectral(_random(57, 81)), diagnostics=False)
        assert calls.count("phi") == 1
        assert calls.count("raw") == int(name in ("RawD", "PhiDLocRaw"))
        assert calls.count("lap") == int(name == "LapD")
        assert calls.count("graph") == int(name == "PhiDLocQ19")
        assert calls.count("top") == int(name in ("Q11", "PhiNegTop", "PhiMeanTop"))


def test_native_2448_by_2048():
    rgb = _random(2048, 2448)
    maps, scores, _ = op.measurements(NAMES, Spectral(rgb))
    assert all(h.shape == rgb.shape[-2:] and torch.isfinite(h).all() for h in maps.values())
    assert len({h.data_ptr() for h in maps.values()}) == 3
    assert 0 < scores["PhiD"] == scores["PhiDLocQ19"] == scores["PhiDLocRaw"] < 1
    assert scores["PhiD"] == pytest.approx(_independent_d(maps["PhiD"]), rel=2e-6)

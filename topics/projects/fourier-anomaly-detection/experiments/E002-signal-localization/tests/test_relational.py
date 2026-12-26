import json
import math

import pytest
import torch

from signalops import relational as ops
from signalops.spectral import Spectral, mirror_pad


def _fixture(h=65, w=97):
    return torch.rand((3, h, w), generator=torch.Generator().manual_seed(42))


def test_all_ids_match_solo_requests_and_are_finite():
    query = _fixture()
    reference = torch.roll(query, (2, -3), (-2, -1))
    ids = set(ops.BASE)
    for family in (ops.MECH, ops.AUX, ops.PARAM):
        ids.update(name for variants in family.values() for name in variants)
    image, normal = Spectral(query), Spectral(reference)
    shared = ops.Relational(image, normal)
    grouped = shared.maps(ids)
    assert set(grouped) == ids
    assert shared.meta["registration"]["dx"] == 3
    assert shared.meta["registration"]["dy"] == -2
    assert not shared.meta["registration"]["failed"]
    json.dumps(shared.meta, allow_nan=False)
    for name, response in grouped.items():
        assert response.shape == query.shape[-2:]
        assert response.dtype == torch.float32
        assert torch.isfinite(response).all()
        assert response.min() >= 0
        solo = ops.Relational(image, normal).maps({name})
        assert set(solo) == {name}
        torch.testing.assert_close(solo[name], response, rtol=0, atol=0)


@pytest.mark.parametrize("h,w", [(1, 1), (9, 13), (25, 29)])
def test_constant_and_small_odd_inputs(h, w):
    q = Spectral(torch.full((3, h, w), 0.173))
    relational = ops.Relational(q, q)
    output = relational.maps(set(ops.BASE))
    for response in output.values():
        assert response.shape == (h, w)
        torch.testing.assert_close(response, torch.zeros_like(response), rtol=0, atol=1e-6)
    assert relational.meta["registration"]["reason"] == "degenerate"
    assert relational.meta["registration"]["overlap_xyxy"] == [0, 0, w, h]
    assert relational.meta["Q20"]["peak"] == 0
    assert not relational.matches.any()


def test_registration_sign_overlap_and_unregistered_exposed_fallback():
    reference = _fixture(81, 105)
    query = torch.roll(reference, shifts=(-3, 5), dims=(-2, -1))
    query[:, :4, -2:] = 1
    image = ops.Relational(Spectral(query), Spectral(reference))
    response = image.maps({"R01", "R02", "R04", "R04_zero", "R04_total", "R04_total_zero", "R05", "R05_zero",
                           "R05_scale", "R05_scale_zero", "R07", "R08"})
    reg = image.meta["registration"]
    assert (reg["dx"], reg["dy"]) == (5, -3)
    assert reg["overlap_xyxy"] == [5, 0, 105, 78]
    for shifted, zero in (("R02", "R01"), ("R04", "R04_zero"), ("R04_total", "R04_total_zero"),
                          ("R05", "R05_zero"), ("R05_scale", "R05_scale_zero")):
        torch.testing.assert_close(response[shifted][:, :5], response[zero][:, :5], rtol=0, atol=0)
        torch.testing.assert_close(response[shifted][-3:, :], response[zero][-3:, :], rtol=0, atol=0)
    assert response["R02"][4:78, 5:].max() == 0
    assert response["R02"][:4, -2:].min() > 0
    assert response["R04"][48, 63] == 0
    assert response["R07"].mean() <= response["R02"].square().mean() / 3


def test_registration_excess_shift_falls_back_to_identical_zero_control():
    reference = _fixture(77, 101)
    query = torch.roll(reference, shifts=9, dims=-1)
    model = ops.Relational(Spectral(query), Spectral(reference))
    maps = model.maps({"R01", "R02", "R04", "R04_zero", "R05", "R05_zero"})
    assert model.meta["registration"]["candidate_dx"] == 9
    assert model.meta["registration"]["reason"] == "shift_limit"
    for k, zero in (("R02", "R01"), ("R04", "R04_zero"), ("R05", "R05_zero")):
        torch.testing.assert_close(maps[k], maps[zero], rtol=0, atol=0)


def test_period_search_agrees_with_explicit_nonwrapped_overlap():
    y = _fixture(45, 61)[0]
    x = y - y.mean()
    h, w = y.shape
    expected = None
    for dy in range(-(h // 4), h // 4 + 1):
        for dx in range(-(h // 4), h // 4 + 1):
            if not 16 <= dx**2 + dy**2 <= (h / 4) ** 2:
                continue
            qy, qx, ry, rx = ops._slices(h, w, dx, dy)
            left, right = x[qy, qx].flatten(), x[ry, rx].flatten()
            similarity = float(left.dot(right) / (left.norm() * right.norm()))
            if expected is None or similarity > expected[2] + 1e-7:
                expected = (dx, dy, similarity)
    dx, dy, peak = ops._period(y)
    assert (dx, dy) == expected[:2]
    assert peak == pytest.approx(expected[2], abs=2e-7)


def test_period_search_keeps_fractional_radius_and_row_major_perfect_ties():
    # The repeating diagonal lies at distance sqrt(5^2+8^2), which is
    # between floor(39/4) and 39/4.
    y = torch.arange(39)[:, None]
    x = torch.arange(55)[None, :]
    repeated = ((8 * y - 5 * x) % 251).float() / 251
    assert ops._period(repeated) == (-8, -5, 1.0)
    stripes = ((torch.arange(97) % 8).float() / 8).repeat(65, 1)
    assert ops._period(stripes) == (0, -16, 1.0)
    ramp = torch.arange(7 * 11).reshape(7, 11).float()
    response, support = ops._prediction(ramp, 3, 2, True, True)
    assert support[0, -1] == 0
    assert response[0, -1] == 0
    assert support[0, 0] == 1
    assert response[0, 0] == ramp[2, 3]
    assert support[2, 3] == 2
    assert response[2, 3] == 0


def test_nearest_exact_matches_and_row_major_coordinates():
    q = torch.zeros((2, 3, 10))
    q[0, 0, 0] = 0.9
    q[1, 2, 1] = 0.44
    r = torch.zeros((3, 4, 10))
    r[2, 3, 0], r[1, 2, 0] = 0.9, 0.9
    r[0, 2, 1], r[0, 3, 1] = 0.44, 0.44
    area, coordinates = ops._nearest(q, r, chunk_size=1)
    oracle = (q.reshape(-1, 1, 10) - r.reshape(1, -1, 10)).norm(dim=-1)
    values, indices = oracle.min(dim=1)
    assert area.flatten().equal(values)
    assert coordinates.flatten(0, 1).equal(torch.stack((indices % 4, indices // 4), dim=1) * 16)
    assert coordinates[0, 0].tolist() == [32, 16]

    ragged = Spectral(_fixture(33, 49))
    descriptor = ops.block_descriptors(ragged)
    assert descriptor.shape == (3, 4, 10)
    assert (descriptor >= 0).all() and (descriptor <= 1).all()
    torch.testing.assert_close(descriptor[..., 6:].sum(dim=-1), torch.ones((3, 4)))
    model = ops.Relational(ragged, ragged, reference_blocks=descriptor)
    assert not model.maps({"R06"})["R06"].any()
    assert model.meta == {}
    assert model.matches[-1, -1].tolist() == [48, 32]


def test_nonlocal_excludes_own_and_all_adjacent_blocks():
    descriptors = torch.arange(16).reshape(4, 4, 1).float()
    actual = ops._nonlocal_residual(descriptors)
    nearest = [2, 3, 6, 7, 8]
    assert actual[0, 0] == sum(nearest) / len(nearest)
    assert not ops._nonlocal_residual(torch.rand((2, 2, 10))).any()


def test_rx_matches_direct_regularized_covariance_at_border_and_inside():
    x = _fixture(35, 37)
    actual = ops._rx(x)
    padded = mirror_pad(x, 12, 12, 12, 12)
    valid = torch.ones((25, 25), dtype=torch.bool)
    valid[9:16, 9:16] = False
    for i, j in ((0, 0), (0, 36), (17, 18), (34, 36)):
        values = padded[:, i : i + 25, j : j + 25][:, valid]
        mean = values.mean(dim=1)
        centered = values - mean[:, None]
        cov = (centered @ centered.T) / len(centered.T) + 0.0001 * torch.eye(3)
        delta = x[:, i, j] - mean
        expected = delta.dot(torch.linalg.solve(cov, delta))
        torch.testing.assert_close(actual[i, j], expected, rtol=6e-6, atol=2e-6)


def test_polarity_morphology_and_line_direction():
    x = torch.full((3, 53, 59), 0.5)
    x[:, 2, 3] = 1
    x[:, 18, 19] = 0
    x[:, 36, 7:51] = 0.9
    model = ops.Relational(Spectral(x))
    output = model.maps({"Q16", "Q21", *ops.AUX["Q21"], "Q22", *ops.AUX["Q22"],
                         "Q23", "Q23_l33_d0", "Q23_l33_d4"})
    assert output["Q16"][2, 3] > output["Q16"][2, 18]
    assert output["Q21_r3_white"][2, 3] == pytest.approx(0.5)
    assert output["Q21_r3_black"][18, 19] == pytest.approx(0.5)
    assert output["Q22_bright"][2, 3] > 0
    assert output["Q22_dark"][18, 19] > 0
    assert output["Q23_l33_d0"][36, 29] > output["Q23_l33_d4"][36, 29]
    torch.testing.assert_close(output["Q21"], torch.stack([output[key] for key in ops.AUX["Q21"]]).amax(0))


def test_r04_detects_known_band_and_polarity():
    h, w = 71, 91
    t = torch.arange(w) * (math.tau / 3)
    stripes = (0.5 + 0.4 * t.sin()).reshape(1, 1, w).expand(3, h, w)
    constant = torch.full_like(stripes, 0.5)
    output = ops.Relational(Spectral(stripes), Spectral(constant)).maps({"R04_zero", *ops.AUX["R04"]})
    assert output["R04_b3_inc"][35, 45] > output["R04_b2_inc"][35, 45]
    assert output["R04_b3_inc"][35, 45] > output["R04_b1_inc"][35, 45]
    assert output["R04_b3_dec"].max() == 0


def test_photometric_fit_uses_affine_span_and_median_for_degenerate_channel():
    q = _fixture(31, 37)
    r = q * 0.65 + 0.12
    q[2].fill_(0.43)
    r[2].fill_(0.81)
    corrected = ops._photometric(q, r)
    assert corrected.max() < 4e-7


def test_query_only_and_zero_controls_do_not_run_reference_dependencies(monkeypatch):
    q, r = Spectral(_fixture(27, 37)), Spectral(_fixture(27, 37))
    def unexpected(*args, **kwargs):
        raise AssertionError("Unrequested reference dependency ran")
    monkeypatch.setattr(ops, "_register", unexpected)
    monkeypatch.setattr(ops, "block_descriptors", unexpected)
    monkeypatch.setattr(ops, "direction_amplitudes", unexpected)
    response = ops.Relational(q, r).maps({"Q16", "R01", "R04_total_zero"})
    assert set(response) == {"Q16", "R01", "R04_total_zero"}


def test_ssim_uses_full_explicit_11x11_support():
    q = torch.zeros((23,25))
    r = q.clone()
    r[11,12] = 1
    result = ops._ssim(q, r)
    ax=torch.arange(-5,6,dtype=torch.float64)
    g=torch.exp(-ax.square()/(2*1.5**2))
    g=g/g.sum()
    mu=torch.outer(g,g)
    expected=1-(.01**2/(mu.square()+.01**2))*(.03**2/(mu-mu.square()+.03**2))
    torch.testing.assert_close(result[6:17,7:18].double(),expected,rtol=2e-5,atol=4e-7)
    assert result[11,7]>0 and not result[11,6]


def test_remote_flat_plateau_has_no_gradient_or_variance():
    rgb=torch.full((3,80,80),.8)
    rgb[:,0,0]=0
    spec=Spectral(rgb)
    assert torch.count_nonzero(ops.block_descriptors(spec)[2,2,6:])==0
    for v in spec.maps({'Q01','Q03'}).values():
        assert torch.count_nonzero(v[16:48,16:48])==0

"""CPU-only synthetic tests. Independent full DFT, dense solves and overlap averaging."""

import json

import numpy as np
import pytest
import torch

from mechanism import dependence as dep
from signalops.relational import _register
from signalops.spectral import Spectral, power


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _names(k, pos):
    return [f"K{k}dep{pos}{op}" for op in ("Full", "Equi", "Diag", "Total", "RGB")]


def _image(array):
    return Spectral(torch.tensor(array, dtype=torch.float32, device="cpu"))


def _synthetic(n, shape=(53, 71), seed=227):
    rng = np.random.default_rng(seed)
    return [_image(rng.random((3, *shape), dtype=np.float32)) for _ in range(n)]


def _features(image, shift=(0, 0)):
    """Explicitly slice each window from the source image, never shift a padded raster."""
    dx, dy = shift
    rgb = image.rgb.numpy().astype(np.float64)
    y = np.einsum("chw,c->hw", rgb, [.299, .587, .114])
    h, w = y.shape
    padded = np.pad(np.concatenate((y[None], rgb)), ((0, 0), (0, 31), (0, 31)), mode="reflect")
    hann = np.outer(np.hanning(32), np.hanning(32))
    fy, fx = np.meshgrid(np.fft.fftfreq(32), np.fft.fftfreq(32), indexing="ij")
    radius = np.hypot(fx, fy)
    masks = [(radius >= lo) & (radius < hi) for lo, hi in
             [(1/32, 1/8), (1/8, 1/4), (1/4, 1)]]
    rows = []
    moved = 0
    for row in range(0, max(1, h-16), 16):
        cells = []
        for col in range(0, max(1, w-16), 16):
            r, c = row, col
            if ((dx or dy) and row+32 <= h and col+32 <= w
                    and 0 <= row-dy <= h-32 and 0 <= col-dx <= w-32):
                r, c = row-dy, col-dx
                moved += 1
            a = padded[:, r:r+32, c:c+32]
            z = (a - a.mean((1, 2), keepdims=True)) * hann
            spectrum = np.fft.fft2(z, norm="ortho")
            energy = abs(spectrum)**2 / (hann**2).sum()
            cells.append([*[energy[0, mask].sum() for mask in masks],
                          *energy[:, radius > 0].sum(1)])
        rows.append(cells)
    out = np.log(np.array(rows) + 1e-6)
    return out, moved


def _oracle(query, refs, shifts):
    q = _features(query)[0]
    rows = [_features(r, shift) for r, shift in zip(refs, shifts)]
    bank = np.array([v for v, _ in rows])
    moved = sum(m for _, m in rows)
    ny, nx = q.shape[:2]
    scores = np.zeros((5, ny, nx))
    losses = np.zeros((3, ny, nx))
    spread = np.zeros((ny, nx))
    for y, x in np.ndindex(ny, nx):
        for group, section in enumerate((slice(0, 3), slice(3, 4), slice(4, 7))):
            samples = bank[:, y, x, section]
            delta = q[y, x, section] - samples.mean(0)
            cov = np.atleast_2d(np.cov(samples.T, ddof=1))
            shrink = .75 * cov + np.eye(len(delta)) * (.25 * np.trace(cov)/len(delta) + .0001)
            if group:
                scores[2 + group, y, x] = delta @ np.linalg.solve(shrink, delta)
                continue
            sd = np.sqrt(np.diag(shrink))
            corr = shrink / np.outer(sd, sd)
            r = corr[np.triu_indices(3, 1)]
            spread[y, x] = r.std()
            equi = (1-r.mean()) * np.eye(3) + r.mean() * np.ones((3, 3))
            z = delta / sd
            for j, matrix in enumerate((corr, equi, np.eye(3))):
                squared = z @ np.linalg.solve(matrix, z)
                scores[j, y, x] = squared
                losses[j, y, x] = .5 * (squared + np.linalg.slogdet(matrix)[1])
    full = np.zeros((5, (ny+1)*16, (nx+1)*16))
    n = np.zeros_like(full[0])
    for y, x in np.ndindex(ny, nx):
        yy, xx = slice(16*y, 16*y+32), slice(16*x, 16*x+32)
        full[:, yy, xx] += scores[:, y, x, None, None]
        n[yy, xx] += 1
    h, w = query.rgb.shape[-2:]
    return (full/n)[:, :h, :w], losses.mean((1, 2)), moved, spread


def test_registered_specs_and_controls():
    expected = [name for k in (4, 16) for pos in ("Same", "Align") for name in _names(k, pos)]
    assert list(dep.SPECS) == expected
    json.dumps(dep.SPECS, allow_nan=False)
    for k in (4, 16):
        same = _names(k, "Same")
        aligned = _names(k, "Align")
        assert dep.SPECS[same[0]]["controls"] == same[1:]
        assert dep.SPECS[aligned[0]]["controls"] == aligned[1:] + [same[0]]
        for a, b in zip(aligned[1:], same[1:]):
            assert dep.SPECS[a]["controls"] == [b]


def test_specific_band_pair_changes_order_for_equal_norm_and_sum():
    z = torch.tensor([[1., 1.], [-1., 0.], [0., -1.]])
    r = torch.tensor([[.6, .6], [0., 0.], [0., 0.]])
    full, p, t = dep._quadratic(z, r)
    equi, ep, et = dep._quadratic(z, (r.mean(0),)*3)
    torch.testing.assert_close(z.square().sum(0), torch.tensor([2., 2.]))
    torch.testing.assert_close(equi, torch.tensor([2.5, 2.5]))
    torch.testing.assert_close(full, torch.tensor([5., 2.5625]))
    torch.testing.assert_close(p*t, torch.full((2,), .64))
    torch.testing.assert_close(ep*et, torch.full((2,), (1-.2)**2 * (1+.4)))


@pytest.mark.parametrize("k,n", [(4, 3), (4, 4), (16, 15), (16, 16)])
def test_equal_coordinate_full_and_holdout_agree_with_dense_double_oracle(k, n):
    query, *refs = _synthetic(n+1)
    names = _names(k, "Same")
    rows = list(map(dep.prepare, refs))
    maps, d = dep.compute(names, query, rows)
    expected, loss, _, spread = _oracle(query, refs, [(0, 0)]*n)
    assert d["nominal_k"] == k and d["references"] == n and d["registered"] == 0
    assert rows[0][0].dtype == torch.int64 and rows[0][0].tolist() == [53, 71]
    for name, a in zip(names, expected):
        np.testing.assert_allclose(maps[name].numpy(), a, rtol=4e-4, atol=2e-4)
    for key, value in zip(("nll_full", "nll_equi", "nll_diag"), loss):
        assert d[key] == pytest.approx(value, rel=2e-4, abs=1e-4)
    assert d["nll_full_minus_equi"] == pytest.approx(loss[0]-loss[1], abs=2e-4)
    assert d["nll_full_minus_diag"] == pytest.approx(loss[0]-loss[2], abs=2e-4)
    assert d["corr_spread_mean"] == pytest.approx(spread.mean(), abs=1e-5)
    assert d["corr_spread_max"] == pytest.approx(spread.max(), abs=1e-5)
    assert d["min_pivot"] >= .099 and d["pivot_clamps"] == d["rgb_pivot_clamps"] == 0
    json.dumps(d, allow_nan=False)


def _translated():
    query = _synthetic(1, shape=(101, 87))[0]
    shifts = [(2, -3), (-2, 2), (0, 0), (11, 0)]
    items = []
    noise = torch.Generator(device="cpu").manual_seed(34)
    for dx, dy in shifts:
        source = query.rgb.roll((-dy, -dx), dims=(-2, -1))
        varied = .76 * source + .24 * torch.rand(source.shape, generator=noise)
        items.append(Spectral(varied))
    return query, items, [*shifts[:-1], (0, 0)]


def test_alignment_sign_and_exposed_windows_independent_oracle(monkeypatch):
    query, refs, shifts = _translated()
    calls = []

    def observed(q, r):
        result = _register(q, r)
        calls.append((result["dx"], result["dy"]))
        return result

    monkeypatch.setattr(dep, "_register", observed)
    names = _names(4, "Align")
    prepared = list(map(dep.prepare, refs))
    saved = [tuple(a.clone() for a in row) for row in prepared]
    maps, d = dep.compute(names, query, prepared)
    assert calls == shifts
    expected, loss, moved, _ = _oracle(query, refs, shifts)
    for name, value in zip(names, expected):
        np.testing.assert_allclose(maps[name].numpy(), value, rtol=5e-4, atol=3e-4)
    assert d["nll_full_minus_equi"] == pytest.approx(loss[0]-loss[1], abs=2e-4)
    assert d["nll_full_minus_diag"] == pytest.approx(loss[0]-loss[2], abs=2e-4)
    assert (d["registered"], d["shifted"], d["reg_failed"], d["reg_shift_limit"]) == (4, 2, 1, 1)
    assert (d["abs_dx_sum"], d["abs_dy_sum"]) == (4, 5)
    assert d["aligned_pairs"] == moved > 0
    assert d["edge_fallback_pairs"] == 2*d["windows"] - moved > 0
    assert all(torch.equal(a, b) for row, prev in zip(prepared, saved) for a, b in zip(row, prev))


@pytest.mark.parametrize("shape", [(1, 1), (1, 45), (31, 15), (32, 32), (51, 83)])
@pytest.mark.parametrize("pos", ["Same", "Align"])
def test_constants_are_exact_zeros_and_recorded(shape, pos):
    images = [Spectral(torch.full((3, *shape), v, dtype=torch.float32)) for v in (0., .1, .37, .94, 1.)]
    maps, d = dep.compute(_names(4, pos), images[0], list(map(dep.prepare, images[1:])))
    assert d["low_reference_pairs"] == 4*d["windows"]
    assert d["low_query_windows"] == d["degenerate_windows"] == d["ridge_dominated_windows"] == d["windows"]
    assert d["reg_degenerate"] == d["reg_failed"] == (4 if pos == "Align" else 0)
    assert d["nll_full"] == d["nll_equi"] == d["nll_diag"] == 0
    assert d["min_pivot"] == 1 and d["corr_spread_max"] == d["unequal_windows"] == 0
    assert all(a.shape == shape and a.dtype == torch.float32 and a.count_nonzero() == 0 for a in maps.values())


@pytest.mark.parametrize("k,pos", [(4, "Same"), (4, "Align"), (16, "Same"), (16, "Align")])
@pytest.mark.parametrize("leave_out", [False, True])
def test_single_timed_and_joint_quality_paths_match_bitwise(k, pos, leave_out):
    query, translated, _ = _translated()
    n = k - int(leave_out)
    refs = translated[:n] + _synthetic(max(0, n-4), shape=(101, 87), seed=33)
    prepared = list(map(dep.prepare, refs))
    names = _names(k, pos)
    together, d = dep.compute(names, query, prepared)
    repeated, other = dep.compute(names[::-1], query, prepared)
    assert list(repeated) == names[::-1] and d == other
    for name in names:
        alone, _ = dep.compute([name], query, prepared, audit=False)
        assert list(alone) == [name]
        assert together[name].is_contiguous() and torch.isfinite(alone[name]).all()
        assert torch.equal(together[name], alone[name]) and torch.equal(together[name], repeated[name])


def test_all_windows_fall_back_when_shift_has_no_complete_overlap(monkeypatch):
    query, *refs = _synthetic(5, shape=(32, 32))

    def shifted(q, r):
        return dict(dx=1, dy=0, failed=False, reason=None, overlap_xyxy=[1, 0, 32, 32])

    monkeypatch.setattr(dep, "_register", shifted)
    bank = list(map(dep.prepare, refs))
    same, _ = dep.compute(_names(4, "Same"), query, bank)
    aligned, d = dep.compute(_names(4, "Align"), query, bank)
    assert d["shifted"] == d["edge_fallback_pairs"] == 4 and d["aligned_pairs"] == 0
    assert all(torch.equal(x, y) for x, y in zip(same.values(), aligned.values()))


def test_rejected_ambiguous_matches_use_unmodified_same_bank(monkeypatch):
    query, *refs = _synthetic(5)

    def ambiguous(q, r):
        return dict(dx=0, dy=0, failed=True, reason="peak_ratio")

    monkeypatch.setattr(dep, "_register", ambiguous)
    bank = list(map(dep.prepare, refs))
    same, _ = dep.compute(_names(4, "Same"), query, bank)
    aligned, d = dep.compute(_names(4, "Align"), query, bank)
    assert d["reg_peak_ratio"] == d["reg_failed"] == 4 and d["shifted"] == 0
    assert all(torch.equal(x, y) for x, y in zip(same.values(), aligned.values()))


def test_r04_power_identity_and_parseval_including_mirror_padding():
    query = _synthetic(1, shape=(65, 71))[0]
    _, _, _, bands, total, _ = dep.prepare(query)
    assert torch.equal(bands, power(query.y, 32))
    torch.testing.assert_close(bands.sum(0), total[0], rtol=2e-6, atol=1e-7)


def test_rank_one_bank_and_fixed_shrinkage_do_not_require_full_rank():
    # Three normal observations make the three-channel sample covariance singular.
    raw = torch.tensor([.01, .04, .16]).view(3, 1, 1, 1).expand(3, 3, 2, 2)
    q = torch.full((3, 2, 2), .02)
    diag = {}
    scores = dep._band_scores(q, raw, {"Full", "Equi", "Diag"}, diag, True)
    assert torch.equal(scores["Full"], scores["Equi"])
    assert torch.all(scores["Full"] < scores["Diag"])
    assert diag["min_pivot"] >= .099 and diag["pivot_clamps"] == diag["unequal_windows"] == 0


def test_invalid_bank_shape_and_precision_or_merged_groups_rejected():
    query, *refs = _synthetic(5)
    prepared = list(map(dep.prepare, refs))
    names = _names(4, "Same")
    with pytest.raises(ValueError):
        dep.prepare(Spectral(query.rgb.double()))
    for bad in ([], names*2, ["unknown"], names + _names(16, "Same"), names + _names(4, "Align")):
        with pytest.raises(ValueError):
            dep.compute(bad, query, prepared)
    first = prepared[0]
    for broken in (prepared[:2], prepared + prepared, [first[:-1]] + prepared[1:],
                   [(first[0]+1, *first[1:])] + prepared[1:],
                   [(first[0].float(), *first[1:])] + prepared[1:],
                   [(first[0], first[1].double(), *first[2:])] + prepared[1:]):
        with pytest.raises(ValueError):
            dep.compute(names, query, broken)


def test_preserved_marginals_and_average_correlation_but_different_pair_identity():
    # Same high/low values and marginal distributions in every reference column.
    # Only the location of the correlated band pair changes.
    a = torch.tensor([.02, .02, .08, .08])
    b = torch.tensor([.02, .08, .02, .08])
    first = torch.stack((a, a, b), dim=1)[:, :, None, None]
    second = first[:, [0, 2, 1]]
    q = torch.tensor([.08, .02, .04])[:, None, None]
    left, right = {}, {}
    full = {"Full", "Equi", "Diag"}
    one = dep._band_scores(q, first, full, left, True)
    two = dep._band_scores(q, second, full, right, True)
    assert left["rho_mean"] == pytest.approx(right["rho_mean"])
    assert left["corr_spread_mean"] == pytest.approx(right["corr_spread_mean"])
    assert left["unequal_windows"] == right["unequal_windows"] == 1
    torch.testing.assert_close(one["Diag"], two["Diag"])
    torch.testing.assert_close(one["Equi"], two["Equi"])
    assert one["Full"].item() > two["Full"].item()


def test_unaligned_spatial_controls_skip_fft_in_single_method_timing(monkeypatch):
    query, *refs = _synthetic(5)
    prepared = list(map(dep.prepare, refs))
    combined, _ = dep.compute(_names(4, "Same"), query, prepared)

    def unexpected(*args, **kwargs):
        raise AssertionError("unexpected FFT in spatial control")

    monkeypatch.setattr(torch.fft, "rfft2", unexpected)
    for method in ("K4depSameTotal", "K4depSameRGB"):
        maps, _ = dep.compute([method], query, prepared, audit=False)
        assert torch.equal(combined[method], maps[method])

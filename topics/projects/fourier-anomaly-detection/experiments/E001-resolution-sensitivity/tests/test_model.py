import numpy as np
import pytest
import torch

from fad.geometry import geometry
from fad.model import Features, _distance, _strict_precision, _unit, answer_label, match, raster_patches


def test_coordinate_raster_rectangle_odd_merge_shape():
    hh, ww = 5, 7
    cell_order = [
        y * ww + x
        for top in range(0, hh, 4) for left in range(0, ww, 4)
        for y in range(top, min(top + 4, hh)) for x in range(left, min(left + 4, ww))
    ]
    rows = []
    for cell in cell_order:
        y, x = divmod(cell, ww)
        rows += [[2 * y + iy, 2 * x + ix] for iy in range(2) for ix in range(2)]
    found = raster_patches(torch.tensor(rows), torch.tensor(cell_order), (hh, ww))
    y, x = torch.meshgrid(torch.arange(2 * hh), torch.arange(2 * ww), indexing="ij")
    torch.testing.assert_close(found, torch.stack((y, x), dim=-1))
    cell_order[0] = cell_order[1]
    with pytest.raises(RuntimeError, match="window permutation"):
        raster_patches(torch.tensor(rows), torch.tensor(cell_order), (hh, ww))


def test_similarity_matches_full_fp32_for_two_chunked_unequal_grids():
    _strict_precision()
    generator = torch.Generator().manual_seed(42)
    q_raw = torch.randn(1057, 19, generator=generator)
    r_raw = torch.randn(1431, 19, generator=generator)
    q_raw[0] = 0
    r_raw[0] = 0
    q_raw[1] *= 1e-10
    q, ref = _unit(q_raw), _unit(r_raw)
    expected = 1.0 - (q @ ref.T).amax(dim=1).clip(-1, 1)
    torch.testing.assert_close(_distance(q, ref), expected, atol=1e-5, rtol=0)
    torch.testing.assert_close(_distance(q[:19], ref[:33], block=5), 1.0 - (q[:19] @ ref[:33].T).amax(dim=1).clip(-1, 1),
                               atol=1e-5, rtol=0)
    assert float(_distance(q[:1], ref)) == 1.0
    torch.testing.assert_close(q[1], q_raw[1] / 1e-8)


def test_nonfinite_and_wrong_grid_fail_early():
    _strict_precision()
    for bad in (torch.inf, torch.nan):
        with pytest.raises(RuntimeError, match="Non-finite"):
            _unit(torch.tensor([[bad, 1.0]]))
    meta = geometry(29, 15, "N")
    with pytest.raises(ValueError, match="valid grid"):
        match(Features(meta, {16: torch.zeros(7, 3)}), Features(meta, {16: torch.zeros(6, 3)}))


def test_valid_cells_top_percent_and_32_to_merger_max_on_partial_edges():
    _strict_precision()
    query_meta = geometry(1414, 14, "N")
    ref_meta = geometry(28, 14, "N")
    angles = torch.linspace(0, torch.pi, steps=101)
    query_rows = torch.stack((angles.cos(), angles.sin()), dim=-1)
    reference_rows = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    query = Features(query_meta, {32: query_rows, "merger": query_rows[::2]})
    ref = Features(ref_meta, {32: reference_rows, "merger": reference_rows[:1]})
    found = match(query, ref)
    grid, top, maximum = found[32]
    assert grid.shape == (2, 102)
    np.testing.assert_array_equal(grid[1, :], 0.0)
    assert grid[0, 101] == 0
    assert maximum == pytest.approx(2.0)
    assert top == pytest.approx((float(1.0 - angles[-2].cos()) + 2.0) / 2)
    pooled = found["32_pool"][0]
    assert pooled.shape == found["merger"][0].shape
    np.testing.assert_allclose(pooled[0, :-1], grid[0, 1:101:2])
    assert pooled[0, -1] == grid[0, 100]
    for key, (timed_grid, timed_top, timed_max) in match(query, ref, return_grids=False).items():
        assert timed_grid is None
        assert (timed_top, timed_max) == found[key][1:]


@pytest.mark.parametrize(
    "text,expected",
    [("Yes.", 1), (" \n NO \t", 0), ("no.", 0), ("yEs", 1), ("Yes..", None), ("No!", None),
     ("No, it is normal", None), ("Maybe", None), ("", None), ("Yes .", None)],
)
def test_language_answer_parser_accepts_only_yes_no(text, expected):
    assert answer_label(text) == expected

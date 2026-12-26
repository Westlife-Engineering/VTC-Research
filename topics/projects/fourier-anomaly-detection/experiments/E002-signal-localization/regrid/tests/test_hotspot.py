"""Synthetic native-pixel, tie, connected-component and group-weighting oracles."""

from fractions import Fraction
from hashlib import sha256
from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from regrid import hotspot as hs


@pytest.mark.parametrize("w,h,ew,eh", [
    (1, 1, 1, 1), (5, 3, 28, 28), (11, 13, 111, 167),
    (43, 31, 19, 21), (137, 91, 137, 91), (57, 113, 201, 49),
])
def test_exact_centers_and_native_tie_mass_match_explicit_raster(w, h, ew, eh):
    shape = 2*((eh+27)//28), 2*((ew+27)//28)
    x, y, counts = hs._projection(w, h, ew, eh, shape)
    def raster(n, target):
        return [int((i + Fraction(1, 2)) * target / n / 14) for i in range(n)]
    xx, yy = raster(w, ew), raster(h, eh)
    np.testing.assert_array_equal(x, xx)
    np.testing.assert_array_equal(y, yy)
    population = np.zeros(shape, dtype=np.int64)
    for j in yy:
        for i in xx:
            population[j, i] += 1
    np.testing.assert_array_equal(counts, population)
    if (w, ew) == (5, 28):
        assert x[2] == 1  # exact boundary belongs to the next half-open cell
    rng = np.random.default_rng(111)
    for levels in (1, 4, 201):
        grid = rng.integers(levels, size=shape).astype(np.float32)
        grid[population == 0] = 300  # even a larger score cannot consume mass
        units, den = hs._allocation(grid, counts)
        native = grid[np.ix_(yy, xx)]
        cut = np.sort(native.ravel())[-int(np.ceil(Fraction(w*h, 100)))]
        a, b = int((native > cut).sum()), int((native == cut).sum())
        fraction = (Fraction(w*h, 100) - a) / b
        expected = np.where(native > cut, 1., np.where(native == cut, float(fraction), 0.))
        np.testing.assert_array_equal(units[np.ix_(yy, xx)] / den, expected)
        assert Fraction(int((units * counts).sum()), den) == Fraction(w*h, 100)
        assert not units[population == 0].any()


def test_one_strict_pixel_and_two_unequal_cells_sharing_the_boundary():
    counts = np.array([[1, 50, 3], [15, 209, 12]], dtype=np.int64)
    grid = np.array([[4, 3, 3], [0, 1, 1]], dtype=np.float32)
    units, den = hs._allocation(grid, counts)
    assert units[0, 0] == den
    assert units[0, 1] == units[0, 2]
    assert Fraction(int(units[0, 1]), den) == Fraction(19, 530)
    assert not units[1].any()


def test_exact_integer_quota_with_zeros_and_entire_boundary_included():
    counts = np.array([[2, 29, 169, 0]])
    grid = np.array([[1., .5, 0., 2.]], dtype=np.float32)
    units, den = hs._allocation(grid, counts)
    np.testing.assert_array_equal(units, [[den, 0, 0, 0]])


def test_original_diagonal_component_repeated_cells_and_region_denominators():
    x, y, counts = hs._projection(28, 28, 28, 28, (2, 2))
    grid = np.array([[1., 0.], [0., 0.]], dtype=np.float32)
    mask = np.zeros((28, 28), bool)
    mask[[12, 13, 14, 26], [12, 13, 14, 26]] = True
    parts = hs._region_cells(mask, x, y, 2)
    np.testing.assert_array_equal(parts[2], [3, 1])
    # 784/100 pixels across 196 tied pixels gives 4% weight per selected pixel.
    # Pixel 14 joins the first two diagonally but lies in the lower scored cell.
    result = hs._coverage(grid, counts, parts)
    assert result == pytest.approx((.04 * 2/3 + 0)/2)
    assert result != pytest.approx(.04 * 2/4)
    assert hs._coverage(np.zeros_like(grid), counts, parts) == pytest.approx(.01)


def test_tiny_native_region_does_not_disappear_when_its_grid_is_coarse():
    x, y, counts = hs._projection(169, 127, 15, 15, (2, 2))
    mask = np.zeros((127, 169), bool)
    mask[-1, -1] = True
    parts = hs._region_cells(mask, x, y, 2)
    assert counts[1, 1] < mask.size / 100
    grid = np.array([[0, 0], [0, 1]], np.float32)
    assert hs._coverage(grid, counts, parts) == 1
    assert hs._coverage(1-grid, counts, parts) == 0


def test_score_bundle_requires_exact_methods_and_float32_hashes():
    valid = np.array([[True, True, False, False]]*2)
    x, y, counts = hs._projection(15, 15, 15, 15, valid.shape)
    mask = np.zeros((15, 15), bool)
    mask[0, 0] = True
    parts = hs._region_cells(mask, x, y, valid.shape[1])
    a = valid.astype(np.float32)
    arrays = {m: a.copy() for m in hs.SPECS}
    pred = dict(methods={m: dict(map_sha256=sha256(a.tobytes()).hexdigest()) for m in arrays})
    def read_maps():
        blob = BytesIO()
        np.savez(blob, **arrays)
        blob.seek(0)
        return hs._read_maps(blob, pred, valid, counts, parts)
    assert set(read_maps()) == set(hs.SPECS)
    arrays["DctJoin"][0, 0] = 0
    with pytest.raises(ValueError, match="sealed map mismatch"):
        read_maps()
    del arrays["DctJoin"]
    with pytest.raises(ValueError, match="incomplete"):
        read_maps()


def _row(uid, category, db, group, score, regions=1, arm="M"):
    values = dict.fromkeys(hs.SPECS, .25)
    values["DctJoin"] = score
    return dict(uid=uid, db=db, category=category, group=group, arm=arm, regions=regions, **values)


def test_images_groups_classes_and_databases_keep_distinct_weights():
    rows = [_row(i, "a", "a2", 0, 1.) for i in range(3)]
    rows += [_row(3, "b", "a2", 1, 1., 7), _row(4, "b", "a2", 1, 1.),
             _row(5, "b", "a2", 2, 0.), _row(6, "c", "real", 0, 0.)]
    classes, macro = hs._tables(rows[::-1])
    assert not set(("uid", "group", "task")).intersection(classes.columns.union(macro.columns))
    assert classes.query("method=='DctJoin' and category=='b'").iloc[0].coverage == .5
    equal = macro.query("db=='equal-db'").set_index("method", verify_integrity=True)
    assert (equal.images == 7).all() and (equal.groups == 4).all() and (equal.regions == 13).all()
    assert equal.loc["DctJoin", "coverage"] == .375
    assert equal.loc["DctJoin", "dct_minus_method"] == 0
    assert equal.loc["Raw", "dct_minus_method"] == .125
    with pytest.raises(ValueError, match="roster"):
        hs._tables(rows + rows[:1])
    with pytest.raises(ValueError, match="unmatched"):
        hs._tables(rows + [dict(r, arm="H") for r in rows[1:]])


def test_full_size_synthetic_denominators_and_id_free_csv_roundtrip(tmp_path, monkeypatch):
    # A synthetic 7-class cohort with the planned image/group/region counts.
    blocks, jobs = {}, []
    uid = 0
    for i in range(7):
        category, db = str(i), "a2" if i < 4 else "real"
        rows = []
        for group in range(1 if i == 0 else 8):
            for _ in range(7 if i == 0 else (6 if i < 4 else 1)):
                rows.append(_row(uid, category, db, group, float(i == 0), 2 + int(uid < 94)))
                uid += 1
        for arm in "LMHN":
            jobs.append(dict(arm=arm, cat=category))
            blocks[arm, category] = [dict(r, arm=arm) for r in rows]
    monkeypatch.setattr(hs, "_packet", lambda j: blocks[j["arm"], j["cat"]])
    result = hs.hotspot_tables(jobs, tmp_path, workers=1)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path/"hotspot.csv"), result)
    classes = pd.read_csv(tmp_path/"hotspot_classes.csv")
    assert len(result) == 4*9*3 and len(classes) == 4*9*7
    assert not classes.duplicated(["arm", "db", "category", "method"]).any()
    eq = result.query("db=='equal-db'")
    assert (eq.images == 175).all() and (eq.groups == 49).all() and (eq.regions == 444).all()
    assert (eq.query("method=='DctJoin'").coverage == .125).all()
    assert (eq.query("method=='Raw'").dct_minus_method == -.125).all()
    with pytest.raises(ValueError, match="packet plan"):
        hs.hotspot_tables(jobs[:-1], tmp_path, workers=1)


def test_reject_empty_component_negative_population_and_impossible_canvas():
    with pytest.raises(ValueError):
        hs._projection(10, 10, 15, 14, (1, 1))
    with pytest.raises(ValueError):
        hs._region_cells(np.zeros((3, 3), bool), np.arange(3), np.arange(3), 3)
    for counts in (np.array([[0, 0]]), np.array([[5, -1]])):
        with pytest.raises(ValueError):
            hs._allocation(np.ones_like(counts), counts)


def test_synthetic_packet_requires_acceptance_sealed_predictions_and_original_gt(tmp_path, monkeypatch):
    from fad.geometry import geometry
    from signalops import audit, dispatch
    from signalops.prepare import data
    from signalops.provenance import digest, sha, write

    monkeypatch.setattr(dispatch, "TASKS", tmp_path)
    uid = "1" * 64
    query = dict(uid=uid, effective="2"*64)
    req = dict(protocol="synthetic", arm="N", support=[], queries=[query],
               methods=list(hs.SPECS), native=[64, 64])
    job = dict(request=req, cat="toy", arm="N", task=digest(req))
    folder = tmp_path / job["task"] / "attempt"
    folder.mkdir(parents=True)
    grid = (geometry(64, 64, "N").valid_fractions(14) > 0).astype(np.float32)
    methods = {m: dict(map_sha256=sha256(grid.tobytes()).hexdigest()) for m in hs.SPECS}
    np.savez(folder / (uid+".npz"), **dict.fromkeys(methods, grid))
    write(folder/"request.json", req)
    write(folder/"pred.jsonl", dict(**query, failed=False, methods=methods))
    files = {k: sha(folder/k) for k in ("request.json", "pred.jsonl", uid+".npz")}
    write(folder/"seal.json", dict(request=digest(req), files=files))
    seal = sha(folder/"seal.json")
    gt = sha256(f"{uid}/mask/3\n".encode()).hexdigest()
    write(folder/"pixel.json", dict(seal=seal, n=1, gt=gt))

    row = dict(role="dev", category="toy", dataset="a2", group="one", width=64, height=64,
               tiny=True, mask_pixels=3, mask_sha256="mask")
    mask = np.zeros((64, 64), bool)
    mask[[0, 1, 63], [0, 1, 63]] = True
    loaded = []
    monkeypatch.setattr(audit, "source_ids", lambda: {uid: row})
    def original(r):
        loaded.append(r["group"])
        return mask
    monkeypatch.setattr(data, "load_mask", original)
    with pytest.raises(FileNotFoundError):
        hs._packet(job)
    assert not loaded
    write(folder.parent/"accepted.json", dict(task=job["task"], attempt=folder.name,
          protocol=req["protocol"], seal=seal, pixel=sha(folder/"pixel.json")))
    record, = hs._packet(job)
    assert record["regions"] == 2 and loaded == ["one"]
    assert all(record[m] == pytest.approx(.01) for m in methods)
    row["role"] = "other"
    with pytest.raises(ValueError, match="development query"):
        hs._packet(job)
    row["role"] = "dev"
    (folder / (uid+".npz")).write_bytes(b"tampered packet")
    with pytest.raises(ValueError):
        hs._packet(job)
    assert loaded == ["one"]

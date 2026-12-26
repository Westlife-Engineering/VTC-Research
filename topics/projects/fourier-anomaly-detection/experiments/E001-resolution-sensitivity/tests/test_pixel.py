import numpy as np
import pytest

from fad.pixel import PixelSpaceError, pixel_ap


def entry(name, group, scores, mask):
    scores = np.asarray(scores, dtype=np.float32).reshape(1, -1)
    mask = np.asarray(mask, dtype=bool).reshape(scores.shape)
    row = {
        "id": name, "group": group, "dataset": "a2", "category": "sheet_metal",
        "width": scores.shape[1], "height": 1, "mask_pixels": int(mask.sum()), "label": int(mask.any()),
    }
    return row, scores, mask


def reference(entries, weights):
    chunks = [(float(score), int(label), weights[row["group"]])
              for row, scores, truth in entries for score, label in zip(scores.ravel(), truth.ravel())]
    total_positive = sum(label * weight for _, label, weight in chunks)
    total = sum(weight for _, _, weight in chunks)
    if total_positive in (0, total):
        return np.nan
    tp = seen = 0
    ap = 0
    for threshold in sorted({score for score, _, _ in chunks}, reverse=True):
        new_tp = sum(label * weight for score, label, weight in chunks if score == threshold)
        seen += sum(weight for score, _, weight in chunks if score == threshold)
        tp += new_tp
        if seen:
            ap += (new_tp / total_positive) * (tp / seen)
    return ap


def test_external_shards_match_tie_reference(tmp_path):
    entries = [
        entry("a", "g1", [0.75] * 12 + [0.5, 0.2, 0, 2], [0, 1] * 8),
        entry("b", "g1", [0.75] * 8 + [0.2, 0.9, -0.0], [0] * 8 + [1, 0, 1]),
        entry("c", "g2", [0.011, 0.3, 0.899, 0.75], [0, 1, 1, 0]),
    ]
    with pixel_ap(iter(entries), tmp_path, bootstrap=True, chunk_pixels=3) as result:
        assert result.ap == pytest.approx(reference(entries, {"g1": 1, "g2": 1}))
        assert result.bootstrap_method == "histogram"
        weights = np.array([[1, 1], [4, 0], [0, 3], [0, 0]])
        expected = [reference(entries, dict(zip(("g2", "g1"), weight))) for weight in weights]
        values = result.weighted_ap(weights, ["g2", "g1"])
        np.testing.assert_allclose(values, expected)
        values[0] = 0
        np.testing.assert_allclose(result.weighted_ap(weights, ["g2", "g1"]), expected)
    assert not list(tmp_path.iterdir())


def test_histogram_mismatch_uses_weighted_exact_or_flags_limit(tmp_path):
    score = np.float32(0.8)
    higher = np.nextafter(score, np.float32(2))
    entries = [entry("a", "g1", [higher, score, score], [1, 0, 0]),
               entry("b", "g2", [score, score, score], [0, 0, 0])]
    with pixel_ap(iter(entries), tmp_path, bootstrap=True, chunk_pixels=2) as result:
        assert result.ap == 1
        assert result.histogram_ap == pytest.approx(1 / 6)
        assert result.bootstrap_method == "exact"
        assert result.weighted_ap(np.array([[1, 1], [2, 0]]), ["g1", "g2"]).tolist() == [1, 1]
    with pixel_ap(iter(entries), tmp_path, bootstrap=True, max_exact_work=8) as result:
        assert result.ap == 1
        assert np.isnan(result.weighted_ap(np.array([[1, 1], [2, 0]]), ["g1", "g2"])).all()
    assert not list(tmp_path.iterdir())


def test_scratch_limits_cleanup_and_missing_positives(tmp_path):
    entries = [entry("a", "g1", [0.75, 0.7501] * 6, [1, 0] * 6)]
    with pytest.raises(PixelSpaceError, match="repartitioning"):
        pixel_ap(iter(entries), tmp_path, max_bytes=90, chunk_pixels=2)
    assert not list(tmp_path.iterdir())
    with pixel_ap(iter([entry("a", "g1", [0.5, 0], [0, 0])]), tmp_path) as result:
        assert result.ap is None
    assert not list(tmp_path.iterdir())


def test_weighted_exact_matches_reference_with_many_scores_and_groups(tmp_path):
    rng = np.random.default_rng(23)
    # Narrow score range forces the histogram to merge distinct thresholds.
    scores = 0.75 + np.arange(13) * 1e-7
    entries = [
        entry(str(i), "g" + str(i % 4), rng.choice(scores, 31), rng.random(31) > 0.76)
        for i in range(8)
    ]
    groups = ["g2", "g1", "g3", "g0"]
    weights = rng.integers(0, 4, (60, 4))
    values = [reference(entries, dict(zip(groups, weight))) for weight in weights]
    with pixel_ap(iter(entries), tmp_path, bootstrap=True, chunk_pixels=4) as result:
        assert result.bootstrap_method == "exact"
        np.testing.assert_allclose(result.weighted_ap(weights, groups), values, rtol=1e-12)

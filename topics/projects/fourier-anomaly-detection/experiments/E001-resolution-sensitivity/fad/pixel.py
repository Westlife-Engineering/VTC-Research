"""Tie-exact external pixel AP and bounded group-weighted bootstrap AP."""

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

_BINS = 65536
_SHARDS = 1024
_SAMPLE = np.dtype("<u4")
_GROUP_SAMPLE = np.dtype([("packed", "<u4"), ("group", "<u2")])


class PixelSpaceError(RuntimeError):
    """The exact point estimate cannot fit its authorized scratch budget."""


def _packed(records):
    return records["packed"] if records.dtype == _GROUP_SAMPLE else records


def _append_shards(records, digits, directory, prefix):
    order = np.argsort(digits, kind="stable")
    digits = digits[order]
    starts = np.r_[0, np.flatnonzero(digits[1:] != digits[:-1]) + 1]
    for start, end in zip(starts, np.r_[starts[1:], len(digits)]):
        path = directory / f"{prefix}{int(digits[start]):04d}"
        with path.open("ab") as handle:
            records[order[start:end]].tofile(handle)


def _sorted_shards(path, dtype, chunk_pixels, shift, retain, space):
    count = path.stat().st_size // dtype.itemsize
    if count > chunk_pixels and shift >= 0:
        minimum, maximum = 2**32 - 1, 0
        with path.open("rb") as handle:
            while len(records := np.fromfile(handle, dtype=dtype, count=chunk_pixels)):
                packed = _packed(records)
                minimum = min(minimum, int(packed.min()))
                maximum = max(maximum, int(packed.max()))
        span = (minimum >> 1) ^ (maximum >> 1)
        shift = ((span.bit_length() - 1) // 8) * 8
    if count <= chunk_pixels or shift < 0:
        with path.open("rb") as handle:
            while len(records := np.fromfile(handle, dtype=dtype, count=chunk_pixels)):
                if shift >= 0:
                    if dtype == _SAMPLE:
                        records.sort(kind="stable")
                        records = records[::-1]
                    else:
                        order = np.argsort(records["packed"], kind="stable")
                        records = records[order[::-1]]
                    if retain:
                        records.tofile(path)
                yield records
        if not retain:
            path.unlink()
            space[0] -= count * dtype.itemsize
        return

    # A shard can be arbitrarily skewed. Repartition by the remaining ordered
    # float32 key bytes, streaming identical-score runs at the deepest level.
    if space[0] + path.stat().st_size > space[1]:
        raise PixelSpaceError("external pixel AP exhausted scratch budget repartitioning a shard")
    space[0] += path.stat().st_size
    space[2] = max(space[2], space[0])
    prefix = f"{path.name}."
    with path.open("rb") as handle:
        while len(records := np.fromfile(handle, dtype=dtype, count=chunk_pixels)):
            digits = (_packed(records) >> (shift + 1)) & 255
            _append_shards(records, digits, path.parent, prefix)
    path.unlink()
    space[0] -= count * dtype.itemsize
    for child in sorted(path.parent.glob(f"{prefix}*"), reverse=True):
        yield from _sorted_shards(child, dtype, chunk_pixels, shift - 8, retain, space)


def _exact_ap(chunks):
    """Accumulate one PR step per unique score across arbitrary chunk boundaries."""
    total_seen = 0
    seen_positive = 0
    area_times_positives = 0.0
    last_key = None
    last_positive = 0
    last_count = 0

    for records in chunks:
        packed = _packed(records)
        keys = packed >> 1
        starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
        run_keys = keys[starts]
        total = np.diff(np.r_[starts, len(keys)])
        positive = np.add.reduceat(packed & 1, starts, dtype=np.int64)
        if last_key == run_keys[0]:
            total[0] += last_count
            positive[0] += last_positive
        elif last_key is not None:
            total = np.r_[last_count, total]
            positive = np.r_[last_positive, positive]
        last_key = run_keys[-1]
        last_count = int(total[-1])
        last_positive = int(positive[-1])
        if len(total) > 1:
            cumulative_total = total_seen + np.cumsum(total[:-1])
            cumulative_positive = seen_positive + np.cumsum(positive[:-1])
            precision = np.divide(
                cumulative_positive, cumulative_total,
                out=np.zeros(len(cumulative_total), dtype=float), where=cumulative_total > 0,
            )
            area_times_positives += float(np.dot(positive[:-1], precision))
            total_seen = int(cumulative_total[-1])
            seen_positive = int(cumulative_positive[-1])

    total_seen += last_count
    seen_positive += last_positive
    if seen_positive == 0 or seen_positive == total_seen:
        return None
    area_times_positives += last_positive * (seen_positive / total_seen)
    return float(area_times_positives / seen_positive)



def _weighted_exact_ap(chunks, weights, n_groups):
    """Project exact sorted scores onto positive-score thresholds before weighting."""
    from scipy.sparse import csr_matrix

    weights_t = np.ascontiguousarray(weights.T, dtype=float)
    seen = np.zeros(len(weights))
    true = np.zeros(len(weights))
    area = np.zeros(len(weights))
    pending = np.zeros(n_groups, dtype=np.int64)
    held_total = np.zeros(n_groups, dtype=np.int64)
    held_positive = np.zeros(n_groups, dtype=np.int64)
    held_key = None

    def group_counts(records):
        groups = records["group"]
        positive = records["packed"] & 1
        return (
            np.bincount(groups, minlength=n_groups),
            np.bincount(groups[positive.astype(bool)], minlength=n_groups),
        )

    def accumulate(total_bins, positive_bins):
        total_bins[0] += pending
        pending[:] = 0
        totals = csr_matrix(total_bins) @ weights_t
        positives = csr_matrix(positive_bins) @ weights_t
        tp = true + np.cumsum(positives, axis=0)
        cumulative = seen + np.cumsum(totals, axis=0)
        precision = np.divide(tp, cumulative, out=np.zeros_like(tp), where=cumulative > 0)
        area[:] += (positives * precision).sum(axis=0)
        true[:] = tp[-1]
        seen[:] = cumulative[-1]

    def flush_held():
        if held_positive.any():
            accumulate(held_total[None, :], held_positive[None, :])
        else:
            pending[:] += held_total
        held_total[:] = 0
        held_positive[:] = 0

    # Limit both the sparse count blocks and their dense products over draws.
    threshold_block = max(1, min(1024, 2_000_000 // max(1, len(weights))))
    for records in chunks:
        keys = records["packed"] >> 1
        if held_key == keys[0]:
            end = len(keys) if keys[-1] == held_key else int(np.argmax(keys != held_key))
            total, positive = group_counts(records[:end])
            held_total += total
            held_positive += positive
            records, keys = records[end:], keys[end:]
        if not len(keys):
            continue
        if held_key is not None:
            flush_held()
        held_key = keys[-1]
        main_count = 0 if keys[0] == held_key else len(keys) - int(np.argmax(keys[::-1] != held_key))
        held_total, held_positive = group_counts(records[main_count:])

        main_keys = keys[:main_count]
        main_records = records[:main_count]
        positive_keys = main_keys[(main_records["packed"] & 1).astype(bool)]
        lower = 0
        if len(positive_keys):
            thresholds = positive_keys[np.r_[True, positive_keys[1:] != positive_keys[:-1]]]
            ends = main_count - np.searchsorted(main_keys[::-1], thresholds, side="left")
            for start in range(0, len(ends), threshold_block):
                end_block = ends[start:start + threshold_block]
                upper = end_block[-1]
                section = main_records[lower:upper]
                sizes = np.diff(np.r_[lower, end_block])
                bins = np.repeat(np.arange(len(sizes), dtype=np.int64) * n_groups, sizes)
                bins += section["group"]
                block_size = len(sizes) * n_groups
                total = np.bincount(bins, minlength=block_size).reshape(-1, n_groups)
                bins = bins[(section["packed"] & 1).astype(bool)]
                positive = np.bincount(bins, minlength=block_size).reshape(-1, n_groups)
                accumulate(total, positive)
                lower = upper
        pending += np.bincount(main_records["group"][lower:], minlength=n_groups)

    if held_key is not None:
        flush_held()
    seen += pending @ weights_t
    valid = (true > 0) & (true < seen)
    return np.divide(area, true, out=np.full(len(weights), np.nan), where=valid)


class PixelResult:
    def __init__(self, ap, images, positives, pixels, groups, bins, temp,
                 chunk_pixels, max_exact_work, peak_bytes):
        self.ap = ap
        self.ids = frozenset(images)
        self.image_groups = dict(images)
        self.positives = positives
        self.pixels = pixels
        self.scratch_peak_bytes = peak_bytes
        self.groups = tuple(groups)
        self._bins = bins
        self._temp = temp
        self._chunk_pixels = chunk_pixels
        self._max_exact_work = max_exact_work
        self._cache = {}
        self.weighted_status = "not_requested"
        if bins is None:
            self.histogram_ap = None
            self.bootstrap_method = "unavailable"
        else:
            values = self._histogram_values(np.ones((1, len(groups)), dtype=float))
            self.histogram_ap = float(values[0]) if np.isfinite(values[0]) else None
            self.bootstrap_method = "histogram"
            if ap is not None and abs(ap - self.histogram_ap) > 0.001:
                self.bootstrap_method = "exact" if temp is not None else "exact_work_limit"
        if self.bootstrap_method != "exact":
            self.close()

    def compact(self):
        return {
            "ap": self.ap,
            "positives": self.positives,
            "pixels": self.pixels,
            "images": len(self.ids),
            "scratch_peak_bytes": self.scratch_peak_bytes,
            "histogram_ap": self.histogram_ap,
            "bootstrap_method": self.bootstrap_method,
            "weighted_status": self.weighted_status,
        }

    def close(self):
        if self._temp is not None:
            self._temp.cleanup()
            self._temp = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def _histogram_values(self, weights):
        positive_bins, total_bins = self._bins
        values = np.full(len(weights), np.nan)
        for start in range(0, len(weights), 32):
            block = weights[start:start + 32]
            positive = block @ positive_bins
            tp = np.cumsum(positive, axis=1)
            total = np.cumsum(block @ total_bins, axis=1)
            precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
            pos_count = positive.sum(axis=1)
            valid = (pos_count > 0) & (pos_count < total[:, -1])
            np.divide(
                (positive * precision).sum(axis=1), pos_count,
                out=values[start:start + len(block)], where=valid,
            )
        return values

    def _disk_chunks(self):
        if self._temp is None:
            raise ValueError("exact pixel AP scratch files have been closed")
        for path in sorted(Path(self._temp.name).iterdir(), reverse=True):
            with path.open("rb") as handle:
                while len(records := np.fromfile(handle, dtype=_GROUP_SAMPLE, count=self._chunk_pixels)):
                    yield records

    def weighted_ap(self, weights, groups):
        """Return one AP per multiplicity vector, in the caller's group order."""
        weights = np.asarray(weights)
        groups = tuple(groups)
        if weights.ndim != 2 or weights.shape[1] != len(groups) or set(groups) != set(self.groups):
            raise ValueError("bootstrap weights do not match pixel groups")
        if len(set(groups)) != len(groups) or weights.dtype.kind not in "iu" or (weights < 0).any():
            raise ValueError("bootstrap weights must be nonnegative integers over unique groups")
        if self.ap is None or self.bootstrap_method in ("unavailable", "exact_work_limit"):
            self.weighted_status = self.bootstrap_method
            return np.full(len(weights), np.nan)
        index = {group: i for i, group in enumerate(groups)}
        weights = np.ascontiguousarray(weights[:, [index[group] for group in self.groups]], dtype=np.int64)
        key = weights.tobytes()
        if key in self._cache:
            result, self.weighted_status = self._cache[key]
            return result.copy()
        unique, order = np.unique(weights, axis=0, return_inverse=True)
        self.weighted_status = "computed"
        if self.bootstrap_method == "histogram":
            values = self._histogram_values(unique.astype(float))
        elif self._max_exact_work is not None and self.pixels * len(unique) > self._max_exact_work:
            # Bounded fallback. The exact point estimate remains available.
            self.weighted_status = "exact_work_limit"
            values = np.full(len(unique), np.nan)
        else:
            values = _weighted_exact_ap(self._disk_chunks(), unique, len(self.groups))
        result = values[order]
        self._cache[key] = (result, self.weighted_status)
        return result.copy()


def pixel_ap(entries, scratch_dir, *, bootstrap=False, max_bytes=8 * 1024**3,
             chunk_pixels=4_000_000, max_exact_work=None):
    """Score (row, original-size float32 heatmap, bool mask) entries one at a time.

    The point estimate is always exact. Scratch limits count all this call's
    record files, including the overlap during recursive partitioning.
    """
    if chunk_pixels < 1 or max_bytes < 1 or (max_exact_work is not None and max_exact_work < 0):
        raise ValueError("invalid pixel AP resource limits")
    scratch_dir = Path(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    temp = TemporaryDirectory(prefix="pixel-ap-", dir=scratch_dir)
    directory = Path(temp.name)
    dtype = _GROUP_SAMPLE if bootstrap else _SAMPLE
    space = [0, max_bytes, 0]
    groups = {}
    images = {}
    hist = {}
    positives = 0
    pixels = 0
    category = None
    try:
        for row, scores, mask in entries:
            this_category = (row["dataset"], row["category"])
            if category is not None and this_category != category:
                raise ValueError("pixel AP requires one dataset and category")
            category = this_category
            image_id, group = row["id"], row["group"]
            if image_id in images:
                raise ValueError(f"duplicate pixel image: {image_id}")
            images[image_id] = group
            group_num = groups.setdefault(group, len(groups))
            if bootstrap and group_num >= 2**16:
                raise ValueError("pixel bootstrap accepts at most 65,536 groups per class")
            if scores.shape != (row["height"], row["width"]) or mask.shape != scores.shape:
                raise ValueError(f"original pixel dimensions do not match: {image_id}")
            if scores.dtype != np.float32 or mask.dtype != np.bool_:
                raise ValueError(f"pixel arrays must be float32 scores and bool mask: {image_id}")
            if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 2:
                raise ValueError(f"pixel scores must be finite cosine distances in [0, 2]: {image_id}")
            mask_pixels = int(mask.sum())
            if mask_pixels != row["mask_pixels"] or bool(mask_pixels) != bool(row["label"]):
                raise ValueError(f"pixel mask disagrees with the manifest: {image_id}")
            positives += mask_pixels
            pixels += scores.size
            flat_scores, flat_mask = scores.ravel(), mask.ravel()
            for start in range(0, scores.size, chunk_pixels):
                score_block = flat_scores[start:start + chunk_pixels]
                truth_block = flat_mask[start:start + chunk_pixels]
                records = np.empty(len(score_block), dtype=dtype)
                # Addition canonicalizes negative zero for uint32 score ordering.
                _packed(records)[:] = ((score_block + np.float32(0)).view(np.uint32) << 1) | truth_block
                if bootstrap:
                    records["group"] = group_num
                    bins = np.minimum((score_block * (_BINS / 2)).astype(np.int32), _BINS - 1)
                    if group not in hist:
                        hist[group] = np.zeros((2, _BINS), dtype=np.int64)
                    hist[group][0] += np.bincount(bins[truth_block], minlength=_BINS)
                    hist[group][1] += np.bincount(bins, minlength=_BINS)
                if space[0] + records.nbytes > max_bytes:
                    raise PixelSpaceError("external pixel AP exhausted scratch budget collecting entries")
                digits = np.minimum((score_block * (_SHARDS / 2)).astype(np.uint16), _SHARDS - 1)
                _append_shards(records, digits, directory, "")
                space[0] += records.nbytes
                space[2] = max(space[2], space[0])

        ap = None
        retain = False
        if 0 < positives < pixels:
            retain = bootstrap and (max_exact_work is None or pixels <= max_exact_work)
            ap = _exact_ap(
                records
                for path in sorted(directory.iterdir(), reverse=True)
                for records in _sorted_shards(path, dtype, chunk_pixels, 24, retain, space)
            )
        weighted_bins = None
        if bootstrap and ap is not None:
            histograms = np.stack([hist[group] for group in groups])
            active = histograms[:, 1, :].sum(axis=0) > 0
            descending = np.flatnonzero(active)[::-1]
            weighted_bins = (
                np.ascontiguousarray(histograms[:, 0, descending], dtype=float),
                np.ascontiguousarray(histograms[:, 1, descending], dtype=float),
            )
        if not retain:
            temp.cleanup()
        return PixelResult(
            ap, images, positives, pixels, groups, weighted_bins, temp if retain else None,
            chunk_pixels, max_exact_work, space[2],
        )
    except BaseException:
        temp.cleanup()
        raise

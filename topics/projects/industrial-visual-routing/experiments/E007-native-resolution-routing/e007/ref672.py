"""Assemble the 672 x 672 reference table from read-only E006 archives.

Per image and dataset split: the Yes-minus-No score of the ten E007 arms, the pick orders of
X_OO_8_FR and X_OO_8_FO, and the four routing signals recomputed from the cached E006 maps.
Sources (all under ~/VTC-Research-routing-E006/.tmp/e006):
  runs/<cal|test>-<ds>>/scores.npy      the original 64 configurations: ST, AN, AP192, A5_side_3/5, D
  runs/<extra-cal|test>-<ds>>/scores.npy F155: the crossed X_* configurations
  extension/coverage_choice/features/features.npz   FR and FO pick orders
  extension/adaptive/{maps,library}     raw maps for the signals (verified bit-exact against E006)

    python -m e007.ref672
"""
from __future__ import annotations

import json
import time

import numpy as np

from .common import ARMS, DATASETS, E006_ARCHIVE, R, load, log, sha256_file
from .data import Dataset, install_manifests
from .signals import SignalModel


def run_dir(tag):
    return E006_ARCHIVE / "runs" / (E006_ARCHIVE / "control" / f"{tag}-id").read_text().strip()


def build():
    install_manifests()
    out = R / "ref672"
    out.mkdir(parents=True, exist_ok=True)
    features = np.load(E006_ARCHIVE / "extension/coverage_choice/features/features.npz", allow_pickle=False)
    sources = {}
    report = {}
    for ds in DATASETS:
        data = Dataset(ds)
        normal = {cat: SignalModel(np.load(E006_ARCHIVE / "extension/adaptive/library" / f"{ds}-{cat}" / "normal.npy"), 576)
                  for cat in data.cats}
        for phase in ("cal", "test"):
            rows = getattr(data, phase)
            main, extra = run_dir(f"{phase}-{ds}"), run_dir(f"extra-{phase}-{ds}")
            main_meta, extra_meta = load(main / "accepted.json"), load(extra / "accepted.json")
            main_scores, extra_scores = np.load(main / "scores.npy"), np.load(extra / "scores.npy")
            columns = {}
            for arm in ARMS:
                if arm.startswith("X_"):
                    columns[arm] = (extra_scores[:, extra_meta["arms"].index(arm)], "extra-" + phase + "-" + ds)
                else:
                    columns[arm] = (main_scores[:, main_meta["arms"].index(arm)], phase + "-" + ds)
            scores = np.stack([columns[a][0] for a in ARMS], axis=1).astype(np.float64)
            maps = np.asarray(np.load(E006_ARCHIVE / "extension/adaptive/maps" / f"{phase}-{ds}" / "input.npy", mmap_mode="r")[:, :4])
            signals = np.zeros((len(rows), 8), dtype=np.float64)
            start = 0
            for cat in data.cats:
                count = sum(1 for s in rows if s["category"] == cat)
                model = normal[cat]
                keys = ("pkb", "tm", "ms", "pkb_w", "tm_w", "ms_w", "cp31", "cp31_plain")
                signals[start:start + count] = np.array([list(model(maps[i]).values()) for i in range(start, start + count)])
                start += count
            assert start == len(rows) == scores.shape[0], "cohort size"
            pick = np.flatnonzero((features["phase"] == phase) & (features["dataset"] == ds))
            by_id = {str(i): j for j, i in zip(pick, features["ids"][pick])}
            align = np.array([by_id[s["id"]] for s in rows])
            fr = features["fr_order"][align].astype(np.int16)
            fo = features["fo_order"][align].astype(np.int16)
            cells = np.array([576] * len(rows), dtype=np.int32)
            keep = np.array([192] * len(rows), dtype=np.int32)
            ids = np.array([s["id"] for s in rows])
            assert np.isfinite(scores).all() and np.isfinite(signals).all()
            path = out / f"{ds}-{phase}.npz"
            np.savez(path, ids=ids, scores=scores, signals=signals, X_OO_8_FR=fr, X_OO_8_FO=fo,
                     cells=cells, keep=keep, category=np.array([s["category"] for s in rows]))
            report[f"{ds}-{phase}"] = dict(images=len(rows), sha256=sha256_file(path),
                                           main_run=main.name, extra_run=extra.name,
                                           main_scores_sha256=sha256_file(main / "scores.npy"),
                                           extra_scores_sha256=sha256_file(extra / "scores.npy"))
            log("ref672", ds, phase, len(rows), scores.shape, "K", keep[0])
    for name, p in (("features", E006_ARCHIVE / "extension/coverage_choice/features/features.npz"),):
        sources[name] = dict(path=str(p), sha256=sha256_file(p))
    (out / "SOURCES.json").write_text(json.dumps(dict(created=time.time(), splits=report, sources=sources), indent=1, sort_keys=True))
    return report


if __name__ == "__main__":
    build()

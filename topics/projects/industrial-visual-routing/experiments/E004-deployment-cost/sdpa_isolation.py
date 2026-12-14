"""Separate live observation and receipt audit for the two SDPA timing groups."""

from __future__ import annotations

from contextlib import contextmanager
import sys

import single_device
from shared.evidence import R, idrun, load, digest


@contextmanager
def snapshot(scale):
    assert scale in ("3B", "7B")
    prev = single_device.OBS
    try:
        single_device.OBS = R / "inputs" / ("sdpa-device-" + scale + ".json")
        yield single_device.OBS
    finally:
        single_device.OBS = prev


def check(scale, files, accepted):
    with snapshot(scale) as path:
        assert digest(path) == files[str(path)]
        observations = single_device.check()
    label = "sdtime" + scale[0]
    run = idrun(label)
    config = load(run / "config.json")
    assert config["backend"] == "sdpa" and config["kind"] == "sdpa_timing"
    assert config["scale"] == scale and config["suite"] == "main"
    assert run.name in accepted
    order = config["first_wave"]["uuids"]
    for row in observations:
        assert row["tag"] == label and row["scale"] == scale and row["suite"] == "main"
        assert row["run"] == run.name
        owned = []
        for job in config["jobs"]:
            marker = load(run / "outputs" / (job["name"] + ".done"))
            if marker["uuid"] == row["uuid"]:
                assert marker["pid"] == row["pid"]
                owned.append(job["name"])
        assert len(owned) == row["pid_shards"]
        index = order.index(row["uuid"])
        preferred = config["jobs"][index]["name"]
        row.update(
            preferred_first=preferred, actual_first=owned[0], matched_first=int(preferred == owned[0])
        )
    return observations


if __name__ == "__main__":
    (scale,) = sys.argv[1:]
    with snapshot(scale):
        single_device.capture(["sdtime" + scale[0]])

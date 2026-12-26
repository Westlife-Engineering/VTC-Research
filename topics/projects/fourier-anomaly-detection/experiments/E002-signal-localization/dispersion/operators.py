"""Single-image tests separating the scalar used to open windows from their positions."""
from __future__ import annotations

import math

import torch

from explore import bands, placement
from signalops.relational import Relational
from signalops.spectral import Spectral
from signalops.windows import image_score


def _spec(stat="dispersion", *, source="Q11", location="Q11", reverse=False, controls=()):
    return dict(k=0, controls=list(controls), setup=dict(
        version="dispersion_v1", source=source, location=location, statistic=stat,
        reverse=reverse, reversal="1/(1+x) in binary64" if reverse else None,
        zero_source_score=0, effective_map_dtype="float32", top_fraction=0.001,
        dispersion="mean(H/max(H))^2 / mean((H/max(H))^2)",
    ))


SPECS = {
    "PhiD": _spec(controls=("Q11", "PhiNegTop", "PhiMeanTop", "PhiNegD", "RawD", "LapD")),
    "Q11": _spec("top"),
    "PhiNegTop": _spec("top", reverse=True, controls=("Q11",)),
    "PhiMeanTop": _spec("mean_top", controls=("PhiNegTop",)),
    "PhiNegD": _spec(reverse=True),
    "RawD": _spec(source="FRawMasked"),
    "LapD": _spec(source="FLapEnergy"),
    "PhiDLocRaw": _spec(location="FRawMasked", controls=("PhiD",)),
    "PhiDLocQ19": _spec(location="Q19", controls=("PhiD",)),
}
_PREFIX = {"Q11": "d_phi_", "FRawMasked": "d_raw_", "FLapEnergy": "d_lap_", "Q19": "d_q19_"}


def _responses(needed, query):
    maps = {"Q11": query.maps({"Q11"})["Q11"].contiguous()}
    if "FRawMasked" in needed:
        maps.update(bands.compute(["FRawMasked"], query, diagnostics=False)[0])
    if "FLapEnergy" in needed:
        maps.update(placement.compute(["FLapEnergy"], query, diagnostics=False)[0])
    if "Q19" in needed:
        maps.update(Relational(query, None).maps({"Q19"}))
    return {name: value.contiguous() for name, value in maps.items()}


def _nonzero(value):
    return torch.where(value == 0, 1., value)


def _measure(source, response, requested, diagnostics):
    """FP32 reductions on one effective map, with no floor on positive denominators."""
    stats = {}
    if diagnostics:
        stats["min"], stats["peak"] = torch.aminmax(response)
        if source == "Q19":
            return stats
    if diagnostics or "dispersion" in requested:
        peak = stats["peak"] if diagnostics else response.amax()
        unit = response / _nonzero(peak)
        mean = unit.mean()
        second = unit.square().mean()
        stats["dispersion"] = (mean.square() / _nonzero(second)).clamp_max(1)
        if diagnostics:
            stats["unit_mean"], stats["unit_second"] = mean, second
    if diagnostics or "mean_top" in requested:
        stats["mean"] = response.mean()
    if (diagnostics and source == "Q11") or requested.intersection(("top", "mean_top")):
        stats["top"] = image_score(response)
        if diagnostics or "mean_top" in requested:
            stats["mean_top"] = (stats["mean"] / _nonzero(stats["top"])).clamp_max(1)
    return stats


def _reverse(value: float) -> float:
    # Keep an all-zero source at the bottom under either direction.
    return 1.0 / (1.0 + value) if value > 0 else 0.0


@torch.no_grad()
def measurements(names: list[str], query: Spectral, *, diagnostics=True):
    """Return raw localization maps, nonnegative Python scores and flat JSON diagnostics."""
    if not names or len(set(names)) != len(names) or not set(names) <= SPECS.keys():
        raise ValueError(f"Expected distinct dispersion method names, got {names!r}")
    if query.rgb.dtype != torch.float32 or query.rgb.ndim != 3 or query.rgb.shape[0] != 3:
        raise ValueError("expected FP32 RGB in CHW layout")
    setup = {name: SPECS[name]["setup"] for name in names}
    needed = {spec[key] for spec in setup.values() for key in ("source", "location")}
    maps = _responses(needed, query)
    records = {}
    for source, response in maps.items():
        requested = {s["statistic"] for s in setup.values() if s["source"] == source}
        if requested or diagnostics:
            stats = _measure(source, response, requested, diagnostics)
            records.update({_PREFIX[source]+key: val for key, val in stats.items()})
    values = dict(zip(records, torch.stack(list(records.values())).tolist()))
    if not all(math.isfinite(v) and v >= 0 for v in values.values()):
        raise ValueError("invalid dispersion measurement")
    if diagnostics:
        for source in maps:
            prefix = _PREFIX[source]
            values[prefix+"zero"] = values[prefix+"peak"] == 0
            values[prefix+"constant"] = values[prefix+"min"] == values[prefix+"peak"]
    scores = {}
    for name, spec in setup.items():
        value = values[_PREFIX[spec["source"]] + spec["statistic"]]
        scores[name] = _reverse(value) if spec["reverse"] else value
    locations = {name: maps[spec["location"]] for name, spec in setup.items()}
    return locations, scores, values if diagnostics else {}

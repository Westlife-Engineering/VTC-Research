"""The frozen E006 Efficiency matrix and resource envelope."""
from common_eff import *
from signals import P24, P53, SHORT, LONG, POLICIES

CARDS = (2, 3, 7)
CORES = {2:list(range(32,40)), 3:list(range(48,56)), 7:list(range(112,120))}
NODES = {2:0, 3:0, 7:1}
WAVES = ({2:LONG, 3:P53}, {2:SHORT, 3:P24})
FIXED = (0, 1, 16, 64)
SEGMENTS = (LONG, SHORT, P53, P24)
START_UTC = "2026-12-19T10:24:02+00:00"
BUDGET = dict(wall_hours=24, GPU_h=72, disk_bytes=30*1024**3, extra_attempts=2, warning_fraction=.8,
              begin=START_UTC, hard_stop="2026-12-20T10:24:02+00:00", cards=CARDS)
HOLD = Path.home()/"VTC-Research-routing-E007"/E4.parent.relative_to(ROOT)/"E007-native-resolution-routing/tools/hold/hold.sh"
EXCLUDE = Path.home()/"VTC-Research-routing-E007/.tmp/e008/EXCLUDE"
REJECT = 232
THERMAL = ("sw_thermal_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown")
BINS = ("merger_search", "patch_search", "neighbors", "residual", "window", "risk", "select_setup",
        "single", "dual_fr", "dual_fo", "dual_gate", "continuation")
ROUTE = ("features", "bank_transfer", *BINS, "dispatch", "gather")
DECISION = ("process", "vision", *ROUTE, "lm", "projection", "first_sync", "score", "unassigned")
PARTS = (*DECISION,"decode")
assert len(set(PARTS)) == len(PARTS)


def job(method, suite, lengths=None):
    assert method in ARM[1:] and suite in ("main","segments")
    allowed = FIXED if suite == "main" else (0,)
    lengths = list(allowed if lengths is None else lengths)
    assert lengths and sorted(set(lengths)) == lengths and set(lengths) <= set(allowed)
    ps = [dict(fixed=n, phase=z, warm=20 if n else 10, count=100)
          for n in lengths for z in range(2 if suite == "main" else 1)]
    return dict(cohort="real", task="defect", labels=["D", method], protocols=ps,
                predictions=sum(2*(x["warm"]+100) for x in ps), name=suite+"-"+method, lengths=lengths)


def grid():
    return [job(a, s) for s in ("main","segments") for a in ARM[1:]]


def attempts(path):
    root = path/"attempts"
    return sorted((x for x in root.glob("*") if (x/"request.json").is_file()),
                  key=lambda x:load(x/"request.json")["submitted"])

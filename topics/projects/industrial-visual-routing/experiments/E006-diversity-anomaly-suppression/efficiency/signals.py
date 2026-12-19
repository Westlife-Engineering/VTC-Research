"""Exact FP64 E006 map statistics, product normalizers and online gates."""
import numpy as np
from common_eff import ARM

P24, P53, SHORT, LONG = ARM[1:]
CP = 0.435696935861624
MEAN4 = ("MS1339", "MS0025", "MS0924", "MS1266")
LOW = "X_RO_2_FO"
LINEAR = "X_RO_2_LR"
FR, FO, SIDE = "X_OO_8_FR", "X_OO_8_FO", "A5_side_3"
WIDTH = {SHORT: 41, LONG: 178}
POLICIES = {
    "D": dict(visual=576, layers=28, sequence=613, actions=["D"]),
    P24: dict(risk="mean4", terms=list(MEAN4), threshold=1.2, actions=[LOW, "X_RO_8_FO"],
              source="CA0212/11798/left"),
    P53: dict(risk="TM0190", threshold=1.32, cp=CP, actions=[LOW, LINEAR, FR, SIDE],
              source="normal_switch/72463"),
    SHORT: dict(risk="PKB0131", threshold=1.255, cp=CP, prefix=41, choose_fo="x < 1",
                actions=[LINEAR, FR, FO, SIDE], source="peak_prefix/36231"),
    LONG: dict(risk="PKB0131", threshold=1.255, cp=CP, prefix=178, choose_fo="x >= 4",
               low_switch="MS0297 >= 0.75", actions=[LOW, LINEAR, FR, FO, SIDE],
               source="peak_prefix/160510"),
}
for a in ARM[1:]:
    POLICIES[a].update(visual=192, layers=28, sequence=229)


def location_scale(x, axes=0):
    loc = np.median(x, axis=axes, keepdims=True)
    dev = np.median(abs(x-loc), axis=axes, keepdims=True)
    return loc, np.maximum(dev, 1.e-8)


def standardized(x, stats):
    loc, dev = stats
    return (x-loc)/dev


def top(x, k):
    return np.sort(x, axis=1)[:, -k:].mean(1)


def mean4_terms(maps, z, stats):
    # P9 MS1339 normalizes maxima in the three blocks *before* layer averaging.
    maxima = np.sort(maps[:, 1:], axis=2)[:, :, -1:].mean(2)
    three = z[:, (1, 2, 3)].mean(1)
    late = z[:, (2, 3)].mean(1)
    return {
        "MS1339": standardized(maxima, stats["maxima"]).mean(1),
        "MS0025": top(three, 3),
        "MS0924": top(.875*three + .125*z[:, (0,)].mean(1), 3),
        "MS1266": top(.5*late + .5*z[:, (1,)].mean(1), 3),
    }


def pooled(z):
    four = z[:, (0, 1, 2, 3)].mean(1)
    return np.sort(four, axis=1), four.mean(1)


def tm0190(v, bg):
    # P39 index 189, weights (0,12), gain -0.125.
    return (0*v[:, -1:].mean(1) + 8*v[:, -2:].mean(1) + 12*v[:, -3:].mean(1))/20 - (-.125)*bg


def pkb0131(v, bg):
    # P57 uses the mean of two, then the maximum. Do not reassociate.
    return 1.375*v[:, -2:].mean(1) + (-.375)*v[:, -1:].mean(1) - (-.0625)*bg


def ms0297(v, bg):
    return v[:, -2:].mean(1) - (-.5)*bg


def concentration(z):
    field = z[:, (1, 2, 3)].mean(1)
    positive = np.sort(np.maximum(field, 0.), axis=1)[:, ::-1]
    cum = np.cumsum(positive, axis=1, dtype=np.float64)
    return np.divide(cum[:, 47], cum[:, 191], out=np.zeros(len(z)), where=cum[:, 191] > 0.)


def fit(normal):
    x = normal.astype(np.float64)
    assert 12 <= len(x) <= 32 and x.shape[1:] == (4, 576) and np.isfinite(x).all()
    summary = dict(layers=location_scale(x, (0, 2)), maxima=location_scale(x[:, 1:].max(2)))
    z = standardized(x, summary["layers"])
    raw = mean4_terms(x, z, summary)
    v, bg = pooled(z)
    raw.update(TM0190=tm0190(v, bg), PKB0131=pkb0131(v, bg), MS0297=ms0297(v, bg))
    summary.update({k: location_scale(v) for k, v in raw.items()})
    return summary


def coefficients(stats, method=None):
    keys = ["layers"]
    if method in (None, P24):
        keys += ["maxima", *MEAN4]
    if method in (None, P53):
        keys.append("TM0190")
    if method in (None, SHORT, LONG):
        keys.append("PKB0131")
    if method in (None, LONG):
        keys.append("MS0297")
    return {k: tuple(np.asarray(x, dtype=np.float64) for x in stats[k]) for k in keys}


def fields(maps, stats, method=None):
    """Current request only online. The offline audit also checks the batch path."""
    x = maps.astype(np.float64)
    z = standardized(x, stats["layers"])
    out = {}
    if method in (None, P24):
        raw = mean4_terms(x, z, stats)
        for k in MEAN4:
            out[k] = standardized(raw[k], stats[k])/1.4826
        a, b, c, d = (out[k] for k in MEAN4)
        out["mean4"] = (a + b + c + d)/4.
    if method != P24:
        v, bg = pooled(z)
        if method in (None, P53):
            out["TM0190"] = standardized(tm0190(v, bg), stats["TM0190"])/1.4826
        if method in (None, SHORT, LONG):
            out["PKB0131"] = standardized(pkb0131(v, bg), stats["PKB0131"])/1.4826
        if method in (None, LONG) and (method is None or out["PKB0131"][0] < 1.255):
            out["MS0297"] = standardized(ms0297(v, bg), stats["MS0297"])/1.4826
        if method in (None, P53) or out["PKB0131"][0] >= 1.255:
            out["CP31"] = concentration(z)
    return out


def gate(method, values):
    """Return branch and action. Only P61 U needs a further prefix decision."""
    policy = POLICIES[method]
    low = values[policy["risk"]] < policy["threshold"]
    if method == P24:
        return ("low", LOW) if low else ("high", "X_RO_8_FO")
    if low:
        choose = ((method == P53 and values["CP31"] < CP)
                  or (method == LONG and values["MS0297"] >= .75))
        return "L", LOW if choose else LINEAR
    if values["CP31"] >= CP:
        return "U", FR if method == P53 else None
    return "B", SIDE


def decide(method, x):
    assert method in WIDTH and 0 <= x <= WIDTH[method]
    use_fo = x < 1 if method == SHORT else x >= 4
    return FO if use_fo else FR

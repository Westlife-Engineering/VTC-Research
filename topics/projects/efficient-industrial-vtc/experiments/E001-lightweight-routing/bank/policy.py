"""E006 P61-160510 gates with the E008 budget mapping."""

import numpy as np


LOW_FIXED = "X_RO_2_FO"
LOW_LINEAR = "X_RO_2_LR"
UP_RANK = "X_OO_8_FR"
UP_BASE = "X_OO_8_FO"
SIDE = "A5_side_3"
RISK_THRESHOLD = 1.255
LOW_SWITCH = 0.75
CONCENTRATION_THRESHOLD = 0.435696935861624
MAD_FLOOR = 1.0e-8
MAD_TO_SD = 1.4826


def carried(value, k):
    """Carry a count from the 192-cell policy using E008's half-up rule."""
    return max(1, (value * k + 96) // 192)


def location_scale(values, axis=0):
    center = np.median(values, axis=axis, keepdims=True)
    spread = np.median(np.abs(values - center), axis=axis, keepdims=True)
    return center, np.maximum(spread, MAD_FLOOR)


def standardize(values, stats):
    loc, spread = stats
    return (values - loc) / spread


def pooled_risk(field):
    ordered = np.sort(field, axis=1)
    top_two = ordered[:, -2:].mean(1)
    top_one = ordered[:, -1:].mean(1)
    background = field.mean(1)
    # Match the E006 operand order and leave the thresholds in their source units.
    return (
        1.375 * top_two + (-0.375) * top_one - (-0.0625) * background,
        top_two - (-0.5) * background,
    )


def fit(leave_reference_out):
    """Fit risk location/scale from normal LOO maps [references, 1 or 4, cells]."""
    maps = np.asarray(leave_reference_out, dtype=np.float64)
    if maps.ndim != 3 or maps.shape[1] not in (1, 4) or len(maps) < 2:
        raise ValueError("need at least two normal leave-reference-out maps")
    if not np.isfinite(maps).all():
        raise ValueError("normal maps contain nonfinite values")
    layers = location_scale(maps, (0, 2))
    field = standardize(maps, layers).mean(1)
    risk, low = pooled_risk(field)
    return dict(layers=layers, PKB0131=location_scale(risk), MS0297=location_scale(low))


def policy(maps, stats, k):
    """Return branch and action. The U branch defers its action to prefix comparison."""
    maps = np.asarray(maps, dtype=np.float64)[None, :, :]
    z = standardize(maps, stats["layers"])
    risk, low = pooled_risk(z.mean(1))
    risk = float((standardize(risk, stats["PKB0131"]) / MAD_TO_SD)[0])
    values = dict(PKB0131=risk)
    if risk < RISK_THRESHOLD:
        aux = float((standardize(low, stats["MS0297"]) / MAD_TO_SD)[0])
        values["MS0297"] = aux
        return "L", LOW_FIXED if aux >= LOW_SWITCH else LOW_LINEAR, values
    focus = z[:, 1:].mean(1) if z.shape[1] == 4 else z[:, 0]
    positive = np.sort(np.maximum(focus, 0.0), axis=1)[:, ::-1]
    mass = np.cumsum(positive, axis=1, dtype=np.float64)[0]
    top = carried(48, k)
    cp = float(mass[top - 1] / mass[k - 1]) if mass[k - 1] > 0.0 else 0.0
    values["CP31"] = cp
    return ("U", None, values) if cp >= CONCENTRATION_THRESHOLD else ("B", SIDE, values)

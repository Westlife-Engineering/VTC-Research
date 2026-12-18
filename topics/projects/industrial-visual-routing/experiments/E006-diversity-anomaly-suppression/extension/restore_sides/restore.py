"""Exact finite-population pair contributions when either test side is restored."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from common6 import require

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from label_diagnostic.partition import GROUPS, PAIRS, win_sums

BINS = (2, 4, 8, 16, 32)
STRATA = ('subtype', *(f'p3_{b}' for b in BINS))
STATES = ('RR', 'OR', 'RO', 'OO')
SIDES = ('anomaly', 'normal')
EFFECTS = ('anomaly_only', 'normal_only', 'interaction', 'anomaly_mean', 'normal_mean', 'total')
P3 = 'MS1339'
EPS = 1.e-10


@dataclass(frozen=True)
class Assignment:
    probability: np.ndarray
    exchangeable: np.ndarray
    expected_switch: np.ndarray


def strata(labels, risk):
    """Left empirical ranks within the product. Intersect each bin with the three true classes."""
    require(labels.shape == risk.shape and labels.ndim == 1 and len(labels) > 1 and
            np.issubdtype(labels.dtype, np.integer) and np.isin(labels, (0, 1, 2)).all() and
            0 < np.count_nonzero(labels) < len(labels) and np.isfinite(risk).all(), 'bad product')
    left = np.searchsorted(np.sort(risk), risk, side='left')
    return tuple(labels * b + left * b // len(labels) for b in (1, *BINS))


def assignments(labels, high, blocks):
    """Hold the observed count fixed in each stratum. Exchange rates use images as denominator."""
    require(high.dtype == np.bool_ and high.shape == labels.shape and len(blocks) == len(STRATA),
            'bad gate panel')
    side_mask = (labels > 0, labels == 0)
    probability = np.empty((len(blocks) + 1, len(high)), dtype=np.float64)
    exchangeable = np.empty((len(blocks), len(SIDES)), dtype=np.float64)
    expected_switch = np.empty_like(exchangeable)
    for i, group in enumerate(blocks):
        size = np.bincount(group)
        hits = np.bincount(group, weights=high, minlength=len(size))
        prob = hits[group] / size[group]
        probability[i] = prob
        eligible = (0. < prob) & (prob < 1.)
        change = np.where(high, 1. - prob, prob)
        for j, side in enumerate(side_mask):
            exchangeable[i, j] = eligible[side].mean()
            expected_switch[i, j] = change[side].mean()
            require(abs(prob[side].sum() - high[side].sum()) < EPS, 'side high count drift')
    probability[-1] = high
    require((np.diff(exchangeable, axis=0) <= EPS).all() and
            (np.diff(expected_switch, axis=0) <= EPS).all(), 'non-nested conditioning')
    return Assignment(probability, exchangeable, expected_switch)


def decompose(states):
    """Last axis is RR, OR, RO, OO. Preserve both the interaction and the order averages."""
    rr, or_, ro, oo = np.moveaxis(states, -1, 0)
    anomaly = or_ - rr
    normal = ro - rr
    total = oo - rr
    interaction = (oo - ro) - anomaly
    anomaly_mean = (anomaly + oo - ro) / 2.
    normal_mean = (normal + oo - or_) / 2.
    close(anomaly + normal + interaction, total, 'restoration decomposition')
    close(anomaly_mean + normal_mean, total, 'order-average decomposition')
    close(anomaly + interaction / 2., anomaly_mean, 'anomaly order average')
    close(normal + interaction / 2., normal_mean, 'normal order average')
    return np.stack((anomaly, normal, interaction, anomaly_mean, normal_mean, total), axis=-1)


def close(observed, expected, reason):
    require(np.allclose(observed, expected, rtol=0., atol=EPS), reason)


def evaluate(values, labels, randomization):
    """Compute the state-by-cell wins without a Cartesian image-pair matrix.

    A random abnormal image and a random normal image can never belong to the same
    stratum. Their endpoint marginals can therefore be multiplied for every pair.
    """
    require(values.shape == (len(labels), 2) and np.isfinite(values).all(), 'bad score panel')
    pos, neg = labels > 0, labels == 0
    probability = randomization.probability
    nplans = len(STRATA)
    count = int(pos.sum()) * int(neg.sum())
    wins = np.empty((nplans, len(STATES), len(PAIRS)), dtype=np.float64)
    mass = np.empty(len(PAIRS), dtype=np.float64)
    for i in range(2):
        for j in range(2):
            col = 2 * i + j
            pw = probability[:, pos] if i else 1. - probability[:, pos]
            nw = probability[:, neg] if j else 1. - probability[:, neg]
            # All states retain each side's high count, so the pair-cell masses are fixed.
            close(pw.sum(1), pw[-1].sum(), 'anomaly margin drift')
            close(nw.sum(1), nw[-1].sum(), 'normal margin drift')
            mass[col] = pw[-1].sum() * nw[-1].sum() / count
            w = win_sums(values[pos, i], values[neg, j], nw)
            wins[:, 0, col] = (pw[:-1] * w[:-1]).sum(1)
            wins[:, 1, col] = (pw[-1] * w[:-1]).sum(1)
            wins[:, 2, col] = pw[:-1] @ w[-1]
            wins[:, 3, col] = pw[-1] @ w[-1]
    wins /= count
    close(mass.sum(), 1., 'pair mass')
    require((wins >= 0.).all() and (wins <= mass + EPS).all(), 'impossible winning contribution')
    no_anomaly = randomization.exchangeable[:, 0] == 0.
    no_normal = randomization.exchangeable[:, 1] == 0.
    close(wins[no_anomaly, 0], wins[no_anomaly, 1], 'fixed anomaly with random normal')
    close(wins[no_anomaly, 2], wins[no_anomaly, 3], 'fixed anomaly with observed normal')
    close(wins[no_normal, 0], wins[no_normal, 2], 'fixed normal with random anomaly')
    close(wins[no_normal, 1], wins[no_normal, 3], 'fixed normal with observed anomaly')
    return mass, wins


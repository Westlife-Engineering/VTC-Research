"""P15b expected positive-negative wins under symmetric endpoint selection."""
from dataclasses import dataclass

import numpy as np


ENDPOINTS = 19
PROBABILITY_ATOL = 1.e-10  # P15 design.PROB_TOL
_MINUS, _CENTER, _PLUS = range(3)

# Each path chooses a distribution for low risk, then high risk.
_PATH_CHOICES = {
    'center': (_CENTER, _CENTER),
    'static_plus': (_PLUS, _PLUS),
    'static_minus': (_MINUS, _MINUS),
    'forward': (_MINUS, _PLUS),
    'reverse': (_PLUS, _MINUS),
    'high_plus': (_CENTER, _PLUS),
    'high_minus': (_CENTER, _MINUS),
    'low_plus': (_PLUS, _CENTER),
    'low_minus': (_MINUS, _CENTER),
}


@dataclass(frozen=True)
class PairDecomposition:
    """Cell arrays use [positive risk, negative risk], each ordered low, high."""

    total_pair_count: int
    pair_count: np.ndarray
    pair_auc: dict[str, np.ndarray]
    contribution: dict[str, np.ndarray]
    total: dict[str, float]
    single_sided_delta: dict[str, np.ndarray]
    single_sided_contribution: dict[str, np.ndarray]


def _midrank(mass):
    """Weighted mass below each score, plus half the mass tied at that score."""
    return np.cumsum(mass, axis=-1) - 0.5 * mass


def _divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan),
                     where=denominator > 0)


def _risk_array(risk, n, *, batch):
    risk = np.asarray(risk)
    shapes = (1, 2) if batch else (1,)
    if risk.ndim not in shapes or risk.shape[-1] != n or risk.dtype != bool:
        raise ValueError('risk must be boolean with one entry per image')
    return risk


def risk_contributions(risk_masks, image_delta):
    """Reduce per-image AUROC contributions, returning high and low on the last axis.

    Masks have shape (images,) or (draws, images). Image deltas have shape
    (images,) or (images, laws). The second form reuses each mask for all laws.
    """
    effect = np.asarray(image_delta, dtype=np.float64)
    if effect.ndim not in (1, 2):
        raise ValueError('image_delta must have shape (images,) or (images, laws)')
    risk = _risk_array(risk_masks, effect.shape[0], batch=True)
    return np.stack((risk @ effect, (~risk) @ effect), axis=-1)


class ProductAUROC:
    """Reuse exact score bins and uniform-center ranks for one product's laws."""

    def __init__(self, scores, y):
        scores = np.asarray(scores)
        label = np.asarray(y)
        if scores.ndim != 2 or scores.shape[1] != ENDPOINTS or not scores.shape[0]:
            raise ValueError(f'scores must have shape (images, {ENDPOINTS}) with at least one image')
        if scores.dtype.kind != 'f' or scores.dtype.itemsize != 8 or not np.isfinite(scores).all():
            raise ValueError('scores must be finite float64 values')
        if label.shape != (len(scores),) or label.dtype != bool:
            raise ValueError('y must be a boolean label per image')

        values, rank = np.unique(scores.ravel(), return_inverse=True)
        self._rank = rank.reshape(scores.shape)
        self._width = len(values)
        self._positive = label.copy()
        positive_count = int(label.sum())
        self.total_pair_count = positive_count * (len(label) - positive_count)

        class_rank = self._rank + self._width * label[:, None]
        center_count = np.bincount(class_rank.ravel(), minlength=2 * self._width)
        center_count = center_count.reshape(2, self._width)
        lower = _midrank(center_count)
        positive_wins = lower[0, self._rank]
        negative_wins = positive_count * ENDPOINTS - lower[1, self._rank]
        self._center_wins = np.where(label[:, None], positive_wins, negative_wins) / ENDPOINTS

    def law(self, plus, minus):
        """Prepare one pair of probability arrays sharing the uniform center."""
        return ProductLaw(self, plus, minus)


class ProductLaw:
    """Image count, probability law, and per-image contributions for one product."""

    def __init__(self, product, plus, minus):
        p = np.stack((np.asarray(minus, dtype=np.float64), np.asarray(plus, dtype=np.float64)))
        if p.shape != (2, *product._rank.shape) or not np.isfinite(p).all() or (p < 0.).any():
            raise ValueError('plus and minus must be finite nonnegative endpoint probabilities')
        if np.max(np.abs(p.sum(axis=-1) - 1.)) > PROBABILITY_ATOL:
            raise ValueError('plus and minus must each sum to one per image')
        if np.max(np.abs(p.mean(axis=0) - 1. / ENDPOINTS)) > PROBABILITY_ATOL:
            raise ValueError('plus and minus must share the uniform center per image')

        self._product = product
        self._probability = p
        win_delta = np.einsum('ij,ij->i', p[1] - p[0], product._center_wins)
        self.image_delta = _divide(win_delta, product.total_pair_count)

    def contributions(self, risk_masks):
        """Summed high and low single-sided effects, each on full-product AUROC."""
        return risk_contributions(risk_masks, self.image_delta)

    def decompose(self, risk):
        """Evaluate observed paths in all four positive-negative risk strata."""
        product = self._product
        positive = product._positive
        risk = _risk_array(risk, len(positive), batch=False)
        group = 2 * positive + risk
        count = np.bincount(group, minlength=4).reshape(2, 2)
        pair_count = count[1, :, None] * count[0, None, :]

        width = product._width
        index = (product._rank + width * group[:, None]).ravel()
        mass = np.empty((3, 4, width), dtype=np.float64)
        mass[_CENTER] = np.bincount(index, minlength=4 * width).reshape(4, width) / ENDPOINTS
        for arm, probability in zip((_MINUS, _PLUS), self._probability, strict=True):
            mass[arm] = np.bincount(index, weights=probability.ravel(),
                                    minlength=4 * width).reshape(4, width)

        mass_positive = mass[:, 2:].reshape(6, width)
        mass_negative = mass[:, :2].reshape(6, width)
        wins = (mass_positive @ _midrank(mass_negative).T).reshape(3, 2, 3, 2)
        risk_axis = np.arange(2)
        path_wins = {}
        for path, choices in _PATH_CHOICES.items():
            chosen = np.asarray(choices)
            path_wins[path] = wins[chosen[:, None], risk_axis[:, None], chosen, risk_axis]

        denominator = product.total_pair_count
        auc = {path: _divide(value, pair_count) for path, value in path_wins.items()}
        contribution = {path: _divide(value, denominator) for path, value in path_wins.items()}
        one_side = {side: path_wins[f'{side}_plus'] - path_wins[f'{side}_minus']
                    for side in ('high', 'low')}
        return PairDecomposition(
            total_pair_count=denominator,
            pair_count=pair_count,
            pair_auc=auc,
            contribution=contribution,
            total={path: float(value.sum()) for path, value in contribution.items()},
            single_sided_delta={side: _divide(value, pair_count) for side, value in one_side.items()},
            single_sided_contribution={side: _divide(value, denominator) for side, value in one_side.items()},
        )

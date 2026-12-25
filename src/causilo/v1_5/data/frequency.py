"""Preprocessing helpers for row counts."""

import math
from itertools import chain

import numpy as np


def validate_frequencies(sample_count, rows):
    """Return owned counts, stored as integers when all are whole; reject unsafe totals."""
    weights = np.asarray(sample_count)
    if weights.shape != (rows,) or weights.dtype.kind not in "iuf":
        raise ValueError("sample_count must contain one repetition count per training row")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("sample_count must contain finite nonnegative numbers")
    whole = (weights == np.floor(weights)).all()
    if whole:
        valid = 0 < sum(map(int, weights)) <= 2**53
    else:
        half_min = float(np.finfo(np.float32).smallest_subnormal) / 2
        if ((weights > 0) & (weights <= half_min)).any():
            raise ValueError("Positive sample_count values must remain positive in float32")
        # Include the limit in the sum so even a fractional excess survives rounding.
        valid = float(weights.max()) <= 2**53 and math.fsum(chain([-2**53], weights)) <= 0
    if not valid:
        raise ValueError("Total sample_count must be positive and at most 2**53")
    return weights.astype(np.int64 if whole else np.float64, copy=True)


def _weighted_moments(column, frequency, correction):
    total = frequency.sum()
    center = np.average(column, weights=frequency) if total else 0.0
    # Counts are observations, so the usual n - 1 applies to their total. The floor
    # keeps totals near one from inflating the variance.
    variance = np.dot(frequency, (column - center) ** 2) / max(total - correction, 1)
    return center, max(math.sqrt(variance), 1e-6)


def weighted_outlier_bounds(values, weights):
    """Compute both observed-only bounds without expanding repeated observations."""
    lower, upper = np.empty(values.shape[1]), np.empty(values.shape[1])
    correction = int(weights.sum() > 1)
    for index, column in enumerate(values.T):
        observed = (~np.isnan(column)) & (weights > 0)
        column, frequency = column[observed], weights[observed]
        mean, preliminary = _weighted_moments(column, frequency, correction)
        central = (column >= mean - 4 * preliminary) & (column <= mean + 4 * preliminary)
        center, spread = _weighted_moments(column[central], frequency[central], correction)
        lower[index], upper[index] = center - 4 * spread, center + 4 * spread
    return lower, upper

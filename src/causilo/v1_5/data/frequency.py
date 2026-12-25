"""Preprocessing helpers for row counts."""

import math

import numpy as np

from ...v1_0.data.frequency import degrees_of_freedom


def validate_frequencies(sample_count, rows):
    """Return owned counts, stored as integers when all are whole; reject unsafe totals."""
    weights = np.asarray(sample_count)
    if weights.shape != (rows,) or weights.dtype.kind not in "iuf":
        raise ValueError("sample_count must contain one repetition count per training row")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("sample_count must contain finite nonnegative numbers")
    whole = (weights == np.floor(weights)).all()
    # Float64 preprocessing must be able to represent a whole total exactly. Check
    # before casting so unsigned integers and large floats cannot wrap around.
    # Fractions are summed with the limit so that rounding cannot hide an excess.
    if whole:
        excess = sum(map(int, weights)) - 2**53
    else:
        excess = math.fsum([-2**53, *np.minimum(weights, np.float64(2**54))])
    if not weights.any() or excess > 0:
        raise ValueError("Total sample_count must be positive and at most 2**53")
    if (weights.astype(np.float32) == 0)[weights > 0].any():
        raise ValueError("Positive sample_count values must not round to zero in float32")
    return weights.astype(np.int64 if whole else np.float64, copy=True)


def _weighted_moments(column, frequency):
    total = frequency.sum()
    center = np.average(column, weights=frequency) if total else 0.0
    variance = np.dot(frequency, (column - center) ** 2) / degrees_of_freedom(total) if total else 0.0
    return center, max(math.sqrt(variance), 1e-6)


def weighted_outlier_bounds(values, weights):
    """Compute both observed-only bounds without expanding repeated observations."""
    lower, upper = np.empty(values.shape[1]), np.empty(values.shape[1])
    for index, column in enumerate(values.T):
        observed = (~np.isnan(column)) & (weights > 0)
        column, frequency = column[observed], weights[observed]
        mean, preliminary = _weighted_moments(column, frequency)
        central = (column >= mean - 4 * preliminary) & (column <= mean + 4 * preliminary)
        center, spread = _weighted_moments(column[central], frequency[central])
        lower[index], upper[index] = center - 4 * spread, center + 4 * spread
    return lower, upper

"""Scoring helpers for state-of-charge estimates."""

from __future__ import annotations

import numpy as np


def recovery_time(
    time: np.ndarray,
    estimate: np.ndarray,
    truth: np.ndarray,
    tolerance: float = 0.02,
) -> float | None:
    """Return the first time after which |estimate - truth| <= tolerance to the end.

    Returns time[0] if the error is always within tolerance, and None if the
    last sample is outside tolerance. time must be strictly increasing and in s.
    """
    time_arr = np.asarray(time, dtype=float)
    est_arr = np.asarray(estimate, dtype=float)
    truth_arr = np.asarray(truth, dtype=float)
    if time_arr.ndim != 1 or est_arr.ndim != 1 or truth_arr.ndim != 1:
        raise ValueError("time, estimate, and truth must be one-dimensional arrays")
    if not (time_arr.size == est_arr.size == truth_arr.size):
        raise ValueError("time, estimate, and truth must have the same length")
    if time_arr.size == 0:
        raise ValueError("input arrays must not be empty")
    if not (
        np.all(np.isfinite(time_arr))
        and np.all(np.isfinite(est_arr))
        and np.all(np.isfinite(truth_arr))
    ):
        raise ValueError("input arrays must be finite")
    if np.any(np.diff(time_arr) <= 0.0):
        raise ValueError("time must be strictly increasing")
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be non-negative and finite")
    outside = np.abs(est_arr - truth_arr) > tolerance
    indices = np.flatnonzero(outside)
    if indices.size == 0:
        return float(time_arr[0])
    last = int(indices[-1])
    if last == time_arr.size - 1:
        return None
    return float(time_arr[last + 1])


def first_hold_time(
    time: np.ndarray,
    estimate: np.ndarray,
    truth: np.ndarray,
    tolerance: float = 0.05,
    hold: float = 600.0,
) -> float | None:
    """Return the first time the error stays within tolerance for hold seconds.

    The error must be <= tolerance at the start sample and at every sample up
    to at least hold seconds later. Returns None if no such interval exists.
    """
    time_arr = np.asarray(time, dtype=float)
    est_arr = np.asarray(estimate, dtype=float)
    truth_arr = np.asarray(truth, dtype=float)
    if time_arr.ndim != 1 or est_arr.ndim != 1 or truth_arr.ndim != 1:
        raise ValueError("time, estimate, and truth must be one-dimensional arrays")
    if not (time_arr.size == est_arr.size == truth_arr.size):
        raise ValueError("time, estimate, and truth must have the same length")
    if time_arr.size == 0:
        raise ValueError("input arrays must not be empty")
    if not (
        np.all(np.isfinite(time_arr))
        and np.all(np.isfinite(est_arr))
        and np.all(np.isfinite(truth_arr))
    ):
        raise ValueError("input arrays must be finite")
    if np.any(np.diff(time_arr) <= 0.0):
        raise ValueError("time must be strictly increasing")
    tolerance = float(tolerance)
    hold = float(hold)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be non-negative and finite")
    if not np.isfinite(hold) or hold < 0.0:
        raise ValueError("hold must be non-negative and finite")
    inside = np.abs(est_arr - truth_arr) <= tolerance
    n = time_arr.size
    index = 0
    while index < n:
        if not inside[index]:
            index += 1
            continue
        start = index
        while index < n and inside[index]:
            index += 1
        end = index - 1
        if time_arr[end] - time_arr[start] >= hold:
            return float(time_arr[start])
    return None


def rms_error(
    time: np.ndarray,
    estimate: np.ndarray,
    truth: np.ndarray,
    after: float | None = None,
) -> float:
    """Return RMS soc error over samples with time >= after (all samples if None)."""
    time_arr, est_arr, truth_arr = _validate_score_inputs(time, estimate, truth)
    mask = np.ones(time_arr.size, dtype=bool) if after is None else time_arr >= float(after)
    if not np.any(mask):
        raise ValueError("no samples at or after the requested time")
    error = est_arr[mask] - truth_arr[mask]
    return float(np.sqrt(np.mean(error**2)))


def max_error(
    time: np.ndarray,
    estimate: np.ndarray,
    truth: np.ndarray,
    after: float | None = None,
) -> float:
    """Return maximum absolute soc error over samples with time >= after."""
    time_arr, est_arr, truth_arr = _validate_score_inputs(time, estimate, truth)
    mask = np.ones(time_arr.size, dtype=bool) if after is None else time_arr >= float(after)
    if not np.any(mask):
        raise ValueError("no samples at or after the requested time")
    return float(np.max(np.abs(est_arr[mask] - truth_arr[mask])))


def _validate_score_inputs(
    time: np.ndarray, estimate: np.ndarray, truth: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    time_arr = np.asarray(time, dtype=float)
    est_arr = np.asarray(estimate, dtype=float)
    truth_arr = np.asarray(truth, dtype=float)
    if time_arr.ndim != 1 or est_arr.ndim != 1 or truth_arr.ndim != 1:
        raise ValueError("time, estimate, and truth must be one-dimensional arrays")
    if not (time_arr.size == est_arr.size == truth_arr.size):
        raise ValueError("time, estimate, and truth must have the same length")
    if time_arr.size == 0:
        raise ValueError("input arrays must not be empty")
    if not (
        np.all(np.isfinite(time_arr))
        and np.all(np.isfinite(est_arr))
        and np.all(np.isfinite(truth_arr))
    ):
        raise ValueError("input arrays must be finite")
    if np.any(np.diff(time_arr) < 0.0):
        raise ValueError("time must be non-decreasing")
    return time_arr, est_arr, truth_arr


def coverage(
    estimate: np.ndarray,
    sigma: np.ndarray,
    truth: np.ndarray,
    k: float = 2.0,
) -> float:
    """Return the share of samples with |estimate - truth| <= k*sigma."""
    est_arr = np.asarray(estimate, dtype=float)
    sigma_arr = np.asarray(sigma, dtype=float)
    truth_arr = np.asarray(truth, dtype=float)
    if est_arr.ndim != 1 or sigma_arr.ndim != 1 or truth_arr.ndim != 1:
        raise ValueError("estimate, sigma, and truth must be one-dimensional arrays")
    if not (est_arr.size == sigma_arr.size == truth_arr.size):
        raise ValueError("estimate, sigma, and truth must have the same length")
    if est_arr.size == 0:
        raise ValueError("input arrays must not be empty")
    if not (
        np.all(np.isfinite(est_arr))
        and np.all(np.isfinite(sigma_arr))
        and np.all(np.isfinite(truth_arr))
    ):
        raise ValueError("estimate, sigma, and truth must be finite")
    if np.any(sigma_arr < 0.0):
        raise ValueError("sigma must be non-negative")
    k = float(k)
    if not np.isfinite(k) or k < 0.0:
        raise ValueError("k must be non-negative and finite")
    return float(np.mean(np.abs(est_arr - truth_arr) <= k * sigma_arr))


def mean_normalised_innovation_squared(
    innovation: np.ndarray, innovation_std: np.ndarray
) -> float:
    """Return the mean of (innovation / innovation_std)^2; equals 1 when matched."""
    innov_arr = np.asarray(innovation, dtype=float)
    std_arr = np.asarray(innovation_std, dtype=float)
    if innov_arr.ndim != 1 or std_arr.ndim != 1:
        raise ValueError("innovation and innovation_std must be one-dimensional arrays")
    if innov_arr.size != std_arr.size:
        raise ValueError("innovation and innovation_std must have the same length")
    if innov_arr.size == 0:
        raise ValueError("input arrays must not be empty")
    if not (np.all(np.isfinite(innov_arr)) and np.all(np.isfinite(std_arr))):
        raise ValueError("innovation and innovation_std must be finite")
    if np.any(std_arr <= 0.0):
        raise ValueError("innovation_std must be positive")
    return float(np.mean((innov_arr / std_arr) ** 2))

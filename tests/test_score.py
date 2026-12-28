import math

import numpy as np
import pytest

from fuelgauge.score import (
    coverage,
    max_error,
    mean_normalised_innovation_squared,
    recovery_time,
    rms_error,
)


def test_recovery_time_hand_cases():
    time = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0])
    truth = np.zeros(6)
    assert recovery_time(time, truth, truth) == 0.0
    assert recovery_time(time, np.array([0.02] * 6), truth) == 0.0

    error = np.array([0.05, 0.03, 0.01, 0.0, 0.01, 0.005])
    assert recovery_time(time, error, truth, tolerance=0.02) == 20.0

    late = np.array([0.0, 0.0, 0.0, 0.05, 0.0, 0.0])
    assert recovery_time(time, late, truth, tolerance=0.02) == 40.0

    never = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.05])
    assert recovery_time(time, never, truth, tolerance=0.02) is None


def test_recovery_time_uses_absolute_error_and_custom_tolerance():
    time = np.array([0.0, 2.5, 7.0])
    truth = np.array([0.5, 0.5, 0.5])
    estimate = np.array([0.45, 0.4, 0.45])
    assert recovery_time(time, estimate, truth, tolerance=0.06) == 7.0


def test_recovery_time_validation_errors():
    good = np.array([0.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        recovery_time(good, np.zeros(2), np.zeros(3))
    with pytest.raises(ValueError):
        recovery_time(good, np.zeros(3), np.zeros(2))
    with pytest.raises(ValueError):
        recovery_time(np.array([]), np.array([]), np.array([]))
    with pytest.raises(ValueError):
        recovery_time(np.array([0.0, 2.0, 1.0]), np.zeros(3), np.zeros(3))
    with pytest.raises(ValueError):
        recovery_time(good, np.zeros(3), np.zeros(3), tolerance=-0.01)
    with pytest.raises(ValueError):
        recovery_time(good, np.array([0.0, np.nan, 0.0]), np.zeros(3))


def test_rms_and_max_error_with_after_time():
    time = np.array([0.0, 1.0, 2.0, 3.0])
    truth = np.zeros(4)
    estimate = np.array([0.0, 1.0, 2.0, 3.0])
    assert rms_error(time, estimate, truth) == pytest.approx(math.sqrt(3.5), abs=1e-15)
    assert max_error(time, estimate, truth) == pytest.approx(3.0, abs=1e-15)
    assert rms_error(time, estimate, truth, after=2.0) == pytest.approx(
        math.sqrt(6.5), abs=1e-15
    )
    assert max_error(time, estimate, truth, after=2.0) == pytest.approx(3.0, abs=1e-15)
    assert rms_error(time, estimate, truth, after=3.0) == pytest.approx(3.0, abs=1e-15)
    with pytest.raises(ValueError):
        rms_error(time, estimate, truth, after=4.0)
    with pytest.raises(ValueError):
        max_error(time, estimate[:2], truth)


def test_coverage_hand_case_and_validation():
    estimate = np.array([0.0, 0.0, 0.0])
    sigma = np.array([0.1, 0.1, 0.1])
    truth = np.array([0.15, 0.05, 0.3])
    assert coverage(estimate, sigma, truth, k=2.0) == pytest.approx(2.0 / 3.0, abs=1e-15)
    assert coverage(estimate, sigma, truth, k=1.0) == pytest.approx(1.0 / 3.0, abs=1e-15)
    with pytest.raises(ValueError):
        coverage(estimate, sigma, truth[:2])
    with pytest.raises(ValueError):
        coverage(estimate, np.array([0.1, -0.1, 0.1]), truth)
    with pytest.raises(ValueError):
        coverage(estimate, sigma, truth, k=-1.0)
    with pytest.raises(ValueError):
        coverage(np.array([]), np.array([]), np.array([]))


def test_mean_normalised_innovation_squared_hand_case_and_validation():
    innovation = np.array([1.0, -2.0, 0.0])
    innovation_std = np.array([1.0, 2.0, 1.0])
    assert mean_normalised_innovation_squared(
        innovation, innovation_std
    ) == pytest.approx(2.0 / 3.0, abs=1e-15)
    assert mean_normalised_innovation_squared(
        np.array([1.0, 2.0]), np.array([1.0, 2.0])
    ) == pytest.approx(1.0, abs=1e-15)
    with pytest.raises(ValueError):
        mean_normalised_innovation_squared(innovation, innovation_std[:2])
    with pytest.raises(ValueError):
        mean_normalised_innovation_squared(np.array([1.0]), np.array([0.0]))
    with pytest.raises(ValueError):
        mean_normalised_innovation_squared(np.array([]), np.array([]))

import numpy as np
import pytest

from fuelgauge.cell import OcvCurve, example_cell
from fuelgauge.gauges import kalman_gauge, kalman_gauge_fast
from fuelgauge.score import first_hold_time


def test_first_hold_time_hand_cases():
    time = np.arange(0.0, 2001.0, 1.0)
    truth = np.zeros_like(time)
    estimate = np.full_like(time, 0.1)
    estimate[100:1500] = 0.04
    assert first_hold_time(time, estimate, truth, tolerance=0.05, hold=600.0) == 100.0

    estimate2 = np.full_like(time, 0.1)
    estimate2[100:700] = 0.04
    assert first_hold_time(time, estimate2, truth, tolerance=0.05, hold=600.0) is None

    estimate3 = np.full_like(time, 0.04)
    estimate3[400] = 0.09
    assert first_hold_time(time, estimate3, truth, tolerance=0.05, hold=600.0) == 401.0


def test_first_hold_time_validation():
    good = np.array([0.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        first_hold_time(good, np.zeros(2), np.zeros(3))
    with pytest.raises(ValueError):
        first_hold_time(np.array([0.0, 0.0, 1.0]), np.zeros(3), np.zeros(3))
    with pytest.raises(ValueError):
        first_hold_time(good, np.zeros(3), np.zeros(3), tolerance=-0.1)
    with pytest.raises(ValueError):
        first_hold_time(good, np.zeros(3), np.zeros(3), hold=-1.0)


def test_kalman_gauge_fast_matches_kalman_gauge():
    cell = example_cell()
    rng = np.random.default_rng(9)
    n = 300
    current = rng.normal(0.0, 2.0, n)
    voltage = rng.normal(3.7, 0.3, n)
    for dt in (1.0, rng.uniform(0.5, 5.0, n)):
        slow = kalman_gauge(
            current, voltage, dt, cell, 1.1, 0.05, 0.02, 0.002, 0.3
        )
        fast = kalman_gauge_fast(
            current, voltage, dt, cell, 1.1, 0.05, 0.02, 0.002, 0.3
        )
        assert np.allclose(slow.soc, fast.soc, atol=1e-11, rtol=0.0)
        assert np.allclose(slow.sigma, fast.sigma, atol=1e-11, rtol=0.0)
        assert np.allclose(slow.innovation, fast.innovation, atol=1e-11, rtol=0.0)
        assert np.allclose(
            slow.innovation_std, fast.innovation_std, atol=1e-11, rtol=0.0
        )


def test_kalman_gauge_fast_wider_ocv_grid_matches():
    ocv = OcvCurve(np.array([0.1, 0.4, 0.9]), np.array([3.0, 3.5, 4.1]))
    from fuelgauge.cell import Cell

    cell = Cell(3.0, 0.02, 0.01, 10.0, 0.01, 100.0, ocv)
    rng = np.random.default_rng(17)
    current = rng.normal(0.0, 1.0, 100)
    voltage = rng.normal(3.5, 0.5, 100)
    slow = kalman_gauge(current, voltage, 3.0, cell, 1.2, 0.05, 0.02, 0.002, 0.3)
    fast = kalman_gauge_fast(current, voltage, 3.0, cell, 1.2, 0.05, 0.02, 0.002, 0.3)
    assert np.allclose(slow.soc, fast.soc, atol=1e-11, rtol=0.0)
    assert np.allclose(slow.sigma, fast.sigma, atol=1e-11, rtol=0.0)

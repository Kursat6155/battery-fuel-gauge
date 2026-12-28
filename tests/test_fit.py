import math
from types import SimpleNamespace

import numpy as np
import pytest

from fuelgauge.cell import Cell, OcvCurve, simulate
from fuelgauge.fit import (
    effective_voltage_sigma,
    fit_resistances,
    ocv_from_slow_cycle,
)


def _slow_cycle_test(lowest_soc: float = 0.0, highest_charge_soc: float = 0.8):
    true_ocv = lambda s: 3.0 + 1.0 * s  # noqa: E731
    gap = 0.1
    discharge_soc = np.linspace(1.0, lowest_soc, 501)
    discharge_voltage = 3.0 + discharge_soc - gap / 2.0
    charge_soc = np.linspace(lowest_soc, highest_charge_soc, 401)
    charge_voltage = 3.0 + charge_soc + gap / 2.0
    soc = np.concatenate([discharge_soc, charge_soc])
    voltage = np.concatenate([discharge_voltage, charge_voltage])
    current = np.concatenate(
        [np.full(discharge_soc.size, -0.2), np.full(charge_soc.size, 0.2)]
    )
    time = np.arange(soc.size, dtype=float)
    return SimpleNamespace(
        time=time, current=current, voltage=voltage, soc=soc, true_ocv=true_ocv
    )


def test_ocv_from_slow_cycle_recovers_linear_curve_and_gap():
    test = _slow_cycle_test(lowest_soc=0.0, highest_charge_soc=0.8)
    fit = ocv_from_slow_cycle(test)
    grid = np.linspace(0.0, 1.0, 101)
    expected = test.true_ocv(grid)
    assert np.allclose(fit.ocv.voltage_table, expected, atol=1e-12, rtol=0.0)
    assert np.all(np.diff(fit.ocv.voltage_table) >= 0.0)
    assert fit.mean_gap == pytest.approx(0.1, abs=1e-12)
    assert fit.lowest_soc == pytest.approx(0.0, abs=1e-12)


def test_ocv_from_slow_cycle_holds_flat_below_lowest_soc():
    test = _slow_cycle_test(lowest_soc=0.2, highest_charge_soc=0.8)
    fit = ocv_from_slow_cycle(test)
    assert fit.lowest_soc == pytest.approx(0.2, abs=1e-12)
    held = 3.0 + 0.2
    assert fit.ocv.voltage(0.0) == pytest.approx(held, abs=1e-12)
    assert fit.ocv.voltage(0.1) == pytest.approx(held, abs=1e-12)
    assert fit.ocv.voltage(0.5) == pytest.approx(3.5, abs=1e-12)


def test_fit_resistances_recovers_known_grid_parameters():
    ocv = OcvCurve(np.array([0.0, 1.0]), np.array([3.0, 4.0]))
    cell = Cell(
        capacity_ah=3.0,
        r0=0.02,
        r1=0.015,
        tau1=12.0,
        r2=0.025,
        tau2=500.0,
        ocv=ocv,
    )
    rng = np.random.default_rng(11)
    drives = []
    for seed in range(2):
        n = 5000
        t = np.arange(n, dtype=float)
        current = 1.2 * np.sin(2.0 * np.pi * t / (700.0 + 100.0 * seed))
        current += 0.4 * rng.standard_normal(n)
        soc, voltage = simulate(cell, current, 1.0, 0.8)
        drives.append(
            SimpleNamespace(current=current, voltage=voltage, soc=soc)
        )
    fit = fit_resistances(drives, ocv, min_soc=0.15)
    assert fit.r0 == pytest.approx(0.02, abs=1e-6)
    assert fit.r1 == pytest.approx(0.015, abs=1e-6)
    assert fit.r2 == pytest.approx(0.025, abs=1e-6)
    assert fit.tau1 == 12.0
    assert fit.tau2 == 500.0
    assert fit.weighted_rms < 1e-6


def test_effective_voltage_sigma_ar1_within_twenty_percent():
    phi = 0.9
    sigma_innov = 1.0
    dt = 1.0
    variance = sigma_innov**2 / (1.0 - phi**2)
    analytic = math.sqrt(variance * 2.0 * (dt / (1.0 - phi)) / dt)
    for seed in range(4):
        rng = np.random.default_rng(1234 + seed)
        n = 12000
        noise = rng.normal(0.0, sigma_innov, n)
        residual = np.empty(n)
        state = rng.normal(0.0, math.sqrt(variance))
        for k in range(n):
            state = phi * state + noise[k]
            residual[k] = state
        estimate = effective_voltage_sigma([residual], dt=dt)
        assert abs(estimate - analytic) / analytic < 0.20

import math

import numpy as np
import pytest

from fuelgauge.cell import Cell, OcvCurve, example_cell, simulate, step, terminal_voltage
from fuelgauge.gauges import (
    _kalman_filter,
    _prepare_arrays,
    count_charge,
    kalman_gauge,
    read_voltage,
)
from fuelgauge.score import coverage, mean_normalised_innovation_squared


def _drive_arrays(n=60, dt=10.0, seed=7):
    rng = np.random.default_rng(seed)
    current = 0.8 * np.sin(np.linspace(0.0, 9.0, n)) + 0.25 * rng.standard_normal(n)
    dt_arr = np.full(n, dt)
    return current, dt_arr


def test_count_charge_exact_with_perfect_sensor_and_start():
    cell = example_cell()
    current, dt = _drive_arrays()
    truth_soc, voltage = simulate(cell, current, dt, 0.5)
    estimate = count_charge(current, voltage, dt, cell, 0.5)
    assert np.allclose(estimate, truth_soc, atol=1e-12, rtol=0.0)


def test_count_charge_wrong_start_keeps_constant_offset():
    cell = example_cell()
    current, dt = _drive_arrays()
    truth_soc, voltage = simulate(cell, current, dt, 0.5)
    estimate = count_charge(current, voltage, dt, cell, 0.42)
    assert truth_soc.min() > 0.0 and truth_soc.max() < 1.0
    assert np.allclose(estimate - truth_soc, -0.08, atol=1e-12, rtol=0.0)


def test_count_charge_constant_current_offset_drifts_linearly():
    cell = example_cell()
    n = 100
    dt = np.full(n, 10.0)
    true_current = 0.8 * np.sin(np.linspace(0.0, 12.0, n))
    offset = 0.1
    truth_soc, _ = simulate(cell, true_current, dt, 0.5)
    voltage = np.full(n, 3.7)
    measured_current = true_current + offset
    estimate = count_charge(measured_current, voltage, dt, cell, 0.5)
    elapsed = np.cumsum(dt)
    expected_drift = offset * elapsed / (3600.0 * cell.capacity_ah)
    assert np.allclose(estimate - truth_soc, expected_drift, atol=1e-12, rtol=0.0)


def test_read_voltage_exact_at_rest_after_long_pause():
    cell = example_cell()
    current = np.array([0.5] * 5 + [0.0] * 25)
    dt = np.full(current.size, 600.0)
    truth_soc, voltage = simulate(cell, current, dt, 0.4)
    estimate = read_voltage(current, voltage, dt, cell, 0.1)
    assert np.allclose(estimate[-5:], truth_soc[-5:], atol=1e-9, rtol=0.0)


def test_read_voltage_error_under_load_matches_hand_calculation():
    cell = Cell(
        capacity_ah=10.0,
        r0=0.05,
        r1=0.02,
        tau1=10.0,
        r2=0.03,
        tau2=300.0,
        ocv=OcvCurve(np.array([0.0, 1.0]), np.array([3.0, 4.0])),
    )
    current = np.array([10.0])
    dt = np.array([10.0])
    truth_soc, voltage = simulate(cell, current, dt, 0.2)
    estimate = read_voltage(current, voltage, dt, cell, 0.9)
    a1 = math.exp(-10.0 / cell.tau1)
    a2 = math.exp(-10.0 / cell.tau2)
    v1 = cell.r1 * (1.0 - a1) * 10.0
    v2 = cell.r2 * (1.0 - a2) * 10.0
    # With a unit-slope OCV, the error in soc equals the ignored branch voltages.
    assert estimate[0] - truth_soc[0] == pytest.approx(v1 + v2, abs=1e-12)


def test_read_voltage_inverts_flat_plateau_to_middle_and_clamps():
    cell = Cell(
        capacity_ah=5.0,
        r0=0.0,
        r1=0.0,
        tau1=10.0,
        r2=0.0,
        tau2=10.0,
        ocv=OcvCurve(
            np.array([0.0, 0.3, 0.6, 1.0]),
            np.array([3.0, 3.5, 3.5, 4.0]),
        ),
    )
    voltage = np.array([3.5, 3.25, 2.9, 4.2])
    estimate = read_voltage(np.zeros(4), voltage, 1.0, cell, 0.0)
    assert np.allclose(estimate, np.array([0.45, 0.15, 0.0, 1.0]), atol=1e-15, rtol=0.0)


def test_kalman_matches_independent_linear_kalman_filter():
    slope = 1.2
    cell = Cell(
        capacity_ah=4.0,
        r0=0.03,
        r1=0.02,
        tau1=15.0,
        r2=0.04,
        tau2=200.0,
        ocv=OcvCurve(np.array([0.0, 1.0]), np.array([2.8, 2.8 + slope])),
    )
    rng = np.random.default_rng(123)
    n = 35
    dt = rng.uniform(4.0, 18.0, n)
    true_current = 1.5 * np.sin(np.linspace(0.0, 5.0, n))
    truth_soc, truth_voltage = simulate(cell, true_current, dt, 0.45)
    measured_current = true_current + rng.normal(0.0, 0.08, n)
    measured_voltage = truth_voltage + rng.normal(0.0, 0.03, n)

    sig_i = 0.08
    sig_v = 0.03
    sig_w = 0.004
    sig_z0 = 0.07
    result = kalman_gauge(
        measured_current,
        measured_voltage,
        dt,
        cell,
        0.45,
        sigma_current=sig_i,
        sigma_voltage=sig_v,
        sigma_walk=sig_w,
        sigma_soc0=sig_z0,
    )

    # Independent plain linear Kalman filter written directly from the model.
    x = np.array([0.45, 0.0, 0.0])
    p = np.diag([sig_z0**2, 0.0, 0.0])
    ref_soc = np.empty(n)
    ref_sigma = np.empty(n)
    ref_innov = np.empty(n)
    ref_innov_std = np.empty(n)
    for k in range(n):
        a1 = math.exp(-dt[k] / cell.tau1)
        a2 = math.exp(-dt[k] / cell.tau2)
        b = np.array(
            [
                dt[k] / (3600.0 * cell.capacity_ah),
                cell.r1 * (1.0 - a1),
                cell.r2 * (1.0 - a2),
            ]
        )
        f = np.array([[1.0, 0.0, 0.0], [0.0, a1, 0.0], [0.0, 0.0, a2]])
        x = f @ x + b * measured_current[k]
        q = sig_i**2 * np.outer(b, b)
        q[0, 0] += sig_w**2 * dt[k] / 3600.0
        p = f @ p @ f.T + q
        h = np.array([slope, 1.0, 1.0])
        predicted_v = (
            cell.ocv.voltage(x[0]) + cell.r0 * measured_current[k] + x[1] + x[2]
        )
        innov = measured_voltage[k] - predicted_v
        s = float(h @ p @ h + sig_v**2)
        kg = p @ h / s
        x = x + kg * innov
        p = (np.eye(3) - np.outer(kg, h)) @ p
        p = 0.5 * (p + p.T)
        ref_soc[k] = x[0]
        ref_sigma[k] = math.sqrt(p[0, 0])
        ref_innov[k] = innov
        ref_innov_std[k] = math.sqrt(s)

    assert np.allclose(result.soc, ref_soc, atol=1e-10, rtol=0.0)
    assert np.allclose(result.sigma, ref_sigma, atol=1e-10, rtol=0.0)
    assert np.allclose(result.innovation, ref_innov, atol=1e-10, rtol=0.0)
    assert np.allclose(result.innovation_std, ref_innov_std, atol=1e-10, rtol=0.0)


def test_kalman_covariances_stay_symmetric_and_positive():
    cell = example_cell()
    rng = np.random.default_rng(5)
    n = 80
    current = 1.2 * rng.standard_normal(n)
    voltage = np.full(n, 3.7)
    dt = np.full(n, 10.0)
    prepared = _prepare_arrays(current, voltage, dt)
    _, covariances = _kalman_filter(
        prepared[0], prepared[1], prepared[2], cell, 0.5, 0.05, 0.02, 0.003, 0.06, True
    )
    assert len(covariances) == n
    for p in covariances:
        assert np.array_equal(p, p.T)
        assert np.all(np.isfinite(p))
        assert np.all(np.diag(p) > 0.0)
        eigenvalues = np.linalg.eigvalsh(p)
        assert np.all(eigenvalues >= -1e-12)


def test_kalman_matched_noise_coverage_and_innovation():
    cell = example_cell()
    rng = np.random.default_rng(20261228)
    runs = 200
    n = 100
    dt = np.full(n, 10.0)
    sig_i = 0.05
    sig_v = 0.02
    sig_w = 0.002
    sig_z0 = 0.05
    all_soc = []
    all_sigma = []
    all_truth = []
    all_innov = []
    all_innov_std = []
    for _ in range(runs):
        truth_soc0 = 0.5 + sig_z0 * rng.standard_normal()
        phase = rng.uniform(0.0, 2.0 * np.pi)
        steps = np.arange(1, n + 1)
        true_current = 1.0 * np.sin(2.0 * np.pi * steps / 20.0 + phase)
        true_current = true_current + 0.2 * rng.standard_normal(n)
        measured_current = true_current + sig_i * rng.standard_normal(n)

        state = np.array([truth_soc0, 0.0, 0.0])
        truth_soc = np.empty(n)
        voltage = np.empty(n)
        for k in range(n):
            state = step(cell, state, true_current[k], dt[k])
            state[0] += sig_w * math.sqrt(dt[k] / 3600.0) * rng.standard_normal()
            truth_soc[k] = state[0]
            voltage[k] = terminal_voltage(cell, state, true_current[k])
        voltage = voltage + sig_v * rng.standard_normal(n)

        result = kalman_gauge(
            measured_current,
            voltage,
            dt,
            cell,
            0.5,
            sigma_current=sig_i,
            sigma_voltage=sig_v,
            sigma_walk=sig_w,
            sigma_soc0=sig_z0,
        )
        all_soc.append(result.soc)
        all_sigma.append(result.sigma)
        all_truth.append(truth_soc)
        all_innov.append(result.innovation)
        all_innov_std.append(result.innovation_std)

    coverage_value = coverage(
        np.concatenate(all_soc),
        np.concatenate(all_sigma),
        np.concatenate(all_truth),
        k=2.0,
    )
    mnis_value = mean_normalised_innovation_squared(
        np.concatenate(all_innov), np.concatenate(all_innov_std)
    )
    assert 0.93 <= coverage_value <= 0.97
    assert 0.85 <= mnis_value <= 1.15


def test_kalman_on_flat_curve_learns_nothing_about_charge():
    flat = OcvCurve(np.array([0.0, 1.0]), np.array([3.6, 3.6]))
    cell = Cell(
        capacity_ah=3.0,
        r0=0.02,
        r1=0.015,
        tau1=10.0,
        r2=0.02,
        tau2=300.0,
        ocv=flat,
    )
    n = 50
    dt = np.full(n, 10.0)
    current = np.full(n, 1.0)
    truth_soc, _ = simulate(cell, current, dt, 0.5)
    voltage = np.full(n, 3.6)
    result = kalman_gauge(
        current,
        voltage,
        dt,
        cell,
        0.3,
        sigma_current=0.0,
        sigma_voltage=0.02,
        sigma_walk=0.0,
        sigma_soc0=0.2,
    )
    assert np.allclose(result.soc - truth_soc, -0.2, atol=1e-12, rtol=0.0)
    assert np.allclose(result.sigma, 0.2, atol=1e-12, rtol=0.0)


def test_kalman_returns_after_leaving_the_physical_range():
    cell = example_cell()
    n = 200
    current = np.full(n, -0.3)
    truth, voltage = simulate(cell, current, 10.0, 0.8)
    result = kalman_gauge(
        current, voltage, 10.0, cell, 1.3, sigma_soc0=0.3, sigma_voltage=0.005
    )
    assert abs(result.soc[-1] - truth[-1]) < 0.01

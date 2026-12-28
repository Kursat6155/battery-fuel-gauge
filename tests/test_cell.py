import math

import numpy as np
import pytest

from fuelgauge.cell import (
    Cell,
    OcvCurve,
    example_cell,
    simulate,
    step,
    terminal_voltage,
)


def _linear_cell() -> Cell:
    return Cell(
        capacity_ah=2.5,
        r0=0.01,
        r1=0.02,
        tau1=10.0,
        r2=0.03,
        tau2=100.0,
        ocv=OcvCurve(np.array([0.0, 1.0]), np.array([3.0, 4.0])),
    )


def test_ocv_curve_interpolation_clamping_and_validation():
    ocv = OcvCurve(
        np.array([0.0, 0.3, 0.6, 1.0]),
        np.array([3.0, 3.5, 3.5, 4.0]),
    )
    assert ocv.voltage(0.15) == pytest.approx(3.25, abs=1e-15)
    assert ocv.voltage(-0.2) == pytest.approx(3.0, abs=1e-15)
    assert ocv.voltage(1.3) == pytest.approx(4.0, abs=1e-15)
    assert ocv.slope(0.15) == pytest.approx(0.5 / 0.3, abs=1e-15)
    assert ocv.slope(0.45) == pytest.approx(0.0, abs=1e-15)
    assert ocv.slope(-0.1) == pytest.approx(0.0, abs=1e-15)
    assert ocv.slope(1.1) == pytest.approx(0.0, abs=1e-15)

    with pytest.raises(ValueError):
        OcvCurve(np.array([0.0, 0.5, 0.5]), np.array([3.0, 3.5, 4.0]))
    with pytest.raises(ValueError):
        OcvCurve(np.array([0.0, 0.5, 1.0]), np.array([3.0, 2.9, 4.0]))
    with pytest.raises(ValueError):
        OcvCurve(np.array([0.0, 1.0]), np.array([3.0]))
    with pytest.raises(ValueError):
        OcvCurve(np.array([0.0]), np.array([3.0]))


def test_step_matches_hand_calculation():
    cell = _linear_cell()
    state = np.array([0.4, 0.15, -0.08])
    current = 5.0
    dt = 20.0

    a1 = math.exp(-dt / cell.tau1)
    a2 = math.exp(-dt / cell.tau2)
    bz = dt / (3600.0 * cell.capacity_ah)
    expected = np.array(
        [
            0.4 + bz * current,
            a1 * 0.15 + cell.r1 * (1.0 - a1) * current,
            a2 * (-0.08) + cell.r2 * (1.0 - a2) * current,
        ]
    )
    result = step(cell, state, current, dt)
    assert np.allclose(result, expected, atol=1e-15, rtol=0.0)


def test_long_rest_decays_branches_and_keeps_charge():
    cell = _linear_cell()
    state = np.array([0.4, 0.15, -0.08])
    dt = 10000.0
    result = step(cell, state, 0.0, dt)
    assert result[0] == pytest.approx(0.4, abs=1e-15)
    assert result[1] == pytest.approx(0.15 * math.exp(-dt / cell.tau1), abs=1e-15)
    assert result[2] == pytest.approx(-0.08 * math.exp(-dt / cell.tau2), abs=1e-15)
    assert abs(result[1]) < 1e-12
    assert abs(result[2]) < 1e-12


def test_splitting_a_constant_current_step_in_halves_is_exact():
    cell = _linear_cell()
    state = np.array([0.35, 0.07, -0.04])
    current = -3.2
    dt = 37.0
    full = step(cell, state, current, dt)
    half = step(cell, step(cell, state, current, dt / 2.0), current, dt / 2.0)
    assert np.allclose(full, half, atol=1e-12, rtol=0.0)


def test_simulate_uses_post_step_state_and_step_current():
    cell = _linear_cell()
    current = np.array([10.0, -5.0])
    dt = np.array([10.0, 20.0])
    soc0 = 0.5

    state1 = step(cell, np.array([soc0, 0.0, 0.0]), current[0], dt[0])
    state2 = step(cell, state1, current[1], dt[1])
    expected_soc = np.array([state1[0], state2[0]])
    expected_voltage = np.array(
        [
            terminal_voltage(cell, state1, current[0]),
            terminal_voltage(cell, state2, current[1]),
        ]
    )

    soc, voltage = simulate(cell, current, dt, soc0)
    assert np.allclose(soc, expected_soc, atol=1e-15, rtol=0.0)
    assert np.allclose(voltage, expected_voltage, atol=1e-15, rtol=0.0)
    # First sample voltage includes the loaded first step, not the initial state.
    assert voltage[0] == pytest.approx(
        cell.ocv.voltage(state1[0]) + cell.r0 * current[0] + state1[1] + state1[2],
        abs=1e-15,
    )


def test_simulate_accepts_scalar_dt():
    cell = _linear_cell()
    current = np.array([1.0, 2.0, -1.0])
    soc_a, voltage_a = simulate(cell, current, 10.0, 0.4)
    soc_b, voltage_b = simulate(cell, current, np.full(3, 10.0), 0.4)
    assert np.allclose(soc_a, soc_b, atol=0.0, rtol=0.0)
    assert np.allclose(voltage_a, voltage_b, atol=0.0, rtol=0.0)


def test_example_cell_parameters_and_labels():
    cell = example_cell()
    assert cell.capacity_ah == 3.0
    assert cell.r0 == 0.02
    assert (cell.r1, cell.tau1) == (0.015, 10.0)
    assert (cell.r2, cell.tau2) == (0.02, 300.0)
    assert cell.ocv.voltage(0.0) == pytest.approx(2.90, abs=1e-12)
    assert cell.ocv.voltage(1.0) == pytest.approx(4.18, abs=1e-12)
    assert np.all(np.diff(cell.ocv.voltage_table) >= 0.0)

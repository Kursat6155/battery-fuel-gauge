"""Equivalent-circuit cell model with a piecewise-linear OCV curve.

Units: state of charge z is dimensionless in [0, 1], currents are in A
(positive = charging), capacity is in Ah, time is in s, resistance is in ohm,
and voltage is in V.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


class OcvCurve:
    """Monotone open-circuit-voltage table with piecewise-linear interpolation."""

    def __init__(self, soc: np.ndarray, voltage: np.ndarray) -> None:
        soc_arr = np.asarray(soc, dtype=float)
        v_arr = np.asarray(voltage, dtype=float)
        if soc_arr.ndim != 1 or v_arr.ndim != 1:
            raise ValueError("soc and voltage must be one-dimensional arrays")
        if soc_arr.size != v_arr.size:
            raise ValueError("soc and voltage must have the same length")
        if soc_arr.size < 2:
            raise ValueError("an OCV table needs at least two points")
        if not (np.all(np.isfinite(soc_arr)) and np.all(np.isfinite(v_arr))):
            raise ValueError("OCV table values must be finite")
        if not np.all(np.diff(soc_arr) > 0.0):
            raise ValueError("soc must be strictly increasing")
        if not np.all(np.diff(v_arr) >= 0.0):
            raise ValueError("voltage must be non-decreasing")
        self.soc = soc_arr
        self.voltage_table = v_arr

    def voltage(self, z: np.ndarray | float) -> np.ndarray | float:
        """Return open-circuit voltage in V, clamped outside [0, 1]."""
        z_arr = np.asarray(z, dtype=float)
        z_clamped = np.clip(z_arr, 0.0, 1.0)
        result = np.interp(z_clamped, self.soc, self.voltage_table)
        return float(result) if np.ndim(z) == 0 else result

    def extended(self, z: float) -> tuple[float, float]:
        """Return (voltage, slope), continuing the end segments outside [0, 1].

        The Kalman filter uses this form. With a clamped curve the slope outside
        the range is zero, so an estimate that overshoots could never be pulled back.
        """
        inside = min(max(float(z), 0.0), 1.0)
        slope = float(self.slope(inside))
        return float(self.voltage(inside)) + slope * (float(z) - inside), slope

    def slope(self, z: np.ndarray | float) -> np.ndarray | float:
        """Return dV/dz in V per unit charge; zero outside [0, 1]."""
        z_arr = np.asarray(z, dtype=float)
        inside = (z_arr >= 0.0) & (z_arr <= 1.0)
        z_clamped = np.clip(z_arr, 0.0, 1.0)
        idx = np.searchsorted(self.soc, z_clamped, side="right") - 1
        idx = np.clip(idx, 0, self.soc.size - 2)
        dv = self.voltage_table[idx + 1] - self.voltage_table[idx]
        ds = self.soc[idx + 1] - self.soc[idx]
        result = np.where(inside, dv / ds, 0.0)
        return float(result) if np.ndim(z) == 0 else result


@dataclass(frozen=True)
class Cell:
    """Two-RC-branch equivalent circuit cell with an OCV curve."""

    capacity_ah: float
    r0: float
    r1: float
    tau1: float
    r2: float
    tau2: float
    ocv: OcvCurve

    def __post_init__(self) -> None:
        if not (self.capacity_ah > 0.0 and math.isfinite(self.capacity_ah)):
            raise ValueError("capacity_ah must be positive and finite")
        for name in ("r0", "r1", "r2"):
            value = getattr(self, name)
            if value < 0.0 or not math.isfinite(value):
                raise ValueError(f"{name} must be non-negative and finite")
        for name in ("tau1", "tau2"):
            value = getattr(self, name)
            if value <= 0.0 or not math.isfinite(value):
                raise ValueError(f"{name} must be positive and finite")
        if not isinstance(self.ocv, OcvCurve):
            raise TypeError("ocv must be an OcvCurve")


def step_coefficients(cell: Cell, dt: float) -> tuple[float, float, np.ndarray]:
    """Return branch decay factors (a1, a2) and current input vector b.

    dt is in s. The input vector maps current in A to the state increment.
    """
    dt = float(dt)
    if dt < 0.0 or not math.isfinite(dt):
        raise ValueError("dt must be non-negative and finite")
    a1 = math.exp(-dt / cell.tau1)
    a2 = math.exp(-dt / cell.tau2)
    b = np.array(
        [
            dt / (3600.0 * cell.capacity_ah),
            cell.r1 * (1.0 - a1),
            cell.r2 * (1.0 - a2),
        ],
        dtype=float,
    )
    return a1, a2, b


def step(cell: Cell, state: np.ndarray, current: float, dt: float) -> np.ndarray:
    """Advance the exact discrete state [z, v1, v2] by dt seconds at constant current."""
    x = np.asarray(state, dtype=float)
    if x.shape != (3,):
        raise ValueError("state must have shape (3,)")
    a1, a2, b = step_coefficients(cell, dt)
    current = float(current)
    return np.array(
        [
            x[0] + b[0] * current,
            a1 * x[1] + b[1] * current,
            a2 * x[2] + b[2] * current,
        ],
        dtype=float,
    )


def terminal_voltage(cell: Cell, state: np.ndarray, current: float) -> float:
    """Return terminal voltage in V for the given state and current in A."""
    x = np.asarray(state, dtype=float)
    if x.shape != (3,):
        raise ValueError("state must have shape (3,)")
    return float(cell.ocv.voltage(x[0]) + cell.r0 * current + x[1] + x[2])


def simulate(
    cell: Cell,
    current: np.ndarray,
    dt: np.ndarray | float,
    soc0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a current schedule and return (true soc, terminal voltage).

    Sample k uses the state after step k and the current of step k. dt may be
    a scalar or one value per sample, in s.
    """
    current_arr = np.asarray(current, dtype=float)
    if current_arr.ndim != 1:
        raise ValueError("current must be a one-dimensional array")
    if not np.all(np.isfinite(current_arr)):
        raise ValueError("current must be finite")
    dt_arr = np.broadcast_to(np.asarray(dt, dtype=float), current_arr.shape)
    if not np.all(np.isfinite(dt_arr)) or np.any(dt_arr < 0.0):
        raise ValueError("dt must be finite and non-negative")
    n = current_arr.size
    soc = np.empty(n, dtype=float)
    voltage = np.empty(n, dtype=float)
    state = np.array([float(soc0), 0.0, 0.0], dtype=float)
    for k in range(n):
        state = step(cell, state, current_arr[k], dt_arr[k])
        soc[k] = state[0]
        voltage[k] = terminal_voltage(cell, state, current_arr[k])
    return soc, voltage


def example_cell() -> Cell:
    """Return an illustrative 3 Ah cell; synthetic parameters, not measured data."""
    soc = np.linspace(0.0, 1.0, 51)
    shape = 0.6 * soc + 0.4 * soc**3
    voltage = 2.90 + 1.28 * shape
    ocv = OcvCurve(soc, voltage)
    return Cell(
        capacity_ah=3.0,
        r0=0.02,
        r1=0.015,
        tau1=10.0,
        r2=0.02,
        tau2=300.0,
        ocv=ocv,
    )

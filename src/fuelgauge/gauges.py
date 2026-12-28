"""State-of-charge gauges: charge counting, voltage lookup, and an EKF.

All gauges accept measured current in A (positive = charging), measured
voltage in V, dt in s (scalar or per sample), a Cell, and an initial soc
guess. They return one estimate per sample using the timing of
cell.simulate: sample k is the state after step k.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from typing import NamedTuple

import numpy as np

from .cell import Cell, OcvCurve, step_coefficients


class KalmanResult(NamedTuple):
    """Per-sample EKF outputs; sigma and innovation_std are standard deviations."""

    soc: np.ndarray
    sigma: np.ndarray
    innovation: np.ndarray
    innovation_std: np.ndarray


def _prepare_arrays(
    current: np.ndarray, voltage: np.ndarray, dt: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    current_arr = np.asarray(current, dtype=float)
    voltage_arr = np.asarray(voltage, dtype=float)
    if current_arr.ndim != 1 or voltage_arr.ndim != 1:
        raise ValueError("current and voltage must be one-dimensional arrays")
    if current_arr.size != voltage_arr.size:
        raise ValueError("current and voltage must have the same length")
    if current_arr.size == 0:
        raise ValueError("input arrays must not be empty")
    if not (np.all(np.isfinite(current_arr)) and np.all(np.isfinite(voltage_arr))):
        raise ValueError("current and voltage must be finite")
    dt_arr = np.broadcast_to(np.asarray(dt, dtype=float), current_arr.shape)
    if not np.all(np.isfinite(dt_arr)) or np.any(dt_arr < 0.0):
        raise ValueError("dt must be finite and non-negative")
    return current_arr, voltage_arr, dt_arr


def count_charge(
    current: np.ndarray,
    voltage: np.ndarray,
    dt: np.ndarray | float,
    cell: Cell,
    soc0: float,
) -> np.ndarray:
    """Integrate measured current from soc0 and clip each estimate to [0, 1]."""
    current_arr, _, dt_arr = _prepare_arrays(current, voltage, dt)
    increments = current_arr * dt_arr / (3600.0 * cell.capacity_ah)
    return np.clip(float(soc0) + np.cumsum(increments), 0.0, 1.0)


def _invert_ocv(ocv: OcvCurve, voltage: float) -> float:
    """Invert the OCV table; flat plateaus return the middle of their soc span."""
    soc = ocv.soc
    table = ocv.voltage_table
    if voltage < table[0]:
        return float(soc[0])
    if voltage > table[-1]:
        return float(soc[-1])
    lo = int(np.searchsorted(table, voltage, side="left"))
    hi = int(np.searchsorted(table, voltage, side="right"))
    if lo < hi and table[lo] == voltage:
        return float(0.5 * (soc[lo] + soc[hi - 1]))
    i = lo - 1
    return float(np.interp(voltage, [table[i], table[i + 1]], [soc[i], soc[i + 1]]))


def read_voltage(
    current: np.ndarray,
    voltage: np.ndarray,
    dt: np.ndarray | float,
    cell: Cell,
    soc0: float,
) -> np.ndarray:
    """Estimate soc from voltage alone by removing r0*current and inverting OCV.

    The initial guess soc0 is accepted for a uniform interface but not used;
    this gauge has no memory.
    """
    del soc0
    current_arr, voltage_arr, _ = _prepare_arrays(current, voltage, dt)
    ocv_voltage = voltage_arr - cell.r0 * current_arr
    return np.array([_invert_ocv(cell.ocv, float(v)) for v in ocv_voltage], dtype=float)


def _kalman_filter(
    current_arr: np.ndarray,
    voltage_arr: np.ndarray,
    dt_arr: np.ndarray,
    cell: Cell,
    soc0: float,
    sigma_current: float,
    sigma_voltage: float,
    sigma_walk: float,
    sigma_soc0: float,
    return_covariances: bool = False,
) -> tuple[KalmanResult, list[np.ndarray]]:
    n = current_arr.size
    soc = np.empty(n, dtype=float)
    sigma = np.empty(n, dtype=float)
    innovation = np.empty(n, dtype=float)
    innovation_std = np.empty(n, dtype=float)
    covariances: list[np.ndarray] = []

    x = np.array([float(soc0), 0.0, 0.0], dtype=float)
    p = np.diag([float(sigma_soc0) ** 2, 0.0, 0.0])
    i3 = np.eye(3)
    r_meas = float(sigma_voltage) ** 2
    q_current = float(sigma_current) ** 2
    q_walk = float(sigma_walk) ** 2

    for k in range(n):
        a1, a2, b = step_coefficients(cell, float(dt_arr[k]))
        f = np.array([[1.0, 0.0, 0.0], [0.0, a1, 0.0], [0.0, 0.0, a2]])
        current = float(current_arr[k])
        x_pred = f @ x + b * current
        q = q_current * np.outer(b, b)
        q[0, 0] += q_walk * float(dt_arr[k]) / 3600.0
        p_pred = f @ p @ f.T + q
        p_pred = 0.5 * (p_pred + p_pred.T)

        z_pred = float(x_pred[0])
        ocv_pred, slope_pred = cell.ocv.extended(z_pred)
        h = np.array([slope_pred, 1.0, 1.0])
        v_pred = (
            ocv_pred
            + cell.r0 * current
            + float(x_pred[1])
            + float(x_pred[2])
        )
        y = float(voltage_arr[k]) - v_pred
        s = float(h @ p_pred @ h) + r_meas
        k_gain = (p_pred @ h) / s
        x = x_pred + k_gain * y
        i_kh = i3 - np.outer(k_gain, h)
        p = i_kh @ p_pred @ i_kh.T + r_meas * np.outer(k_gain, k_gain)
        p = 0.5 * (p + p.T)

        soc[k] = x[0]
        sigma[k] = math.sqrt(max(float(p[0, 0]), 0.0))
        innovation[k] = y
        innovation_std[k] = math.sqrt(s)
        if return_covariances:
            covariances.append(p.copy())

    result = KalmanResult(
        soc=soc,
        sigma=sigma,
        innovation=innovation,
        innovation_std=innovation_std,
    )
    return result, covariances


def kalman_gauge(
    current: np.ndarray,
    voltage: np.ndarray,
    dt: np.ndarray | float,
    cell: Cell,
    soc0: float,
    sigma_current: float = 0.05,
    sigma_voltage: float = 0.02,
    sigma_walk: float = 0.002,
    sigma_soc0: float = 0.05,
) -> KalmanResult:
    """Run an extended Kalman filter with state [z, v1, v2].

    sigma_current is current-sensor noise in A and enters through the same
    input vector as the current; sigma_walk is a charge random walk in units
    of soc per sqrt(hour). sigma_voltage is voltage-sensor noise in V and
    sigma_soc0 is the initial soc standard deviation. The charge estimate is
    not clipped to [0, 1] inside the filter; outside that range the voltage
    curve is continued in a straight line, so the filter can return. Uses the
    Joseph-form covariance update.
    """
    current_arr, voltage_arr, dt_arr = _prepare_arrays(current, voltage, dt)
    if not math.isfinite(sigma_current) or sigma_current < 0.0:
        raise ValueError("sigma_current must be non-negative and finite")
    if not math.isfinite(sigma_voltage) or sigma_voltage <= 0.0:
        raise ValueError("sigma_voltage must be positive and finite")
    if not math.isfinite(sigma_walk) or sigma_walk < 0.0:
        raise ValueError("sigma_walk must be non-negative and finite")
    if not math.isfinite(sigma_soc0) or sigma_soc0 < 0.0:
        raise ValueError("sigma_soc0 must be non-negative and finite")
    result, _ = _kalman_filter(
        current_arr,
        voltage_arr,
        dt_arr,
        cell,
        soc0,
        sigma_current,
        sigma_voltage,
        sigma_walk,
        sigma_soc0,
    )
    return result


def kalman_gauge_fast(
    current: np.ndarray,
    voltage: np.ndarray,
    dt: np.ndarray | float,
    cell: Cell,
    soc0: float,
    sigma_current: float = 0.05,
    sigma_voltage: float = 0.02,
    sigma_walk: float = 0.002,
    sigma_soc0: float = 0.05,
) -> KalmanResult:
    """Scalar-loop version of kalman_gauge with the same model and outputs.

    It avoids small-array allocation in the sample loop while keeping the
    same state, applied-current, Joseph-update result, and extended OCV
    handling as kalman_gauge.
    """
    current_arr, voltage_arr, dt_arr = _prepare_arrays(current, voltage, dt)
    if not math.isfinite(sigma_current) or sigma_current < 0.0:
        raise ValueError("sigma_current must be non-negative and finite")
    if not math.isfinite(sigma_voltage) or sigma_voltage <= 0.0:
        raise ValueError("sigma_voltage must be positive and finite")
    if not math.isfinite(sigma_walk) or sigma_walk < 0.0:
        raise ValueError("sigma_walk must be non-negative and finite")
    if not math.isfinite(sigma_soc0) or sigma_soc0 < 0.0:
        raise ValueError("sigma_soc0 must be non-negative and finite")

    n = current_arr.size
    soc_out = np.empty(n, dtype=float)
    sigma_out = np.empty(n, dtype=float)
    innovation = np.empty(n, dtype=float)
    innovation_std = np.empty(n, dtype=float)

    soc_list = cell.ocv.soc.tolist()
    volt_list = cell.ocv.voltage_table.tolist()
    n_segment = len(soc_list) - 1

    r_meas = float(sigma_voltage) ** 2
    q_current = float(sigma_current) ** 2
    q_walk = float(sigma_walk) ** 2
    cap = cell.capacity_ah
    r0 = cell.r0
    r1 = cell.r1
    r2 = cell.r2
    tau1 = cell.tau1
    tau2 = cell.tau2

    x0 = float(soc0)
    x1 = 0.0
    x2 = 0.0
    p00 = float(sigma_soc0) ** 2
    p01 = 0.0
    p02 = 0.0
    p11 = 0.0
    p12 = 0.0
    p22 = 0.0

    uniform = bool(np.all(dt_arr == dt_arr[0]))
    if uniform:
        dt0 = float(dt_arr[0])
        a1 = math.exp(-dt0 / tau1)
        a2 = math.exp(-dt0 / tau2)
        b0 = dt0 / (3600.0 * cap)
        b1 = r1 * (1.0 - a1)
        b2 = r2 * (1.0 - a2)
        q00_walk = q_walk * dt0 / 3600.0
        qb00 = q_current * b0 * b0 + q00_walk
        qb01 = q_current * b0 * b1
        qb02 = q_current * b0 * b2
        qb11 = q_current * b1 * b1
        qb12 = q_current * b1 * b2
        qb22 = q_current * b2 * b2

    for k in range(n):
        if not uniform:
            dtk = float(dt_arr[k])
            a1 = math.exp(-dtk / tau1)
            a2 = math.exp(-dtk / tau2)
            b0 = dtk / (3600.0 * cap)
            b1 = r1 * (1.0 - a1)
            b2 = r2 * (1.0 - a2)
            q00_walk = q_walk * dtk / 3600.0
            qb00 = q_current * b0 * b0 + q00_walk
            qb01 = q_current * b0 * b1
            qb02 = q_current * b0 * b2
            qb11 = q_current * b1 * b1
            qb12 = q_current * b1 * b2
            qb22 = q_current * b2 * b2

        cur = float(current_arr[k])
        xp0 = x0 + b0 * cur
        xp1 = a1 * x1 + b1 * cur
        xp2 = a2 * x2 + b2 * cur

        pp00 = p00 + qb00
        pp01 = a1 * p01 + qb01
        pp02 = a2 * p02 + qb02
        pp11 = a1 * a1 * p11 + qb11
        pp12 = a1 * a2 * p12 + qb12
        pp22 = a2 * a2 * p22 + qb22

        inside = 0.0 if xp0 < 0.0 else (1.0 if xp0 > 1.0 else xp0)
        slope_index = bisect_right(soc_list, inside) - 1
        if slope_index < 0:
            slope_index = 0
        elif slope_index > n_segment - 1:
            slope_index = n_segment - 1
        slope = (volt_list[slope_index + 1] - volt_list[slope_index]) / (
            soc_list[slope_index + 1] - soc_list[slope_index]
        )
        if inside <= soc_list[0]:
            ocv_inside = volt_list[0]
        elif inside >= soc_list[-1]:
            ocv_inside = volt_list[-1]
        else:
            idx = bisect_right(soc_list, inside) - 1
            seg_slope = (volt_list[idx + 1] - volt_list[idx]) / (
                soc_list[idx + 1] - soc_list[idx]
            )
            ocv_inside = volt_list[idx] + seg_slope * (inside - soc_list[idx])
        h0 = slope
        ocv_pred = ocv_inside + slope * (xp0 - inside)
        v_pred = ocv_pred + r0 * cur + xp1 + xp2
        innov = float(voltage_arr[k]) - v_pred

        s_value = (
            pp00 * h0 * h0
            + pp11
            + pp22
            + 2.0 * h0 * (pp01 + pp02)
            + 2.0 * pp12
            + r_meas
        )
        k0 = (pp00 * h0 + pp01 + pp02) / s_value
        k1 = (pp01 * h0 + pp11 + pp12) / s_value
        k2 = (pp02 * h0 + pp12 + pp22) / s_value

        x0 = xp0 + k0 * innov
        x1 = xp1 + k1 * innov
        x2 = xp2 + k2 * innov

        p00 = pp00 - s_value * k0 * k0
        p01 = pp01 - s_value * k0 * k1
        p02 = pp02 - s_value * k0 * k2
        p11 = pp11 - s_value * k1 * k1
        p12 = pp12 - s_value * k1 * k2
        p22 = pp22 - s_value * k2 * k2

        soc_out[k] = x0
        sigma_out[k] = math.sqrt(max(p00, 0.0))
        innovation[k] = innov
        innovation_std[k] = math.sqrt(s_value)

    return KalmanResult(
        soc=soc_out,
        sigma=sigma_out,
        innovation=innovation,
        innovation_std=innovation_std,
    )

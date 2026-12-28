"""Fit the equivalent-circuit model to measured drive tests."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from .cell import OcvCurve

TAU1_GRID = (3.0, 5.0, 8.0, 12.0, 20.0, 30.0, 50.0)
TAU2_GRID = (100.0, 200.0, 300.0, 500.0, 800.0, 1200.0, 2000.0)


@dataclass(frozen=True)
class OcvFit:
    """Fitted open-circuit-voltage curve and its diagnostics."""

    ocv: OcvCurve
    mean_gap: float
    lowest_soc: float


@dataclass(frozen=True)
class ResistanceFit:
    """Fitted two-branch equivalent-circuit parameters.

    residuals holds one array per training drive, restricted to the samples
    with soc > min_soc. weighted_rms is the equal-drive weighted rms residual.
    """

    r0: float
    r1: float
    r2: float
    tau1: float
    tau2: float
    weighted_rms: float
    residuals: tuple[np.ndarray, ...]


def _interp_branch(grid: np.ndarray, soc: np.ndarray, voltage: np.ndarray) -> np.ndarray:
    order = np.argsort(soc, kind="mergesort")
    return np.interp(grid, soc[order], voltage[order])


def ocv_from_slow_cycle(test: Any) -> OcvFit:
    """Build a monotone OCV curve from the C/20 discharge-charge test.

    The discharge branch uses samples with current < -0.1 A up to the lowest
    SOC. The charge branch uses later samples with current > 0.1 A and
    voltage < 4.199 V. Both are interpolated on a 101-point SOC grid and
    averaged. Above the highest charge-branch SOC the curve continues as
    discharge + half the gap at that SOC. The result is made non-decreasing
    by a running maximum; below the lowest measured SOC it is held flat.
    """
    soc_all = np.asarray(test.soc, dtype=float)
    current_all = np.asarray(test.current, dtype=float)
    voltage_all = np.asarray(test.voltage, dtype=float)
    if soc_all.ndim != 1 or current_all.ndim != 1 or voltage_all.ndim != 1:
        raise ValueError("soc, current, and voltage must be one-dimensional arrays")
    if not (soc_all.size == current_all.size == voltage_all.size):
        raise ValueError("soc, current, and voltage must have the same length")
    if soc_all.size == 0:
        raise ValueError("input arrays must not be empty")
    if not (
        np.all(np.isfinite(soc_all))
        and np.all(np.isfinite(current_all))
        and np.all(np.isfinite(voltage_all))
    ):
        raise ValueError("soc, current, and voltage must be finite")

    discharge_mask = current_all < -0.1
    if not np.any(discharge_mask):
        raise ValueError("no discharge samples with current < -0.1 A")
    discharge_indices = np.flatnonzero(discharge_mask)
    lowest_index = int(discharge_indices[np.argmin(soc_all[discharge_indices])])
    discharge_mask = discharge_mask.copy()
    discharge_mask[lowest_index + 1 :] = False

    charge_mask = np.zeros(soc_all.size, dtype=bool)
    later = slice(lowest_index + 1, None)
    charge_mask[later] = (current_all[later] > 0.1) & (voltage_all[later] < 4.199)
    if not np.any(charge_mask):
        raise ValueError("no charge samples with current > 0.1 A and voltage < 4.199 V")

    soc_d = soc_all[discharge_mask]
    volt_d = voltage_all[discharge_mask]
    soc_c = soc_all[charge_mask]
    volt_c = voltage_all[charge_mask]

    grid = np.linspace(0.0, 1.0, 101)
    discharge = _interp_branch(grid, soc_d, volt_d)
    charge = _interp_branch(grid, soc_c, volt_c)
    lowest_soc = float(np.min(soc_d))
    highest_charge_soc = float(np.max(soc_c))
    order_d = np.argsort(soc_d)
    order_c = np.argsort(soc_c)
    sorted_d = (soc_d[order_d], volt_d[order_d])
    sorted_c = (soc_c[order_c], volt_c[order_c])

    discharge_at_high = float(np.interp(highest_charge_soc, *sorted_d))
    charge_at_high = float(np.interp(highest_charge_soc, *sorted_c))
    gap_at_high = charge_at_high - discharge_at_high
    above = grid > highest_charge_soc
    charge = charge.copy()
    charge[above] = discharge[above] + gap_at_high
    gap = charge - discharge
    ocv_values = 0.5 * (discharge + charge)

    below = grid < lowest_soc
    if np.any(below):
        discharge_at_low = float(np.interp(lowest_soc, *sorted_d))
        charge_at_low = float(np.interp(lowest_soc, *sorted_c))
        ocv_values[below] = 0.5 * (discharge_at_low + charge_at_low)
    ocv_values = np.maximum.accumulate(ocv_values)

    gap_mask = (grid > 0.2) & (grid < 0.9)
    mean_gap = float(np.mean(gap[gap_mask]))
    ocv = OcvCurve(grid, ocv_values)
    return OcvFit(ocv=ocv, mean_gap=mean_gap, lowest_soc=lowest_soc)


def _first_order_filter(current: np.ndarray, tau: float, dt: float = 1.0) -> np.ndarray:
    """Return the exact first-order filter response with unit gain."""
    a = math.exp(-dt / tau)
    gain = 1.0 - a
    out = np.empty_like(current, dtype=float)
    state = 0.0
    for index, value in enumerate(current):
        state = a * state + gain * float(value)
        out[index] = state
    return out


def _solve_nonnegative(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve min ||a x - b|| subject to x >= 0 for three columns."""
    full, *_ = np.linalg.lstsq(a, b, rcond=None)
    if np.all(full >= 0.0):
        return full
    best_x = np.zeros(3)
    best_sse = float(b @ b)
    for mask_bits in range(1, 8):
        columns = [index for index in range(3) if mask_bits & (1 << index)]
        solution, *_ = np.linalg.lstsq(a[:, columns], b, rcond=None)
        if np.any(solution < 0.0):
            continue
        x = np.zeros(3)
        x[columns] = solution
        residual = a @ x - b
        sse = float(residual @ residual)
        if sse < best_sse:
            best_sse = sse
            best_x = x
    return best_x


def fit_resistances(
    drives: Sequence[Any], ocv: OcvCurve, min_soc: float, dt: float = 1.0
) -> ResistanceFit:
    """Fit r0, r1, r2 and the branch time constants on a fixed grid.

    y = V - ocv(SOC) is regressed on [I, L1(I), L2(I)] where L1 and L2 are
    exact first-order filters with unit gain. Each drive has total weight 1
    (sample weight 1/sqrt(number of samples in the drive)). Only samples with
    SOC > min_soc are used, all resistances are constrained non-negative, and
    the grid pair with the smallest weighted rms residual is kept.
    """
    if not drives:
        raise ValueError("at least one training drive is required")
    if not isinstance(ocv, OcvCurve):
        raise TypeError("ocv must be an OcvCurve")
    min_soc = float(min_soc)
    if not math.isfinite(min_soc):
        raise ValueError("min_soc must be finite")

    currents: list[np.ndarray] = []
    voltages: list[np.ndarray] = []
    socs: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for drive in drives:
        current = np.asarray(drive.current, dtype=float)
        voltage = np.asarray(drive.voltage, dtype=float)
        soc = np.asarray(drive.soc, dtype=float)
        if current.ndim != 1 or voltage.ndim != 1 or soc.ndim != 1:
            raise ValueError("drive fields must be one-dimensional arrays")
        if not (current.size == voltage.size == soc.size):
            raise ValueError("drive fields must have the same length")
        mask = soc > min_soc
        if not np.any(mask):
            raise ValueError("a training drive has no samples with SOC > min_soc")
        currents.append(current)
        voltages.append(voltage)
        socs.append(soc)
        masks.append(mask)

    filters1 = [
        {tau: _first_order_filter(current, tau, dt) for tau in TAU1_GRID}
        for current in currents
    ]
    filters2 = [
        {tau: _first_order_filter(current, tau, dt) for tau in TAU2_GRID}
        for current in currents
    ]

    n_drives = len(drives)
    total_weight_sq = float(n_drives)

    y_parts: list[np.ndarray] = []
    current_parts: list[np.ndarray] = []
    l1_parts_all: list[dict[float, np.ndarray]] = []
    l2_parts_all: list[dict[float, np.ndarray]] = []
    weight_parts: list[np.ndarray] = []
    for drive_index, mask in enumerate(masks):
        current = currents[drive_index]
        voltage = voltages[drive_index]
        soc = socs[drive_index]
        n_selected = int(np.count_nonzero(mask))
        weight = 1.0 / math.sqrt(n_selected)
        weight_parts.append(np.full(n_selected, weight))
        y_parts.append(voltage[mask] - np.asarray(ocv.voltage(soc[mask]), dtype=float))
        current_parts.append(current[mask])
        l1_parts_all.append(
            {tau: filters1[drive_index][tau][mask] for tau in TAU1_GRID}
        )
        l2_parts_all.append(
            {tau: filters2[drive_index][tau][mask] for tau in TAU2_GRID}
        )

    y = np.concatenate(y_parts)
    current_all = np.concatenate(current_parts)
    weights = np.concatenate(weight_parts)
    y_weighted = weights * y
    current_weighted = weights * current_all

    best: ResistanceFit | None = None
    for tau1 in TAU1_GRID:
        l1 = np.concatenate([parts[tau1] for parts in l1_parts_all])
        l1_weighted = weights * l1
        for tau2 in TAU2_GRID:
            l2 = np.concatenate([parts[tau2] for parts in l2_parts_all])
            design = np.column_stack([current_weighted, l1_weighted, weights * l2])
            coefficients = _solve_nonnegative(design, y_weighted)
            r0, r1, r2 = (float(value) for value in coefficients)
            residual = design @ coefficients - y_weighted
            weighted_sse = float(residual @ residual)
            weighted_rms = math.sqrt(max(weighted_sse, 0.0) / total_weight_sq)
            if best is None or weighted_rms < best.weighted_rms:
                residuals = []
                for index, mask in enumerate(masks):
                    part_soc = socs[index][mask]
                    part_fit = (
                        r0 * currents[index][mask]
                        + r1 * l1_parts_all[index][tau1]
                        + r2 * l2_parts_all[index][tau2]
                        + np.asarray(ocv.voltage(part_soc), dtype=float)
                    )
                    residuals.append(voltages[index][mask] - part_fit)
                best = ResistanceFit(
                    r0=r0,
                    r1=r1,
                    r2=r2,
                    tau1=float(tau1),
                    tau2=float(tau2),
                    weighted_rms=weighted_rms,
                    residuals=tuple(residuals),
                )

    if best is None:
        raise ValueError("could not fit any tau pair")
    return best


def correlation_time(
    residual: np.ndarray, dt: float = 1.0, max_share: float = 0.5
) -> float:
    """Return the correlation time T in s: sum of normalised autocorrelation lags
    up to the first negative value, and at most up to max_share of the record,
    because longer lags rest on few pairs. The autocorrelation is unbiased and
    not mean-removed."""
    e = np.asarray(residual, dtype=float)
    if e.ndim != 1:
        raise ValueError("residual must be a one-dimensional array")
    if e.size < 2:
        raise ValueError("residual needs at least two samples")
    if not np.all(np.isfinite(e)):
        raise ValueError("residual must be finite")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be positive and finite")
    n = e.size
    nfft = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(e, n=nfft)
    raw = np.fft.irfft(spectrum * np.conj(spectrum), n=nfft)[:n]
    raw = raw / np.arange(n, 0, -1)
    if raw[0] <= 0.0:
        return 0.0
    rho = raw / raw[0]
    cumulative = 0.0
    for lag in range(max(1, int(n * max_share))):
        value = float(rho[lag])
        if lag > 0 and value < 0.0:
            break
        cumulative += value
    return float(dt * cumulative)


def effective_voltage_sigma(
    residuals: Iterable[np.ndarray], dt: float = 1.0, max_share: float = 0.5
) -> float:
    """Return the average effective voltage-noise sigma over the drives.

    For each drive's residual, the correlation time T is the sum of the
    normalised, unbiased, non-mean-removed autocorrelation up to the first
    negative lag (at most half the record). The effective sigma is
    sqrt(mean(residual^2) * 2 * T / dt). This is a heuristic that treats 2T
    seconds of correlated error as one independent reading, then averages
    sigma over the training drives.
    """
    if isinstance(residuals, np.ndarray) and residuals.ndim == 1:
        drive_list = [residuals]
    else:
        drive_list = [np.asarray(item, dtype=float) for item in residuals]
    if not drive_list:
        raise ValueError("at least one residual drive is required")
    sigmas = []
    for residual in drive_list:
        e = np.asarray(residual, dtype=float)
        if e.ndim != 1 or e.size < 2:
            raise ValueError("each residual must be a one-dimensional array of length >= 2")
        if not np.all(np.isfinite(e)):
            raise ValueError("residual must be finite")
        t_corr = correlation_time(e, dt=dt, max_share=max_share)
        mean_square = float(np.mean(e**2))
        sigmas.append(math.sqrt(max(mean_square * 2.0 * t_corr / dt, 0.0)))
    return float(np.mean(sigmas))

"""Measurement protocol and shared helpers for the measured study."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .cell import Cell, OcvCurve
from .data import TestData, load_test
from .fit import (
    correlation_time,
    effective_voltage_sigma,
    fit_resistances,
    ocv_from_slow_cycle,
)
from .gauges import count_charge, kalman_gauge_fast, read_voltage
from .score import (
    coverage,
    first_hold_time,
    max_error,
    recovery_time,
    rms_error,
)

TEMPERATURES = (25, 0, -10)
TRAIN_NAMES = ("REORDERED1", "HWCUST1")
TEST_NAMES = (
    "REORDERED2",
    "REORDERED3",
    "REORDERED4",
    "REORDERED5",
    "REORDERED6",
    "REORDERED7",
    "REORDERED8",
    "HWGRADE1",
)
LOOKED_AT = ("REORDERED2", "REORDERED5", "HWGRADE1")
UNTOUCHED = ("REORDERED3", "REORDERED4", "REORDERED6", "REORDERED7", "REORDERED8")
MIN_SOC = {25: 0.15, 0: 0.30, -10: 0.30}
STUDY_NOTE = (
    "REORDERED2, REORDERED5 and HWGRADE1 were looked at while the method was "
    "being chosen; REORDERED3, REORDERED4, REORDERED6, REORDERED7 and "
    "REORDERED8 were not."
)

CURRENT_OFFSET_A = 0.05
CURRENT_NOISE_A = 0.05
VOLTAGE_NOISE_V = 0.005
SENSOR_SEED_BASE = 20261228

SOC0 = 0.70
SIGMA_CURRENT = 0.05
SIGMA_WALK = 0.01
SIGMA_SOC0 = 0.3
TEXTBOOK_SIGMA_VOLTAGE = 0.005
AFTER_SECONDS = 1800.0
FIRST_HOLD_SECONDS = 600.0
FIRST_HOLD_TOLERANCE = 0.05

MAIN_GAUGES = ("count_charge", "read_voltage", "textbook", "cautious")
ALL_LAGS_GAUGE = "cautious_all_lags"
COLD_EXTRA_GAUGES = ("textbook_25C", "cautious_25C")


def temperature_key(temperature: int) -> str:
    return f"{int(temperature)}C"


def fit_temperature(folder: str | Path, temperature: int) -> dict[str, Any]:
    """Fit OCV, resistances, and effective voltage sigma at one temperature."""
    slow = load_test(folder, temperature, "8_C_20_Discharge_Charge")
    ocv_fit = ocv_from_slow_cycle(slow)
    train_drives = [load_test(folder, temperature, name) for name in TRAIN_NAMES]
    resistance_fit = fit_resistances(
        train_drives, ocv_fit.ocv, MIN_SOC[temperature]
    )
    corr_times: dict[str, float] = {}
    drive_sigmas: dict[str, float] = {}
    drive_rms: dict[str, float] = {}
    for name, residual in zip(TRAIN_NAMES, resistance_fit.residuals):
        corr = correlation_time(residual)
        corr_times[name] = corr
        drive_sigmas[name] = effective_voltage_sigma([residual])
        drive_rms[name] = float(np.sqrt(np.mean(residual**2)))
    effective_sigma = effective_voltage_sigma(resistance_fit.residuals)
    return {
        "r0": resistance_fit.r0,
        "r1": resistance_fit.r1,
        "r2": resistance_fit.r2,
        "tau1": resistance_fit.tau1,
        "tau2": resistance_fit.tau2,
        "ocv_soc": [float(v) for v in ocv_fit.ocv.soc],
        "ocv_voltage": [float(v) for v in ocv_fit.ocv.voltage_table],
        "mean_gap": ocv_fit.mean_gap,
        "lowest_soc": ocv_fit.lowest_soc,
        "training_rms": resistance_fit.weighted_rms,
        "training_drive_rms": drive_rms,
        "correlation_times_s": corr_times,
        "drive_sigmas": drive_sigmas,
        "effective_voltage_sigma": effective_sigma,
        "effective_voltage_sigma_all_lags": effective_voltage_sigma(
            resistance_fit.residuals, max_share=1.0
        ),
        "min_soc": MIN_SOC[temperature],
    }


def build_cell(model: dict[str, Any], capacity_ah: float) -> Cell:
    ocv = OcvCurve(
        np.asarray(model["ocv_soc"], dtype=float),
        np.asarray(model["ocv_voltage"], dtype=float),
    )
    return Cell(
        capacity_ah=float(capacity_ah),
        r0=float(model["r0"]),
        r1=float(model["r1"]),
        tau1=float(model["tau1"]),
        r2=float(model["r2"]),
        tau2=float(model["tau2"]),
        ocv=ocv,
    )


def sensor_arrays(test: TestData, test_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Return measured current (A) and voltage (V) for one test drive."""
    n = int(test.current.size)
    rng = np.random.default_rng(SENSOR_SEED_BASE + int(test_index))
    current_noise = rng.normal(0.0, CURRENT_NOISE_A, n)
    voltage_noise = rng.normal(0.0, VOLTAGE_NOISE_V, n)
    measured_current = (
        np.asarray(test.current, dtype=float) + CURRENT_OFFSET_A + current_noise
    )
    measured_voltage = np.asarray(test.voltage, dtype=float) + voltage_noise
    return measured_current, measured_voltage


def score_estimate(
    time: np.ndarray,
    estimate: np.ndarray,
    truth: np.ndarray,
    sigma: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Score one estimate with the protocol metrics."""
    first_hold = first_hold_time(
        time,
        estimate,
        truth,
        tolerance=FIRST_HOLD_TOLERANCE,
        hold=FIRST_HOLD_SECONDS,
    )
    rec_05 = recovery_time(time, estimate, truth, tolerance=0.05)
    rec_10 = recovery_time(time, estimate, truth, tolerance=0.10)
    rms = rms_error(time, estimate, truth, after=AFTER_SECONDS)
    maximum = max_error(time, estimate, truth, after=AFTER_SECONDS)
    if sigma is None:
        cov = None
        width = None
    else:
        mask = time >= AFTER_SECONDS
        cov = coverage(estimate[mask], sigma[mask], truth[mask], k=2.0)
        width = float(np.median(2.0 * sigma[mask]))
    return {
        "first_hold_s": first_hold,
        "recovery_05_s": rec_05,
        "recovery_10_s": rec_10,
        "rms_after_30min": rms,
        "max_error_after_30min": maximum,
        "coverage_2sigma_after_30min": cov,
        "median_2sigma_width_after_30min": width,
    }


def run_test_gauges(
    test: TestData,
    model: dict[str, Any],
    test_index: int,
    model_25: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, float | None]], dict[str, np.ndarray]]:
    """Run the protocol gauges on one test and return metrics and trajectories.

    Trajectories are kept only for the four main gauges and the truth; they
    are used by the figure scripts.
    """
    if test.capacity_ah is None:
        raise ValueError("test capacity_ah is unknown")
    measured_current, measured_voltage = sensor_arrays(test, test_index)
    n = int(test.soc.size)
    time = np.arange(n, dtype=float)
    truth = np.asarray(test.soc, dtype=float)
    cell = build_cell(model, test.capacity_ah)

    estimates: dict[str, np.ndarray] = {}
    sigmas: dict[str, np.ndarray] = {}
    estimates["count_charge"] = count_charge(
        measured_current, measured_voltage, 1.0, cell, SOC0
    )
    estimates["read_voltage"] = read_voltage(
        measured_current, measured_voltage, 1.0, cell, SOC0
    )
    textbook = kalman_gauge_fast(
        measured_current,
        measured_voltage,
        1.0,
        cell,
        SOC0,
        sigma_current=SIGMA_CURRENT,
        sigma_voltage=TEXTBOOK_SIGMA_VOLTAGE,
        sigma_walk=SIGMA_WALK,
        sigma_soc0=SIGMA_SOC0,
    )
    estimates["textbook"] = textbook.soc
    sigmas["textbook"] = textbook.sigma
    cautious = kalman_gauge_fast(
        measured_current,
        measured_voltage,
        1.0,
        cell,
        SOC0,
        sigma_current=SIGMA_CURRENT,
        sigma_voltage=float(model["effective_voltage_sigma"]),
        sigma_walk=SIGMA_WALK,
        sigma_soc0=SIGMA_SOC0,
    )
    estimates["cautious"] = cautious.soc
    sigmas["cautious"] = cautious.sigma

    metrics: dict[str, dict[str, float | None]] = {}
    for name in ("count_charge", "read_voltage"):
        metrics[name] = score_estimate(time, estimates[name], truth, None)
    for name in ("textbook", "cautious"):
        metrics[name] = score_estimate(
            time, estimates[name], truth, sigmas[name]
        )

    all_lags = kalman_gauge_fast(
        measured_current,
        measured_voltage,
        1.0,
        cell,
        SOC0,
        sigma_current=SIGMA_CURRENT,
        sigma_voltage=float(model["effective_voltage_sigma_all_lags"]),
        sigma_walk=SIGMA_WALK,
        sigma_soc0=SIGMA_SOC0,
    )
    metrics[ALL_LAGS_GAUGE] = score_estimate(time, all_lags.soc, truth, all_lags.sigma)

    if model_25 is not None:
        cell_25 = build_cell(model_25, test.capacity_ah)
        textbook_25 = kalman_gauge_fast(
            measured_current,
            measured_voltage,
            1.0,
            cell_25,
            SOC0,
            sigma_current=SIGMA_CURRENT,
            sigma_voltage=TEXTBOOK_SIGMA_VOLTAGE,
            sigma_walk=SIGMA_WALK,
            sigma_soc0=SIGMA_SOC0,
        )
        metrics["textbook_25C"] = score_estimate(
            time, textbook_25.soc, truth, textbook_25.sigma
        )
        cautious_25 = kalman_gauge_fast(
            measured_current,
            measured_voltage,
            1.0,
            cell_25,
            SOC0,
            sigma_current=SIGMA_CURRENT,
            sigma_voltage=float(model_25["effective_voltage_sigma"]),
            sigma_walk=SIGMA_WALK,
            sigma_soc0=SIGMA_SOC0,
        )
        metrics["cautious_25C"] = score_estimate(
            time, cautious_25.soc, truth, cautious_25.sigma
        )

    trajectories = {
        "time": time,
        "truth": truth,
        "count_charge": estimates["count_charge"],
        "read_voltage": estimates["read_voltage"],
        "textbook": estimates["textbook"],
        "textbook_sigma": textbook.sigma,
        "cautious": estimates["cautious"],
        "cautious_sigma": cautious.sigma,
    }
    return metrics, trajectories


def worker_fit(payload: tuple[str, int]) -> tuple[int, dict[str, Any]]:
    """Process-pool worker: fit one temperature."""
    folder, temperature = payload
    return temperature, fit_temperature(folder, temperature)


def worker_evaluate(payload: tuple[str, int, str, int, dict[str, Any], dict[str, Any] | None]):
    """Process-pool worker: load one test and score its gauges."""
    folder, temperature, test_name, index, model, model_25 = payload
    test = load_test(folder, temperature, test_name)
    metrics, _ = run_test_gauges(test, model, index, model_25)
    return test_name, metrics


MAX_METRICS = (
    "first_hold_s",
    "recovery_05_s",
    "recovery_10_s",
    "rms_after_30min",
    "max_error_after_30min",
    "median_2sigma_width_after_30min",
)
MIN_METRICS = ("coverage_2sigma_after_30min",)


def _median_with_none(values: Iterable[float | None]) -> float | None:
    cleaned = [math.inf if value is None else float(value) for value in values]
    cleaned.sort()
    if not cleaned:
        return None
    middle = len(cleaned) // 2
    if len(cleaned) % 2 == 1:
        result = cleaned[middle]
    else:
        result = 0.5 * (cleaned[middle - 1] + cleaned[middle])
    if not math.isfinite(result):
        return None
    return float(result)


def summarize(
    runs: dict[str, dict[str, dict[str, float | None]]],
    names: Iterable[str],
    gauge_names: Iterable[str],
) -> dict[str, dict[str, dict[str, float | None]]]:
    """Return median and worst over names for every gauge and metric."""
    name_list = list(names)
    summary: dict[str, dict[str, dict[str, float | None]]] = {}
    for gauge in gauge_names:
        medians: dict[str, float | None] = {}
        worsts: dict[str, float | None] = {}
        for metric in MAX_METRICS:
            values = [runs[name][gauge][metric] for name in name_list]
            medians[metric] = _median_with_none(values)
            if any(value is None for value in values) and gauge in (
                "count_charge",
                "read_voltage",
                "textbook",
                "cautious",
                ALL_LAGS_GAUGE,
                "textbook_25C",
                "cautious_25C",
            ):
                worsts[metric] = None
            elif not values:
                worsts[metric] = None
            else:
                worsts[metric] = float(max(float(v) for v in values if v is not None))
        for metric in MIN_METRICS:
            values = [runs[name][gauge][metric] for name in name_list]
            if all(value is None for value in values):
                medians[metric] = None
                worsts[metric] = None
            else:
                finite = [float(v) for v in values if v is not None]
                medians[metric] = _median_with_none(finite)
                worsts[metric] = float(min(finite))
        summary[gauge] = {"median": medians, "worst": worsts}
    return summary

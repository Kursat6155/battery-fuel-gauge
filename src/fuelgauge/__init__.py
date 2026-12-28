"""Battery fuel-gauge models, estimators, and scoring helpers."""

from .cell import Cell, OcvCurve, example_cell, simulate, step, terminal_voltage
from .gauges import KalmanResult, count_charge, kalman_gauge, read_voltage
from .score import (
    coverage,
    first_hold_time,
    max_error,
    mean_normalised_innovation_squared,
    recovery_time,
    rms_error,
)

__all__ = [
    "Cell",
    "KalmanResult",
    "OcvCurve",
    "count_charge",
    "coverage",
    "example_cell",
    "first_hold_time",
    "kalman_gauge",
    "max_error",
    "mean_normalised_innovation_squared",
    "read_voltage",
    "recovery_time",
    "rms_error",
    "simulate",
    "step",
    "terminal_voltage",
]

__version__ = "0.1.0"

"""Write a small noise-free fixture for comparing the JavaScript and Python filters."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from fuelgauge.cell import example_cell, simulate
from fuelgauge.gauges import count_charge, kalman_gauge_fast, read_voltage

ROOT = Path(__file__).resolve().parents[1]
SIGMAS = {"textbook": 0.005, "cautious": 5.0}


def build_fixture() -> dict:
    cell = example_cell()
    n = 120
    steps = np.arange(n, dtype=float)
    current = 1.2 * np.sin(2.0 * math.pi * steps / 60.0) + 0.6 * np.sin(
        2.0 * math.pi * steps / 17.0
    )
    soc, voltage = simulate(cell, current, 1.0, 0.72)
    soc0 = 0.50
    options = {"sigma_current": 0.05, "sigma_walk": 0.01, "sigma_soc0": 0.3}
    expected = {}
    for name, sigma_voltage in SIGMAS.items():
        result = kalman_gauge_fast(
            current,
            voltage,
            1.0,
            cell,
            soc0,
            sigma_current=options["sigma_current"],
            sigma_voltage=sigma_voltage,
            sigma_walk=options["sigma_walk"],
            sigma_soc0=options["sigma_soc0"],
        )
        expected[name] = {
            "sigma_voltage": sigma_voltage,
            "soc": [float(v) for v in result.soc],
            "sigma": [float(v) for v in result.sigma],
        }
    return {
        "cell": {
            "capacity_ah": cell.capacity_ah,
            "r0": cell.r0,
            "r1": cell.r1,
            "tau1": cell.tau1,
            "r2": cell.r2,
            "tau2": cell.tau2,
            "ocv_soc": [float(v) for v in cell.ocv.soc],
            "ocv_voltage": [float(v) for v in cell.ocv.voltage_table],
        },
        "drive": {
            "current": [float(v) for v in current],
            "voltage": [float(v) for v in voltage],
            "soc": [float(v) for v in soc],
        },
        "soc0": soc0,
        "options": options,
        "expected": expected,
        "count_charge": [
            float(v) for v in count_charge(current, voltage, 1.0, cell, soc0)
        ],
        "read_voltage": [
            float(v) for v in read_voltage(current, voltage, 1.0, cell, soc0)
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "tests_web" / "fixture.json")
    args = parser.parse_args()
    fixture = build_fixture()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(fixture, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

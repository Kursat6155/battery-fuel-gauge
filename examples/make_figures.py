"""Create the three study figures in docs/img from the frozen protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fuelgauge.data import load_test
from fuelgauge.gauges import count_charge, kalman_gauge_fast, read_voltage
from fuelgauge.study import (
    MAIN_GAUGES,
    TEST_NAMES,
    build_cell,
    sensor_arrays,
)

COLOURS = {
    "truth": "#000000",
    "textbook": "#0072B2",
    "cautious": "#D55E00",
    "count_charge": "#009E73",
    "read_voltage": "#E69F00",
}


def _setup_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def make_figures(data_folder: Path, results_path: Path, out_folder: Path) -> None:
    study = json.loads(results_path.read_text(encoding="utf-8"))
    temperatures = study["temperatures"]

    # Figure 1: claimed bands vs truth, -10 C HWGRADE1.
    model_neg10 = temperatures["-10C"]["model"]
    test1 = load_test(data_folder, -10, "HWGRADE1")
    index = TEST_NAMES.index("HWGRADE1")
    measured_current, measured_voltage = sensor_arrays(test1, index)
    cell1 = build_cell(model_neg10, test1.capacity_ah)
    textbook = kalman_gauge_fast(
        measured_current,
        measured_voltage,
        1.0,
        cell1,
        0.70,
        sigma_current=0.05,
        sigma_voltage=0.005,
        sigma_walk=0.01,
        sigma_soc0=0.3,
    )
    cautious = kalman_gauge_fast(
        measured_current,
        measured_voltage,
        1.0,
        cell1,
        0.70,
        sigma_current=0.05,
        sigma_voltage=float(model_neg10["effective_voltage_sigma"]),
        sigma_walk=0.01,
        sigma_soc0=0.3,
    )
    time_min = np.arange(test1.soc.size, dtype=float) / 60.0
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    _setup_axes(ax)
    ax.plot(
        time_min,
        test1.soc * 100.0,
        color=COLOURS["truth"],
        linewidth=1.8,
        label="True SOC",
    )
    for name, result in (("textbook", textbook), ("cautious", cautious)):
        colour = COLOURS[name]
        band = 200.0 * result.sigma
        ax.fill_between(
            time_min,
            result.soc * 100.0 - band,
            result.soc * 100.0 + band,
            color=colour,
            alpha=0.20,
            linewidth=0.0,
        )
        ax.plot(
            time_min,
            result.soc * 100.0,
            color=colour,
            linewidth=1.5,
            label=f"{name.capitalize()} Kalman, 2-sigma band",
        )
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("State of charge (%)")
    ax.set_xlim(0.0, float(time_min[-1]))
    ax.set_ylim(0.0, 115.0)
    ax.set_title("-10 °C, HWGRADE1", fontsize=10)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    _save(fig, out_folder / "claimed_vs_true.png")

    # Figure 2: coverage after 30 min, textbook vs cautious.
    order = ("-10C", "0C", "25C")
    labels = ("-10", "0", "25")
    drive_offsets = np.linspace(-0.06, 0.06, len(TEST_NAMES))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    _setup_axes(ax)
    for position, key in enumerate(order):
        runs = temperatures[key]["runs"]
        for gauge_index, gauge in enumerate(("textbook", "cautious")):
            x_base = position + (-0.14 if gauge == "textbook" else 0.14)
            values = []
            for drive_index, test_name in enumerate(TEST_NAMES):
                value = runs[test_name][gauge]["coverage_2sigma_after_30min"]
                x_value = x_base + drive_offsets[drive_index]
                ax.scatter(
                    [x_value],
                    [value],
                    s=26,
                    color=COLOURS[gauge],
                    alpha=0.75,
                    edgecolors="none",
                    label=gauge.capitalize() if (position == 0 and drive_index == 0) else None,
                )
                values.append(value)
    ax.axhline(0.95, color="0.45", linewidth=1, linestyle="--")
    ax.text(-0.47, 0.90, "target 95 %", fontsize=8, color="0.35")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(labels)
    ax.set_xlabel("Test temperature (°C)")
    ax.set_ylabel("Share inside 2-sigma band after 30 min")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlim(-0.5, 2.5)
    ax.legend(loc="center right", fontsize=8, frameon=False)
    _save(fig, out_folder / "coverage.png")

    # Figure 3: recovery at 0 C, REORDERED2, first 60 minutes.
    model_zero = temperatures["0C"]["model"]
    test3 = load_test(data_folder, 0, "REORDERED2")
    index3 = TEST_NAMES.index("REORDERED2")
    measured_current3, measured_voltage3 = sensor_arrays(test3, index3)
    cell3 = build_cell(model_zero, test3.capacity_ah)
    estimates = {
        "count_charge": count_charge(
            measured_current3, measured_voltage3, 1.0, cell3, 0.70
        ),
        "read_voltage": read_voltage(
            measured_current3, measured_voltage3, 1.0, cell3, 0.70
        ),
        "textbook": kalman_gauge_fast(
            measured_current3,
            measured_voltage3,
            1.0,
            cell3,
            0.70,
            sigma_current=0.05,
            sigma_voltage=0.005,
            sigma_walk=0.01,
            sigma_soc0=0.3,
        ).soc,
        "cautious": kalman_gauge_fast(
            measured_current3,
            measured_voltage3,
            1.0,
            cell3,
            0.70,
            sigma_current=0.05,
            sigma_voltage=float(model_zero["effective_voltage_sigma"]),
            sigma_walk=0.01,
            sigma_soc0=0.3,
        ).soc,
    }
    time_min3 = np.arange(test3.soc.size, dtype=float) / 60.0
    mask = time_min3 <= 60.0
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    _setup_axes(ax)
    ax.plot(
        time_min3[mask],
        test3.soc[mask] * 100.0,
        color=COLOURS["truth"],
        linewidth=2.0,
        label="True SOC",
    )
    labels3 = {
        "count_charge": "Count charge",
        "read_voltage": "Read voltage",
        "textbook": "Textbook Kalman",
        "cautious": "Cautious Kalman",
    }
    for gauge in MAIN_GAUGES:
        ax.plot(
            time_min3[mask],
            estimates[gauge][mask] * 100.0,
            color=COLOURS[gauge],
            linewidth=1.5,
            label=labels3[gauge],
        )
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("State of charge (%)")
    ax.set_xlim(0.0, 60.0)
    ax.set_title("0 °C, REORDERED2", fontsize=10)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    _save(fig, out_folder / "recovery.png")


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default="data/raw",
        help="folder with the read-only dataset files",
    )
    parser.add_argument(
        "--results",
        default=str(root / "results" / "study.json"),
        help="study results JSON path",
    )
    parser.add_argument(
        "--out",
        default=str(root / "docs" / "img"),
        help="output folder for PNG figures",
    )
    args = parser.parse_args()
    make_figures(
        Path(args.data).expanduser(),
        Path(args.results),
        Path(args.out),
    )
    print(f"wrote figures to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

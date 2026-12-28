"""Export the six browser drives and fitted cell models for the static web page.

The drive file stores, drive by drive, one record per second:
current in mA (signed 16-bit), voltage in 0.1 mV or 1 mV (unsigned 16-bit),
and state of charge in 1/10000 (unsigned 16-bit), all little-endian.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from fuelgauge.data import load_test

ROOT = Path(__file__).resolve().parents[1]
TEMPERATURES = ((25, "25C"), (0, "0C"), (-10, "-10C"))
DRIVES = ("HWGRADE1", "REORDERED3")


def _int16(values: np.ndarray, scale: float, name: str) -> np.ndarray:
    rounded = np.rint(values * scale)
    if rounded.size and (rounded.min() < -32768 or rounded.max() > 32767):
        raise ValueError(f"{name} does not fit in a signed 16-bit integer")
    return rounded.astype("<i2")


def _uint16(values: np.ndarray, scale: float, name: str) -> np.ndarray:
    rounded = np.rint(values * scale)
    if rounded.size and (rounded.min() < 0 or rounded.max() > 65535):
        raise ValueError(f"{name} does not fit in an unsigned 16-bit integer")
    return rounded.astype("<u2")


def export(data_folder: Path, results_path: Path, out_folder: Path) -> None:
    study = json.loads(results_path.read_text(encoding="utf-8"))
    protocol = study["protocol"]
    model: dict[str, Any] = {
        "source": "Tesla 2170 m80 cell drive-cycle tests, McMaster University",
        "doi": "10.5683/SP3/ZVTR4B",
        "license": "CC BY 4.0",
        "credit": (
            "Data: McMaster University, Tesla 2170 cell drive cycles, "
            "doi:10.5683/SP3/ZVTR4B, CC BY 4.0. Changes made: six drives "
            "resampled to 1 Hz, quantised to 16-bit integers."
        ),
        "encoding": {
            "endianness": "little",
            "bytes_per_value": 2,
            "values_per_sample": 3,
            "order": "current, voltage, charge level (SOC), sample by sample",
            "offset_unit": "sample index from the start of drives.bin",
            "current": "signed int16, mA (divide by 1000 for A)",
            "voltage": "unsigned uint16, units given by voltage_units_per_volt",
            "soc": "unsigned uint16, 1/10000 (divide by 10000)",
        },
        "sensor": {
            "current_offset_A": protocol["sensor"]["current_offset_A"],
            "current_noise_A": protocol["sensor"]["current_noise_A"],
            "voltage_noise_V": protocol["sensor"]["voltage_noise_V"],
            "seed_base": int(protocol["sensor"]["seed_base"]),
            "test_drives": list(protocol["test_drives"]),
        },
        "temperatures": {},
    }

    drives_raw: list[tuple[str, str, dict[str, np.ndarray], float]] = []
    voltage_scale = 10000.0
    for temperature, key in TEMPERATURES:
        temperature_model = study["temperatures"][key]["model"]
        entry: dict[str, Any] = {
            "ocv_soc": temperature_model["ocv_soc"],
            "ocv_voltage": temperature_model["ocv_voltage"],
            "r0": temperature_model["r0"],
            "r1": temperature_model["r1"],
            "r2": temperature_model["r2"],
            "tau1": temperature_model["tau1"],
            "tau2": temperature_model["tau2"],
            "effective_voltage_sigma": temperature_model["effective_voltage_sigma"],
            "drives": {},
        }
        for drive_name in DRIVES:
            test = load_test(data_folder, temperature, drive_name)
            if test.capacity_ah is None:
                raise ValueError(f"missing capacity for {drive_name} at {temperature} C")
            arrays = {
                "current": np.asarray(test.current, dtype=float),
                "voltage": np.asarray(test.voltage, dtype=float),
                "soc": np.asarray(test.soc, dtype=float),
            }
            if arrays["voltage"].size and np.max(np.abs(arrays["voltage"])) * 10000.0 > 65535:
                voltage_scale = 1000.0
            drives_raw.append((key, drive_name, arrays, float(test.capacity_ah)))
        model["temperatures"][key] = entry

    model["encoding"]["voltage_units_per_volt"] = voltage_scale
    records: list[np.ndarray] = []
    offset = 0
    raw_by_key = {(key, name): (arrays, capacity) for key, name, arrays, capacity in drives_raw}
    for _, key in TEMPERATURES:
        for drive_name in DRIVES:
            arrays, capacity = raw_by_key[(key, drive_name)]
            n = int(arrays["soc"].size)
            current16 = _int16(arrays["current"], 1000.0, f"{key} {drive_name} current")
            voltage16 = _uint16(
                arrays["voltage"], voltage_scale, f"{key} {drive_name} voltage"
            )
            soc16 = _uint16(arrays["soc"], 10000.0, f"{key} {drive_name} charge level")
            block = np.empty((n, 3), dtype="<u2")
            block[:, 0] = current16.view("<u2")
            block[:, 1] = voltage16
            block[:, 2] = soc16
            records.append(block.reshape(-1))
            model["temperatures"][key]["drives"][drive_name] = {
                "offset": offset,
                "length": n,
                "capacity_ah": capacity,
            }
            offset += n

    out_folder.mkdir(parents=True, exist_ok=True)
    all_records = np.concatenate(records) if records else np.empty(0, dtype="<u2")
    all_records.astype("<u2").tofile(out_folder / "drives.bin")
    (out_folder / "model.json").write_text(
        json.dumps(model, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {offset} samples to {out_folder / 'drives.bin'} "
        f"and {out_folder / 'model.json'}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/raw"), help="dataset folder")
    parser.add_argument(
        "--results",
        type=Path,
        default=ROOT / "results" / "study.json",
        help="study results JSON path",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "web",
        help="output folder for drives.bin and model.json",
    )
    args = parser.parse_args()
    export(args.data.expanduser(), args.results, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

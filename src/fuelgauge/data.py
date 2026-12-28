"""Load measured cell tests from the Tesla 2170 dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TestData:
    """One measured test at a fixed temperature, resampled to 1 Hz.

    Units: time in s, current in A (positive = charging), voltage in V, soc
    dimensionless in [0, 1], temperature in degrees Celsius, capacity_ah in Ah.
    """

    time: np.ndarray
    current: np.ndarray
    voltage: np.ndarray
    soc: np.ndarray
    temperature: np.ndarray
    capacity_ah: float | None


def _temperature_prefix(temperature: int | float | str) -> str:
    if isinstance(temperature, str):
        token = temperature.strip()
        if not token:
            raise ValueError("temperature must not be empty")
        if token[-1].upper() == "C":
            return token[:-1] + "C"
        return token + "C"
    value = float(temperature)
    if not np.isfinite(value):
        raise ValueError("temperature must be finite")
    if value.is_integer():
        return f"{int(value)}C"
    return f"{value:g}C"


def _as_float_array(value: Any, field: str, path: Path) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path.name}: field {field!r} is not numeric") from exc
    if array.ndim != 1:
        raise ValueError(f"{path.name}: field {field!r} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{path.name}: field {field!r} is empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{path.name}: field {field!r} contains non-finite values")
    return array


def load_test(folder: str | Path, temperature: int | float | str, name: str) -> TestData:
    """Load one test by temperature and name substring.

    The file must start with ``<temperature>C__`` and contain ``name``. Raises
    FileNotFoundError when the folder or file is missing and ValueError when
    a required field is missing or malformed.
    """
    folder_path = Path(folder).expanduser()
    if not folder_path.is_dir():
        raise FileNotFoundError(f"data folder not found: {folder_path}")

    prefix = _temperature_prefix(temperature) + "__"
    query = name.strip()
    if not query:
        raise ValueError("name must not be empty")
    matches = sorted(
        path
        for path in folder_path.iterdir()
        if path.is_file()
        and path.name.startswith(prefix)
        and path.suffix == ".mat"
        and query in path.name
    )
    if not matches:
        raise FileNotFoundError(
            f"no .mat file in {folder_path} starts with {prefix!r} and contains {query!r}"
        )
    if len(matches) > 1:
        names = ", ".join(path.name for path in matches)
        raise ValueError(f"ambiguous test name {query!r} at {temperature}: {names}")
    path = matches[0]

    try:
        import scipy.io
    except ImportError as exc:
        raise ImportError(
            "load_test needs scipy; install the optional extra: pip install '.[study]'"
        ) from exc

    try:
        mat = scipy.io.loadmat(path, simplify_cells=True)
    except Exception as exc:
        raise ValueError(f"could not read {path.name}: {exc}") from exc
    if "meas" not in mat:
        raise ValueError(f"{path.name}: missing 'meas' structure")
    meas = mat["meas"]
    if not isinstance(meas, dict):
        raise ValueError(f"{path.name}: 'meas' is not a structure")

    required = ("Time", "Voltage", "Current", "Ah", "SOC", "Battery_Temp_degC")
    missing = [field for field in required if field not in meas]
    if missing:
        raise ValueError(f"{path.name}: missing field(s): {', '.join(missing)}")

    time = _as_float_array(meas["Time"], "Time", path)
    voltage = _as_float_array(meas["Voltage"], "Voltage", path)
    current = _as_float_array(meas["Current"], "Current", path)
    ah = _as_float_array(meas["Ah"], "Ah", path)
    soc = _as_float_array(meas["SOC"], "SOC", path)
    temperature_arr = _as_float_array(
        meas["Battery_Temp_degC"], "Battery_Temp_degC", path
    )
    lengths = {
        time.size,
        voltage.size,
        current.size,
        ah.size,
        soc.size,
        temperature_arr.size,
    }
    if len(lengths) != 1:
        raise ValueError(f"{path.name}: required fields have different lengths")

    denominator = 1.0 - float(soc[-1])
    if abs(denominator) <= 1e-12:
        capacity: float | None = None
    else:
        capacity = float(ah[-1] / denominator)
    return TestData(
        time=time,
        current=current,
        voltage=voltage,
        soc=soc,
        temperature=temperature_arr,
        capacity_ah=capacity,
    )

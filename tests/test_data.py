from pathlib import Path

import numpy as np
import pytest

from fuelgauge.data import load_test


def test_load_test_missing_folder(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_test(tmp_path / "missing", 25, "REORDERED1")


def test_load_test_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_test(tmp_path, 25, "REORDERED1")


def test_load_test_success_and_capacity_formula(tmp_path: Path):
    scipy_io = pytest.importorskip("scipy.io")
    meas = {
        "Time": np.array([10.0, 11.0, 12.0]),
        "Voltage": np.array([4.1, 4.0, 3.9]),
        "Current": np.array([0.0, -1.0, -1.0]),
        "Ah": np.array([0.0, 1.0, 2.0]),
        "SOC": np.array([1.0, 0.9, 0.8]),
        "Battery_Temp_degC": np.array([24.5, 24.6, 24.7]),
    }
    path = tmp_path / "25C__10_REORDERED1_test.mat"
    scipy_io.savemat(path, {"meas": meas})
    loaded = load_test(tmp_path, 25, "REORDERED1")
    assert loaded.time.tolist() == [10.0, 11.0, 12.0]
    assert loaded.capacity_ah == pytest.approx(2.0 / 0.2, abs=1e-12)
    assert loaded.soc.shape == (3,)


def test_load_test_missing_field(tmp_path: Path):
    scipy_io = pytest.importorskip("scipy.io")
    meas = {
        "Time": np.array([0.0, 1.0]),
        "Current": np.array([0.0, 0.0]),
        "Ah": np.array([0.0, 0.1]),
        "SOC": np.array([1.0, 0.9]),
        "Battery_Temp_degC": np.array([25.0, 25.0]),
    }
    path = tmp_path / "25C__10_REORDERED1_test.mat"
    scipy_io.savemat(path, {"meas": meas})
    with pytest.raises(ValueError, match="Voltage"):
        load_test(tmp_path, 25, "REORDERED1")

"""Run the frozen measured-study protocol and write results/study.json."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from fuelgauge.study import (
    AFTER_SECONDS,
    ALL_LAGS_GAUGE,
    COLD_EXTRA_GAUGES,
    CURRENT_NOISE_A,
    CURRENT_OFFSET_A,
    FIRST_HOLD_SECONDS,
    FIRST_HOLD_TOLERANCE,
    LOOKED_AT,
    MAIN_GAUGES,
    MIN_SOC,
    SENSOR_SEED_BASE,
    SIGMA_CURRENT,
    SIGMA_SOC0,
    SIGMA_WALK,
    SOC0,
    STUDY_NOTE,
    TEMPERATURES,
    TEST_NAMES,
    TEXTBOOK_SIGMA_VOLTAGE,
    TRAIN_NAMES,
    UNTOUCHED,
    VOLTAGE_NOISE_V,
    summarize,
    temperature_key,
    worker_evaluate,
    worker_fit,
)


def _rounded(value: Any, digits: int = 6) -> Any:
    if isinstance(value, dict):
        return {str(key): _rounded(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(item, digits) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return round(number, digits)
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default="data/raw",
        help="folder with the read-only dataset files",
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parents[1] / "results" / "study.json"),
        help="output JSON path",
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="worker processes (at most 4)"
    )
    args = parser.parse_args()

    started = time.time()
    folder = str(Path(args.data).expanduser())
    models: dict[int, dict[str, Any]] = {}
    collected: dict[tuple[int, str], dict[str, Any]] = {}
    workers = max(1, min(int(args.workers), 4, os.cpu_count() or 1))

    def record_models(pairs: list[tuple[int, dict[str, Any]]]) -> None:
        for temperature, model in pairs:
            models[temperature] = model
            print(
                f"fitted {temperature}C: r0={model['r0']:.4f} "
                f"r1={model['r1']:.4f} "
                f"r2={model['r2']:.4f} "
                f"tau1={model['tau1']:.0f} "
                f"tau2={model['tau2']:.0f} "
                f"sigma_eff={model['effective_voltage_sigma']:.3f} V",
                flush=True,
            )

    if workers == 1:
        record_models([worker_fit((folder, temperature)) for temperature in TEMPERATURES])
        tasks = []
        for temperature in TEMPERATURES:
            for index, test_name in enumerate(TEST_NAMES):
                model_25 = None if temperature == 25 else models[25]
                tasks.append(
                    (
                        folder,
                        temperature,
                        test_name,
                        index,
                        models[temperature],
                        model_25,
                    )
                )
        for task in tasks:
            test_name, metrics = worker_evaluate(task)
            collected[(task[1], test_name)] = metrics
    else:
        try:
            context = mp.get_context("fork")
        except ValueError:
            context = None
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            fit_pairs = list(pool.map(worker_fit, [(folder, t) for t in TEMPERATURES]))
            record_models(fit_pairs)
            tasks = []
            for temperature in TEMPERATURES:
                for index, test_name in enumerate(TEST_NAMES):
                    model_25 = None if temperature == 25 else models[25]
                    tasks.append(
                        (
                            folder,
                            temperature,
                            test_name,
                            index,
                            models[temperature],
                            model_25,
                        )
                    )
            for task, result in zip(tasks, pool.map(worker_evaluate, tasks)):
                test_name, metrics = result
                collected[(task[1], test_name)] = metrics

    results: dict[str, Any] = {
        "note": STUDY_NOTE,
        "looked_at": list(LOOKED_AT),
        "untouched": list(UNTOUCHED),
        "protocol": {
            "temperatures_C": list(TEMPERATURES),
            "train_drives": list(TRAIN_NAMES),
            "test_drives": list(TEST_NAMES),
            "min_soc": {str(key): value for key, value in MIN_SOC.items()},
            "sensor": {
                "current_offset_A": CURRENT_OFFSET_A,
                "current_noise_A": CURRENT_NOISE_A,
                "voltage_noise_V": VOLTAGE_NOISE_V,
                "seed_base": SENSOR_SEED_BASE,
                "seed_rule": "seed_base + index of the test in test_drives",
            },
            "initial_soc": SOC0,
            "kalman": {
                "sigma_current": SIGMA_CURRENT,
                "sigma_walk": SIGMA_WALK,
                "sigma_soc0": SIGMA_SOC0,
                "textbook_sigma_voltage": TEXTBOOK_SIGMA_VOLTAGE,
            },
            "metrics": {
                "after_seconds": AFTER_SECONDS,
                "first_hold_seconds": FIRST_HOLD_SECONDS,
                "first_hold_tolerance": FIRST_HOLD_TOLERANCE,
            },
        },
        "temperatures": {},
    }

    for temperature in TEMPERATURES:
        gauge_names = [*MAIN_GAUGES, ALL_LAGS_GAUGE]
        if temperature != 25:
            gauge_names.extend(COLD_EXTRA_GAUGES)
        runs = {
            test_name: collected[(temperature, test_name)]
            for test_name in TEST_NAMES
        }
        results["temperatures"][temperature_key(temperature)] = {
            "model": models[temperature],
            "runs": runs,
            "summary": {
                "all_8": summarize(runs, TEST_NAMES, gauge_names),
                "hwgrade1": summarize(runs, ("HWGRADE1",), gauge_names),
                "untouched_5": summarize(runs, UNTOUCHED, gauge_names),
                "looked_at_3": summarize(runs, LOOKED_AT, gauge_names),
            },
        }

    rounded = _rounded(results)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(rounded, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out_path} in {time.time() - started:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

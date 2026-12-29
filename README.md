# Battery Fuel Gauge: State-of-Charge Estimation with Kalman Filters

A tested Kalman-filter state-of-charge gauge for one battery cell, with measured drive data showing when its error claim fails.

[![CI](https://github.com/Kursat6155/battery-fuel-gauge/actions/workflows/ci.yml/badge.svg)](https://github.com/Kursat6155/battery-fuel-gauge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

Does your battery gauge know how wrong it is? Usually not. A textbook Kalman filter on a cell from a Tesla Model 3 claims to be within +/- 0.2 points of charge. At -10 C its typical error is 7.9 points, its largest is 54.6, and the truth is inside the claim 0.5% of the time.

The reason is that the filter mistakes slow errors of its battery model for fresh sensor noise. Measuring how long those errors last, on separate training drives, gives a cautious filter whose claim holds. At 25 C it is also more accurate. In the cold it avoids the largest errors but is less accurate on a typical drive.

![Claimed range against truth](docs/img/claimed_vs_true.png)

*Figure 1. A hilly highway drive at -10 C. The textbook filter (blue) swings around the true charge (black); its claimed band is too narrow to see. The cautious filter (orange) stays closer and its band contains the truth.*

### [▶ Run the live simulation](https://kursat6155.github.io/battery-fuel-gauge/)

Eight test drives per temperature, scored after the first 30 minutes. All gauges start 30 points too low. Errors and claims are in points of charge.

<!-- table-start -->
| Temperature | Gauge | Typical error | Largest error | Claimed +/- | Truth inside claim |
| ---: | :--- | ---: | ---: | ---: | ---: |
| -10 C | Textbook | 7.9 | 54.6 | 0.2 | 0.5% |
| -10 C | Cautious | 10.9 | 18.6 | 12.6 | 100.0% |
| 0 C | Textbook | 4.5 | 44.5 | 0.2 | 1.1% |
| 0 C | Cautious | 5.6 | 12.5 | 6.3 | 100.0% |
| 25 C | Textbook | 3.3 | 14.8 | 0.2 | 0.8% |
| 25 C | Cautious | 1.8 | 7.2 | 3.8 | 95.2% |
<!-- table-end -->

Typical error: median over the drives of the rms error. Largest error: worst moment of any drive. Claimed +/-: median of two standard deviations. Truth inside claim: median share of time; the target is 95%.

## Why it happens

The fitted cell model misses the measured voltage by 0.018 V at 25 C and 0.065 V at -10 C on its own training drives. The sensor noise is only 0.005 V, so most of the mismatch comes from the model. And it is slow: it changes over minutes to hours. The textbook filter treats every second as a new, independent reading, averages thousands of them, and concludes that it is almost certain.

## The fix and its price

The cautious filter is the same filter with one number changed: the voltage error it allows for. If an error lasts a time T, readings within 2T count as one. Measured on the training drives, this gives 1.62 V at 25 C, 2.75 V at 0 C and 5.21 V at -10 C.

- **Typical error in the cold is larger**: 10.9 points instead of 7.9 at -10 C, and 5.6 instead of 4.5 at 0 C.
- **The claim is wide in the cold**: +/- 12.6 points at -10 C. It is honest, not precise.
- **A wrong start takes longer to correct**: at 0 C the error settles within 10 points after 54 minutes, against 42 for the textbook filter; at -10 C after 139 minutes, against 85.
- **It does not rescue a wrong model**: a gauge that uses the 25 C model at -10 C fails either way, and its claim never contains the truth.

## Is it fair?

Each temperature is fitted on two drives and tested on eight others. Three of the eight (REORDERED2, REORDERED5, HWGRADE1) were looked at while the method was being chosen. The other five were not, and they show the same pattern: in the median drive the cautious claim holds 94.5% of the time at 25 C and 100.0% at 0 C and -10 C, the textbook claim 0.4% to 1.1%. The lowest value for the cautious claim in any of the eight drives is 87.0%, at 0 C.

One rule was added after a first run: the error duration is measured over at most half of a recording. Without it the claims in the cold are wider still. Both versions are in `results/study.json`, and [docs/METHOD.md](docs/METHOD.md) explains the details.

![Coverage after 30 minutes](docs/img/coverage.png)

*Figure 2. Share of time the truth is inside the claim, one dot per test drive.*

## Run it

Python 3.10 or newer.

```bash
pip install git+https://github.com/Kursat6155/battery-fuel-gauge
```

An example that needs no data:

```python
import numpy as np
from fuelgauge import example_cell, simulate, kalman_gauge, rms_error
cell = example_cell()
current = 1.5 * np.sin(np.arange(600) / 60.0)
soc, voltage = simulate(cell, current, 1.0, 0.7)
result = kalman_gauge(current, voltage + 0.005 * np.random.default_rng(1).standard_normal(600), 1.0, cell, 0.5, sigma_voltage=0.005, sigma_walk=0.01, sigma_soc0=0.3)
print(f"RMS error after 5 min: {100 * rms_error(np.arange(600.0), result.soc, soc, after=300.0):.2f} points")
```

To reproduce the study, clone the repository. The fetch step downloads the 34 files that are needed, about 52 MB of a 705 MB archive:

```bash
pip install -e ".[dev,study]"
python tools/fetch_data.py --out data/raw --yes
python examples/run_study.py --data data/raw
python examples/make_figures.py --data data/raw
```

## Limits

- One cell in a laboratory, at three temperatures. This is not Tesla's own gauge, and the project is not affiliated with Tesla.
- The cell's capacity is given. A real gauge has to estimate it as the battery ages.
- The model has constant resistances at each temperature. Real resistance also depends on current, charge level and self-heating, and the voltage differs between charging and discharging. This is where most of the model error comes from in the cold.
- The sensor errors are ours: a 0.05 A offset, plus noise of 0.05 A and 0.005 V.
- The rule for the voltage error is a rule of thumb, not an exact statistical result.

## Data and references

Data: "Tesla Model 3 2170 Li-ion Cell Dataset and Battery SOC Estimation Blind Modeling Tool", McMaster University, Borealis, [doi:10.5683/SP3/ZVTR4B](https://doi.org/10.5683/SP3/ZVTR4B), CC BY 4.0. The browser page uses six of the drives, rounded to 16-bit integers.

Method reference: G. L. Plett, "Extended Kalman filtering for battery management systems of LiPB-based HEV battery packs", Journal of Power Sources 134 (2004), parts 1-3.

## Related simulations

- [Kalman Filter](https://eigenarium.com/en/sim/kalman-filter/): the same predict and correct cycle on a moving target.
- [Bayesian Inference](https://eigenarium.com/en/sim/bayes-inference/): how a belief is updated by data.

[Eigenarium](https://eigenarium.com/en/) is my free, open collection of interactive science simulations.

MIT licence. Built with AI assistance (Claude and DeepSeek).

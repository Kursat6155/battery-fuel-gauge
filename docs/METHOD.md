# Method

This note describes the model, fitting procedure, filter, effective-noise heuristic, and
protocol used in `results/study.json`. All numerical results are in that file; this
document describes how they are produced.

## Equivalent-circuit model

State of charge `z` is dimensionless in `[0, 1]`, current `I` is in A (positive charging),
capacity `C` is in Ah, time step `dt` is 1 s, and resistances are in ohm. The cell has an
open-circuit-voltage curve `OCV(z)`, an ohmic resistance `r_0`, and two RC branches with
resistances `r_1`, `r_2` and time constants `tau_1`, `tau_2`. Each sample advances the state
`[z, v_1, v_2]` with the exact first-order step of `fuelgauge.cell.step`:

```math
z_k = z_{k-1} + \frac{\Delta t}{3600 C} I_k
```

```math
v_{j,k} = a_j v_{j,k-1} + r_j (1 - a_j) I_k
```

```math
V_k = \mathrm{OCV}(z_k) + r_0 I_k + v_{1,k} + v_{2,k}
```

Here `a_j = exp(-dt / tau_j)`. The OCV curve is built from the C/20 discharge-charge test at
each temperature. Discharge samples with current below -0.1 A up to the lowest SOC and later
charge samples with current above 0.1 A and voltage below 4.199 V are interpolated on a
101-point SOC grid. Their mean is the OCV; above the highest charge-branch SOC the curve uses
the discharge branch plus half the gap at that SOC. A running maximum keeps the curve
non-decreasing, and values below the lowest measured SOC are held flat. The reported mean gap
is the average difference between the charge and discharge branches for `0.2 < z < 0.9`.

## Resistance fit

The training drives use `y = V - OCV(z)`. The branch inputs are the exact first-order filters
of the measured current with unit gain:

```math
L_{j,k} = a_j L_{j,k-1} + (1 - a_j) I_k
```

On a fixed grid `tau_1` in 3, 5, 8, 12, 20, 30, 50 s and `tau_2` in 100, 200, 300, 500, 800,
1200, 2000 s, the model is linear in the three resistances:

```math
y_k = r_0 I_k + r_1 L_{1,k} + r_2 L_{2,k}
```

Samples with `z > min_soc` are used, where `min_soc` is 0.15 at 25 C and 0.30 at 0 C and
-10 C. Each drive has total weight 1, so each sample in a drive has weight `1 / sqrt(n_d)`.
The least-squares problem has the constraints `r_0, r_1, r_2 >= 0`. The grid pair with the
smallest weighted rms residual is kept. The training rms is the square root of the
drive-averaged mean squared residual.

## Effective voltage noise

Residuals from the training drives are not white; they drift slowly with SOC and
temperature. For each drive the autocorrelation is estimated without mean removal and with
the unbiased denominator `N - lag`, then normalised at lag zero:

```math
\rho_\ell = \frac{\frac{1}{N-\ell} \sum_{k=1}^{N-\ell} e_k e_{k+\ell}}{\frac{1}{N} \sum_{k=1}^{N} e_k^2}
```

The correlation time `T` is the sum of `rho_lag` up to, but not including, the first negative
lag and at most half the record, multiplied by `dt`. The drive's effective sigma is

```math
\sigma_{\mathrm{eff}} = \sqrt{\overline{e^2} \cdot 2 T / \Delta t}
```

where the bar is the mean over the drive. This is a heuristic that treats `2T`
seconds of correlated error as one independent voltage reading. Effective sigmas are averaged
over the training drives.

The limit of half the record was added after a first run of the study: at 0 C and -10 C the
autocorrelation of REORDERED1 never turns negative, so without a limit `T` depends on how long
the record is. The gauge `cautious_all_lags` in `results/study.json` shows the result without it.

## Filter and gauges

The Kalman filter state is `[z, v_1, v_2]`. The prediction uses the same exact step as the
model, with current-noise covariance from `sigma_current` and a small charge random walk
`sigma_walk`. Cold temperature dependence enters only through separately fitted model
parameters. The measurement is terminal voltage; the measurement Jacobian is
`[dOCV/dz, 1, 1]` and the voltage measurement variance is `sigma_voltage^2`. The filter uses
an extended Kalman update with the Joseph covariance form and continues the OCV curve
outside `[0, 1]` so an estimate can return. The study compares four gauges: charge counting
from the measured current, instantaneous voltage lookup after removing the ohmic drop, a
textbook filter with `sigma_voltage = 0.005` V, and an cautious filter with the training-drive
effective sigma. At 0 C and -10 C both filters are also run with the 25 C model as a gauge
that does not know it is cold.

## Protocol

The single cell is the m80 Tesla Model 3 2170 cell from McMaster University (Borealis,
doi:10.5683/SP3/ZVTR4B, CC BY 4.0). Each temperature is fitted on REORDERED1 and HWCUST1 and
tested on REORDERED2 through REORDERED8 and HWGRADE1. Every gauge starts at `z = 0.70` while
the cell starts full. Measured current adds a 0.05 A offset and 0.05 A white noise; measured
voltage adds 0.005 V white noise; the seed is the base seed plus the test index. The filter
uses `sigma_current = 0.05`, `sigma_walk = 0.01`, and `sigma_soc0 = 0.3`. Capacity is known
for each drive. Each step is treated as 1 s.

A run reports the first time the absolute error is within 5 points and stays there for 10
minutes, recovery times to within 5 and 10 points, rms and maximum error after 30 minutes,
2-sigma coverage after 30 minutes, and the median claimed 2-sigma width after 30 minutes.
Summary tables give medians and worst values over the eight test drives, HWGRADE1 separately,
and over the five untouched drives. REORDERED2, REORDERED5, and HWGRADE1 were inspected while
choosing the method; REORDERED3, REORDERED4, REORDERED6, REORDERED7, and REORDERED8 were not.

## Assumptions and limitations

- Only one cell and one payload (m80) are used; results may differ for other cells, temperatures, or loads.
- Capacity is assumed known in advance from the laboratory data; it is not estimated from the drive.
- The fitted model uses constant resistances and one temperature per model, although real resistance depends on current, charge, and temperature.
- The 0.05 A current offset, current-noise level, and voltage-noise level are chosen by us for the gauge simulation; they are not measured sensor data.
- The laboratory SOC counter is treated as truth; it is not independent of the measured current used by the gauges.
- The effective-sigma heuristic is not a formal likelihood and can produce wide bands when residual correlation extends across much of a drive.
- This is a study of generic gauges on one open dataset, not Tesla's own production battery gauge.

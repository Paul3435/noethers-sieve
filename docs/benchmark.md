# Which equations survive measurement noise?

Angular momentum was the most robust of the four Kepler quantities in this experiment. At a noise standard deviation of 0.01, it passed all 20 splits. Orbital energy and both components of the eccentricity vector passed none. At 0.02 and 0.05, the solver returned no candidates for any system.

[Raw measurements](recovery.csv) · [Benchmark code](../src/noethers_sieve/benchmark.py) · [Data generator](../src/noethers_sieve/examples.py)

## Results

Each recovery column counts successes out of **20** train/test splits. **L** is angular momentum, **E** is orbital energy, **Ax** and **Ay** are components of the eccentricity vector and **H** is the undamped Duffing energy. The last two columns count damped trials with no candidate and unmatched predictions across all systems, respectively.

| Noise SD | L | E | Ax | Ay | H | Damped abstentions | Extras |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 20 | 20 | 20 | 20 | 20 | 20 | 0 |
| 0.001 | 20 | 20 | 20 | 20 | 20 | 20 | 0 |
| 0.0025 | 20 | 0 | 20 | 19 | 20 | 20 | 0 |
| 0.005 | 20 | 0 | 2 | 1 | 20 | 20 | 0 |
| 0.01 | 20 | 0 | 0 | 0 | 13 | 20 | 0 |
| 0.02 | 0 | 0 | 0 | 0 | 0 | 20 | 0 |
| 0.05 | 0 | 0 | 0 | 0 | 0 | 20 | 0 |

## Where recovery failed

At 0.0025, 18 out of 20 fits never returned orbital energy. The other two found the right terms with accurate coefficients but failed on fresh orbits. For seeds 106 and 107, the coefficient error was only 0.067%. Drift rose from 2.58% during training to 4.00% on the test set. Reproduce that split with

```sh
noethers-sieve demo kepler --seed 106 --noise 0.0025
```

The oscillator illustrates the cost of judging a fit on training data alone. At 0.01 all 20 fits found the energy expression. Seven exceeded the drift limit on unseen trajectories, leaving 13 recoveries.

Across the 700 target evaluations, 355 passed, 328 lacked a matching candidate and 17 failed only the held-out drift check. No candidate with the right terms failed the coefficient check. The damped oscillator served as a negative control. The solver returned no candidates in all 140 damped trials. This control is informative at low noise, where the solver still recovers undamped energy. At high noise it rejects both systems.

## Protocol

- Each of 420 fits uses 24 training paths and 12 held-out paths with 160 samples each. Training seeds are the even integers from 100 through 138. Each test seed is the following odd integer. The original demonstration uses seeds 7 and 8.
- The generator adds independent Gaussian errors to dimensionless state coordinates before computing features. Noise SD is an absolute standard deviation. Within a split, each noise level reuses the initial conditions and standardized random errors. Comparisons across noise levels are paired.
- Every fit uses the [same feature libraries](../README.md#what-the-search-learns), at most three terms and a 3% training drift limit. Reference coefficients enter only during scoring. Drift is the within-path RMS variation divided by the total standard deviation, with equal path weights.
- A recovery requires exactly the reference terms, at most 2% coefficient error and at most 3% test drift. For fitted vector $c$ and reference $r$, the error is the relative residual after choosing a single scale $a$ that minimizes $\lVert ac-r\rVert_2/\lVert r\rVert_2$. This handles arbitrary sign and scale.
- The CSV records each target's first failed check as `missing`, `coefficients` or `held_out`. A successful match is `recovered`. An unmatched prediction is `extra`, even if it fails on the test split. A control run with no predictions is `abstained`. Blank numeric fields mean no applicable measurement.

These counts describe synthetic data with fixed feature sets, a fixed threshold and a particular distribution of initial conditions. The 20 splits measure variability across samples from that distribution. Different physical systems or sensors may behave differently.

## Reproduce the sweep

From the repository root, run

```sh
python -m pip install -e .
python -m noethers_sieve.benchmark --output recovery.csv
```

The program prints the table and writes a CSV with the individual scores. The checked-in run used Python 3.11.0, NumPy 2.4.6 and one OpenBLAS thread. The CSV stores nine significant digits. Floating-point details, especially drift near zero, may differ across linear algebra libraries.

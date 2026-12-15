# Noether’s Sieve

**Which equations survive a change of orbit?** Give the solver groups of noisy observations. It looks for short expressions that stay nearly constant along each trajectory while taking different values on different trajectories.

On synthetic Kepler orbits, the solver recovered angular momentum, energy and both components of the eccentricity vector on all 20 test splits at a noise standard deviation of 0.001. At 0.0025, energy failed on every split. [Explore the noise benchmark](docs/benchmark.md) or [download the measurements](docs/recovery.csv).

![Six test orbits and the values of the four learned expressions along them](docs/kepler.svg)

Each color follows one held-out orbit. The left panel shows position. On the right, a horizontal trace means the expression changed little during that orbit. The four strips use separate vertical scales.

## Try it

The search uses NumPy and needs no timestamps, acceleration labels or numerical derivatives.

From a checkout with Python 3.10 or later, run

```sh
python -m pip install -e .
noethers-sieve demo kepler --json laws.json --svg orbits.svg
noethers-sieve demo duffing
noethers-sieve demo damped
```

## One split in detail

The default run trains on 24 trajectories and tests on 12 fresh ones, with 160 samples each. Seeds are 7 and 8. Independent Gaussian noise with standard deviation 0.001 is added to each dimensionless state coordinate before feature construction.

| Experiment | Candidate, up to scale and rounding | Held-out drift |
| --- | --- | ---: |
| Kepler | $x v_y - y v_x$ | 0.210% |
| Kepler | $x v_y^2 - y v_x v_y - x/r$ | 0.563% |
| Kepler | $x v_x v_y - y v_x^2 + y/r$ | 0.911% |
| Kepler | $v_x^2 + v_y^2 - 2/r$ | 1.444% |
| Duffing | $x^2 + v^2 + 0.5x^4$ | 0.185% |
| Damped Duffing | No candidate passed the 3% training cutoff | — |

Drift is the ratio of within-trajectory RMS variation to the overall standard deviation. Smaller is better. These are measurements from one synthetic split. The four Kepler expressions are algebraically related. The solver makes no claim of functional independence.

**Try to break a law.** Run `python examples/damping.py`. The fitted oscillator energy's drift rises from 0.185% to 76.870% on paths with damping. The same coefficient vector is evaluated in both cases.

## Work with measurements

The [example sensor](examples/sensors.py) mixes velocity into its position reading, so the two observed channels are $u=x+0.4v$ and $w=v$. Search for a quadratic invariant without supplying the mixing coefficient.

```sh
noethers-sieve fit examples/train.csv examples/test.csv --degree 2
```

```text
8 training paths | 4 held out | 5 features
   train      test    expression
  0.352%    0.209%    u^2 - 0.79961 u*w + 1.1596 w^2
```

Expanding $(u-0.4w)^2+w^2$ gives the reference coefficients $1,-0.8,1.16$.

Use one CSV per split with the same headers. The first column must be `trajectory`. Give each run a distinct ID and keep all of its rows in one split. The remaining columns are numeric measurements or precomputed features. Remove timestamps and metadata that are constant within a run. Provide at least two trajectories per split, with at least two observations each. Their lengths can differ.

## What the search learns

For feature matrix $F_i$ with $n_i$ rows, let $D_i$ be the matrix after subtracting its own column means. Define $W$ as the mean of $D_i^T D_i/n_i$ over trajectories. Add the covariance of the trajectory means to $W$ to get the total covariance $T$. Every trajectory has equal weight.

The [solver](src/noethers_sieve/core.py) minimizes

$$
\operatorname{drift}(c) = \sqrt{\frac{c^T W c}{c^T T c}}
$$

on each small feature subset. It standardizes columns, rejects singular subsets, whitens $T$ and solves a symmetric eigenproblem. It then scores the proposed coefficients directly on the original samples. Once a subset passes the training cutoff, larger sets containing it are skipped. The result is a list of minimal candidates under that rule. The test split is used only for scoring.

- The Kepler experiment supplies all monomials through degree three in four state variables, plus $1/r$, $x/r$ and $y/r$. That makes 37 features and at most 8,473 subsets of size one to three. Without reciprocal-distance features, the quadratic search misses orbital energy.
- The Duffing experiment supplies monomials through degree four in position and velocity. The simulator splits damping around velocity Verlet. The acceleration is $-x-x^3-\gamma v$, with $\gamma=0$ or $0.22$.
- The search cannot invent missing features. Nearly constant channels, short arcs and narrowly sampled initial conditions can all give misleading results. A low drift score is empirical evidence for a candidate. Proving a conservation law requires a separate argument.

## Python API

```python
from noethers_sieve import discover
from noethers_sieve.examples import simulate

train = simulate("kepler", seed=7)
test = simulate("kepler", seed=8, paths=12)
for law in discover(train.features, train.names, max_terms=3, tolerance=0.03):
    print(law.terms, law.drift(test.features))
```

Supply one array of shape `(samples, features)` per trajectory to use a custom dictionary. The default budget is 50,000 subsets before pruning. Raise `max_supports` explicitly for larger searches. The CLI writes raw coefficients and both scores with `--json`.

## Verification and context

```sh
python -m pip install -e ".[test]"
python -m pytest
ruff check .
ruff format --check .
```

Tests cover coefficient recovery, changed units, unequal path lengths, duplicate features, missing basis terms, mixed trajectory labels, damping and disjoint CSV splits.

For related work on first integrals from trajectories, see [Arora et al., Model-agnostic machine learning of conservation laws from data](https://arxiv.org/abs/2301.07503). For the eccentricity vector, see [Holm's notes on the Laplace–Runge–Lenz vector](https://www.ma.imperial.ac.uk/~dholm/classnotes/M3-4A16-Assess2-probsolns27Nov2010.pdf).

"""Score one learned law on new trajectories before and after adding dissipation."""

from noethers_sieve import discover
from noethers_sieve.examples import simulate

train = simulate("duffing", seed=7)
(energy,) = discover(train.features, train.names)
print(energy)
for system in ("duffing", "damped"):
    test = simulate(system, seed=8, paths=12)
    print(f"{system:8} {energy.drift(test.features):.3%}")

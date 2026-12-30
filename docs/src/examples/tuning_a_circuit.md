# Tuning a circuit

This page lowers the static ZZ of two coupled transmons with a solver of Optimization.jl, without a pulse or any time evolution.
No special function of this package is needed, since [`derivatives`](@ref) gives the slopes that the solver asks for.

The circuit is that of [Two tunable transmons](@ref), here with two different anharmonicities.
The coupling lets the transmons exchange an excitation at the rate `J`, which a two-qubit gate makes use of, and it also causes a ZZ that is always on.
A weaker coupling lowers both, so `J` is held here.
The free parameters are the coupling `g` and the junction energy `E_J2`, which sets the detuning.

```@example tune
using KronFreeCircuits, OptimizationOptimJL
using OptimizationOptimJL.OptimizationBase                                 # for OptimizationProblem and solve, which `using Optimization` brings too

spec = load_spec("two_transmons.json")
q(i) = Node([Symbol("phi_$i") => ChargeBasis(15)]; keep=lowest(6), ports=[(Symbol("phi_$i"), nport())])
q1, q2 = q(1), q(2)
root = Node([q1, q2]; solver=Dense(), keep=lowest(6))
circuit(x) = materialize(root, spec, (E_J1=12.0, E_C1=0.3, n_g1=0.0, E_J2=x[1], E_C2=0.2, n_g2=0.0, g=x[2]))
start = [15.5, 0.0024]                                                     # E_J2 and g in GHz
nothing # hide
```

## The ZZ, the exchange and their slopes

The static ZZ is `ζ = E₁₁ − E₁₀ − E₀₁ + E₀₀`.
It is a sum of energies, so the same sum of their derivatives is its slope.
[`dressed_index`](@ref) finds the four levels by their labels, whatever their order, as long as none of them is at a resonance.
The exchange is `J = g |⟨0|n₁|1⟩⟨0|n₂|1⟩|`, with the two matrix elements from the [`port`](@ref)s of the transmons.

```@example tune
function zz_and_exchange(x)
    sys = circuit(x)
    D = derivatives(sys; wrt=(:E_J2, :g))
    k00, k10, k01, k11 = [dressed_index(sys, label) for label in ((1, 1), (2, 1), (1, 2), (2, 2))]
    zz(E) = 1e6 * (E[k11] - E[k10] - E[k01] + E[k00])                      # kHz
    n1 = port(sys, :phi_1, nport(), q1)[1, 2]
    n2, dn2 = port(sys, :phi_2, nport(), q2)[1, 2], port(D, :E_J2, :phi_2, nport(), q2)[1, 2]
    J = 1e3 * x[2] * abs(n1 * n2)                                          # MHz
    dJ = [J * dn2 / n2, J / x[2]]                                          # J goes as g n1 n2, and n1 is fixed
    return (; ζ=zz(energies(sys)), J, dζ=[zz(energies(D, :E_J2)), zz(energies(D, :g))], dJ)
end
before = zz_and_exchange(start)
```

A difference of two solves confirms the slope of the ZZ along `E_J2`.

```@example tune
(slope=before.dζ[1], difference=(zz_and_exchange(start + [1e-3, 0]).ζ - zz_and_exchange(start - [1e-3, 0]).ζ) / 2e-3)
```

## The search

The loss is the square of the ZZ plus a penalty that holds `J` at its start value.
The limits of `E_J2` keep the search between two resonances.
Near 15.0 GHz `|1,1⟩` meets `|2,0⟩` and the ZZ gets very large.
Near 17.3 GHz the two transmons have the same frequency, and the labels `(2, 1)` and `(1, 2)` are ambiguous.
The ZZ can be much smaller when the transmons are far apart in frequency, well beyond these limits.
This page keeps them close, so that a gate has to move one of them only a little to start the exchange.

```@example tune
unit = [1.0, 1e-4]                                                         # GHz, a typical step along each parameter
function loss(u)
    now = zz_and_exchange(start + unit .* u)
    δJ = now.J - before.J                                                  # 0.03 MHz count as much as a ZZ of 100 kHz
    return (now.ζ / 100)^2 + 1000 * δJ^2, unit .* (2 * now.ζ / 100^2 * now.dζ + 2000 * δJ * now.dJ)
end
objective = OptimizationFunction((u, _) -> loss(u)[1]; grad=(G, u, _) -> copyto!(G, loss(u)[2]))
lb, ub = ([15.2, 0.001] - start) ./ unit, ([17.1, 0.004] - start) ./ unit
solution = solve(OptimizationProblem(objective, zeros(2); lb, ub), BFGS())
x = start + unit .* solution.u
after = zz_and_exchange(x)
(E_J2=x[1], g=x[2], ζ=(before.ζ, after.ζ), J=(before.J, after.J))
```

The ZZ falls from 251 to 118 kHz at the same `J`.

## Why this detuning

`|1,1⟩` has two neighbors with as many excitations, `|2,0⟩` and `|0,2⟩`.
At a detuning `Δ = ω₁ − ω₂` they lie below it by `|α₁| − Δ` and `|α₂| + Δ`, with `α` the anharmonicities.
While both distances are positive, each neighbor pushes `|1,1⟩` up by about `2J²` over its distance.
`|1,0⟩` and `|0,1⟩` push each other apart by equal amounts, which cancel in `ζ`, so the ZZ is the sum of the two pushes on `|1,1⟩`.
The two distances add up to `|α₁| + |α₂|`, so in this range the sum is smallest when they are equal, at `Δ = (|α₁| − |α₂|)/2`.

```@example tune
sys = circuit(x)
E1, E2 = energies(sys, q1), energies(sys, q2)
Δ = 1e3 * ((E1[2] - E1[1]) - (E2[2] - E2[1]))                              # MHz
α1, α2 = 1e3 * (E1[3] - 2 * E1[2] + E1[1]), 1e3 * (E2[3] - 2 * E2[2] + E2[1])
(; Δ, α1, α2, equal_distances=(abs(α1) - abs(α2)) / 2)
```

The optimizer ends within 3 MHz of this detuning.
The matrix elements that couple `|1,1⟩` to its two neighbors are not quite equal, which explains most of the difference.

To move a pulse and the circuit together, see [The circuit too](@ref).

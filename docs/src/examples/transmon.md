# Transmon charge dispersion

A transmon's levels depend on the offset charge `n_g`, and that dependence falls off exponentially in `√(E_J/E_C)`.
This page redraws Fig. 2 of Koch et al., [Phys. Rev. A 76, 042319 (2007)](https://doi.org/10.1103/PhysRevA.76.042319), and checks the numbers against their asymptotic formula.
Each point is one call to `materialize`, which takes about a millisecond for a single charge-basis leaf.

```@example transmon
using KronFreeCircuits, CairoMakie
CairoMakie.activate!(type="png") # hide
figdir = mkpath(joinpath(pkgdir(KronFreeCircuits), "docs", "build", "examples")) # hide

spec = load_spec("transmon.json")
leaf = Node([:phi_1 => ChargeBasis(20)]; keep=lowest(3))
levels(EJ, ng) = energies(materialize(leaf, spec, (E_J=EJ, E_C=1.0, n_g=ng)))
ngs = range(-1, 1; length=101)

fig = Figure(size=(900, 260))
for (k, r) in enumerate((1, 5, 10, 50))
    E = reduce(hcat, [levels(r, ng) for ng in ngs])'          # 101 × 3
    E01 = levels(r, 0.5)[2] - levels(r, 0.5)[1]                # the paper's unit, E₀₁ at n_g = 1/2
    ax = Axis(fig[1, k]; title="E_J/E_C = $r", xlabel="n_g", ylabel=k == 1 ? "E / E₀₁" : "")
    for m in 1:3
        lines!(ax, ngs, (E[:, m] .- minimum(E[:, 1])) ./ E01)
    end
end
save(joinpath(figdir, "charge_dispersion.png"), fig); nothing # hide
```

![The three lowest transmon levels against offset charge for E_J/E_C = 1, 5, 10 and 50](charge_dispersion.png)

The charge dispersion `ε_m = E_m(1/2) − E_m(0)` of level `m` approaches Koch et al.'s Eq. (2.5) from above as `E_J/E_C` grows.

```@example transmon
ε(EJ, m) = abs(levels(EJ, 0.5)[m + 1] - levels(EJ, 0.0)[m + 1])
asymptotic(EJ, m; EC=1.0) = EC * 2^(4m + 5) / factorial(m) * sqrt(2 / π) * (EJ / 2EC)^(m / 2 + 3 / 4) * exp(-sqrt(8EJ / EC))
[(EJ_over_EC=r, ε0=ε(r, 0), ε0_asymptotic=asymptotic(r, 0), ε1=ε(r, 1), ε1_asymptotic=asymptotic(r, 1)) for r in (10, 20, 50, 80)]
```

The anharmonicity tends to `−E_C`, and `E₀₁` to `√(8 E_J E_C) − E_C`.

```@example transmon
map((10, 20, 50, 80)) do r
    E = levels(r, 0.0)
    (EJ_over_EC=r, α=(E[3] - E[2]) - (E[2] - E[1]), E01=E[2] - E[1], sqrt8EJEC_minus_EC=sqrt(8r) - 1)
end
```

`ChargeBasis(20)` is far more than these levels need. [Convergence](@ref "Checking convergence") shows how to check a cutoff.

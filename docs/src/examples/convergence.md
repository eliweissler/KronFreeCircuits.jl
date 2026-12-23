# Checking convergence

Every result depends on discretization choices, namely a charge cutoff, a grid or a Fock basis, and how many states each node keeps.
This page checks each against a larger reference.

## A charge cutoff

A transmon's levels converge exponentially in the cutoff.

```@example conv
using KronFreeCircuits, CairoMakie
CairoMakie.activate!(type="png") # hide
figdir = mkpath(joinpath(pkgdir(KronFreeCircuits), "docs", "build", "examples")) # hide

spec = load_spec("transmon.json")
θ = (E_J=30.0, E_C=1.2, n_g=0.25)
E(ncut) = energies(materialize(Node([:phi_1 => ChargeBasis(ncut)]; keep=lowest(4)), spec, θ))
ref = E(40)
[(ncut=n, err=maximum(abs, E(n) .- ref)) for n in (4, 6, 8, 10, 12, 15, 20)]
```

## A Fock basis and a phase grid

The same fluxonium at half flux, in a Fock basis and on a phase grid, should give the same levels.
The Fock basis uses the zero-point width of the inductive well.

```@example conv
spec = load_spec("fluxonium.json")
θ = (E_J=8.9, E_C=2.5, E_L=0.5, varphi_ext=π)
zpf = (2θ.E_C / θ.E_L)^(1 / 4)
fock(N) = Node([:phi_1 => FockBasis(N; phi_zpf=zpf)]; keep=lowest(6))
grid(N) = Node([:phi_1 => PhaseGrid(-10π, 10π, N)]; compute=6, keep=lowest(6))
refF = energies(materialize(fock(200), spec, θ))
[(N=N, err=maximum(abs, energies(materialize(fock(N), spec, θ)) .- refF)) for N in (30, 60, 100, 150)]
```

A grid has two limits, its window and its spacing.
`KronFreeCircuits.edge_weight` is the amplitude of the lowest kept state on the grid's ends, the quantity behind `materialize`'s edge warning.
Here it stays negligible, so only the spacing limits the accuracy.

```@example conv
map((101, 151, 301, 601)) do N
    leaf = grid(N)
    sys = materialize(leaf, spec, θ)
    (N=N, edge=KronFreeCircuits.edge_weight(materialized(sys, leaf)), err=maximum(abs, energies(sys) .- refF))
end
```

[`suggest_bases`](@ref) sizes a grid from the mode's own scales, centered on the flux-shifted well.
Its default grid is a good starting point to check from.

```@example conv
bases = suggest_bases(spec, θ)
bases, maximum(abs, energies(materialize(Node(bases; keep=lowest(6)), spec, θ)) .- refF)
```

## Truncation in a tree

Two coupled transmons can also be solved as one leaf that holds both modes, here 961 product states.
Comparing the tree with it shows how many states each transmon must keep.

```@example conv
spec = load_spec("two_transmons.json")
θ = (E_J1=30.0, E_C1=1.2, n_g1=0.25, E_J2=25.0, E_C2=1.0, n_g2=0.0, g=0.3)
flat = Node([:phi_1 => ChargeBasis(15), :phi_2 => ChargeBasis(15)]; compute=8, keep=lowest(8))
Eflat = energies(materialize(flat, spec, θ))
function tree_levels(k)
    q(i) = Node([Symbol("phi_$i") => ChargeBasis(15)]; keep=lowest(k))
    return energies(materialize(Node([q(1), q(2)]; keep=lowest(8)), spec, θ))
end
ks = 3:12
err = [maximum(abs, tree_levels(k) .- Eflat) for k in ks]

fig = Figure(size=(500, 330))
ax = Axis(fig[1, 1]; xlabel="states kept per transmon", ylabel="max error of the 8 lowest levels (GHz)", yscale=log10,
          xticks=ks)
scatterlines!(ax, ks, err)
save(joinpath(figdir, "tree_truncation.png"), fig); nothing # hide
```

![The truncation error of the two-transmon tree against the number of states each transmon keeps](tree_truncation.png)

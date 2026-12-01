"""
    KronFreeCircuits.Experimental

Features that work and are tested but whose interface is not settled. They are kept out of the main export list.

- Born–Oppenheimer reduction (`bo_surface`, `fit_surfaces`, `slow_spec`, …, in `experimental/bo.jl`) solves a fast
  subsystem on a grid of the slow coordinates and hands the slow coordinates an effective potential.
- Mean field (`self_consistent`, `mean_field_solutions`, `mean_field_terms`, …, in `experimental/meanfield.jl`) and basis
  augmentation from its solutions (`mean_field_augment`). The augmentation itself, `KronFreeCircuits.augment`, is core.
- DMRG of the root (`dmrg_levels`, a thin wrapper on ITensorMPS, and `tree_mpo`, a node's Hamiltonian as an MPO),
  available once `ITensorMPS` is loaded.

`using KronFreeCircuits.Experimental` brings these names into scope.
"""
module Experimental

using ..KronFreeCircuits: periodic_grid, BOSurface, bo_surface, fourier_coefficients, slow_spec, BOFit, fit_surfaces,
                          Expectations, straddling_terms, child_keys, expectations, pinned_expectations,
                          delocalized_expectations, mean_field_terms, MeanFieldChild, bare_child, mean_field_child,
                          product_energy, MeanFieldSolution, default_starts, self_consistent, mean_field_solutions,
                          mean_field_augment

export periodic_grid, BOSurface, bo_surface, fourier_coefficients, slow_spec, BOFit, fit_surfaces,
       Expectations, straddling_terms, child_keys, expectations, pinned_expectations, delocalized_expectations,
       mean_field_terms, MeanFieldChild, bare_child, mean_field_child, product_energy, MeanFieldSolution, default_starts,
       self_consistent, mean_field_solutions, mean_field_augment, dmrg_levels, tree_mpo

"""
    dmrg_levels(H::MPO; nlevels=1, weight, init=nothing, sweeps=nothing, observer=nothing, kwargs...)
        -> (; energies, states, variances, overlaps, observers)

The lowest `nlevels` eigenpairs of the MPO `H` by DMRG (ITensorMPS), a thin wrapper. The ground state comes from
`ITensorMPS.dmrg(H, ψ_init; kwargs...)`, then each excited state `k` from `ITensorMPS.dmrg(H, [ψ_0, …, ψ_{k-1}], ψ_init;
weight, kwargs...)`. [`tree_mpo`](@ref) builds `H` from a materialized tree, and any other MPO works too. Needs
`using ITensorMPS` (a package extension). `H` and the states may live on the GPU (`adapt(CuArray, H)`), as ITensorMPS
allows.

`weight` (required when `nlevels > 1`) is the penalty on overlapping the states already found. The excited solve
minimizes `⟨ψ|H|ψ⟩ + weight Σ_j |⟨ψ_j|ψ⟩|²`. It must exceed the gap between the state sought and the states it should not
fall back to, or a mixture with an earlier state can come out lower than the true next level. A weight much larger than
the spectrum's scale only slows convergence and costs precision. A few times the largest gap of interest, in the units
of `H`, is the usual choice (for circuits in GHz with levels within a few GHz, 10 to 100). See the ITensorMPS
documentation of `dmrg` (its "excited states" section) for the method. The returned `overlaps` let you check the choice.
A weight that is too small shows as overlaps with earlier states that are not small.

- `init` is the start of every level. It is `nothing` for a random MPS on the MPO's site indices (`random_mps`, bond
  dimension 10), an `MPS`, or a vector of state names that the sites' type defines (`MPS(sites, init)`). It can also be
  a function `k -> start` returning one of these for level `k` (e.g. a product state for the ground state and random
  starts above it). On the GPU, return an `MPS` already on the device (the random and named starts are built on the CPU).
- `sweeps` is an ITensorMPS `Sweeps`, passed to every `dmrg` call (else give `nsweeps`, `maxdim`, … as keywords).
- `observer` is a function `k -> observer` (e.g. `k -> DMRGObserver(; energy_tol=1e-10)`), called once per level. It is a
  function, not an observer, because an observer keeps the energies it has seen. One shared by the levels would carry
  the ground state's history into the excited solves and stop them early. The observers are returned.
- `kwargs` go to every `dmrg` call unchanged (`nsweeps`, `maxdim`, `cutoff`, `noise`, `eigsolve_krylovdim`, `outputlevel`, …).

Returns `energies`, `states`, `variances`, `overlaps` and `observers`. `energies` are in the order found, real, and of the
states themselves (`dmrg`'s own value at `k > 1` includes the penalty). `states` are the MPSs. `variances` hold
`⟨H²⟩ − ⟨H⟩²` per state, a convergence check in the units of `H` squared. `overlaps` holds `|⟨ψ_i|ψ_j⟩|` for `i ≠ j`, a
matrix with zeros on the diagonal. `observers` is `nothing` per level when none was given.
"""
function dmrg_levels end

"""
    tree_mpo(sys::System, node=root; sites=nothing) -> (; H::MPO, sites)

The Hamiltonian of a materialized `node` as an MPO, with one site per child of the node, in the order of its children.
Needs `using ITensorMPS` (a package extension).

A site is a child's kept states (its dimension is the child's number of kept states) or, for a leaf, a mode's basis.
Each child's kept energies are an on-site term, and each term that couples children is the product of their kept-basis
ports, the operators `materialize` built the node from. So the MPO is `KronFreeCircuits.operator(sys, node)` term by term, and
its levels are the levels of that operator, which `energies(sys, node)` holds for the states `node` kept. At the root
the spec's constant is included, so DMRG energies compare with `energies(sys)` directly.

The bond dimension of `H` grows with the number of couplings that cross each cut. A coupling between distant sites
costs bond dimension at every cut between them, so order the root's children to keep coupled children close.
Only the children's kept states enter, so the MPO is only as accurate as the children's truncation.

`sites` gives the site indices (by default `Index(d, "Site,n=a")` for child `a`), whose dimensions must match the
children's. An augmented node throws an `ArgumentError`, as `operator` does.

```julia
using KronFreeCircuits, ITensorMPS
using KronFreeCircuits.Experimental: tree_mpo, dmrg_levels
using KronFreeCircuits: energies                 # ITensorMPS exports an `energies` too
sys = materialize(root, spec, θ)
H, sites = tree_mpo(sys)
r = dmrg_levels(H; nlevels=3, weight=50.0, nsweeps=30, maxdim=[16, 32, 64], cutoff=1e-14, noise=[1e-6, 1e-8, 0.0])
r.energies .- energies(sys)[1:3]                 # zero to DMRG's accuracy when the root kept these states
```
"""
function tree_mpo end

end # module Experimental

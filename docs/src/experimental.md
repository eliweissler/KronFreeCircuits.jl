# Experimental

Features that work and are tested but whose interface is not settled live in `KronFreeCircuits.Experimental`, outside the main export list.

```julia
using KronFreeCircuits, KronFreeCircuits.Experimental
```

!!! note
    These examples take minutes and are not run by the docs build.
    Run them from `pkgdir(KronFreeCircuits)`.

## Born–Oppenheimer reduction

A slow mode can be promoted to a parameter, the fast modes diagonalized on a grid of its coordinate, and the resulting surface fitted to a one-mode reduced spec.
This is the zero-pi of Di Paolo et al. (arXiv:1811.07921v1, Appendix B), with θ slow and φ fast.

```julia
using KronFreeCircuits, KronFreeCircuits.Experimental

p = promote_mode(load_spec("test/fixtures/zero_pi_bo.json"), :theta)        # fast spec over φ; θ is a parameter
leaf = Node([:phi => PhaseGrid(-12π, 12π, 481)]; solver=Dense(), compute=2, keep=lowest(2))
θ = (E_Cphi=40 / (16 * 0.165), E_Ctheta=0.007, E_J=6.6, E_L=0.04)           # GHz
S = [bo_surface(leaf, p, merge(θ, (varphi_ext=2π * f,)), periodic_grid(32; start=-π/2)) for f in 0:0.125:0.5]
F = fit_surfaces(S, [:constant => ["1", "cos(varphi_ext)", "cos(2*varphi_ext)", "cos(3*varphi_ext)", "cos(4*varphi_ext)"],
                     (:cos, 2) => ["1", "cos(varphi_ext)"], (:cos, 1) => ["cos(varphi_ext/2)"]])
F.constants, F.stderr, F.rms_residual                                        # E_α = c[6], E_β = −c[7], E_γ = c[8] in GHz
save_spec("zero_pi_reduced.json", F.spec; metadata=F.metadata)              # a kronfree-spec with its _bo provenance
```

`slow_spec(S[1])` gives the slow spec of one surface from its Fourier coefficients instead of a fit.
Promotion is a spec-to-spec transformation.
A charge coupling between slow and fast modes is rejected, and only the lowest surface is used, with no derivative couplings.
This reproduction matches the published E_α and E_γ to 0.12%.

## Mean-field bases

In a frame that mixes modes, a Josephson cosine spans several children.
A bare leaf then never sees the junction, and its eigenstates are a poor basis for the parent.
Instead, solve each child in the mean field of its siblings, once per well, and give the parent the union of those states.
The parent's Hamiltonian is unchanged.
Only the truncation is.
This is the self-consistent product-state method of the circuit-quantization paper's Appendix C.

Here is the KITE in the paper's optimum frame. Each mode has its own leaf, which keeps 20 states, and two wells feed each leaf's basis.

```julia
using KronFreeCircuits, KronFreeCircuits.Experimental
using KronFreeCircuits: augment, union_basis, BasisSource

spec = load_spec("test/fixtures/kite/optimum.json")
θ = (;)
terms = circuit_terms(spec)
bases = [ChargeBasis(16), PhaseGrid(-18.915907192616967, 18.915907192616967, 120),      # the paper's bases
         PhaseGrid(-17.714011073078225, 17.714011073078225, 120)]
leaves = [Node([m.name => b]; solver=Dense(), compute=20, keep=lowest(20), arithmetic=:complex)
          for (m, b) in zip(spec.modes, bases)]
root = Node(leaves; solver=LOBPCG(tol=1e-10), compute=8, keep=lowest(8))

# the self-consistent loop from each start; the distinct solutions, lowest product energy first
names = [m.name for m in spec.modes]
starts = [Dict(zip(names, (0.0, 0.0, 0.0))), Dict(zip(names, (π, -π/2, π))), nothing]   # nothing: delocalized
bare = IdDict(leaf => bare_child(root, terms, θ, leaf) for leaf in leaves)    # each leaf's bare solve, formed once
sols = mean_field_solutions(root, spec, θ; starts, bare)
wells = filter(s -> s.energy - sols[1].energy <= 0.5, sols)                               # two, at -9.4294736 GHz

# each leaf's basis: the wells' m lowest mean-field states, merged level by level; its bare operator projected on it
m = 12
aug = map(leaves) do leaf
    sources = [BasisSource("well $i", s.children[leaf].solved.vectors[:, 1:m], s.children[leaf].solved.energies[1:m])
               for (i, s) in enumerate(wells)]
    U, report = union_basis(sources; m)                                                     # report: taken and dropped
    augment(root, terms, θ, leaf, bare[leaf], U, report)
end
sys = materialize(root, spec, θ; augmented=aug)
energies(sys)
```

`mean_field_augment` does the same in one call.

```julia
r = mean_field_augment(root, spec, θ; m=12, starts)    # (; children, solutions, used, energy, unconverged)
sys = materialize(root, spec, θ; augmented=r.children)
```

Pass the same bare solves to `mean_field_solutions` and to `augment`.
The solutions' states are coordinates on the bare solve's children, so `U` must be read on that solve, not on a new one.
Both routes give the optimum frame's `m = 12` entry of the table below, 2.2679e-3 GHz.

The bases are the ones the paper's prototype used, recorded in `test/fixtures/kite/meanfield_reference.json`, so the table below compares like with like.
For a new circuit [`suggest_bases`](@ref) proposes bases.

`materialize` refuses an augmented child at a `θ` that differs in a parameter its bare terms depend on.
Mean field acts one level deep, among the children of one node.
Mean-field and augmented nodes run in complex arithmetic.
`KronFreeCircuits.operator(sys, node)` throws for an augmented node, and derivatives through the mean-field bases are not provided.

Figure 8(b) of the paper, reproduced.
Each entry is the largest error of the four lowest levels in GHz, with two-well leaves, and in brackets its ratio to the reference calculation's.

| frame | m = 8 | m = 12 | m = 16 | m = 20 |
|---|---|---|---|---|
| published | 6.9179e-01 (1.0000) | 2.2134e-01 (1.0000) | 3.7649e-02 (0.9986) | 6.5900e-04 (0.9726) |
| normal modes | 6.2176e-01 (1.0000) | 1.9890e-01 (1.0000) | 3.6005e-02 (1.0000) | 8.0124e-04 (1.0000) |
| optimum | 3.6677e-02 (1.0000) | 2.2679e-03 (1.0000) | 2.6093e-04 (1.0000) | 2.0717e-05 (1.0000) |

In the normal-mode and optimum frames the levels match the reference calculation's to 1.5e-13 GHz.
In the published frame the two wells' states coincide on one mode, so the union basis there depends on round-off, the likely cause of the ratios below 1.

Optimizing the frame from the identity on the product energy ends at a frame as good as the paper's optimum (two wells at −9.429473654505 GHz against −9.429473599561, on the same bases).
The optimizer stopped at its 150-iteration cap without meeting its gradient tolerance.

## DMRG

`dmrg_levels(H::MPO; nlevels)` wraps ITensorMPS DMRG for the lowest levels of an MPO, and loads with `using ITensorMPS`.
`tree_mpo(sys, node)` writes a materialized node's Hamiltonian as that MPO.
Each child of the node is one site, holding its kept states, and the couplings between children are products of their kept ports.
So a root with many children, such as a chain of junctions, can be solved by DMRG where its product basis is too large to diagonalize.
Their docstrings are in the [API reference](@ref "Experimental module").

```julia
using KronFreeCircuits, ITensorMPS
using KronFreeCircuits.Experimental: tree_mpo, dmrg_levels
using KronFreeCircuits: energies                 # ITensorMPS exports an `energies` too

sys = materialize(root, spec, θ)
H, sites = tree_mpo(sys)                         # one site per child of the root
r = dmrg_levels(H; nlevels=3, weight=50.0, nsweeps=30, maxdim=[16, 32, 64], cutoff=1e-14)
```

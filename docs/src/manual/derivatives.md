# Derivatives

`derivatives` gives the first and second derivatives of every kept energy, kept state and port of a materialized tree with respect to named parameters, at the root and at every node.
They are computed by perturbation theory carried upward through the tree, children first, with no autodiff engine and no re-solve.

Take two coupled transmons.

```@example deriv
using KronFreeCircuits

spec = load_spec("two_transmons.json")
θ = (E_J1=30.0, E_C1=1.2, n_g1=0.21, E_J2=25.0, E_C2=1.0, n_g2=0.09, g=0.3)
q1, q2 = (Node([Symbol("phi_$i") => ChargeBasis(30)]; solver=Dense(), keep=lowest(4)) for i in 1:2)
root = Node([q1, q2]; solver=Dense(), keep=lowest(6), ports=[(:phi_1, nport())])
sys = materialize(root, spec, θ)

d = derivatives(sys; wrt=(:E_J1, :g), order=2, mixed=((:E_J1, :g),), scale=(g=0.5,))
energies(d, :E_J1)                  # ∂E/∂E_J1 of the root's kept levels (GHz per GHz)
```

```@example deriv
energies(d, :E_J1, :g)              # the mixed second derivative ∂²E/∂E_J1∂g
```

```@example deriv
energies(d, :E_J1, q1)              # ∂E/∂E_J1 at a child node
```

Other derivatives are read the same way.

```julia
eigenvectors(d, :g)                 # ∂ψ/∂g, one column per kept state, in the root's product basis
port(d, :g, :g, :phi_1, nport()) # ∂²/∂g² of the root's charge port
```

`scale=(g=0.5,)` says that `g` will be moved by about 0.5.
Kept states that mix strongly over that displacement form a near-degenerate block.
Its second-order Taylor expansion is not trusted, and `block_levels` gives its levels at a finite displacement instead.

```@example deriv
b = first(blocks(d))
b.states, block_levels(b, (g=0.2,))  # the block's levels at g + 0.2, from its effective Hamiltonian
```

## What is held fixed

These are derivatives of the calculation as performed.
The kept-state selection, the bases and grids, the frame, the solvers, the arithmetic and the phase convention are all held fixed.
They agree with finite differences of `materialize` to within the finite differences' own error.
At an iterative node the part of each state derivative outside the computed states comes from a linear solve.
Its residuals are in `d.linear_solves`, and the [`derivatives`](@ref) docstring gives its accuracy at very weak couplings.

A pair of kept states forms a block when their coupling `|⟨ψ_l|∂H/∂x|ψ_i⟩| δx` exceeds `r = 0.1` times their detuning, with `δx` from `scale`.
The point derivatives are the true derivatives whatever the blocks.
Without `scale` only exact degeneracies are looked for.

Near degeneracies are reported, not hidden.
- Two coupled kept states degenerate within `degenerate_tol` give `NaN` derivatives, a warning, and a block.
- A kept state degenerate with, or close to, an unkept computed state gives a warning and an entry in `d.boundary`.
- At an iterative node, a kept state at or above an uncomputed one is an error.
  Raise `compute`.
- A `NaN` child propagates `NaN` to its ancestors, with one warning per node.

Derivatives need the eigenvectors of states that were computed but not kept, so nodes retain them by default (`retain`, see [`Node`](@ref)).
A retaining `Dense` node computes its full decomposition, which costs time and makes stored sweeps larger.
`retain = :never` turns retention off, and a `Dense` node without it is re-diagonalized by the derivative pass.
With retention, the rotation inside an exactly degenerate pair of kept states can differ from the one without it.

**Not supported.**
- Nodes phased by `phase = :follow` with `previous`.
  Re-materialize without `previous`, or set `phase = :positive_sector` (`follow(...)` defaults to `:follow`).
- `GivenSystem` children, unless `given_independent = true`.
- Third order, derivatives with respect to the frame or the bases, and reverse mode.
  The cost is one pass per parameter and per mixed pair.

Augmented children are differentiated with their basis held fixed.

## Gradients through ChainRules

`spectrum(root, spec, θ; ports)` returns the root's energies and ports and has ChainRules rules, so a loss built from them can be differentiated with Zygote.

```julia
using Zygote
L(θ) = (y = spectrum(root, spec, θ; ports=[(:phi_1, nport())]); y.energies[2] - y.energies[1] + abs2(y.ports[1][1, 2]))
Zygote.gradient(L, θ)[1]            # a NamedTuple: ∂L/∂E_J1, …, ∂L/∂g
```

The rules run `derivatives` to first order.
For second derivatives use `derivatives(...; order = 2)`, not the rule differentiated twice.

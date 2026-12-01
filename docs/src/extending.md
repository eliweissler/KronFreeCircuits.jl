# Extending

You can plug in your own solvers and selection rules.

## A custom solver

A solver subtypes `KronFreeCircuits.Solver` and defines `KronFreeCircuits.solve(s, H, m)`, which returns the lowest `m` eigenpairs as host arrays of `eltype(H)`.
The [`KronFreeCircuits.Solver`](@ref) docstring gives the full contract and what `H` provides.

```@example ext
using KronFreeCircuits, LinearAlgebra

struct MySolver <: KronFreeCircuits.Solver end
function KronFreeCircuits.solve(::MySolver, H, m)
    F = eigen(Hermitian(Matrix(H)), 1:m)                      # exact, so the residuals are at round-off
    return F.values, F.vectors
end

spec = load_spec("transmon.json")
leaf = Node([:phi_1 => ChargeBasis(30)]; solver=MySolver(), compute=6, keep=lowest(6))
energies(materialize(leaf, spec, (E_J=30.0, E_C=1.2, n_g=0.25)))
```

!!! tip
    These names are public but not exported.
    Extend `KronFreeCircuits.solve`, not a bare `solve`, which after `using KronFreeCircuits` defines a new function.

A system solved with a custom solver loads without the solver's code ([Saving and loading](manual/saveload.md)).

## A custom selection rule

A rule subtypes `KronFreeCircuits.SelectionRule` and defines `KronFreeCircuits.select(rule, ctx)`, which returns the indices of the computed states to keep, in order.
`ctx` is a [`KronFreeCircuits.SelectionContext`](@ref) holding the computed `energies` and `vectors`, the ports in the eigenbasis, and the previous solution of a sweep.
A rule that reads ports also defines `KronFreeCircuits.ports_needed(rule)`, which lists the `(mode, port)` pairs it needs.

Here is a rule that keeps only every other state.

```@example ext
struct EveryOther <: KronFreeCircuits.SelectionRule end
KronFreeCircuits.select(::EveryOther, ctx::KronFreeCircuits.SelectionContext) = collect(1:2:length(ctx.energies))

leaf = Node([:phi_1 => ChargeBasis(30)]; compute=8, keep=EveryOther())
energies(materialize(leaf, spec, (E_J=30.0, E_C=1.2, n_g=0.25)))
```

## Operators

The operator types (`LocalOp`, `DenseOp`, `DiagonalOp`, `BandedOp`, `ShiftOp`, `KronFreeOperator`) and `apply_axis!` are public, for writing solvers.
See the [API reference](@ref "Public, not exported").

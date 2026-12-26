# Real arithmetic

A node runs in `Float64` whenever its structure guarantees a real Hamiltonian at every θ.
Real arithmetic saves time and memory.
The decision comes from the terms and the tree, not from parameter values.
Every port must have a known behavior under conjugation, and every coefficient must respect it.
A coefficient that isn't real-analytic in θ, such as `abs` or `sign`, makes the node complex.
So does any complex child.

In practice the transmon and fluxonium leaves, the symmetric zero-pi at any flux and `n_g`, and the two-zero-pi parent are real.
The asymmetric zero-pi is complex.
So is a `PeriodicGrid` mode whose `n_g` is a parameter or the literal `"0.5"`, but the literal `"0"` is real.
A circuit that is complex by structure but real at special parameter values (a charge-basis SQUID at zero flux) stays complex.

!!! details "Port characters"
    Each basis declares how complex conjugation acts on the ports it serves.

    | Basis | real | imaginary | paired |
    |---|---|---|---|
    | `ChargeBasis` | `n`, `n2`, `expiphi(k)`, `cosphi(k)` | `sinphi(k)` | `exp2pin(k)` with `exp2pin(-k)` |
    | `PhaseGrid` | `n2`, `phi`, `phi2`, `cosphi(k)`, `sinphi(k)`, `exp2pin(k)` | `n` | `expiphi(k)` with `expiphi(-k)` |
    | `PeriodicGrid` | `n2`, `cosphi(k)`, `sinphi(k)` | `n` | `expiphi(k)` with `expiphi(-k)` |
    | `FockBasis` | `phi`, `phi2`, `n2`, `cosphi(k)`, `sinphi(k)`, `exp2pin(k)` | `n` | `expiphi(k)` with `expiphi(-k)` |
    | `GivenSystem` | operator with real data | operator with purely imaginary data | none (an operator with both real and imaginary parts nonzero is general and makes its node complex) |

## Inputs

Parameters are real.
Pass a complex amplitude as two parameters.
Spec expressions may not use `im`, `cis` or `cispi`.

## Controlling it

The `arithmetic` keyword of `Node` defaults to `:auto`, which follows the classification.
`arithmetic=:complex` forces complex arithmetic there and above.
`arithmetic=:real` insists on real arithmetic, and `materialize` throws an error with the first reason when the structure does not allow it.
`arithmetic(sys, node)` returns `:real` or `:complex` for a materialized node.

```@example real
using KronFreeCircuits
spec = load_spec("transmon.json")
leaf = Node([:phi_1 => ChargeBasis(20)]; keep=lowest(4))
sys = materialize(leaf, spec, (E_J=30.0, E_C=1.2, n_g=0.25))
arithmetic(sys), eltype(eigenvectors(sys))
```

## Outputs

Outputs keep the node's type.
A real node returns real eigenvectors and real ports, except imaginary or paired ports (a grid or Fock `n`, a grid's `expiphi`, a charge-basis `sinphi`), which are complex.

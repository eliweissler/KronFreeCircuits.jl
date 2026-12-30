# KronFreeCircuits.jl

Hierarchical diagonalization of superconducting circuits without Kronecker products.

A circuit is a tree of nodes.
Each leaf diagonalizes a few modes in a charge, phase-grid or Fock basis, and each parent diagonalizes in the product of its children's kept states.
Operators act axis by axis and are never assembled as Kronecker products, so large composite systems stay tractable.

Hamiltonians come from circuit specs written by the [`circuit-quantization`](https://github.com/eliweissler/circuit-quantization) package, as a JSON file or in memory from a Julia session.

!!! note "Status"
    Pre-alpha research code.
    The design, algorithms and validation are mine, but much of the implementation was written with Claude Code.
    Results are checked against scqubits, SQcircuit and published papers.

## Installation

The package is not registered yet and needs Julia 1.11 or later.

```julia
using Pkg
Pkg.add(url="https://github.com/eliweissler/KronFreeCircuits.jl")
```

## A first example

This solves two coupled transmons, each diagonalized in its own leaf and combined at the root.
Run the examples from the package's `test/fixtures/generated`, where their specs are (see [Getting started](@ref)).

```@example index
using KronFreeCircuits

spec = load_spec("two_transmons.json")
θ = (E_J1=30.0, E_C1=1.2, n_g1=0.25, E_J2=25.0, E_C2=1.0, n_g2=0.0, g=0.3)   # one entry per spec parameter, in GHz
leaf(i) = Node([Symbol("phi_$i") => ChargeBasis(30)]; keep=lowest(8))      # each transmon keeps its 8 lowest states
root = Node([leaf(1), leaf(2)]; keep=lowest(20), ports=[(:phi_1, nport())])
sys = materialize(root, spec, θ)
energies(sys)[1:4] .- energies(sys)[1]                                       # transition energies in GHz
```

`dressed_state_string` writes a state of the root in the two transmons' own states, counting from 0.

```@example index
println(dressed_state_string(sys, 1))                                        # the first excited state
```

## Where to go next

- [Getting started](@ref) solves a transmon and two coupled transmons and reads their states.
- [A soft zero-pi qubit](@ref) solves the Gyenis et al. device and draws its wavefunctions.
- [Two coupled soft zero-pi qubits](@ref) couples two of them as in Liu, Weissler and Combes, with a three-level tree and the static ZZ rate.
- [Time evolution of two transmons](@ref) drives two coupled transmons with QuantumToolbox, through the Schrödinger and the master equation in both bases, and ends with a noisy CZ gate.
- [Tuning a circuit](@ref) lowers the static ZZ of two coupled transmons with an optimizer and the derivatives of their energies.
- [Tuning a readout with gradients](@ref) differentiates a readout error through the master equation and uses the gradient to improve the circuit.
- [Limitations and pitfalls](@ref) lists what can go wrong without an error, and what is not supported yet.

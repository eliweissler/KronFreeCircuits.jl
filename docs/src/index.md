# KronFreeCircuits.jl

Hierarchical diagonalization of superconducting circuits without Kronecker products.

A circuit is a tree of nodes.
Each leaf diagonalizes a few modes in a charge, phase-grid or Fock basis, and each parent diagonalizes in the product of its children's kept states.
Operators act axis by axis on that tensor and are never assembled as Kronecker products, so large composite systems stay tractable.

The Hamiltonian comes from a circuit spec written by the [`circuit-quantization`](https://github.com/eliweissler/circuit-quantization) package, as a JSON file or in memory from a Julia session.

!!! note "Status"
    Pre-alpha research code. The design, algorithms and validation are mine, but much of the implementation was written with Claude Code. Results are checked against scqubits, SQcircuit and published papers.

## Installation

The package is not registered yet and needs Julia 1.11 or later.

```julia
using Pkg
Pkg.add(url="https://github.com/eliweissler/KronFreeCircuits.jl")
```

## A first example

This solves a single transmon.
Run the examples from the package's `test/fixtures/generated`, where their specs are (see [Getting started](@ref)).

```@example index
using KronFreeCircuits

spec = load_spec("transmon.json")
θ = (E_J=30.0, E_C=1.2, n_g=0.25)                      # one entry per spec parameter, in GHz
leaf = Node([:phi_1 => ChargeBasis(30)]; keep=lowest(6), ports=[(:phi_1, nport())])
sys = materialize(leaf, spec, θ)
energies(sys) .- energies(sys)[1]                       # transition energies in GHz
```

```@example index
port(sys, :phi_1, nport())                              # the charge operator in the kept eigenbasis
```

## Where to go next

- [Getting started](@ref) solves a transmon and two coupled transmons and reads their states.
- [A soft zero-pi qubit](@ref) solves the Gyenis et al. device and draws its wavefunctions.
- [Two coupled soft zero-pi qubits](@ref) couples two of them as in Liu, Weissler and Combes, with a three-level tree and the static ZZ rate.
- [Time evolution of two transmons](@ref) drives two coupled transmons with QuantumToolbox, through the Schrödinger and the master equation in both bases, and ends with a noisy CZ gate.
- [Limitations and pitfalls](@ref) lists what can go wrong without an error, and what is not supported yet.

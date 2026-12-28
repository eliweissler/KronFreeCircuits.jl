"""
    KronFreeCircuits.TimeEvolution

Time evolution of a solved [`System`](@ref) under drives and noise, and the fidelity of the gate that comes out.

`using KronFreeCircuits.TimeEvolution` brings the names into scope. All but `Frame`, `to_lab` on plain arrays and
`average_gate_fidelity` need `using QuantumToolbox` as well. See
[Time evolution with QuantumToolbox](../manual/quantumtoolbox.md).
"""
module TimeEvolution

using LinearAlgebra
using ..KronFreeCircuits: System, energies, port_operator, bare_labels, dressed_index, derivatives      # for the docstrings

export qt_hamiltonian, qt_operator, qt_ket, to_dressed, drive_hamiltonian, drive_liouvillian, Frame, to_lab, evolve_states,
       evolution_gradient, top_population, skipped_pulse_check, average_gate_fidelity, logical_channel

include("quantumtoolbox.jl")
include("fidelity.jl")

end # module

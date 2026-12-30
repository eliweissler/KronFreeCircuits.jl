"""
    KronFreeCircuits.TimeEvolution

Time evolution of a solved [`System`](@ref) under drives and noise, pulses for the drives, and the fidelity of the gate
that comes out.

`using KronFreeCircuits.TimeEvolution` brings the names into scope. All but `TonePulse`, `WaveformPulse`, `Frame`,
`to_lab` on plain arrays, `average_gate_fidelity` and `gate_loss` need `using QuantumToolbox` as well, and
`optimize_pulse` also needs `using OptimizationOptimJL`. See
[Time evolution with QuantumToolbox](../manual/quantumtoolbox.md).
"""
module TimeEvolution

using LinearAlgebra
using ..KronFreeCircuits: System, energies, port_operator, bare_labels, dressed_index, derivatives, Derivatives, GivenSystem,
                          load_system                                      # for the docstrings

export qt_hamiltonian, qt_operator, qt_ket, to_dressed, drive_hamiltonian, drive_liouvillian, Frame, to_lab, evolve_states,
       evolution_gradient, top_population, skipped_pulse_check, average_gate_fidelity, logical_channel,
       TonePulse, WaveformPulse, gate_loss, optimize_pulse

include("quantumtoolbox.jl")
include("fidelity.jl")
include("pulses.jl")
include("gate_loss.jl")
include("optimize_pulse.jl")

end # module

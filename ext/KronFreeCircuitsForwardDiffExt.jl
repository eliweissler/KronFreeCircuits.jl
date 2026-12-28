# The derivative of a `TonePulse` along its parameters. ForwardDiff loads with QuantumToolbox.
module KronFreeCircuitsForwardDiffExt

using LinearAlgebra: dot
using ForwardDiff: ForwardDiff
using KronFreeCircuits.TimeEvolution: TonePulse, _parameters, _with_parameters
import KronFreeCircuits.TimeEvolution: _pull

_pull(f::TonePulse, free, ts, d) = ForwardDiff.gradient(x -> dot(d, _with_parameters(f, free, x).(ts)), _parameters(f, free))

end # module

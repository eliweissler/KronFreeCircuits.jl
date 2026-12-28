# The derivatives of a `TonePulse` along its parameters and of a gate loss. ForwardDiff loads with QuantumToolbox.
module KronFreeCircuitsForwardDiffExt

using LinearAlgebra: dot
using ForwardDiff: ForwardDiff
using KronFreeCircuits.TimeEvolution: TonePulse, GateLoss, _parameters, _with_parameters, _value
import KronFreeCircuits.TimeEvolution: _pull, _gate_cotangent

_pull(f::TonePulse, free, ts, d) = ForwardDiff.gradient(x -> dot(d, _with_parameters(f, free, x).(ts)), _parameters(f, free))

function _gate_cotangent(loss::GateLoss, M::Matrix{ComplexF64})
    J = _value(loss, M)
    d = ForwardDiff.gradient(x -> _value(loss, complex.(x[:, :, 1], x[:, :, 2])), cat(real(M), imag(M); dims=3))
    B = complex.(d[:, :, 1], d[:, :, 2])
    loss.correction isa Function && !(isfinite(J) && all(isfinite, B)) && throw(ArgumentError(
        "the gate loss or its derivative is not finite. Its correction may read the phase of a matrix element that is " *
        "zero. Start from a pulse that already does part of the gate"))
    return J, B
end

end # module

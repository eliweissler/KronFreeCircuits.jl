# The derivatives of a `TonePulse` along its parameters and of a gate loss. ForwardDiff loads with QuantumToolbox.
module KronFreeCircuitsForwardDiffExt

using LinearAlgebra: I, dot, tr
using ForwardDiff: ForwardDiff
using KronFreeCircuits.TimeEvolution: TonePulse, GateLoss, _parameters, _with_parameters, _value, _no_phase, _correction,
                                      _hermitian_basis, _main_kraus, _choi, _reorder, _kraus, _pull_kraus
import KronFreeCircuits.TimeEvolution: _pull, _gate_cotangent

_pull(f::TonePulse, free, ts, d) = ForwardDiff.gradient(x -> dot(d, _with_parameters(f, free, x).(ts)), _parameters(f, free))

function _gate_cotangent(loss::GateLoss, M::Matrix{ComplexF64})
    J = _value(loss, M); B = _cotangent(M -> _value(loss, M), M)
    loss.correction isa Function && !(isfinite(J) && all(isfinite, B)) && _no_phase()
    return J, B
end

# ∂f/∂Re M + i ∂f/∂Im M of a real function f of a complex matrix. The callers have the value on plain numbers already, so a method that is
# missing here is missing for dual numbers.
function _cotangent(f, M)
    d = try ForwardDiff.gradient(x -> f(complex.(x[:, :, 1], x[:, :, 2])), cat(real(M), imag(M); dims=3)) catch e
        e isa MethodError || rethrow()
        throw(ArgumentError("the correction of the gate loss does not take the dual numbers of ForwardDiff, which its derivative needs. " *
            "$(e.f) has no method for them. The function must accept complex matrices of any number type"))
    end
    return complex.(d[:, :, 1], d[:, :, 2])
end

# For a noisy gate J = 1 − (w† C w + Σ_k tr(B_k) tr(R_k)) / (d(d+1)), with the Choi matrix C of R and w = vec(correction† target). At a
# fixed w this is linear in R. A correction function changes w through the matrix K that it reads, and ForwardDiff goes through it alone.
function _gate_cotangent(loss::GateLoss, R::Array{ComplexF64,3})
    J = _value(loss, R); d = size(R, 1)
    w(K) = vec(_correction(loss, K)' * loss.target)                        # a constant correction does not look at K
    K = loss.correction isa Function ? _main_kraus(R) : nothing
    dC = w(K) * w(K)'                                                      # the cotangent of w† C w along C
    if K !== nothing
        Cw = _choi(R) * w(K)
        dC += _pull_kraus(_kraus(R)..., vec(_cotangent(K -> 2real(dot(w(K), Cw)), K)))
        all(isfinite, dC) || _no_phase()
    end
    S = _reorder(dC)                                                       # takes B_k to the same along R_k
    return J, stack(-(reshape(S * vec(B), d, d) + tr(B) * I) / (d * (d + 1)) for B in _hermitian_basis(d))
end

end # module

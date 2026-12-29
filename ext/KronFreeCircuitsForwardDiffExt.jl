# The derivatives of a `TonePulse` along its parameters and of a gate loss. ForwardDiff loads with QuantumToolbox.
module KronFreeCircuitsForwardDiffExt

using LinearAlgebra: Hermitian, dot, eigen
using ForwardDiff: ForwardDiff
using KronFreeCircuits.TimeEvolution: TonePulse, GateLoss, _parameters, _with_parameters, _value, _no_phase, _choi
import KronFreeCircuits.TimeEvolution: _pull, _gate_cotangent, _main_kraus

_pull(f::TonePulse, free, ts, d) = ForwardDiff.gradient(x -> dot(d, _with_parameters(f, free, x).(ts)), _parameters(f, free))

function _gate_cotangent(loss::GateLoss, M::Array{ComplexF64,N}) where {N}
    J = _value(loss, M)
    joined(x) = complex.(selectdim(x, N + 1, 1), selectdim(x, N + 1, 2))
    B = joined(ForwardDiff.gradient(x -> _value(loss, joined(x)), cat(real(M), imag(M); dims=N + 1)))
    loss.correction isa Function && !(isfinite(J) && all(isfinite, B)) && _no_phase()
    return J, B
end

# `eigen` takes no dual numbers, so the leading eigenvector v comes from the values. A change dC of the Choi matrix adds
# Σ_k v_k ⟨v_k|dC|v⟩ / (λ₁ − λ_k) over the other eigenvectors, a sum that is zero in the value, and ⟨v|dC|v⟩ to λ₁.
function _main_kraus(R::AbstractArray{<:Complex{<:ForwardDiff.Dual}})
    C = _choi(R)
    λ, V = eigen(Hermitian(map(z -> complex(ForwardDiff.value(real(z)), ForwardDiff.value(imag(z))), C)))
    v, others = V[:, end], V[:, 1:end-1]; Cv = C * v
    return reshape(sqrt(real(dot(v, Cv))) * (v + others * ((others' * Cv) ./ (λ[end] .- λ[1:end-1]))), size(R, 1), :)
end

end # module

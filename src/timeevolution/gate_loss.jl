# The unitary matrix of the gate, the logical states in the order of its rows, and I, a matrix or a function of the gate.
struct GateLoss{M<:AbstractMatrix,L<:AbstractVector,C}
    target::M
    labels::L
    correction::C
end

"""
    gate_loss(target, labels; correction=I)

The average gate infidelity as a loss for [`evolution_gradient`](@ref) and [`optimize_pulse`](@ref), one minus
[`average_gate_fidelity`](@ref). Leakage counts as an error. No start states are needed, since the loss makes them from
the labels.

- `target` is the unitary matrix of the gate on the logical states.
- `labels` lists the logical states as in [`logical_channel`](@ref), one for each row of `target` and in the same order.
- `correction` is a unitary matrix applied after the gate, or a function that takes the gate and returns this matrix. It is
  unitary at every noise level, since that is what a correction can be physically. The function gets the `d×d` block of
  the evolution on the `d` logical states. This block is not unitary when there is leakage, and the function must return
  a unitary matrix for it all the same. The derivative goes through it. ForwardDiff takes this derivative, so the
  function must accept complex matrices of any number type.

With `noise=:master` the function gets the main Kraus operator of the noisy gate, the one with the largest weight. This is a
`d×d` matrix like the block above, and without noise it is that block. Only its phase as a whole has no meaning. This phase
may turn the correction as a whole and must not change it in any other way. The function of the example below is fine. One
that takes out the phase of a single matrix element, and not that of the others, throws an error. Take the angle of a ratio
or a product of elements and do not average angles, since each angle jumps by 2π at a phase of its own.

An X gate on the first of two qubits needs only the right populations if a rotation about Z after it is done in software.
The correction then takes out the phases that the gate has at that moment.

```julia
X = [0 1; 1 0]
phases(U) = Diagonal(cis.(-angle.(diag(U * X'))))          # the best rotation about Z after the gate U
loss = gate_loss(X, [(1, 1), (2, 1)]; correction=phases)
r = evolution_gradient(loss, sys, [(:phi_1, nport()) => pulse], T)
```

A phase has no derivative where its matrix element is zero, as for a pulse that moves nothing. `evolution_gradient` then
throws an error. Start from a pulse that already does part of the gate.

A target or a constant correction that is not unitary throws an error, and so does a number of labels that does not fit
the target.
"""
function gate_loss(target::AbstractMatrix, labels::AbstractVector; correction=I)
    _, d = _corrected_target(target, correction isa Function ? I : correction)              # both must be unitary
    length(labels) == d || throw(ArgumentError(
        "labels has $(length(labels)) label(s) and the target acts on $d states. Give one label for each row of the target"))
    return GateLoss(target, labels, correction)
end

_value(loss::GateLoss, U::AbstractMatrix) = 1 - average_gate_fidelity(U, loss.target; correction=_correction(loss, U))

# The same for a noisy gate. R[:, :, k] is the d×d block of the final density that started from the k-th matrix of
# _hermitian_basis(d). A correction function gets the main Kraus operator K.
function _value(loss::GateLoss, R::AbstractArray{<:Number,3})
    loss.correction isa Function || return 1 - average_gate_fidelity(_channel(R), loss.target; loss.correction)
    K = _main_kraus(R); correction = _correction(loss, K)
    J = 1 - average_gate_fidelity(_channel(R), loss.target; correction)                    # throws if it is not unitary
    # The phase of K has no meaning. A function that averages angles goes wrong at some phases alone, so the test takes many. None of
    # them is a rational part of a turn, where a power of the phase would hide.
    d = size(loss.target, 1); W = correction' * loss.target
    all(φ -> abs(abs(dot(_correction(loss, cis(φ) * K)' * loss.target, W)) - d) <= 1e-6, 0.5:0.5:6) || throw(ArgumentError(
        "the correction of the gate loss depends on the phase of the whole gate, which has no meaning for a noisy gate. This " *
        "phase may change the correction by a phase as a whole and by nothing else. Take the angle of a ratio or a product of " *
        "matrix elements and do not average angles. If the function reads the phase of a matrix element that is zero, start from " *
        "a pulse that already does part of the gate"))
    return J
end

# Whether the loss sees the phases that the logical states have among each other. Those mean nothing in a complex node. With other ones
# D the gate U is D'UD. One gate without any symmetry tells. A correction that fails there counts as one that sees nothing.
function _sees_phases(loss)
    d = size(loss.target, 1); D = Diagonal(cis.((1:d) .^ 2)); U = Matrix(qr([cis(i * j^2) / (i + j) for i in 1:d, j in 1:d]).Q)
    try
        return abs(_value(loss, D' * U * D) - _value(loss, U)) > 1e-6
    catch
        return false
    end
end

function _correction(loss, gate)
    loss.correction isa Function || return loss.correction
    correction = loss.correction(gate); _check_correction(correction, size(loss.target, 1), " from the function")
    all(isfinite, correction' * loss.target) || _no_phase()
    return correction
end
@noinline _no_phase() = throw(ArgumentError("the correction of the gate loss or its derivative is not finite. It may read " *
    "the phase of a matrix element that is zero. Start from a pulse that already does part of the gate"))

# The Kraus operator with the largest weight, √λ₁ times the leading eigenvector of the Choi matrix
_main_kraus(R) = ((λ, V) = _kraus(R); reshape(sqrt(λ[end]) * V[:, end], size(R, 1), :))

# The weights λ of the Kraus operators √λ_k V[:, k], the largest last. The phase of an operator is arbitrary. In the last one the first
# large entry is made positive, so equal gates give equal matrices also where several entries have the same size.
function _kraus(R)
    λ, V = eigen(Hermitian(_choi(R))); v = view(V, :, length(λ))
    length(λ) > 1 && λ[end] - λ[end-1] <= 1e-8λ[end] && throw(ArgumentError(
        "the noisy gate has no single main part, since its two largest Kraus operators have the same weight. So the function in " *
        "correction has nothing to read. A constant matrix as the correction works"))
    v .*= cis(-angle(v[findfirst(>=(maximum(abs, v) / 2), abs.(v))]))
    return λ, V
end

# For K = √λ₁ v, the last operator of _kraus, a change dC of the Choi matrix gives
#     dK = ⟨v|dC|v⟩ v / 2√λ₁ + √λ₁ Σ_k v_k ⟨v_k|dC|v⟩ / (λ₁ − λ_k)     over the other eigenvectors v_k
# and a phase that no correction sees. This takes the cotangent y along K back to the one along C.
function _pull_kraus(λ, V, y)
    v = V[:, end]; λ₁ = λ[end]
    z = V * ([sqrt(λ₁) ./ (λ₁ .- λ[1:end-1]); 1 / 2sqrt(λ₁)] .* (V' * y))
    return (z * v' + v * z') / 2
end

# Σ_k vec(K_k) vec(K_k)' over the Kraus operators, which is the matrix of the map with its indices in another order
_choi(R) = (C = _reorder(_map_matrix(R)); (C + C') / 2)                    # R is Hermitian up to the error of the solver
_reorder(S) = (d = isqrt(size(S, 1)); reshape(permutedims(reshape(S, d, d, d, d), (1, 3, 2, 4)), d^2, d^2))      # its own inverse

# The value of the loss for the block M of an evolution, or for the blocks R of a noisy one, and its cotangent
# ∂J/∂Re M + i ∂J/∂Im M. The method is in the ForwardDiff extension, which loads with QuantumToolbox.
function _gate_cotangent end
const _FORWARDDIFF_HINT = "load ForwardDiff for the derivatives of gate_loss and TonePulse (`using ForwardDiff`)"

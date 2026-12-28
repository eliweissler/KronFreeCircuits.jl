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
- `correction` is a unitary matrix applied after the gate, or a function that takes the gate and returns this matrix. The
  function gets the `d×d` block of the evolution on the `d` logical states. This block is not unitary when there is
  leakage, and the function must return a unitary matrix for it all the same. The derivative goes through it. ForwardDiff
  takes this derivative, so the function must accept complex matrices of any number type.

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

function _value(loss::GateLoss, gate)
    loss.correction isa Function || return 1 - average_gate_fidelity(gate, loss.target; loss.correction)
    correction = loss.correction(gate)
    all(isfinite, correction' * loss.target) || _no_phase()
    return 1 - average_gate_fidelity(gate, loss.target; correction)
end
@noinline _no_phase() = throw(ArgumentError("the correction of the gate loss or its derivative is not finite. It may read " *
    "the phase of a matrix element that is zero. Start from a pulse that already does part of the gate"))

# The value of the loss for the block M of an evolution and its cotangent ∂J/∂Re M + i ∂J/∂Im M. The method is in the
# ForwardDiff extension, which loads with QuantumToolbox.
function _gate_cotangent end
const _FORWARDDIFF_HINT = "load ForwardDiff for the derivatives of gate_loss and TonePulse (`using ForwardDiff`)"

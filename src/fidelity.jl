"""
    average_gate_fidelity(gate, target; correction=I)

The fidelity of `gate` with the unitary matrix `target`, averaged uniformly over all pure input states. It follows
Pedersen, Møller and Mølmer, "Fidelity of quantum operations", Phys. Lett. A 367, 47 (2007),
[arXiv:quant-ph/0701138](https://arxiv.org/abs/quant-ph/0701138), Eq. (5),

`F = [Σ_k tr(M_k† M_k) + Σ_k |tr(M_k)|²] / (d(d+1))`, with `M_k = target† * correction * G_k`

for a gate with Kraus operators `G_k` on `d` states. A unitary gate has a single `G_k`.

`gate` takes one of three forms.
- A `d×d` matrix is the evolution on the states that `target` acts on.
- A vector of `d×d` matrices holds the Kraus operators `G_k`.
- A function takes a `d×d` input matrix `ρ` and returns the `d×d` output, for example from a master equation solve. It
  must be linear. It is called `d²` times, on Hermitian matrices that need not be density matrices, so it works with
  [`drive_liouvillian`](@ref).

Leakage counts as an error. If the evolution has more than `d` states, start in the `d` states of the target and pass
only their block of the result, without normalizing it. The population missing from the block lowers the fidelity.

`correction` is a `d×d` unitary matrix applied after the gate, the same for every input and every Kraus operator. Use it
for operations you would undo or track in software, such as single-qubit phases.

```julia
average_gate_fidelity(U, target)                    # U = V[idx, idx], the block of a larger evolution V
average_gate_fidelity(U, target; correction=Z)      # the fidelity of Z * U
```

A target or correction that is not unitary, or a gate of the wrong size, throws an error.
"""
function average_gate_fidelity(gate::AbstractMatrix, target::AbstractMatrix; correction=I)
    return average_gate_fidelity([gate], target; correction)
end

function average_gate_fidelity(kraus::AbstractVector, target::AbstractMatrix; correction=I)
    isempty(kraus) && throw(ArgumentError("there are no Kraus operators"))
    W, d = _corrected_target(target, correction)
    total = sum(kraus) do G
        _check_block(G, d)
        sum(abs2, G) + abs2(dot(W, G))
    end
    return total / (d * (d + 1))
end

# Σ_k |tr(W† G_k)|² = Σ_B tr((W B W†)† G(B)) over any orthonormal basis of the d×d matrices, here a Hermitian one.
function average_gate_fidelity(channel, target::AbstractMatrix; correction=I)
    W, d = _corrected_target(target, correction)
    total = 0.0
    for i in 1:d, j in 1:d
        B = zeros(ComplexF64, d, d)
        i == j ? (B[i, i] = 1) : i < j ? (B[i, j] = B[j, i] = 1 / √2) : (B[i, j] = im / √2; B[j, i] = -im / √2)
        out = channel(B)
        _check_block(out, d)
        total += real(dot(W * B * W', out)) + (i == j ? real(tr(out)) : 0.0)
    end
    return total / (d * (d + 1))
end

# correction† * target, which the gate itself is compared with
function _corrected_target(target, correction)
    d = LinearAlgebra.checksquare(target)
    norm(target' * target - I) <= 1e-8 || throw(ArgumentError("the target must be unitary"))
    W = correction' * target
    size(W) == (d, d) && norm(W' * W - I) <= 1e-8 || throw(ArgumentError("the correction must be a $d×$d unitary matrix"))
    return W, d
end

_check_block(G, d) = size(G) == (d, d) || throw(DimensionMismatch(
    "the target acts on $d states, but the gate gives a matrix of size $(size(G)). Pass the block on the target's states"))

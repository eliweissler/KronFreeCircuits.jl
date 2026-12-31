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
- A function takes a `d×d` input matrix `ρ` and returns the `d×d` output. [`logical_channel`](@ref) makes one from a
  master equation. A function of your own must be linear. It is called `d²` times, on Hermitian matrices that need not
  be density matrices.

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
    total = sum(_hermitian_basis(d)) do B
        out = channel(B)
        _check_block(out, d)
        real(dot(W * B * W', out)) + real(tr(B)) * real(tr(out))   # tr(B) is 1 for |i⟩⟨i| and 0 for the others
    end
    return total / (d * (d + 1))
end

# d² Hermitian matrices, orthonormal under tr(A†B): |i⟩⟨i|, (|i⟩⟨j| + |j⟩⟨i|)/√2 and i(|i⟩⟨j| − |j⟩⟨i|)/√2.
function _hermitian_basis(d)
    return map(vec(collect(Iterators.product(1:d, 1:d)))) do (i, j)
        B = zeros(ComplexF64, d, d)
        i == j ? (B[i, i] = 1) : i < j ? (B[i, j] = B[j, i] = 1 / √2) : (B[i, j] = im / √2; B[j, i] = -im / √2)
        B
    end
end

# The map ρ -> d×d matrix that takes the k-th matrix of _hermitian_basis(d) to R[:, :, k]
function _channel(R)
    S = _map_matrix(R); d = size(R, 1)
    return function channel(ρ::AbstractMatrix)
        size(ρ) == (d, d) || throw(DimensionMismatch("the channel acts on $d logical states, got a matrix of size $(size(ρ))"))
        return reshape(S * vec(ρ), d, d)
    end
end
_map_matrix(R) = sum(vec(A) * vec(B)' for (A, B) in zip(eachslice(R; dims=3), _hermitian_basis(size(R, 1))))    # on vec(ρ)

# correction† * target, which the gate itself is compared with
function _corrected_target(target, correction)
    d = LinearAlgebra.checksquare(target)
    norm(target' * target - I) <= 1e-8 || throw(ArgumentError("the target must be unitary"))
    _check_correction(correction, d)
    W = correction' * target
    size(W) == (d, d) && norm(W' * W - I) <= 1e-8 || throw(ArgumentError("the correction must be a $d×$d unitary matrix"))
    return W, d
end

# A matrix of another size would fail in the product with the target. `from` says where it comes from.
_check_correction(C, d, from="") = C isa AbstractArray && (size(C, 1), size(C, 2)) != (d, d) && throw(ArgumentError(
    "the correction must be a $d×$d unitary matrix, got one of size $(join(size(C), "×"))$from"))

_check_block(G, d) = size(G) == (d, d) || throw(DimensionMismatch(
    "the target acts on $d states, but the gate gives a matrix of size $(size(G)). Pass the block on the target's states"))

"""
    logical_channel(sys, L, frame, labels, T, node=root; shortest_feature, threads, stack, kwargs...) -> channel
    logical_channel(sys, H, frame, labels, T, node=root; shortest_feature, threads, stack, kwargs...) -> U

What an evolution from time 0 to `T` (in ns) does to a few logical states, ready for [`average_gate_fidelity`](@ref).

`labels` lists the logical states by their bare labels, such as `[(1, 1), (1, 2), (2, 1), (2, 2)]` for two qubits, or
by their numbers among the kept states, such as `[1, 2]` for a circuit that is a single leaf. A bare label stands for the
dressed state that [`dressed_index`](@ref) assigns to it, whatever the basis of the solve. Their order is
the order of the rows and columns of the result, which is in the lab frame. With `d` labels

- `L` and `frame` from [`drive_liouvillian`](@ref) give a function `channel(ρ)`, which takes a `d×d` matrix to the
  `d×d` block of the final state. The evolution runs here, once, and calling `channel` afterwards costs nothing. Any
  input matrix is allowed, also one that is not Hermitian.
- `H` and `frame` from [`drive_hamiltonian`](@ref) give the `d×d` block `U` of the propagator.

Population that leaves the logical states is missing from the result, which is how leakage enters the fidelity.

```julia
L, frame = drive_liouvillian(sys, drives; basis=:bare, jumps=[t1 => R])
channel = logical_channel(sys, L, frame, [(1, 1), (1, 2), (2, 1), (2, 2)], T)
average_gate_fidelity(channel, target; correction)
```

The start states, `d²` densities for `L` and `d` kets for `H`, go through [`evolve_states`](@ref), which takes the
keywords, `shortest_feature` for short pulses among them. By default they evolve one per Julia thread on the CPU and in one stacked solve on a GPU, and `threads` and
`stack` change that. A bare `H` must be built with `batch=true` for a stack. `reltol`, `abstol` and other keywords of
QuantumToolbox's `mesolve` or `sesolve` go there too.

Pass the `node` that `L` or `H` was built for if it is not the root.

Two labels that stand for the same dressed state, or a frame that came with another kind of object, throw an
`ArgumentError`.

Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function logical_channel end

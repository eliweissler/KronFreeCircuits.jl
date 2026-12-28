# The evolution cut to a few dressed states (docstring in src/timeevolution/fidelity.jl), from the final states of
# `evolve_states`.

function logical_channel(sys::System, L::AbstractQuantumObject, frame::Frame, labels::AbstractVector, T::Real,
                         node::Node=sys.root.node; kwargs...)
    _check_node(sys, node)
    issuper(L) == frame.density || throw(ArgumentError("the frame does not belong to this object. Pass the pair that " *
        "drive_liouvillian or drive_hamiltonian returned"))
    N = issuper(L) ? isqrt(size(L.data, 1)) : size(L.data, 1)
    W = _logical_states(sys, node, frame, labels, N)
    d = size(W, 2)
    lab(ψ) = to_lab(frame, Array(ψ.data), T; density=frame.density)
    if !issuper(L)
        ψs = evolve_states(L, [Qobj(W[:, k]; dims=N) for k in 1:d], T; kwargs...)
        return W' * reduce(hcat, lab.(ψs))
    end
    basis = TimeEvolution._hermitian_basis(d)
    ρs = evolve_states(L, [Qobj(W * B * W'; dims=N) for B in basis], T; kwargs...)
    S = sum(vec(W' * lab(ρ) * W) * vec(B)' for (ρ, B) in zip(ρs, basis))                   # the map on vec(ρ)
    return function channel(ρ::AbstractMatrix)
        size(ρ) == (d, d) || throw(DimensionMismatch("the channel acts on $d logical states, got a matrix of size $(size(ρ))"))
        return reshape(S * vec(ρ), d, d)
    end
end

# The dressed states of `labels`, as columns in the basis of the solve.
function _logical_states(sys, node, frame, labels, N)
    frame.basis === nothing && throw(ArgumentError("the frame has no basis. Pass the one that came with the object"))
    n = frame.basis === :dressed ? N : length(energies(sys, node))
    idx = _logical_indices(sys, node, labels, n)
    frame.basis === :dressed && return Matrix{ComplexF64}(I, N, N)[:, idx]
    V = eigenvectors(sys, node)
    size(V, 1) == N || throw(DimensionMismatch("the operator acts on $N states and the node has $(size(V, 1)) product states"))
    return Matrix{ComplexF64}(V[:, idx])
end

# The numbers of the dressed states of `labels` among the lowest n
function _logical_indices(sys, node, labels, n)
    isempty(labels) && throw(ArgumentError("there are no labels"))
    idx = [_label_index(sys, node, l, :dressed, n) for l in labels]
    allunique(idx) || throw(ArgumentError("two of the labels $labels stand for the same dressed state"))
    return idx
end

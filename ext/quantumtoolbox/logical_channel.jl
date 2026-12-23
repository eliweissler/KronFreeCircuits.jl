# The evolution cut to a few dressed states (docstring in src/fidelity.jl). All start states are the columns of one
# block, evolved as one state of the solver.

function logical_channel(sys::System, L::AbstractQuantumObject, frame::Frame, labels::AbstractVector, T::Real,
                         node::Node=sys.root.node; reltol=1e-8, abstol=1e-10, progress_bar=Val(false), kwargs...)
    _check_node(sys, node)
    issuper(L) == frame.density || throw(ArgumentError("the frame does not belong to this object. Pass the pair that " *
        "drive_liouvillian or drive_hamiltonian returned"))
    N = issuper(L) ? isqrt(size(L.data, 1)) : size(L.data, 1)
    W = _logical_states(sys, node, frame, labels, N)
    d = size(W, 2)
    options = (; reltol, abstol, progress_bar, kwargs...)
    if !issuper(L)
        L.data isa KronFreeSciMLOperator && !L.data.batch &&
            throw(ArgumentError("a bare Hamiltonian must be built with batch=true, since all logical states evolve at once"))
        ψ = Qobj(_beside(L, W); type=Operator(), dims=((N,), (d,)))
        ψT = sesolve(L, ψ, [0.0, T]; options...).states[end]
        return W' * Array(to_lab(frame, ψT, T; density=false).data)
    end
    basis = KronFreeCircuits._hermitian_basis(d)
    ρ = Qobj(_beside(L, reduce(hcat, [vec(W * B * W') for B in basis])); type=SuperOperator(),
             dims=QuantumToolbox.Dimensions(_liouville_space(N), _liouville_space(d)))
    ρT = Array(mesolve(L, ρ, [0.0, T]; options...).states[end].data)
    S = sum(enumerate(basis)) do (k, B)                                                    # the map on vec(ρ)
        vec(W' * to_lab(frame, reshape(ρT[:, k], N, N), T) * W) * vec(B)'
    end
    return function channel(ρ::AbstractMatrix)
        size(ρ) == (d, d) || throw(DimensionMismatch("the channel acts on $d logical states, got a matrix of size $(size(ρ))"))
        return reshape(S * vec(ρ), d, d)
    end
end

# X on the device of the object
_beside(L, X) = L.data isa KronFreeSciMLOperator && !_on_host(_op_storage(L.data.op)) ?
                copyto!(similar(_op_storage(L.data.op), ComplexF64, size(X)), X) : X

# The dressed states of `labels`, as columns in the basis of the solve.
function _logical_states(sys, node, frame, labels, N)
    isempty(labels) && throw(ArgumentError("there are no labels"))
    frame.basis === nothing && throw(ArgumentError("the frame has no basis. Pass the one that came with the object"))
    n = frame.basis === :dressed ? N : length(energies(sys, node))
    idx = [_label_index(sys, node, Tuple(l), :dressed, n) for l in labels]
    allunique(idx) || throw(ArgumentError("two of the labels $labels stand for the same dressed state"))
    frame.basis === :dressed && return Matrix{ComplexF64}(I, N, N)[:, idx]
    V = eigenvectors(sys, node)
    size(V, 1) == N || throw(DimensionMismatch("the operator acts on $N states and the node has $(size(V, 1)) product states"))
    return Matrix{ComplexF64}(V[:, idx])
end

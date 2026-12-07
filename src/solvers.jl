using KrylovKit: KrylovKit
using LinearSolve: LinearSolve

"""
    Solver

The abstract type of node eigensolvers. The built-in ones are [`Auto`](@ref) (the default), `Dense`, `Lanczos`, `LOBPCG`,
`ShiftInvert` and `ChebyshevFilter`. The contract below is what a user-defined
solver implements, and a user solver needs only `solve`.

- `KronFreeCircuits.solve(s, H, m; X0=nothing) -> (E, V)` returns the lowest `m` eigenpairs of the Hermitian
  operator `H::KronFreeOperator`, with `E::Vector{Float64}` ascending and `V::Matrix{eltype(H)}` on the host
  (`size(H, 1) × m`, orthonormal columns, `V[:, j]` the eigenvector of `E[j]`). Every true residual
  `‖H V[:, j] − E[j] V[:, j]‖` must be below the solver's tolerance, checked with `H` itself before
  returning (an inner Krylov tolerance is not an acceptance criterion). `materialize` calls
  `solve(s, H, m)` for every solver except `LOBPCG`, which receives the previous block (`nothing` or
  `m` columns) as `X0`. A user solver may accept `X0=nothing` but need not.
- `KronFreeCircuits.storage(s)` (optional, default `Array`) returns the array type `materialize` builds `H`
  on. A device solver returns its device array type, and still returns `E` and `V` on the host.
- `KronFreeCircuits.resolve(s, info)` (optional, default `s`) returns the solver that actually runs, given
  `info = (; isleaf, dims, m)`. This is how [`Auto`](@ref) picks a solver by node shape.

`H` is real (`eltype(H) <: Real`) at a node that is real by structure, so a user solver must accept real operators and return real `V` for them.

`H` provides `mul!(Y, H, X)` and `H * X` on vectors and blocks of any width on `storage(s)`, and
`size(H)` and `eltype(H)`. On the host it also provides, computed when asked for and memoized on the operator,
`diagonal(H)`, `sparse(H; maxnnz)` (from SparseArrays), `gershgorin_bound(H)`,
`separable_eigenbases(H)` and `product_seed(H, k)`. On `Array` storage `Matrix(H)` forms the dense matrix.
A node with `compute == 0` (all eigenpairs) accepts only a solver that is, or resolves to, `Dense`.
The `Node` constructor exempts only `Auto` from this check, so a user solver with a custom `resolve`
that resolves to `Dense` must set `compute` explicitly.
"""
Solver

"""
    solve(solver, H, m) -> (vals::Vector{Float64}, vecs::Matrix{eltype(H)})

Eigenpairs of the Hermitian operator `H`, ascending.
`Dense` returns the lowest `m` pairs, or all when `m == 0` or `m >= size(H, 1)`.
`Lanczos`, `LOBPCG` and `ShiftInvert` return the lowest `m` (`ShiftInvert` with an interior `shift` returns the `m` nearest it).
See [`Solver`](@ref) for the contract a user-defined solver implements.
"""
function solve end

function solve(::Dense, H::KronFreeOperator, m::Int)
    m >= 0 || throw(ArgumentError("Dense requires m >= 0, got $m"))
    n = size(H, 1)
    A = Hermitian(Matrix(H))
    F = 0 < m < n ? eigen!(A, 1:m) : eigen!(A)
    return Vector{Float64}(F.values), Matrix{eltype(H)}(F.vectors)
end

# The column norms of `A`, as a real 1 × size(A, 2) array on `A`'s storage.
_colnorms(A::AbstractMatrix) = sqrt.(sum(abs2, A; dims=1))

# A small host array `M` (any wrapper: view, reshape, triangular) copied densely onto the storage of `like`.
_to_storage(like::AbstractArray, M::AbstractArray) = copyto!(similar(like, eltype(M), size(M)), Array(M))

"""
    _worst_true_residual(H, E, V) -> (worst, j)

The largest true residual norm `‖H v_j − E_j v_j‖` over the columns of `V` and its column, with a
fresh application of the package operator `H`. `V` lives on `H`'s storage and `E` is a host vector.
Shared acceptance check of the iterative solvers (each raises its own error).
"""
function _worst_true_residual(H::KronFreeOperator, E::AbstractVector, V::AbstractMatrix)
    R = H * V
    R .-= V .* _to_storage(V, reshape(E, 1, :))
    return findmax(vec(Array(_colnorms(R))))
end

# The roundoff floor of the true-residual acceptance shared by the leaf solvers `ShiftInvert` and `ChebyshevFilter`,
# alternatives for the same node: a pair is accepted when its residual is at most max(tol, floor). A backward-stable
# solve leaves residuals of a few eps·‖H‖ (Dense measured 0.4 to 5.4 eps·‖H‖ on stiff leaves), so tol is never asked
# below 10 eps·‖H‖, with ‖H‖ taken as max(|gershgorin_bound(H)|, |E₁|) and E₁ the lowest computed energy.
_residual_floor(hbound::Real, E1::Real) = 10 * eps(float(typeof(hbound))) * max(abs(hbound), abs(E1))

# Above this product dimension a Dense node is slow and memory-hungry (16 n² bytes); LOBPCG is advised at a branch, Lanczos or a warm-started LOBPCG at a stiff leaf.
const _DENSE_WARN_DIM = 10_000
_dense_too_large(solver::Solver, n::Integer) = solver isa Dense && n > _DENSE_WARN_DIM

solve(s::Lanczos, H::KronFreeOperator, m::Int) = lanczos_solve(s, H, m)[1:2]

# `solve(::Lanczos)` plus KrylovKit's `ConvergenceInfo` (`numops` operator applications, `numiter` restarts), for
# `node_timings`. The eigenvectors are copied once into the returned host matrix, in energy order.
function lanczos_solve(s::Lanczos, H::KronFreeOperator, m::Int)
    n = size(H, 1)
    m >= 1 || throw(ArgumentError("Lanczos requires m >= 1, got $m"))
    m <= n || throw(ArgumentError("Lanczos: m = $m exceeds the operator dimension $n"))
    if s.on !== Array && Base.get_extension(KronFreeCircuits, :KronFreeCircuitsCUDAExt) === nothing
        throw(ArgumentError("Lanczos(on=$(s.on)) needs `using CUDA, cuTENSOR` so the KronFreeCircuits CUDA extension loads"))
    end
    krylovdim = max(2m + 10, s.krylovdim)
    H = _on_storage(H, s.on; capacity=max(1, _block_capacity(H)))   # the operator lives with the Krylov vectors
    vals, vecs, info = KrylovKit.eigsolve(v -> H * v, adapt(s.on, randn(eltype(H), n)), m, :SR;
                                          ishermitian=true, tol=s.tol, krylovdim=krylovdim,
                                          maxiter=s.maxiter, verbosity=s.verbosity)
    length(vals) >= m && info.converged >= m ||
        error("Lanczos: only $(info.converged) of $m eigenpairs converged (normres = $(info.normres))")
    E = real.(vals[1:m])
    p = sortperm(E)
    V = Matrix{eltype(H)}(undef, n, m)
    for (j, i) in enumerate(p)
        copyto!(view(V, :, j), Array(vecs[i]))                       # host matrix from either storage (a device vector comes over whole)
    end
    return Vector{Float64}(E[p]), V, info
end

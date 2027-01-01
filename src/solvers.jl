using KrylovKit: KrylovKit
using LinearSolve: LinearSolve

"""
    Solver

The abstract type of node eigensolvers. The built-in ones are [`Auto`](@ref) (the default), `Dense`, `Lanczos`,
`LOBPCG`, `ShiftInvert` and `ChebyshevFilter`. A user-defined solver implements the contract below, of which only
`solve` is required. See [Extending](../extending.md).

- `KronFreeCircuits.solve(s, H, m; X0=nothing) -> (E, V)` returns the lowest `m` eigenpairs of the Hermitian operator
  `H::KronFreeOperator`, with `E::Vector{Float64}` ascending and `V::Matrix{eltype(H)}` on the host (`size(H, 1) × m`,
  orthonormal columns, `V[:, j]` the eigenvector of `E[j]`). Every true residual `‖H V[:, j] − E[j] V[:, j]‖` must be
  below the solver's tolerance. `materialize` does not check this, so a solver should check it with `H` itself before
  returning. `materialize` calls `solve(s, H, m)` for every solver except `LOBPCG`, which receives the previous block
  (`nothing` or `m` columns) as `X0`. A user solver may accept `X0=nothing` but need not.
- `KronFreeCircuits.storage(s)` (optional, default `Array`) returns the array type `materialize` builds `H` on. A
  device solver returns its device array type, and still returns `E` and `V` on the host.
- `KronFreeCircuits.resolve(s, info)` (optional, default `s`) returns the solver that actually runs, given
  `info = (; isleaf, dims, m)`. This is how [`Auto`](@ref) picks a solver by node shape.

`H` is real (`eltype(H) <: Real`) at a node that is real by structure, so a user solver must accept real operators
and return real `V` for them. `H` provides `mul!(Y, H, X)` and `H * X` on vectors and blocks on `storage(s)`,
`size(H)` and `eltype(H)`. On the host it also provides, memoized, `diagonal(H)`, `sparse(H; maxnnz)` (from
SparseArrays), `gershgorin_bound(H)`, `separable_eigenbases(H)` and `product_seed(H, k)`, and on `Array` storage
`Matrix(H)` forms the dense matrix.

A node with `compute == 0` (all eigenpairs) accepts only a solver that is, or resolves to, `Dense`. The `Node`
constructor exempts only `Auto` from this check, so a user solver with a custom `resolve` that resolves to `Dense`
must set `compute` explicitly.
"""
abstract type Solver end

"""
    Dense()

Full diagonalization of the dense product-space matrix. It resolves degenerate levels, can return every eigenpair
(`compute = 0`), and warns above 10 000 states.
"""
struct Dense <: Solver end

"""
    Lanczos(; tol=1e-10, krylovdim=0, maxiter=1000, verbosity=0, on=Array)

KrylovKit's single-vector Krylov solver. `krylovdim == 0` lets the solver choose.
`maxiter` bounds the restarts (grid Hamiltonians are stiff and can need several hundred) and `verbosity` is passed to KrylovKit (0 is silent).
`on` is the array storage the operator and the Krylov vectors live on (`Array`, or a device array type such as
`CuArray` with `using CUDA, cuTENSOR`). The eigenpairs are returned as host arrays either way.
A single-vector Krylov space can miss copies of a repeated eigenvalue. Use `LOBPCG` or `Dense` where exact degeneracies are expected.
"""
Base.@kwdef struct Lanczos <: Solver
    tol::Float64 = 1e-10
    krylovdim::Int = 0
    maxiter::Int = 1000
    verbosity::Int = 0
    on::Any = Array
end
Lanczos(tol, krylovdim, maxiter, verbosity) = Lanczos(tol, krylovdim, maxiter, verbosity, Array)

# `dense_cutoff = 1000` is the most conservative crossover between Dense and the iterative solvers measured on a
# transmon leaf and on the other leaf shapes.
"""
    Auto(; dense_cutoff=1000, on=Array)

The default solver of every [`Node`](@ref). It picks a solver for the node at materialization, from the node's kind,
product dimension and storage.

- `Dense()` when the product dimension `N` is at most `dense_cutoff`, or when `0 < compute` and `N < 3 compute + 5`,
  where the block solvers are unreliable (a node whose children kept their states by an energy window can be small
  without notice).
- Otherwise, at a single-mode leaf (one basis child), `ShiftInvert()` on the host, whatever `on` is. The parent copies
  the kept result onto its own storage.
- Otherwise, at a coupled leaf (two or more basis children), `ChebyshevFilter(on=on)`, on the host or a device. Pass
  `ShiftInvert()` explicitly on the CPU when the inertia certificate matters, or on a fine phase grid where
  Chebyshev's residuals stall.
- Otherwise, at a branch, `LOBPCG(preconditioner=:ritz, seed=:product, on=on)`.

The resolved solvers take their default settings, and an explicit solver always wins. `compute == 0` (all
eigenpairs) is valid only for a node that resolves to `Dense`, and otherwise `materialize` raises an `ArgumentError`
naming the resolved solver. Any `Dense` that runs above 10 000 states warns, explicit or resolved (e.g.
`Auto(dense_cutoff=20000)` on a 15 000-state node). See [Solvers](../manual/solvers.md).
"""
Base.@kwdef struct Auto <: Solver
    dense_cutoff::Int = 1000
    on::Any = Array
    function Auto(dense_cutoff::Integer, on)
        dense_cutoff >= 0 || throw(ArgumentError("Auto: dense_cutoff must be nonnegative, got $dense_cutoff"))
        return new(dense_cutoff, on)
    end
end

# The array storage a solver's block lives on.
storage(::Solver) = Array
storage(s::Lanczos) = s.on
storage(a::Auto) = a.on

"""
    resolve(solver, info) -> Solver

The solver that diagonalizes a node, given its `solver` field and `info = (; isleaf, dims, m)`,
which holds whether all its children are bases, its product dimensions, and the number of eigenpairs requested.
Every solver resolves to itself. [`Auto`](@ref) resolves by the node's shape (see its docstring).
`materialize` resolves each node once, before building its operator, and builds the operator's
storage and scratch from the resolved solver.
"""
resolve(s::Solver, info) = s
function resolve(a::Auto, info)
    N = prod(info.dims)
    N <= a.dense_cutoff && return Dense()
    # A request for 0 < m pairs that the block solvers cannot serve (they need N ≥ 3m + 5) resolves to Dense; `compute == 0`
    # (all pairs, m == N) keeps its own error below, so that a large node asking for everything stays explicit.
    get(info, :compute, info.m) != 0 && N < 3 * info.m + 5 && return Dense()
    # A single-mode leaf is banded, so its shifted factorization costs milliseconds, and ShiftInvert on the host beats
    # every device solver measured there, with a certificate of completeness. It runs on the host whatever `on` is, and the parent copies its result over.
    info.isleaf && length(info.dims) == 1 && return ShiftInvert()
    info.isleaf && return ChebyshevFilter(on=a.on)
    return LOBPCG(preconditioner=:ritz, seed=:product, on=a.on)
end

"""
    solve(solver, H, m) -> (vals::Vector{Float64}, vecs::Matrix{eltype(H)})

Eigenpairs of the Hermitian operator `H`, ascending.
`Dense` returns the lowest `m` pairs, or all when `m == 0` or `m >= size(H, 1)`.
`Lanczos`, `LOBPCG`, `ChebyshevFilter` and `ShiftInvert` return the lowest `m` (`ShiftInvert` with an interior `shift`
returns the `m` nearest it).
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

# Residual norms ‖HX_j − θ_j X_j‖ (host vector), with S scratch of X's size (it may be HX itself).
function _residual_norms!(S, X, HX, θ::AbstractVector)
    S .= HX .- X .* _to_storage(X, reshape(θ, 1, :))
    return vec(Array(_colnorms(S)))
end

# True residual norms of the pairs (E, V), with a fresh application of `H`.
_true_residuals(H, E::AbstractVector, V::AbstractMatrix) = (HV = mul!(similar(V), H, V); _residual_norms!(HV, V, HV, E))

# The roundoff floor of the true-residual acceptance shared by the leaf solvers `ShiftInvert` and `ChebyshevFilter`,
# alternatives for the same node: a pair is accepted when its residual is at most max(tol, floor). A backward-stable
# solve leaves residuals of a few eps·‖H‖ (Dense measured 0.4 to 5.4 eps·‖H‖ on stiff leaves), so tol is never asked
# below 10 eps·‖H‖, with ‖H‖ taken as max(|gershgorin_bound(H)|, |E₁|) and E₁ the lowest computed energy.
_residual_floor(hbound::Real, E1::Real) = 10 * eps(float(typeof(hbound))) * max(abs(hbound), abs(E1))
_accept_limit(s, floor::Real) = max(s.tol, floor)

# The last check of both solvers, on the true residuals `resid` of the pairs they return. `hint` ends the error message.
function _check_accepted(s, resid::AbstractVector, floor::Real, hint::String)
    name = nameof(typeof(s))
    worst, j = findmax(resid)
    worst <= _accept_limit(s, floor) ||
        error("$name: the true residual ‖H v − E v‖ = $worst of pair $j exceeds " *
              (floor > s.tol ? "the roundoff floor 10 eps‖H‖ = $floor (above tol = $(s.tol))" : "tol = $(s.tol)") * hint)
    worst > s.tol && @debug "$name: the true residual $worst of pair $j exceeds tol = $(s.tol) and is accepted " *
                            "at the roundoff floor 10 eps‖H‖ = $floor"
    return nothing
end

# The number of pairs `m` asked of the solver `name` on an operator of dimension `n`.
function _check_count(name, m::Int, n::Int)
    m >= 1 || throw(ArgumentError("$name requires m >= 1, got $m"))
    m <= n || throw(ArgumentError("$name: m = $m exceeds the operator dimension $n"))
    return nothing
end

# Device storage without the CUDA extension, where a solve would run on allocating fallback methods.
_check_storage(name, on) = on === Array || Base.get_extension(KronFreeCircuits, :KronFreeCircuitsCUDAExt) !== nothing ||
    throw(ArgumentError("$name(on=$on) needs `using CUDA, cuTENSOR` so the KronFreeCircuits CUDA extension loads; " *
                        "without it the device path falls back to allocating methods"))

# `H` on the storage `on` of the solver's vectors, with scratch for blocks of `w` columns.
function _solver_operator(H::KronFreeOperator, on, w::Int)
    H = _on_storage(H, on; capacity=max(w, _block_capacity(H)))
    return _block_capacity(H) < w ? with_block_capacity(H, w) : H
end

# Above this product dimension a Dense node is slow and memory-hungry (16 n² bytes). LOBPCG is advised at a branch,
# ChebyshevFilter or ShiftInvert at a leaf.
const _DENSE_WARN_DIM = 10_000
_dense_too_large(solver::Solver, n::Integer) = solver isa Dense && n > _DENSE_WARN_DIM

solve(s::Lanczos, H::KronFreeOperator, m::Int) = lanczos_solve(s, H, m)[1:2]

# `solve(::Lanczos)` plus KrylovKit's `ConvergenceInfo` (`numops` operator applications, `numiter` restarts), for
# `node_timings`. The eigenvectors are copied once into the returned host matrix, in energy order.
function lanczos_solve(s::Lanczos, H::KronFreeOperator, m::Int)
    n = size(H, 1)
    _check_count("Lanczos", m, n)
    _check_storage("Lanczos", s.on)
    krylovdim = max(2m + 10, s.krylovdim)
    H = _solver_operator(H, s.on, 1)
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

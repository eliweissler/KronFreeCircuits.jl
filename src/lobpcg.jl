# LOBPCG solver: LOBPCGEigensolver.lobpcg used through its public interface only
# (`lobpcg`, `precondprep!`, `ldiv!` and the `callback` keyword), with a fixed shifted
# Jacobi or an adaptive per-Ritz Jacobi preconditioner.
#
# Callback contract relied on (LOBPCGEigensolver 0.1.4, `lobpcg_impl.jl`): each iteration calls
# `precondprep!(P, X_active)` then `ldiv!(P, R_active)`, then counts newly locked columns (a
# prefix of the active ones, in order), then `callback(info)` with `info.λs` the Ritz values of
# the columns that were active during the iteration, before the active views shrink.

# LOBPCG, notes for developers.
# - The wrapper uses only the public interface of LOBPCGEigensolver.jl. Unconverged pairs are never returned
#   silently and never retried. The default eta was taken from the audit fixture (GHz).
# - `:ritz` divides column j of the residual by hypot(D − θ_j, eta), θ_j the column's latest Ritz value.
# - Guards are extra states that converge with the block and are then discarded, and the lowest m pairs of the sorted
#   block are returned. They make exact excited-state seeds and sector-confined seeds recoverable in practice. On a
#   stiff grid leaf they can set the iteration count and warn even on a warm start, which guard = 0 avoids for warm
#   leaf sweeps. A guard stopping rule is an open item.
# - With `seed = :product` a warm start's guard columns are the next `guard` product states by energy (random with
#   `:random`), and the product seed is perturbed like X0. Warm-start columns are perturbed by a fixed pseudo-random
#   vector of norm sqrt(eps) times the column's norm, so exact eigenvector seeds do not present a zero residual.
# - With guards a warm start saves applies of H (n_matvec) more than iterations, since once the seeded columns lock
#   each remaining iteration applies H to a few active columns.
# - A failed warm start is retried once from a random block with a warning, and a failure on the perturbed product
#   seed the same way, logged at debug level only.
"""
    LOBPCG(; tol=1e-8, maxiter=1000, preconditioner=:ritz, eta=0.01, guard=4, seed=:product, on=Array, callback=nothing)

Block iterative solver, a wrapper of the JuliaMolSim LOBPCG eigensolver (LOBPCGEigensolver.jl). The operator
dimension must satisfy `N ≥ 3m + 5`, and smaller problems call for `Dense()`. See [Solvers](../manual/solvers.md).

- `tol` is the convergence threshold on each residual norm `‖H v − λ v‖` of a unit vector, in the Hamiltonian's
  energy units. Pairs not converged within `maxiter` iterations raise an error naming the unconverged count and the
  largest residual.
- `preconditioner` is `:ritz` (adaptive per-Ritz Jacobi, `1 / hypot(D − θ_j, eta)` with `D` the diagonal of `H`),
  `:jacobi` (fixed shifted Jacobi, `1 / (D − σ)` with `σ = minimum(D) − 1`) or `:none`.
- `eta` is the regularization of `:ritz`, in the Hamiltonian's energy units. The default suits GHz and must be set
  for other energy scales.
- `guard` is the number of extra columns appended to the block, which converge with the rest and are then dropped.
  They make a missed lower state unlikely but are no guarantee, and `guard=0` drops that protection. The guard
  shrinks so the block fits `N ≥ 3(m + guard) + 5`, and a guard still unconverged at `maxiter` gives a warning.
- `seed=:product` starts the block from [`product_seed`](@ref KronFreeCircuits.product_seed), the lowest product
  states of the separable part, and `:random` from a random block. A previous solution's vectors (`X0`, from the
  `previous` of [`materialize`](@ref)) win for the first `m` columns.
- `on` is the array storage the block lives on (`Array`, or a device array type).
- `callback` is `nothing` or a function called with the solver's per-iteration `info` named tuple. Its return value
  is ignored, and an exception it throws propagates unchanged.

A warm-start block on which the eigensolver fails is replaced once by a random block, with a warning.
"""
struct LOBPCG <: Solver
    tol::Float64
    maxiter::Int
    preconditioner::Symbol
    eta::Float64
    guard::Int
    seed::Symbol
    on::Any
    callback::Any
    function LOBPCG(tol::Real, maxiter::Integer, preconditioner::Symbol, eta::Real, guard::Integer, seed::Symbol, on, callback)
        tol > 0 && isfinite(tol) || throw(ArgumentError("LOBPCG: tol must be positive and finite, got $tol"))
        maxiter >= 1 || throw(ArgumentError("LOBPCG: maxiter must be at least 1, got $maxiter"))
        preconditioner in (:ritz, :jacobi, :none) ||
            throw(ArgumentError("LOBPCG: preconditioner must be :ritz, :jacobi or :none, got :$preconditioner"))
        eta > 0 && isfinite(eta) || throw(ArgumentError("LOBPCG: eta must be positive and finite, got $eta"))
        guard >= 0 || throw(ArgumentError("LOBPCG: guard must be nonnegative, got $guard"))
        seed in (:product, :random) || throw(ArgumentError("LOBPCG: seed must be :product or :random, got $(repr(seed))"))
        return new(tol, maxiter, preconditioner, eta, guard, seed, on, callback)
    end
end
LOBPCG(; tol=1e-8, maxiter=1000, preconditioner=:ritz, eta=0.01, guard=4, seed=:product, on=Array, callback=nothing) =
    LOBPCG(tol, maxiter, preconditioner, eta, guard, seed, on, callback)
storage(s::LOBPCG) = s.on

"""
    FixedJacobi(D)

Shifted Jacobi preconditioner. `ldiv!(P, R)` scales row `i` of `R` by `P.inv[i] = 1 / (D[i] − σ)`, with
`σ = minimum(D) − 1` (a margin of one energy unit). `D` is the real diagonal of the Hamiltonian.
Throws `ArgumentError` when `D` is not finite or the shift is not representable strictly below
the diagonal (an enormous constant offset).
"""
struct FixedJacobi{V}
    inv::V
    function FixedJacobi(D::AbstractVector{<:Real})
        all(isfinite, D) || throw(ArgumentError("FixedJacobi: the diagonal has non-finite entries"))
        Dmin = minimum(D)
        σ = Dmin - 1
        σ < Dmin || throw(ArgumentError("FixedJacobi: the shift minimum(D) - 1 is not representable below " *
                                        "minimum(D) = $Dmin; remove the constant offset or use another preconditioner"))
        inv = 1 ./ (D .- σ)
        return new{typeof(inv)}(inv)
    end
end

function LinearAlgebra.ldiv!(P::FixedJacobi, R::AbstractMatrix)
    R .*= P.inv
    return R
end

_check_eta(eta) = eta > 0 && isfinite(eta) ||
    throw(ArgumentError("eta must be positive and finite, got $eta"))

"""
    RitzJacobi(D, capacity; eta, trace=false)

Adaptive per-Ritz Jacobi preconditioner. `ldiv!(P, R)` divides column `j` of the active residual
block by `hypot.(D .- θ_j, eta)`, with `D` the real diagonal of the Hamiltonian and `θ_j` the
cached energy of active column `j`. At the first `precondprep!` the cache is the diagonal
expectation `Σ_i D_i |X_ij|² / Σ_i |X_ij|²` of each column. Afterwards it holds the previous
iteration's Ritz values, copied in by `_ritz_update!` from the solver callback (hand
`solver_callback(P, user)` to `lobpcg`), with the newly locked prefix dropped.
`capacity` is the full block width, and `eta` is stored in the diagonal's real type. With `trace = true`, each `precondprep!` pushes
`(width, copy of the active cache)` to `P.trace`.
"""
mutable struct RitzJacobi{V,W,R<:Real}
    D::V
    theta::W
    eta::R
    locked::Int
    width::Int
    ready::Bool
    trace::Union{Nothing,Vector{Any}}
end

function RitzJacobi(D::AbstractVector{<:Real}, capacity::Integer; eta::Real, trace::Bool=false)
    _check_eta(eta)
    capacity >= 1 || throw(ArgumentError("RitzJacobi: capacity must be positive, got $capacity"))
    theta = fill!(similar(D, capacity), zero(eltype(D)))
    return RitzJacobi(D, theta, convert(real(eltype(D)), eta), 0, 0, false, trace ? Any[] : nothing)
end

"""
    _diagonal_expectation!(theta, D, X) -> theta

`theta[j] = Σ_i D[i] |X[i,j]|² / Σ_i |X[i,j]|²` for every column of `X`.
"""
function _diagonal_expectation!(theta::AbstractVector, D::AbstractVector, X::AbstractMatrix)
    # Generic (device) fallback: broadcast and reduce.
    A = abs2.(X)
    copyto!(theta, vec(sum(D .* A; dims=1) ./ sum(A; dims=1)))
    return theta
end

# Host arrays: a fused loop per column, with no N×k temporary.
function _diagonal_expectation!(theta::AbstractVector, D::Array, X::AbstractMatrix)
    size(X, 1) == length(D) || throw(DimensionMismatch("_diagonal_expectation!: X has $(size(X, 1)) rows, D has $(length(D))"))
    length(theta) == size(X, 2) || throw(DimensionMismatch("_diagonal_expectation!: theta has $(length(theta)) entries for $(size(X, 2)) columns"))
    R = promote_type(eltype(D), real(eltype(X)))
    for j in axes(X, 2)
        weighted = zero(R)
        weight = zero(R)
        @inbounds @simd for i in axes(X, 1)
            a = abs2(X[i, j])
            weighted += D[i] * a
            weight += a
        end
        theta[j] = weighted / weight
    end
    return theta
end

function LOBPCGEigensolver.precondprep!(P::RitzJacobi, X)
    b = size(X, 2)
    if !P.ready
        b <= length(P.theta) ||
            throw(DimensionMismatch("RitzJacobi: a block of $b columns exceeds the cache capacity $(length(P.theta))"))
        _diagonal_expectation!(view(P.theta, 1:b), P.D, X)
        P.ready = true
    else
        b == P.width || error("RitzJacobi: the solver prepares $b active columns but the cache holds $(P.width); " *
                              "pass solver_callback(P, …) to lobpcg so the cache follows locking")
    end
    P.width = b
    P.trace === nothing || push!(P.trace, (b, Array(view(P.theta, 1:b))))
    return P
end

function LinearAlgebra.ldiv!(P::RitzJacobi, R::AbstractMatrix)
    size(R, 2) == P.width ||
        throw(DimensionMismatch("RitzJacobi: prepared for $(P.width) columns, applied to $(size(R, 2))"))
    R ./= hypot.(P.D .- transpose(view(P.theta, 1:P.width)), P.eta)
    return R
end

# Copy the active Ritz values of this iteration into the cache, dropping the newly locked
# prefix: `info.λs` covers the columns active during the iteration, and the solver has already
# counted the columns it locks at its end. Values are copied, never aliased.
function _ritz_update!(P::RitzJacobi, info)
    b = P.width
    length(info.λs) == b ||
        error("RitzJacobi: the callback reports $(length(info.λs)) Ritz values for $b prepared columns")
    newly = info.n_locked - P.locked
    0 <= newly <= b || error("RitzJacobi: locking went from $(P.locked) to $(info.n_locked) columns with $b active")
    remaining = b - newly
    remaining > 0 && copyto!(view(P.theta, 1:remaining), view(info.λs, newly+1:b))
    P.locked = info.n_locked
    P.width = remaining
    return nothing
end

"""
    solver_callback(P, user)

The single callback handed to `lobpcg`. It runs the user's callback (unless `nothing`), then the
Ritz cache update when `P` is a `RitzJacobi`. Both receive the original `info`, and return values
are ignored (never compose with `∘`, which would feed the user's return value to the update).
"""
solver_callback(P, user) = _SolverCallback(P, user)

# A closure written as a callable struct: holding `user` untyped keeps lobpcg from compiling a
# new specialization for every user callback.
struct _SolverCallback{P}
    precon::P
    user::Any
end

function (cb::_SolverCallback)(info)
    cb.user === nothing || cb.user(info)
    cb.precon isa RitzJacobi && _ritz_update!(cb.precon, info)
    return nothing
end

_lobpcg_preconditioner(s::LOBPCG, D, width::Int) =
    s.preconditioner === :ritz ? RitzJacobi(D, width; eta=s.eta) :
    s.preconditioner === :jacobi ? FixedJacobi(D) : I

# A warm-start block with each column perturbed by a vector of norm sqrt(eps) times the
# column's norm, along a fixed pseudo-random unit direction (its own MersenneTwister, never the
# global RNG). An exactly zero residual column would otherwise become NaN in the eigensolver's
# orthogonalization.
function _perturbed_seed(T, X0)
    X = Matrix{T}(Array(X0))
    rng = Random.MersenneTwister(0x4b46)
    δ = sqrt(eps(real(T)))
    for j in axes(X, 2)
        c = view(X, :, j)
        r = randn(rng, T, length(c))
        c .+= (δ * norm(c) / norm(r)) .* r
    end
    return X
end

# The first m columns and the guard columns (`nothing`: random) of the initial block. `P` is the
# unperturbed `product_seed(H, m + g)` or `nothing` (`seed=:random`). A warm start (`X0`) perturbs X0 and
# takes its guards from the product columns m+1:end; a cold start takes the whole block from `P`.
function _seed_columns(T, N, m, X0, P, rng)
    if X0 !== nothing
        return _perturbed_seed(T, X0), P === nothing ? nothing : _perturbed_seed(T, view(P, :, m+1:size(P, 2)))
    elseif P !== nothing
        Q = _perturbed_seed(T, P)
        return view(Q, :, 1:m), view(Q, :, m+1:size(Q, 2))
    end
    return randn(rng, T, N, m), nothing
end

# Thrown inside the `catch` of the eigensolver's own error, which stays attached ("caused by").
_lobpcg_failed(err) =
    error("LOBPCG: the eigensolver failed ($(sprint(showerror, err))). An exactly zero residual block " *
          "(an operator proportional to the identity on the block, or exact eigenvectors) can break its " *
          "orthogonalization; use Dense() for such operators")

"""
    lobpcg_solve(s::LOBPCG, H::KronFreeOperator, m; X0=nothing) -> (E, V, result)

The lowest `m` eigenpairs of `H` (`E` ascending, host arrays) and `lobpcg`'s result for the
full block (`λ, X, residual_norms, residual_history, n_matvec, …`).
An operator not stored as `s.on` is copied there (data and scratch) for the solve.
`X0` is an `N × m` initial block (finite, no zero column) or `nothing` (a cold start from the
solver's `seed`). A complex `X0` on a real `H` is converted when it is exactly real and is an
`ArgumentError` otherwise. `s.guard` guard columns are appended (shrunk to fit `N ≥ 3(m + g) + 5`). They are the next
product states by energy with `seed=:product` and random vectors with `seed=:random`. The eigensolver is asked to
converge every column of the block, guards included (`n_conv_check = m + g`), and the lowest `m`
of the sorted block are returned. If `maxiter` runs out with the lowest `m` converged but some
guard columns not, the pairs are returned with a warning that a lower state may have been missed.
Warm starts follow a bounded policy. First, each column of `X0` is perturbed by a vector of norm
`sqrt(eps)` times the column's norm, along a fixed pseudo-random unit direction (a seeded
`MersenneTwister`, not the global RNG), so an exact eigenvector seed no longer has the exactly zero residual that breaks the
eigensolver's orthogonalization. Second, if the eigensolver still throws on the warm-start
block, it is retried once from a random block with a warning. A failure on a (perturbed) product-state block is retried the same way with a debug-level log only. A failure on a random block raises
an error. Unconverged pairs raise an error and are never retried.
"""
function lobpcg_solve(s::LOBPCG, H::KronFreeOperator, m::Int; X0=nothing)
    if s.on !== Array && Base.get_extension(KronFreeCircuits, :KronFreeCircuitsCUDAExt) === nothing
        throw(ArgumentError("LOBPCG(on=$(s.on)) needs `using CUDA, cuTENSOR` so the KronFreeCircuits CUDA extension loads; " *
                            "without it the device path falls back to allocating methods"))
    end
    N = size(H, 1)
    m >= 1 || throw(ArgumentError("LOBPCG requires m >= 1, got $m"))
    N >= 3m + 5 || throw(ArgumentError("LOBPCG needs N ≥ 3m + 5, got N = $N for m = $m; " *
                                       "the block eigensolver is unreliable on so small a problem, use Dense()"))
    if X0 !== nothing
        size(X0) == (N, m) || throw(DimensionMismatch("LOBPCG: X0 has size $(size(X0)), expected ($N, $m)"))
        all(isfinite, X0) || throw(ArgumentError("LOBPCG: X0 has non-finite entries"))
        # The eigensolver's initial orthogonalization never terminates on an exactly zero column.
        for j in axes(X0, 2)
            iszero(view(X0, :, j)) && throw(ArgumentError("LOBPCG: column $j of X0 is zero"))
        end
    end
    T = eltype(H)
    if X0 !== nothing && T <: Real && eltype(X0) <: Complex
        # A complex warm start on a real operator: exactly real data converts losslessly, anything else is rejected.
        all(iszero, imag.(X0)) ||
            throw(ArgumentError("LOBPCG: the warm-start block X0 is complex ($(eltype(X0))) but the operator is real ($T); " *
                                "pass a real block or complexify the operator"))
        X0 = real.(X0)
    end
    rng = Random.default_rng()
    g = min(s.guard, (N - 5) ÷ 3 - m)
    w = m + g
    # The product seed is built on the host from the operator as given, before it moves to `s.on`.
    # It supplies the whole cold block, or the guard columns of a warm start (the next product states by energy).
    pseed = s.seed === :product ? product_seed(H, w) : nothing
    H = _on_storage(H, s.on; capacity=max(w, _block_capacity(H)))   # the operator lives with the block
    _block_capacity(H) < w && (H = with_block_capacity(H, w))
    D = adapt(s.on, _full_diagonal(H))
    # An exception from the user's callback propagates unchanged, without the recovery retry.
    user_threw = Ref(false)
    user = s.callback === nothing ? nothing : info -> try
        s.callback(info)
    catch
        user_threw[] = true
        rethrow()
    end

    # The first m columns are `first`; the guard columns are `guards`, or random when `guards === nothing`.
    function attempt(first, guards)
        X = Matrix{T}(undef, N, w)
        X[:, 1:m] .= first
        guards === nothing ? randn!(rng, view(X, :, m+1:w)) : (X[:, m+1:w] .= guards)
        P = _lobpcg_preconditioner(s, D, w)
        # Every column, guards included, must converge: a lower state found by a guard then sorts
        # into the lowest m of the library's final λ instead of being cut off by early locking.
        return LOBPCGEigensolver.lobpcg(H, adapt(s.on, X), I, P, s.tol, s.maxiter;
                                        n_conv_check=w, callback=solver_callback(P, user))
    end

    res = try
        attempt(_seed_columns(T, N, m, X0, pseed, rng)...)
    catch err
        (err isa InterruptException || user_threw[]) && rethrow()
        X0 === nothing && s.seed !== :product && _lobpcg_failed(err)
        # The product seed is perturbed like X0, so it fails only as a last resort; that retry is logged at debug level.
        if X0 === nothing
            @debug "LOBPCG: the eigensolver failed on the product-state block; retrying once from a random block" exception = err
        else
            @warn "LOBPCG: the eigensolver failed on the warm-start block; retrying once from a random block" exception = err
        end
        try
            attempt(randn(rng, T, N, m), nothing)
        catch err2
            (err2 isa InterruptException || user_threw[]) && rethrow()
            _lobpcg_failed(err2)
        end
    end

    resid = Array(res.residual_norms)
    bad = count(r -> !(r <= s.tol), view(resid, 1:m))
    bad == 0 || error("LOBPCG: $bad of $m eigenpairs did not converge within $(s.maxiter) iterations " *
                      "(only $(m - bad) converged; maximum residual $(maximum(view(resid, 1:m))) > tol = $(s.tol))")
    gbad = count(r -> !(r <= s.tol), view(resid, m+1:w))
    gbad == 0 || @warn "LOBPCG: $gbad of $g guard columns did not converge within $(s.maxiter) iterations; " *
                       "a lower state may have been missed"
    E = Vector{real(T)}(Array(res.λ)[1:m])
    V = Matrix{T}(Array(view(res.X, :, 1:m)))
    return E, V, res
end

solve(s::LOBPCG, H::KronFreeOperator, m::Int; X0=nothing) = lobpcg_solve(s, H, m; X0=X0)[1:2]

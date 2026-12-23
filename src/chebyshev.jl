# ChebyshevFilter is Chebyshev-filtered block subspace iteration (Zhou–Saad ChFSI) on the package operator, host or
# device. The block, its image under H and the recurrence scratch stay on the solver's storage. Only nb × nb matrices
# and 1 × nb rows cross to the host, plus the seed going in and the result coming out. This file is the algorithm.
# Every rule that decides whether its input or output can be trusted is a named call into chebyshev_checks.jl.

# The largest `degree` a ChebyshevFilter accepts.
const _MAX_DEGREE = 10_000

# The default number of Krylov cycles (the `krylov` option). A second cycle pays when the product seed places the
# first filter poorly (three-mode Fock leaf, 4 filter steps after one cycle against none after two).
const _KRYLOV_CYCLES = 2

# ChebyshevFilter, notes for developers. The algorithm is src/chebyshev.jl and its checks src/chebyshev_checks.jl,
# whose comments give the degree cap, the cut and the seed admixture in full.
# - Iteration. The unlocked columns of a block of nb = m + extra columns (capped at the dimension) are filtered by the
#   degree-d Chebyshev polynomial of the first kind on [λ_cut, λ_max] mapped to [−1, 1], then orthonormalized, then
#   Rayleigh–Ritz. λ_cut is the largest Ritz value θ_nb of the block (initially of the seed), so every block direction
#   is amplified, the lowest m the most, and the extra columns set the rate. Residuals fall by about cosh(d acosh|x|)
#   per iteration, x the image of the m-th lowest Ritz value on the interval mapped to [−1, 1].
# - Locking and stopping. Columns lock in order from the bottom once their Rayleigh–Ritz residual is below tol/2, below
#   twice the floor 10 eps·‖H‖, or stalled below 100 times the floor (less than halved by a filter that promised a
#   factor of about 10). Block vectors carry rounding of a few eps along the top of the spectrum, which grows with the
#   grid, hence the last two rules. The solve stops when the lowest m + g are locked, g = min(extra − 1, 4) guards, and
#   no unlocked Ritz value lies below the m-th locked energy. Nothing locks before the first filter (unless nb = N),
#   since a seed spanning an invariant subspace has zero residuals however far it lies from the lowest states. The
#   lowest m locked pairs are accepted at tol with a fresh residual.
# - Polishing. Pairs above the threshold get up to three rounds of a short filter with its cut far above the block,
#   which removes that rounding, then Rayleigh–Ritz. The second and third rounds first repeat the last filter of the
#   solve on the wanted columns, for what a column locked on a stalled residual still lacks.
# - Degree. The applied degree is lowered so the filter amplifies the lowest Ritz value at most 1/√eps over λ_cut,
#   past which the upper columns fall below the resolution of the Gram-based orthogonalization. A weak filter (λ_max
#   far above λ_cut, as in a large charge basis) allows a high degree. The maxiter error says when the last filter's
#   d acosh|x| was below 2.
# - Guards. The top column sets λ_cut and sits at the cut, where the filter does not converge it, so it is no guard,
#   hence extra ≥ 2. A guard is waived only while the last filter's log-gain at its Ritz value is below 0.1 times the
#   log-gain at the m-th lowest Ritz value, so a deep ground state cannot waive the guards of the states above it. A
#   guard near-degenerate with the top column gains about nothing and would never lock, and under a filter weak
#   everywhere every guard is waited for. When guards are what remains unconverged at maxiter, the error advises
#   raising extra or maxiter.
# - Rescaling. Every rescale_every steps the pair (T_{k−1}, T_k) is divided column-wise by the norm of T_k. The
#   recurrence is linear, so only column scales change.
# - ortho. SVQB (Stathopoulos and Wu 2002) uses the eigendecomposition of the unit-diagonal Gram matrix, drops
#   directions below 1e-12 times the largest eigenvalue and refills them with random vectors. CholeskyQR2 (Fukaya et
#   al. 2014) is cheaper and orthonormal to working precision while the block's condition number stays below about
#   1/√eps. A pass whose factorization fails, or whose factor has a diagonal ratio above 0.1/√eps, goes to SVQB.
# - Completeness. A lower state outside the seed span is found only if the filter lifts its admixture of about
#   1e-2/√N to O(1) before the m wanted and the guard columns lock, so it is missed below an overlap of about
#   1e-2 G^(−k), G ≈ 1/√eps the capped gain and k the iterations to lock. The defaults were tested against
#   invariant-seed traps, weak filters, crossing sweeps, degenerate blocks and deep references without a wrong
#   result, which is evidence, not proof.
# - Krylov cycles. With `seed=:product`, nb ≥ 32 and an operator at least 4 times the Krylov dimension, up to `krylov`
#   cycles run before the filter iterations. A cycle takes a start block of 16 to 32 random combinations of the
#   current Ritz vectors, builds an orthonormal basis of the block Krylov space of p(H) about 1.5 times the unlocked
#   columns wide, and replaces the unlocked columns by Rayleigh–Ritz with H. It counts as one iteration and locks by
#   the same rule. Its Krylov space holds at most as many copies of a degenerate level as its start block has
#   columns, which three checks cover. A cycle with a wanted Ritz value above the one it would replace is rejected,
#   and filter iterations take over. A converged energy above the product seed's Ritz value of the same index, an
#   upper bound, restarts with filter iterations alone. A level with as many copies as the start block, or more,
#   within 10 max(tol, floor) among the lowest m is tested by projecting the start block of a solve without cycles
#   against the converged columns and filtering it once, and the solve restarts if one of its Ritz values lies below
#   the m-th energy. A restart continues the iteration count against maxiter. Product states that span an invariant
#   subspace start with filter iterations and run cycles only after three have not finished. The start blocks come
#   from a fixed generator. The cycles hold two more blocks of about 1.5 nb columns, released when they end.
# - Performance. A leaf stored as fused global bands (no dense factor, at most 64 flat-index offsets) applies each
#   recurrence step C = (2/e)(H B − c B) − A in one pass, one kernel on a device and a host loop of at most 4 threads,
#   since the step is memory-bound. Other operators apply H and update the recurrence in two passes.
"""
    ChebyshevFilter(; tol=1e-8, degree=2000, extra=40, maxiter=50, rescale_every=20, ortho=:cholqr,
                    bound=:gershgorin, seed=:product, on=Array, callback=nothing, krylov=2)

Block leaf solver using Chebyshev-filtered subspace iteration (Zhou–Saad ChFSI) on the package operator, on the host
or a device. Each iteration filters a block of `m + extra` columns with a Chebyshev polynomial that damps the upper
part of the spectrum, then orthonormalizes it and performs Rayleigh–Ritz. By default a few block Krylov cycles start
the solve. Results are host arrays. See [Solvers](../manual/solvers.md).

- `tol` is the acceptance threshold on each true residual norm `‖H v − E v‖` of a unit vector, in the Hamiltonian's
  energy units. When it lies below the roundoff floor `10 eps·‖H‖`, the floor is the threshold instead, as for
  [`ShiftInvert`](@ref).
- `degree ∈ 1:10000` is the largest polynomial degree per iteration. Each iteration lowers it as far as the block's
  conditioning requires, so the default filters as hard as the block allows.
- `extra ≥ 2` sets the columns beyond `m`. They set the convergence rate and absorb near-degenerate states, and up to
  four of them are guards that must converge before the iteration stops. A small `extra` can take many more
  iterations.
- `maxiter` bounds the iterations. Running out raises an error naming the converged count and the applied degree.
- `rescale_every` sets how often the recurrence is rescaled against overflow.
- `ortho` is `:cholqr` (CholeskyQR2, the default) or `:svqb`, each with two passes. A `:cholqr` pass that fails hands
  its block to SVQB.
- `bound` is the upper end `λ_max` of the filtered interval. `:gershgorin` uses
  [`gershgorin_bound`](@ref KronFreeCircuits.gershgorin_bound), a rigorous bound, and a finite number is used as given.
  A number below the largest eigenvalue is detected and raises an error naming the bound.
- `seed=:product` starts from [`product_seed`](@ref KronFreeCircuits.product_seed), the lowest product states of the
  separable part, plus a fixed random admixture of relative size `1e-2` per column, and `:random` starts from a random
  block. An operator with an axis above 2000 states has no product seed and starts from a random block.
- `on` is the array storage the block lives on (`Array`, or a device array type).
- `callback` is `nothing` or a function called once per iteration, after locking, with the named tuple
  `(; iteration, λ, residuals, n_locked, λ_cut, λ_max, degree)` of host copies. `λ_cut` and `degree` are those of the
  last filter, or `NaN` and `0` before the first, and the residuals at iteration 0 are `Inf` when a Krylov cycle comes
  first. Its return value is ignored.
- `krylov` is the largest number of block Krylov cycles that start a solve from the `:product` seed, each counted as
  one iteration. `krylov=0` runs the filter iterations alone. A node with `solver=Auto()` uses the default, so give a
  leaf `solver=ChebyshevFilter(krylov=0)` to turn them off there. A small block or operator, and `seed=:random`, run
  no cycles. A solve that starts again after a failed check keeps counting its iterations against `maxiter`.

The random parts come from a fixed generator, so a default solve is repeatable and leaves the global one alone.

!!! warning
    There is no completeness certificate. A lower state outside the seed's span is found only through the random
    admixture and the guard columns, and a solve can miss it with passing residuals. This is likelier with a weak
    filter (a low `degree`, or a spectral bound far above the block), a loose `tol` or a small `extra`. Keep
    `tol ≤ 1e-6` and the default or a larger `extra`, and use `ShiftInvert()` (certified) or `Dense()` when
    completeness matters.

# References

- Y. Zhou, Y. Saad, M. L. Tiago and J. R. Chelikowsky, "Self-consistent-field calculations using
  Chebyshev-filtered subspace iteration", J. Comput. Phys. 219, 172–184 (2006),
  [doi:10.1016/j.jcp.2006.03.017](https://doi.org/10.1016/j.jcp.2006.03.017). The filtered subspace iteration.
- Y. Zhou and Y. Saad, "A Chebyshev–Davidson algorithm for large symmetric eigenproblems", SIAM J. Matrix
  Anal. Appl. 29, 954–971 (2007), [doi:10.1137/050630404](https://doi.org/10.1137/050630404). The scaled
  three-term recurrence on the interval mapped to `[−1, 1]`.
- A. Stathopoulos and K. Wu, "A block orthogonalization procedure with constant synchronization
  requirements", SIAM J. Sci. Comput. 23, 2165–2182 (2002),
  [doi:10.1137/S1064827500370883](https://doi.org/10.1137/S1064827500370883). SVQB and Cholesky-QR.
- T. Fukaya, Y. Nakatsukasa, Y. Yanagisawa and Y. Yamamoto, "CholeskyQR2: a simple and communication-avoiding
  algorithm for computing a tall-skinny QR factorization on a large-scale parallel system", ScalA 2014, 31–38,
  [doi:10.1109/ScalA.2014.11](https://doi.org/10.1109/ScalA.2014.11). Two Cholesky-QR passes.
- J. Winkelmann, P. Springer and E. Di Napoli, "ChASE: Chebyshev accelerated subspace iteration eigensolver
  for sequences of Hermitian eigenvalue problems", ACM Trans. Math. Softw. 45(2), 21 (2019),
  [doi:10.1145/3313828](https://doi.org/10.1145/3313828). A related ChFSI implementation with locking.
"""
struct ChebyshevFilter <: Solver
    tol::Float64
    degree::Int
    extra::Int
    maxiter::Int
    rescale_every::Int
    ortho::Symbol
    bound::Union{Symbol,Float64}
    seed::Symbol
    on::Any
    callback::Any
    krylov::Int
    function ChebyshevFilter(tol::Real, degree::Integer, extra::Integer, maxiter::Integer, rescale_every::Integer,
                             ortho::Symbol, bound::Union{Symbol,Real}, seed::Symbol, on, callback, krylov::Integer=_KRYLOV_CYCLES)
        _check_chebyshev_options(tol, degree, extra, maxiter, rescale_every, ortho, bound, seed, krylov)   # chebyshev_checks.jl
        return new(tol, degree, extra, maxiter, rescale_every, ortho, bound isa Real ? Float64(bound) : bound, seed, on, callback, krylov)
    end
end
ChebyshevFilter(; tol=1e-8, degree=2000, extra=40, maxiter=50, rescale_every=20, ortho=:cholqr, bound=:gershgorin,
                seed=:product, on=Array, callback=nothing, krylov=_KRYLOV_CYCLES) =
    ChebyshevFilter(tol, degree, extra, maxiter, rescale_every, ortho, bound, seed, on, callback, krylov)
storage(s::ChebyshevFilter) = s.on

# Relative eigenvalue cutoff of the unit-diagonal Gram matrix in SVQB.
const _SVQB_CUTOFF = 1e-12

# The Gram matrix Z'Z on Z's storage. The CUDA extension computes it with `gemm`, since cuBLAS `syrk` and `herk`, which
# `Z' * Z` calls, are far slower there (A4500, 72541 rows, real, 22.5 ms against 0.4 ms at 16 columns and 90 against
# 60 ms at 340, and complex 78 against 0.9 ms at 16 columns).
_gram(Z::AbstractMatrix) = Z' * Z

# Frees a block's memory at once where the storage has a pool to return it to (a device), and does nothing otherwise.
_release!(X) = nothing

# The Hermitian part of a small matrix, on the host.
_host_hermitian(G::AbstractMatrix) = hermitianpart(Array(G))

# Divide every column of `Z` by its norm (a zero column stays zero).
_normalize_columns!(Z::AbstractMatrix) = Z ./= max.(_colnorms(Z), floatmin(real(eltype(Z))))

# One step of the three-term recurrence T_{k+1} = 2 x T_k − T_{k−1} with x = (H − c) / e, `C ← (2/e)(H B − c B) − A`,
# as one `mul!` and one broadcast. An operator type with a fused step adds a method. An operator stored as fused
# bands does the step in one pass, which took the coupled zero-pi solve from 13.8 to 8.1 s on the CPU.
function _chebyshev_step!(C::AbstractMatrix, H, B::AbstractMatrix, A::AbstractMatrix, c::Real, e::Real)
    mul!(C, H, B)
    C .= (2 / e) .* (C .- c .* B) .- A
    return C
end
_chebyshev_step!(C::AbstractMatrix, H::KronFreeOperator, B::AbstractMatrix, A::AbstractMatrix, c::Real, e::Real) =
    H.bands !== nothing && eltype(C) == eltype(H) ? _cheb_bands!(C, H.bands, B, A, 2 / e, 2c / e) :
                                                    @invoke _chebyshev_step!(C, H::Any, B, A, c, e)

"""
    _chebyshev_filter!(A, B, C, H, X, λcut, λmax, degree, rescale_every) -> Z

`Z = T_degree((H − c) / e) X` with `c = (λmax + λcut) / 2`, `e = (λmax − λcut) / 2`, up to a positive
scale per column. Every `rescale_every` steps the live pair is divided column-wise by the norm of the
newer member. `A`, `B` and `C` are scratch of `X`'s size, and the result is one of them.
"""
function _chebyshev_filter!(A, B, C, H, X, λcut::Real, λmax::Real, degree::Int, rescale_every::Int)
    c, e = (λmax + λcut) / 2, (λmax - λcut) / 2
    copyto!(A, X)                                                # T_0
    mul!(B, H, A)
    B .= (B .- c .* A) ./ e                                      # T_1
    for k in 2:degree
        _chebyshev_step!(C, H, B, A, c, e)
        A, B, C = B, C, A
        if k % rescale_every == 0
            sc = max.(_colnorms(B), floatmin(real(eltype(B))))
            A ./= sc
            B ./= sc
        end
    end
    return B
end

# The filtered image of X with unit columns, and the two of the scratch blocks `bufs` it is not in.
function _filter!(s, bufs, H, X, λcut::Real, λmax::Real, deg::Int)
    A, B, C = bufs
    Z = _chebyshev_filter!(A, B, C, H, X, λcut, λmax, deg, s.rescale_every)
    _check_finite(s, Z, λmax)
    _normalize_columns!(Z)
    return Z, (Z === A ? (B, C) : Z === B ? (C, A) : (A, B))...
end

# Z ← Z − L (L' Z), `passes` times (classical Gram–Schmidt against the orthonormal columns of L, repeated).
function _project_out!(Z::AbstractMatrix, L::AbstractMatrix; passes::Int=2)
    size(L, 2) == 0 && return Z
    for _ in 1:passes
        mul!(Z, L, L' * Z, -one(eltype(Z)), one(eltype(Z)))
    end
    return Z
end

# One SVQB pass. The directions of Z whose eigenvalue of the unit-diagonal Gram matrix lies above `_SVQB_CUTOFF`
# times the largest are written orthonormal into the first k columns of W. Returns k (0 for an all-zero block).
function _svqb_pass!(W::AbstractMatrix, Z::AbstractMatrix)
    size(Z, 2) == 0 && return 0
    G = _host_hermitian(_gram(Z))
    d = 1 ./ sqrt.(max.(real(diag(G)), floatmin(real(eltype(Z)))))
    F = eigen(Hermitian(d .* Matrix(G) .* transpose(d)))
    keep = findall(>(_SVQB_CUTOFF * maximum(F.values)), F.values)
    k = length(keep)
    k == 0 && return 0
    M = (d .* view(F.vectors, :, keep)) ./ transpose(sqrt.(F.values[keep]))
    mul!(view(W, :, 1:k), Z, _to_storage(Z, M))
    return k
end

# SVQB of Z against the locked columns L into W (same width as Z), two passes. Dropped directions are refilled with
# random vectors orthogonalized the same way. A random column that loses all but a √eps fraction of its norm to the
# projections has no room left and is zeroed. Z and S are consumed as scratch.
function _svqb!(W::AbstractMatrix, Z::AbstractMatrix, L::AbstractMatrix, S::AbstractMatrix, rng)
    N, na = size(Z)
    _project_out!(Z, L)
    k1 = _svqb_pass!(S, Z)
    k = _svqb_pass!(W, view(S, :, 1:k1))
    refills = 0
    while k < na
        refills += 1
        _check_refills(refills, na - k)
        Rr = view(Z, :, 1:na-k)
        copyto!(Rr, randn(rng, eltype(Z), N, na - k))
        before = vec(Array(_colnorms(Rr)))
        _project_out!(Rr, L)
        _project_out!(Rr, view(W, :, 1:k))
        after = vec(Array(_colnorms(Rr)))
        room = after .> sqrt(eps(real(eltype(Z)))) .* before
        all(room) || (Rr .*= _to_storage(Rr, reshape(eltype(Z).(room), 1, :)))
        _normalize_columns!(Rr)
        j1 = _svqb_pass!(S, Rr)
        j1 == 0 && continue
        Sv = view(S, :, 1:j1)
        _project_out!(Sv, view(W, :, 1:k))
        k += _svqb_pass!(view(W, :, k+1:na), Sv)
    end
    _project_out!(W, L)
    return W
end

# Largest ratio of the diagonal entries of a pass's Cholesky factor U accepted by Cholesky-QR. The ratio bounds the
# block's condition number from below, and two passes give an orthonormal block to working precision while that
# stays below about 1/√eps (CholeskyQR2, Fukaya et al. 2014).
_cholqr_limit(::Type{R}) where {R} = R(0.1) / sqrt(eps(R))

# Cholesky-QR of Z against the locked columns L into W, two passes (S is scratch), with `passes` Gram–Schmidt passes
# against the blocks `pre` before and against L after. A pass whose factorization fails or whose factor is too
# ill-conditioned falls back to SVQB of Z, which the passes leave intact.
function _cholqr!(W::AbstractMatrix, Z::AbstractMatrix, L::AbstractMatrix, S::AbstractMatrix, rng; passes::Int=2, pre=(L,))
    for Lp in pre
        _project_out!(Z, Lp; passes)
    end
    src = Z
    for dst in (S, W)
        F = cholesky(_host_hermitian(_gram(src)); check=false)
        issuccess(F) || return _svqb!(W, Z, L, S, rng)
        d = abs.(diag(F.U))
        (minimum(d) > 0 && maximum(d) / minimum(d) <= _cholqr_limit(real(eltype(Z)))) || return _svqb!(W, Z, L, S, rng)
        mul!(dst, src, _to_storage(src, inv(F.U)))
        src = dst
    end
    _project_out!(W, L; passes)             # round-off the U⁻¹ scaling amplified along L
    return W
end

_orthonormalize!(s, W, Z, L, S, rng; passes::Int=2, pre=(L,)) =
    s.ortho === :svqb ? _svqb!(W, Z, L, S, rng) : _cholqr!(W, Z, L, S, rng; passes, pre)

# Rayleigh–Ritz on the orthonormal block W with HW = H W. Writes the Ritz vectors and their images into Xa and HXa
# (which must not alias W, HW) and returns the ascending Ritz values (host).
function _rayleigh_ritz!(Xa, HXa, W, HW)
    F = eigen(_host_hermitian(W' * HW))
    Q = _to_storage(W, F.vectors)
    mul!(Xa, W, Q)
    mul!(HXa, HW, Q)
    return F.values
end

# Residual norms ‖HX_j − θ_j X_j‖ (host vector), with S scratch of X's size (it may be HX itself).
function _residual_norms!(S, X, HX, θ::AbstractVector)
    S .= HX .- X .* _to_storage(X, reshape(θ, 1, :))
    return vec(Array(_colnorms(S)))
end

# True residual norms of the pairs (E, V), with a fresh application of `H`.
_true_residuals(H, E::AbstractVector, V::AbstractMatrix) = (HV = mul!(similar(V), H, V); _residual_norms!(HV, V, HV, E))

# The lower end of the damped interval is the largest Ritz value θ_nb of the block (Zhou–Saad's choice), so every
# block direction is amplified. A cut at θ_{m+1} took 2 to 3 times the iterations on the zero-pi leaf. A block that
# reaches the top of the spectrum can hold Ritz values at λ_max up to round-off, so the cut is the largest Ritz
# value clearly below λ_max, and the filter leaves the top columns unamplified (T_d(1) = 1).
function _chebyshev_cut(θ::AbstractVector, λmax::Real)
    k = findlast(<(λmax - 1000 * eps(typeof(λmax)) * max(abs(λmax), one(λmax))), θ)
    return k === nothing ? θ[end] : θ[k]
end

# The degree applied in one iteration is `degree`, lowered so that the filter amplifies the lowest Ritz value θ_1
# at most 1/√eps over the cut, cosh(d acosh|x(θ_1)|) ≤ 1/√eps. Past that the filtered block's condition number
# exceeds 1/√eps, Cholesky-QR breaks down and SVQB's truncation stalls the lowest residuals near √eps ‖H‖. The cap
# binds hard on a narrow spectrum (three oscillators, degree 14 of 100) and near 80 on the zero-pi grid leaves.
function _chebyshev_degree(degree::Int, θ1::Real, λcut::Real, λmax::Real)
    gain = _log_gain(θ1, λcut, λmax)
    gain > 0 || return degree
    cap = acosh(inv(sqrt(eps(typeof(gain))))) / gain
    return cap >= degree ? degree : max(floor(Int, cap), 1)
end

# Above this axis dimension `seed = :product` falls back to a random seed. The product seed diagonalizes every axis
# densely, which on one large axis is the whole problem (a single-mode leaf of 8000 grid points took 37 s there).
const _SEED_AXIS_MAX = 2000

# The relative size of the random block added to the product seed, whose span can be exactly invariant under H and
# miss a low state. A filter step's gain is capped at about 1/√eps ≈ 7e7 over λ_cut. At δ = √eps a component along
# a missed state is still ≈ 1e-8 after one step, below the lowest columns, which are then exact and lock at once. At
# δ = 1e-2 it dominates a column within the first iteration or two.
const _SEED_ADMIXTURE = 1e-2

# The filter's log-gain at Ritz value t per unit degree, acosh|x(t)|, zero at or inside the damped interval.
function _log_gain(t::Real, λcut::Real, λmax::Real)
    x = abs((t - (λmax + λcut) / 2) / ((λmax - λcut) / 2))
    return x > 1 ? acosh(x) : zero(x)
end

"""
    ChebyshevFilterEigen(; seed=:product, tol=1e-8, degree=2000, extra=40, maxiter=50, rescale_every=20,
                         ortho=:cholqr, bound=:gershgorin, on=Array, callback=nothing, krylov=2)
    ChebyshevFilterEigen(solver::ChebyshevFilter, seed=solver.seed)

Chebyshev-filtered subspace iteration as a LinearSolve eigenvalue algorithm, a subtype of
`LinearSolve.AbstractEigenvalueAlgorithm`. It holds a [`ChebyshevFilter`](@ref), which documents the method, the
options, the Krylov cycles, the stop rule and the references, and a start block `seed`. The options read as
properties of the algorithm, as in `alg.tol`.

```julia
using LinearSolve
prob = EigenvalueProblem(H, num_eigenpairs=m, eigentarget=EigenvalueTarget.SmallestRealPart)
sol = solve(prob, KronFreeCircuits.ChebyshevFilterEigen(on=Array))
sol.u, sol.vectors, sol.resid, sol.stats
```

The problem's operator must be Hermitian. An operator that defines `ishermitian` is checked with it, and any other
operator is taken to be Hermitian. Only `EigenvalueTarget.SmallestRealPart` (the lowest `num_eigenpairs`) is
supported. A generalized problem, a shift or another target raises an `ArgumentError`.

The operator is a `KronFreeOperator` or any object with `size`, `eltype` and `mul!` on blocks stored as `on`. A
`KronFreeOperator` is copied to `on` for the solve when it is stored elsewhere, and any other operator is passed
through `Adapt.adapt(on, A)`. With `bound=:gershgorin` the upper end of the filter interval is `gershgorin_bound`
for a `KronFreeOperator` and the largest absolute row sum for an `AbstractMatrix`. Other operator types need a number.

# The start block

- `seed=:product` (the default) starts a `KronFreeOperator` from its product states, as `ChebyshevFilter` does.
  An operator with no product structure starts from a random block. Only this seed runs Krylov cycles.
- `seed=:random` starts from a random block.
- `seed` may be a matrix, or a function `A -> block` called with the problem's operator at every solve. A
  function keeps one algorithm object reusable across a parameter sweep.
- A warm start for one solve is the problem keyword `X0`, as in `EigenvalueProblem(H, num_eigenpairs=m,
  eigentarget=EigenvalueTarget.SmallestRealPart, X0=V)`. `X0` may also be a keyword of `solve`, and a matrix in the
  problem's `u0` is read the same way. A warm start takes precedence over `seed`.

A block given as a matrix, by a function or as a warm start is used as it stands, with no random admixture. It may
live on the host or on `on`. A block of `k` columns, fewer than the `num_eigenpairs + extra` the iteration holds, is
filled up with columns `k + 1` onward of the `:product` start, which carry its random admixture, or with random
columns for an operator without product states. Extra columns are dropped. Give fewer columns than the block holds
when the given ones could span an invariant subspace that misses a low state, so that the filling columns can find it.

# The solution

`sol.u` holds the energies in ascending order and `sol.vectors` the eigenvectors as columns, both on the host.
`sol.resid` holds the true residual norm of every returned pair, from a fresh application of the operator.
`sol.stats` is a named tuple `(; converged, iterations, matvecs, locked, guards, degree, λ_cut, λ_max, floor,
polish_rounds, krylov)`. `krylov` is `nothing` when no cycle ran, and otherwise `(; block, cycles, rejected, matvecs,
fallback, checked)` with the start block's width, the cycles accepted and rejected, their column applies, whether
the solve started again with filter iterations alone and whether a wide level was tested for completeness. A solve
that does not converge raises an error, so a returned solution always has the return code `Success`.
"""
struct ChebyshevFilterEigen <: LinearSolve.AbstractEigenvalueAlgorithm
    solver::ChebyshevFilter
    seed::Any
    function ChebyshevFilterEigen(solver::ChebyshevFilter, seed=solver.seed)
        _check_eigen_seed(seed)
        return new(solver, seed)
    end
end
ChebyshevFilterEigen(; seed=:product, options...) = ChebyshevFilterEigen(ChebyshevFilter(; options...), seed)
Base.getproperty(alg::ChebyshevFilterEigen, name::Symbol) =
    name === :seed || name === :solver ? getfield(alg, name) : getproperty(getfield(alg, :solver), name)

# What the iteration asks of an operator beyond `size`, `eltype` and `mul!` on blocks. Each has a fallback for any
# operator and a method for the package operator. A fused recurrence step is a method of `_chebyshev_step!`.

# An upper bound on the largest eigenvalue, or `nothing` when the operator type offers none.
_chebyshev_upper_bound(H::KronFreeOperator) = gershgorin_bound(H)
_chebyshev_upper_bound(A::AbstractMatrix) = maximum(sum(abs, A; dims=2))
_chebyshev_upper_bound(A) = nothing

# The operator stored as `on`, ready to apply blocks of `nb` columns.
function _chebyshev_operator(H::KronFreeOperator, on, nb::Int)
    _check_storage(on)
    H = _on_storage(H, on; capacity=max(nb, _block_capacity(H)))
    return _block_capacity(H) < nb ? with_block_capacity(H, nb) : H
end
_chebyshev_operator(A, on, nb::Int) = adapt(on, A)

# The lowest `nb` orthonormal product states on the storage `on`, or `nothing` when the operator has none.
_product_block(H::KronFreeOperator, on, nb::Int) = maximum(H.dims) <= _SEED_AXIS_MAX ? product_seed(H, nb, on) : nothing
_product_block(A, on, nb::Int) = nothing

# The start block of `seed = :product` on the host, or `nothing`. It is the product states plus, column by column, a
# random vector of norm `_SEED_ADMIXTURE` times the column's, from a fixed generator, so the seed is reproducible.
function _product_start(A, ::Type{T}, nb::Int) where {T}
    P = _product_block(A, Array, nb)
    P === nothing && return nothing
    X = convert(Matrix{T}, P)
    rng = Random.MersenneTwister(0x4346)
    for j in axes(X, 2)
        c = view(X, :, j)
        r = randn(rng, T, length(c))
        c .+= (_SEED_ADMIXTURE * norm(c) / norm(r)) .* r
    end
    return X
end

# The host start block of `nb` columns from `start`, which is `:product`, `:random` or a matrix. A matrix of k columns
# is used as it stands, cut to the block width or filled up to it with columns k+1 to nb of the product start (random
# columns for an operator without one, which put the cut in the middle of the spectrum and weaken the filter).
function _chebyshev_start(A, ::Type{T}, N::Int, nb::Int, start, rng) where {T}
    _check_start_block(start, N)
    k = start isa Symbol ? 0 : min(size(start, 2), nb)
    P = k == nb || start === :random ? nothing : _product_start(A, T, nb)
    k == 0 && return P === nothing ? randn(rng, T, N, nb) : P
    X = Matrix{T}(undef, N, nb)
    copyto!(view(X, :, 1:k), Array(view(start, :, 1:k)))
    k < nb && copyto!(view(X, :, k+1:nb), P === nothing ? randn(rng, T, N, nb - k) : view(P, :, k+1:nb))
    return X
end

# Rayleigh–Ritz of the start block held in `bufs[1]`, written into (X, HX). Returns the Ritz values.
function _seed_ritz!(s, H, X, HX, bufs, rng, λmax::Real)
    Z, W, S = bufs
    _normalize_columns!(Z)
    _orthonormalize!(s, W, Z, view(X, :, 1:0), S, rng)
    θ = Vector{typeof(λmax)}(_rayleigh_ritz!(X, HX, W, mul!(Z, H, W)))
    _check_bound(s, θ, λmax)
    return θ
end

# Krylov cycles. From the default product seed the solve starts with block Krylov cycles on the filtered operator
# and finishes with the filter steps of subspace iteration. A cycle builds a Krylov space of about `_KRYLOV_NCV`
# times the unlocked columns from a narrow start block, so it needs far fewer filter applications than filter steps
# on the whole block. On the A4500 the coupled zero-pi leaf (54300 states, m = 300) went from 111962 column applies
# in 8 filter steps to about 40000 in one cycle.

# The seed of the generator behind the cycles' start blocks. It is local to a solve, so a default solve is repeatable
# and leaves the global random stream alone.
const _KRYLOV_RNG_SEED = 0x4b52594c

# Gram–Schmidt passes of a new Krylov block against the earlier ones, before and after its Cholesky-QR. The filtered
# image of block i lies along blocks i − 1, i and the new one up to round-off (block Lanczos), and along the locked
# columns. So it is projected against the locked columns and the last two blocks before Cholesky-QR, and against
# every earlier column once after it. Two passes against everything, as a filter step makes them, cost 0.39 s of the
# 1.12 s the coupled zero-pi leaf (m = 300) took on the A4500, against 0.14 s.
const _KRYLOV_PASSES = 1

# The Krylov dimension of a cycle over the number of unlocked columns (1.3 and 1.8 measured within noise of 1.5),
# and the number of blocks of width `b` that gives for `n` columns.
const _KRYLOV_NCV = 1.5
_krylov_blocks(n::Int, b::Int) = max(cld(ceil(Int, _KRYLOV_NCV * n), b), 2)

# The start block of a cycle has a twelfth of the block's columns, between 16 and 32. A narrow block gives a deep
# Krylov space (zero-pi m = 300, 340 columns, 1.0 to 1.4 s at widths 16 to 32 against 1.7 at 43 and 1.8 at 64). The
# width is also the largest multiplicity of a level a cycle resolves (see `_krylov_wide_level`).
_krylov_block(nb::Int) = min(nb, clamp(cld(nb, 12), 16, 32))

# The width of the cycles' start block and the block count of the first cycle, or `nothing` when no cycle runs. The
# cycles need a block of at least two start blocks (32 columns) and room, 4 times the Krylov dimension, so a small
# block or a small operator runs the filter steps alone.
function _krylov_plan(s, N::Int, nb::Int)
    s.krylov > 0 || return nothing
    b = _krylov_block(nb)
    nb >= 2b || return nothing
    q = _krylov_blocks(nb, b)
    return 4 * q * b <= N ? (b, q) : nothing
end

# One block Krylov cycle on the unlocked columns `act = nlock+1:nb`, from the start block in the first `b` columns of
# `bufs[1]`. Q receives the locked columns and then an orthonormal basis of the block Krylov space of p(H) on the
# start block, with p the Chebyshev filter cut at `λcut`. The unlocked (X, HX, θ) are replaced by the lowest Ritz
# pairs of H in that space. Returns the degree, the column applies and whether the cycle was accepted. A cycle
# whose lowest `nwant` Ritz values are worse than `θref` is rejected and leaves (X, HX, θ) as they were.
function _krylov_cycle!(s, H, X, HX, θ, nlock::Int, bufs, Q, HQ, λcut::Real, λmax::Real, b::Int, rng,
                        θref::AbstractVector, nwant::Int, δ::Real)
    nb = size(X, 2)
    act = nlock+1:nb
    na = length(act)
    q = min(_krylov_blocks(na, b), (size(Q, 2) - nlock) ÷ b)                     # q b ≥ na, since nb ≥ 2b
    ncv = q * b
    deg = _chebyshev_degree(s.degree, minimum(θ), λcut, λmax)
    applies = (q - 1) * b * deg + ncv
    small = map(u -> view(u, :, 1:b), bufs)
    L = copyto!(view(Q, :, 1:nlock), view(X, :, 1:nlock))
    block(i) = view(Q, :, nlock+(i-1)*b+1:nlock+i*b)
    _normalize_columns!(small[1])
    _orthonormalize!(s, block(1), small[1], L, small[2], rng)
    for i in 1:q-1
        Z, S, _ = _filter!(s, small, H, block(i), λcut, λmax, deg)
        near = (L, view(Q, :, nlock+max(i-2, 0)*b+1:nlock+i*b))                  # locked, and the last two blocks
        _orthonormalize!(s, block(i + 1), Z, view(Q, :, 1:nlock+i*b), S, rng; passes=_KRYLOV_PASSES, pre=near)
    end
    Qk = view(Q, :, nlock+1:nlock+ncv)
    HQk = view(HQ, :, 1:ncv)
    for j in 1:nb:ncv
        r = j:min(j + nb - 1, ncv)
        mul!(view(HQk, :, r), H, view(Qk, :, r))
    end
    F = eigen(_host_hermitian(Qk' * HQk))
    _cycle_worse(F.values, θref, min(nwant, na), δ) && return deg, applies, false
    mul!(view(X, :, act), Qk, _to_storage(X, F.vectors[:, 1:na]))
    θ[act] .= view(F.values, 1:na)
    # The images of the Ritz vectors by a fresh application of H, which costs less than rotating HQ (zero-pi leaf,
    # m = 300 on the A4500, 340 column applies in 2 ms against 55 ms for the product of 54300 × 522 by 522 × 340).
    mul!(view(HX, :, act), H, view(X, :, act))
    return deg, applies + na, true
end

# Polish rounds tried at return while a fresh residual exceeds max(tol, floor).
const _POLISH_ROUNDS = 3

# The smoothing filter of the polish damps everything above this fraction of the spectrum (from the lowest energy to
# λ_max, or above the solve's last cut if that is higher), at this degree. The wanted pairs lie far below the cut, so
# twenty steps amplify them by about 1e5 over the top of the spectrum.
const _SMOOTH_FRACTION = 0.1
const _SMOOTH_DEGREE = 20

# One polish round of the converged pairs (E, V). A column at the roundoff floor carries rounding along the high end
# of the spectrum, which the smoothing filter removes, and a column locked on a stalled residual also lacks a little
# along the states next to the block, which a filter at the solve's last cut `λcut` and degree `deg` on the columns
# `sel` reduces first. Rayleigh–Ritz is then done in the block's own m dimensions, where no direction has a large
# energy that rounding could mix in (on span[V, H V − V E] the 16001-state transmon leaf came back with residuals of
# 5e-3 in one solve of twelve). On the 16000-point fluxonium grid, 10 to 21 eps·‖H‖ at lock, the smoothing filter
# alone left 10 to 13 on one or two columns and both filters 0.5 to 0.6 on all. Returns E, V and the column applies.
function _polish_pairs(s, H, E::AbstractVector, V::AbstractMatrix, rng, λcut::Real, λmax::Real, deg::Int, sel::AbstractVector{Int})
    m, k = size(V, 2), length(sel)
    bufs = (similar(V), similar(V), similar(V))
    Y = copy(V)
    deg > 0 && k > 0 && (Y[:, sel] = first(_filter!(s, map(b -> view(b, :, 1:k), bufs), H, V[:, sel], λcut, λmax, deg)))
    E1 = minimum(E)
    λs = max(E1 + _SMOOTH_FRACTION * (λmax - E1), λcut)
    ds = min(_SMOOTH_DEGREE, _chebyshev_degree(s.degree, E1, λs, λmax))
    Z, W, S = _filter!(s, bufs, H, Y, λs, λmax, ds)
    _orthonormalize!(s, W, Z, view(V, :, 1:0), S, rng)
    F = eigen(_host_hermitian(W' * mul!(Y, H, W)))
    Vp = W * _to_storage(W, F.vectors)
    foreach(_release!, (bufs..., Y))
    return F.values, Vp, deg * k + (ds + 1) * m
end

# The lowest m of the locked pairs (θ, X), checked with a fresh application of the operator and polished while a
# residual exceeds max(tol, floor). The first round is the smoothing filter alone, and the later ones first filter the
# columns within a factor 10 of the threshold. A round that does not lower the worst residual is dropped. Returns E,
# V (on the storage), the residuals, the floor, the rounds and the column applies.
function _chebyshev_accept(s, H, θ::AbstractVector, X::AbstractMatrix, m::Int, hbound::Real, λcut::Real, λmax::Real, deg::Int, rng)
    idx = sortperm(θ)[1:m]
    E, V = θ[idx], X[:, idx]
    resid = _true_residuals(H, E, V)
    floor = _residual_floor(hbound, E[1])
    limit = _accept_limit(s, floor)
    rounds, applies = 0, m
    while rounds < _POLISH_ROUNDS && maximum(resid) > limit && deg > 0       # deg = 0, no filter ran (nb = N)
        sel = rounds == 0 ? Int[] : findall(>(limit / 10), resid)
        Ep, Vp, mv = _polish_pairs(s, H, E, V, rng, λcut, λmax, _chebyshev_degree(s.degree, minimum(E), λcut, λmax), sel)
        rp = _true_residuals(H, Ep, Vp)
        rounds += 1
        applies += mv + m
        maximum(rp) < maximum(resid) || continue
        _release!(V)
        E, V, resid = Ep, Vp, rp
    end
    _check_accepted(s, resid, floor)
    return E, V, resid, floor, rounds, applies
end

"""
    solve(prob::EigenvalueProblem, alg::ChebyshevFilterEigen; X0=nothing) -> EigenvalueSolution

The lowest `prob.num_eigenpairs` eigenpairs of the Hermitian operator `prob.A` by Chebyshev-filtered subspace
iteration. See [`ChebyshevFilterEigen`](@ref) for the options, the start block and the solution's fields.
"""
function LinearSolve.SciMLBase.solve(prob::LinearSolve.EigenvalueProblem, alg::ChebyshevFilterEigen, args...; kwargs...)
    kw = (; prob.kwargs..., kwargs...)
    _check_eigen_problem(prob, kw)
    A = prob.A
    X0 = get(kw, :X0, prob.u0)
    start = X0 !== nothing ? X0 : alg.seed isa Union{Symbol,AbstractMatrix} ? alg.seed : alg.seed(A)
    m = prob.num_eigenpairs === nothing ? min(size(A, 1), 6) : Int(prob.num_eigenpairs)
    E, V, resid, stats = _chebyshev_solve(alg.solver, A, m, start)
    return LinearSolve.SciMLBase.build_eigenvalue_solution(prob, alg, E, V; resid, stats)
end

# The iteration behind `ChebyshevFilterEigen`, on a block of `nb = min(m + s.extra, N)` columns stored as `s.on`, from
# the start block `start` (`:product`, `:random` or a matrix). Returns the energies, the vectors (host arrays), the
# true residual norms and the statistics.
function _chebyshev_solve(s::ChebyshevFilter, op, m::Int, start)
    ub = _chebyshev_upper_bound(op)
    _check_solve(s, op, m, ub)
    N, T = size(op, 1), eltype(op)
    R = real(T)
    nb = min(m + s.extra, N)
    λmax = R(s.bound === :gershgorin ? ub : s.bound)
    hbound = ub === nothing ? λmax : ub                          # for the roundoff floor, whatever the bound
    g = _chebyshev_guards(s.extra, nb, m)
    H = _chebyshev_operator(op, s.on, nb)
    # Krylov cycles run from the default product seed only. Its product states are then built on the storage and
    # start the solve as they stand, and the random draws come from a generator of the solve's own.
    plan = start === :product ? _krylov_plan(s, N, nb) : nothing
    P = plan === nothing ? nothing : _product_block(op, s.on, nb)
    kb, kq = P === nothing ? (0, 0) : plan
    rng = P === nothing ? Random.default_rng() : Random.Xoshiro(_KRYLOV_RNG_SEED)
    A = P === nothing ? adapt(s.on, convert(Matrix{T}, _chebyshev_start(op, T, N, nb, start, rng))) : P
    bufs = (A, similar(A), similar(A))                           # the start block and two scratch blocks
    X, HX = similar(A), similar(A)                               # the Ritz vectors and their images
    kleft, kfrom = P === nothing ? 0 : s.krylov, 1               # the cycles still allowed, and the first iteration that may be one
    fromseed = false                                             # whether the first cycle is still to start from the product states
    θseed = nothing
    matvecs = nb
    if P !== nothing
        HP = mul!(bufs[2], H, P)
        G = _host_hermitian(P' * HP)
        kfrom = _krylov_hold(G, HP)                              # optional, the invariant-seed hold (without this line kfrom stays 1)
        if kfrom > 1
            # Cycles that wait start from the block the filter steps leave, so those start from the admixed seed.
            θseed = Vector{R}(eigvals(G))
            copyto!(A, _product_start(op, T, nb))
            matvecs += nb
        else
            # The Ritz values of the product states place the first filter. The first cycle starts from `kb` random
            # combinations of their Ritz vectors, kept in the first columns of X, with the seed's random admixture.
            F = eigen(G)
            θseed = Vector{R}(F.values)
            _check_bound(s, θseed, λmax)
            fromseed = true
            V = view(X, :, 1:kb)
            mul!(V, P, _to_storage(X, F.vectors * randn(rng, T, nb, kb)))
            Rn = _to_storage(X, randn(rng, T, N, kb))
            V .+= (_SEED_ADMIXTURE .* _colnorms(V) ./ _colnorms(Rn)) .* Rn
        end
    end
    θ = fromseed ? copy(θseed) : _seed_ritz!(s, H, X, HX, bufs, rng, λmax)

    res, prev = fill(R(Inf), nb), fill(R(Inf), nb)
    nlock = it = deg = 0
    λcut = R(NaN)
    need = m
    cycles = rejected = kmatvecs = 0
    checked = fallback = false
    Q = HQ = nothing
    # The Krylov start could not be trusted. The solve starts again from the admixed product seed with filter steps
    # alone, which keep the whole seed block. Its Rayleigh–Ritz is iteration `it`, so the callback's numbers, the
    # `maxiter` budget and the column applies carry on, and the work blocks and the operator copy are used again.
    function restart!()
        fallback, fromseed, kleft = true, false, 0
        copyto!(A, _product_start(op, T, nb))
        θ = _seed_ritz!(s, H, X, HX, bufs, rng, λmax)
        matvecs += nb
        fill!(res, Inf)
        nlock, deg, λcut = 0, 0, R(NaN)
        return nothing
    end
    while true
        act = nlock+1:nb
        if !fromseed                                             # the product states were never rotated into X
            prev[act] .= view(res, act)
            res[act] .= _residual_norms!(view(bufs[1], :, 1:length(act)), view(X, :, act), view(HX, :, act), view(θ, act))
        end
        floor = _residual_floor(hbound, minimum(θ))
        nlock = _lock_count(s, θ, res, prev, nlock, floor, λcut, λmax, deg, nb == N)
        s.callback === nothing ||
            s.callback((; iteration=it, λ=copy(θ), residuals=copy(res), n_locked=nlock, λ_cut=λcut, λ_max=λmax, degree=deg))
        need = m + _counted_guards(θ, m, g, λcut, λmax, deg)
        if _chebyshev_done(θ, nlock, m, need)
            (cycles == 0 || fallback) && break
            # A block that cycles built is checked before it is accepted. One that lacks a state, or may lack a copy
            # of a wide level, sends the solve to the restart.
            Es, δ = sort(θ), _krylov_slack(s, floor)
            lacking = _above_seed(Es, θseed, m, δ)
            wide = !lacking && _krylov_wide_level(Es, m, kb, δ)
            if wide                                              # optional, the completeness test (without this block every wide level takes the restart)
                wide, mv = _completeness_test(s, op, H, X, HX, bufs, θ, nlock, m, δ, λmax, rng)
                matvecs += mv
                checked = true
            end
            (lacking || wide) || break
            it += 1
            restart!()
            continue
        end
        _check_maxiter(s, it, θ, res, nlock, m, need, floor, λcut, λmax, deg)
        it += 1
        act = nlock+1:nb
        na = length(act)
        λcut = _chebyshev_cut(θ, λmax)
        _check_cut(s, θ, λcut, λmax, N)
        # A Krylov cycle while wanted columns are unlocked, at most `s.krylov` of them, then filter steps. The first
        # iteration that could be a cycle and is not one ends them.
        if kleft > 0 && it >= kfrom
            if (cycles == 0 || nlock < m) && na >= kb
                Q === nothing && (Q = similar(X, N, kq * kb); HQ = similar(Q))
                S0 = view(bufs[1], :, 1:kb)
                fromseed ? copyto!(S0, view(X, :, 1:kb)) : mul!(S0, view(X, :, act), _to_storage(X, randn(rng, T, na, kb)))
                kdeg, mv, accepted = _krylov_cycle!(s, H, X, HX, θ, nlock, bufs, Q, HQ, λcut, λmax, kb, rng,
                                                    fromseed ? θseed : θ[act], max(m - nlock, 0), _krylov_slack(s, floor))
                kmatvecs += mv
                matvecs += mv
                if accepted
                    cycles += 1
                    kleft -= 1
                    deg, fromseed = kdeg, false
                    # A cycle can leave a column's residual higher than it found it, so the stall rule, which reads
                    # an unhalved residual as a column at the roundoff floor, must not compare across one (on the
                    # 16001-state transmon leaf, stall locks after a cycle raised at return in 7 of 12 solves).
                    res[act] .= Inf
                    _check_bound(s, view(θ, act), λmax)
                    continue
                end
                rejected += 1
            end
            kleft = 0
            # A rejected first cycle leaves no block to go on from, since the product states were never rotated into X.
            fromseed && (restart!(); continue)
        end
        Q === nothing || (foreach(_release!, (Q, HQ)); Q = HQ = nothing)          # the cycles are over
        deg = _chebyshev_degree(s.degree, minimum(θ), λcut, λmax)
        Z, W, S = _filter!(s, map(b -> view(b, :, 1:na), bufs), H, view(X, :, act), λcut, λmax, deg)
        _orthonormalize!(s, W, Z, view(X, :, 1:nlock), S, rng)
        matvecs += (deg + 1) * na
        θ[act] .= _rayleigh_ritz!(view(X, :, act), view(HX, :, act), W, mul!(Z, H, W))   # Z is free after orthonormalization
        _check_bound(s, view(θ, act), λmax)
    end
    E, V, resid, floor, polish_rounds, mv = _chebyshev_accept(s, H, view(θ, 1:nlock), X, m, hbound, λcut, λmax, deg, rng)
    Vh = adapt(Array, V)                                         # the only host copy of the vectors
    foreach(_release!, (Q, HQ, bufs..., X, HX, V))
    krylov = cycles + rejected == 0 ? nothing : (; block=kb, cycles, rejected, matvecs=kmatvecs, fallback, checked)
    stats = (; converged=m, iterations=it, matvecs=matvecs + mv, locked=nlock, guards=need - m, degree=deg, λ_cut=λcut,
             λ_max=λmax, floor, polish_rounds, krylov)
    return E, Vh, resid, stats
end

"""
    solve(s::ChebyshevFilter, H::KronFreeOperator, m) -> (E, V)

The lowest `m` eigenpairs of `H` (`E` ascending, host arrays), by Chebyshev-filtered subspace
iteration on a block of `nb = min(m + s.extra, N)` columns stored as `s.on` (an operator stored
elsewhere is copied there, data and scratch, for the solve). See [`ChebyshevFilter`](@ref).
It poses a LinearSolve `EigenvalueProblem` and solves it with [`ChebyshevFilterEigen`](@ref).
"""
function solve(s::ChebyshevFilter, H::KronFreeOperator, m::Int)
    prob = LinearSolve.EigenvalueProblem(H; num_eigenpairs=m, eigentarget=LinearSolve.EigenvalueTarget.SmallestRealPart)
    sol = LinearSolve.solve(prob, ChebyshevFilterEigen(s))
    return sol.u, sol.vectors
end

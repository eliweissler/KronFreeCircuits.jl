# ChebyshevFilter: Chebyshev-filtered block subspace iteration (Zhou–Saad ChFSI) on the package
# operator, host or device. The block, its image under H and the recurrence
# scratch stay on the solver's storage; only nb × nb matrices (Gram, Rayleigh–Ritz, rotations) and
# 1 × nb rows (column norms, Ritz values) cross to the host, plus the seed going in and the result
# coming out. Acceptance is the true residual against the package operator.

# Relative eigenvalue cutoff of the unit-diagonal Gram matrix in SVQB.
const _SVQB_CUTOFF = 1e-12

# Columns lock below this fraction of tol, leaving the fresh acceptance residual a margin over the Rayleigh–Ritz one.
const _LOCK_FRACTION = 0.5

# Columns also lock below this multiple of the roundoff floor 10 eps·‖H‖. Each block vector is a combination of
# nb columns, so it carries rounding of a few eps along the high end of the spectrum, which alone gives a residual
# of several eps·‖H‖. On the 8000-point fluxonium grid the stalled residuals were 7 to 11 eps·‖H‖, against 5.3 for
# LAPACK's own eigenvectors, so half the floor was out of reach. Pairs locked at the floor are polished before
# acceptance (`_polish_pairs`).
const _FLOOR_LOCK = 2
_lock_threshold(tol::Real, floor::Real) = max(_LOCK_FRACTION * tol, _FLOOR_LOCK * floor)
_floor_bound(tol::Real, floor::Real) = _FLOOR_LOCK * floor > _LOCK_FRACTION * tol

# When the floor sets the lock threshold, a column also locks once its residual has stalled: below this multiple of
# the floor and less than halved by a filter whose log-gain at its Ritz value promised at least `_STALL_GAIN` (a factor
# of about 10). A weak filter's slow but steady progress is not a stall (the 7999-state transmon leaf at degree 100
# gains 1.7 per iteration and would lock early, then fail the polish). The stall level grows with the grid (about 1, 4.5, 9 and 20
# eps·‖H‖ on the 1000- to 16000-point fluxonium grids), and the polish takes it below the floor (16000 points: 15 to 23
# down to 1 to 3 eps·‖H‖ in two rounds). A stalled column the polish cannot bring under the floor raises at return.
const _STALL_LOCK = 100
const _STALL_GAIN = 3.0
_stalled(r::Real, rprev::Real, floor::Real, gain::Real) = gain >= _STALL_GAIN && r <= _STALL_LOCK * floor && r > rprev / 2

# Polish rounds tried at return while a fresh residual exceeds max(tol, floor).
const _POLISH_ROUNDS = 3

# One polish round: Rayleigh–Ritz on span[V, H V − V diag(E)], keeping the lowest m. The residual directions carry
# the rounding left along the high end of the spectrum, and the projection removes most of it. On the 8000-point
# fluxonium grid one round took the residuals from 8 to 10 eps·‖H‖ down to 2 to 6.6. H is applied in halves of
# m columns, within the operator's block capacity.
function _polish_pairs(s, H, E::AbstractVector, V::AbstractMatrix, rng)
    m = size(V, 2)
    Z = similar(V, size(V, 1), 2m)
    copyto!(view(Z, :, 1:m), V)
    RV = view(Z, :, m+1:2m)
    mul!(RV, H, V)
    RV .-= V .* _to_storage(V, reshape(E, 1, :))
    _normalize_columns!(Z)
    W = similar(Z)
    _svqb!(W, Z, view(V, :, 1:0), similar(Z), rng)
    HW = similar(W)
    mul!(view(HW, :, 1:m), H, view(W, :, 1:m))
    mul!(view(HW, :, m+1:2m), H, view(W, :, m+1:2m))
    F = eigen(_host_hermitian(W' * HW))
    Vp = W * _to_storage(W, F.vectors[:, 1:m])
    return F.values[1:m], Vp
end

# The Hermitian part of a small matrix, on the host.
_host_hermitian(G::AbstractMatrix) = (Gh = Array(G); Hermitian((Gh + Gh') / 2))

# Divide every column of `Z` by its norm (a zero column stays zero).
function _normalize_columns!(Z::AbstractMatrix)
    Z ./= max.(_colnorms(Z), floatmin(real(eltype(Z))))
    return Z
end

# One step of the three-term recurrence T_{k+1} = 2 x T_k − T_{k−1} with x = (H − c) / e:
# `C ← (2/e)(H B − c B) − A`. Allocates nothing beyond the operator's reserved scratch. An operator stored as
# fused bands does the step in one pass (`_cheb_bands!`), which on the coupled zero-pi leaf took the CPU solve
# from 13.8 to 8.1 s and the A4500 solve from 2.98 to 2.70 s.
function _chebyshev_step!(C::AbstractMatrix, H::KronFreeOperator, B::AbstractMatrix, A::AbstractMatrix, c::Real, e::Real)
    H.bands !== nothing && eltype(C) == eltype(H) && return _cheb_bands!(C, H.bands, B, A, 2 / e, 2c / e)
    return _chebyshev_step_generic!(C, H, B, A, c, e)
end
# Any other operator: one `mul!` and one broadcast. An operator type with a fused step adds a method as above.
_chebyshev_step!(C::AbstractMatrix, H, B::AbstractMatrix, A::AbstractMatrix, c::Real, e::Real) =
    _chebyshev_step_generic!(C, H, B, A, c, e)
function _chebyshev_step_generic!(C, H, B, A, c, e)
    mul!(C, H, B)
    C .= (2 / e) .* (C .- c .* B) .- A
    return C
end

"""
    _chebyshev_filter!(A, B, C, H, X, λcut, λmax, degree, rescale_every) -> Z

`Z = T_degree((H − c) / e) X` with `c = (λmax + λcut) / 2`, `e = (λmax − λcut) / 2`, up to a positive
scale per column. Every `rescale_every` steps the live pair is divided column-wise by the norm of the
newer member. `A`, `B` and `C` are scratch of `X`'s size, and the result is one of them.
"""
function _chebyshev_filter!(A, B, C, H, X, λcut::Real, λmax::Real, degree::Int, rescale_every::Int)
    c = (λmax + λcut) / 2
    e = (λmax - λcut) / 2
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

# Z ← Z − L (L' Z), twice (classical Gram–Schmidt against the orthonormal columns of L, repeated).
function _project_out!(Z::AbstractMatrix, L::AbstractMatrix)
    size(L, 2) == 0 && return Z
    for _ in 1:2
        mul!(Z, L, L' * Z, -one(eltype(Z)), one(eltype(Z)))
    end
    return Z
end

# One SVQB pass: the Gram matrix of Z with unit diagonal, its eigendecomposition on the host, and the
# directions with eigenvalue above `_SVQB_CUTOFF` times the largest, written orthonormal into the first
# k columns of W. Returns k (0 for an all-zero block).
function _svqb_pass!(W::AbstractMatrix, Z::AbstractMatrix)
    size(Z, 2) == 0 && return 0
    R = real(eltype(Z))
    G = _host_hermitian(Z' * Z)
    d = 1 ./ sqrt.(max.(real(diag(G)), floatmin(R)))
    F = eigen(Hermitian(d .* Matrix(G) .* transpose(d)))
    top = maximum(F.values)
    keep = top > 0 ? findall(>(_SVQB_CUTOFF * top), F.values) : Int[]
    k = length(keep)
    k == 0 && return 0
    M = (d .* view(F.vectors, :, keep)) ./ transpose(sqrt.(F.values[keep]))
    mul!(view(W, :, 1:k), Z, _to_storage(Z, M))
    return k
end

# SVQB of Z against the locked columns L into W (same width as Z): two passes; dropped directions are
# refilled with random vectors (host `randn` copied to the storage) orthogonalized the same way. A random
# column that loses all but a √eps fraction of its norm to the projections against L and the kept columns
# has no room left and is zeroed (dropped); after 10 refill rounds short of the width, an error. A final
# projection against L removes round-off the 1/√λ scaling amplified along it. Z and S are consumed as scratch.
function _svqb!(W::AbstractMatrix, Z::AbstractMatrix, L::AbstractMatrix, S::AbstractMatrix, rng)
    N, na = size(Z)
    _project_out!(Z, L)
    k1 = _svqb_pass!(S, Z)
    k = _svqb_pass!(W, view(S, :, 1:k1))
    refills = 0
    while k < na
        refills += 1
        refills > 10 && error("ChebyshevFilter: SVQB could not refill $(na - k) dropped directions with random vectors; " *
                              "the block is wider than the space left beside the locked columns")
        r = na - k
        Rr = view(Z, :, 1:r)
        copyto!(Rr, randn(rng, eltype(Z), N, r))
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

# Largest ratio of the diagonal entries of a pass's Cholesky factor U accepted by Cholesky-QR. The ratio
# bounds the condition number of the block from below. Two passes give an orthonormal block to working
# precision while that condition number stays below about 1/√eps (CholeskyQR2, Fukaya et al. 2014), so a
# ratio above `0.1/√eps` hands the block to SVQB.
_cholqr_limit(::Type{R}) where {R} = R(0.1) / sqrt(eps(R))

# Cholesky-QR of Z against the locked columns L into W, two passes (CholeskyQR2, S is scratch). A pass whose
# Cholesky factorization fails or whose factor is too ill-conditioned (`_cholqr_limit`) falls back to SVQB
# of Z, which drops and refills dependent directions. Z is left intact by the passes, so the fallback sees it.
function _cholqr!(W::AbstractMatrix, Z::AbstractMatrix, L::AbstractMatrix, S::AbstractMatrix, rng)
    _project_out!(Z, L)
    R = real(eltype(Z))
    src = Z
    for dst in (S, W)
        F = cholesky(_host_hermitian(src' * src); check=false)
        issuccess(F) || return _svqb!(W, Z, L, S, rng)
        d = abs.(diag(F.U))
        (minimum(d) > 0 && maximum(d) / minimum(d) <= _cholqr_limit(R)) || return _svqb!(W, Z, L, S, rng)
        mul!(dst, src, _to_storage(src, inv(F.U)))
        src = dst
    end
    _project_out!(W, L)                     # round-off the U⁻¹ scaling amplified along L
    return W
end

_orthonormalize!(s, W, Z, L, S, rng) =
    s.ortho === :svqb ? _svqb!(W, Z, L, S, rng) : _cholqr!(W, Z, L, S, rng)

# Rayleigh–Ritz on the orthonormal block W with HW = H W: the Ritz vectors and their images written
# into Xa and HXa (which must not alias W, HW); returns the ascending Ritz values (host).
function _rayleigh_ritz!(Xa, HXa, W, HW)
    F = eigen(_host_hermitian(W' * HW))
    Q = _to_storage(W, F.vectors)
    mul!(Xa, W, Q)
    mul!(HXa, HW, Q)
    return F.values
end

# True residual norms ‖HX_j − θ_j X_j‖ (host vector), with S scratch of X's size.
function _residual_norms!(S, X, HX, θ::AbstractVector)
    S .= HX .- X .* _to_storage(X, reshape(θ, 1, :))
    return vec(Array(_colnorms(S)))
end

# The lower end of the damped interval: the largest Ritz value θ_nb of the current block (Zhou–Saad's
# choice, as in the validated spike). Every block direction is then amplified, the lowest m by the
# most, and the asymptotic rate of the m-th is T_p(x(λ_{nb+1})) / T_p(x(λ_m)), set by the whole block.
# A cut at θ_{m+1} (with or without a margin) took 2–3 times the iterations on the zero-pi leaf, since
# it leaves the extra columns in the damped interval, where they carry no convergence.
# A block that reaches the top of the spectrum (nb close to N, the bound exact) can hold Ritz values at λ_max
# up to round-off, on either side of it. Those columns are already the top eigenvectors, so the cut is the
# largest Ritz value clearly below λ_max, and the filter leaves the top columns unamplified (T_d(1) = 1).
function _chebyshev_cut(θ::AbstractVector, m::Int, λmax::Real)
    k = findlast(<(λmax - 1000 * eps(typeof(λmax)) * max(abs(λmax), one(λmax))), θ)
    return k === nothing ? θ[end] : θ[k]
end

# The degree applied in one iteration: `degree`, lowered so that the filter amplifies the lowest Ritz
# value θ_1 (minimum over the block, locked columns included) at most 1/√eps over the cut, |T_d(x(θ_1))| = cosh(d acosh|x(θ_1)|) ≤ 1/√eps.
# Past that, a column whose own Ritz value sits near the cut is swamped by its (round-off or
# not-yet-converged) components along the lowest states: the filtered block's condition number exceeds
# 1/√eps, Cholesky-QR breaks down and SVQB's truncation mixes the dropped differences into the leading
# directions, which stalls the lowest residuals near √eps ‖H‖. On a narrow spectrum (the three-oscillator
# test: λ_max ≈ 17 against a ground state at 0.46) the unlowered degree-100 filter amplifies θ_1 by
# about 1e91 and the cap binds hard (degree 14 of 100); on a grid leaf with a large Gershgorin bound it
# binds moderately (the small zero-pi leaf runs at degree 65–81 of 100, lower in a random seed's first
# iterations, so a requested degree above about 80 buys nothing there).
function _chebyshev_degree(degree::Int, θ1::Real, λcut::Real, λmax::Real)
    x = abs((θ1 - (λmax + λcut) / 2) / ((λmax - λcut) / 2))
    x > 1 || return degree
    cap = acosh(inv(sqrt(eps(typeof(x))))) / acosh(x)
    return cap >= degree ? degree : max(floor(Int, cap), 1)
end

_bound_name(s) = s.bound === :gershgorin ? "the Gershgorin bound" : "the user bound bound = $(s.bound)"

# Any Rayleigh quotient above λmax proves the bound wrong (θ ≤ λ_max(H) ≤ bound for a valid one).
function _check_bound(s, θ::AbstractVector, λmax::Real)
    slack = sqrt(eps(typeof(λmax))) * max(abs(λmax), one(λmax))
    top = maximum(θ)
    top <= λmax + slack ||
        error("ChebyshevFilter: a Ritz value $top exceeds the upper end λ_max = $λmax of the filter interval " *
              "($(_bound_name(s))), so the bound is below the true largest eigenvalue; use bound=:gershgorin")
    return nothing
end

# Above this axis dimension `seed = :product` falls back to a random seed (see `solve`).
const _SEED_AXIS_MAX = 2000

# The relative size of the random block added to the product seed. A filter step's gain is capped at
# about 1/√eps ≈ 7e7 over λ_cut (`_chebyshev_degree`), so a component of relative size δ along a low
# state the product states miss (their span can be exactly invariant under H) reaches O(1) only after
# about log(1/δ) / log(7e7) filter steps beyond the first. At δ = √eps (LOBPCG's seed perturbation) the
# component is still ≈ 1e-8 after one step, below the lowest columns, which are then exact and lock at
# once; at δ = 1e-2 it dominates a column within the first iteration or two. The cost is a seed 1e-2
# off the product states, which the first filter step removes.
const _SEED_ADMIXTURE = 1e-2

# The guard columns beyond m that must also lock before the iteration stops, as LOBPCG's
# `n_conv_check = m + g`: up to `_CHEBYSHEV_GUARDS`, and always one extra column fewer than `extra`. The
# top column of the block sets λ_cut = θ_nb, so its own Ritz value sits at the cut, where the filter
# separates nothing: a guard there would never converge (measured: extra = 1 with one guard ran out of
# maxiter on every probe).
const _CHEBYSHEV_GUARDS = 4
_chebyshev_guards(extra::Int) = min(extra - 1, _CHEBYSHEV_GUARDS)

# A guard column counts only while the last filter's log-gain at its Ritz value, deg · acosh|x(θ_j)| with x
# the affine map of the filter interval [λ_cut, λ_max] onto [−1, 1], is at least this fraction of the
# log-gain at the m-th lowest Ritz value θ_m (the highest wanted state). A column's unwanted components lie
# at or above the cut, where |T| ≤ 1, so its residual falls by about exp(−log-gain) per iteration relative
# to them. A guard (near-)degenerate with the top column, which sets the cut, has log-gain ≈ 0 and would
# never lock (a 2-fold level at the top of the block, or a pair 1e-7 apart): its ratio is ≈ 0 and it is
# waived. When
# the filter is weak everywhere (a spectral bound far above the block, so every column gains little per
# iteration) the ratios stay near 1 and the guards are kept: a test on the absolute gain (round 2 counted
# a guard only above a gain of 1e3) waived them all there and accepted a block that had not yet surfaced a
# missing low state. The reference is θ_m, not the bottom Ritz value θ_1 (round 3's choice): a ground state
# far below the rest (θ_1 = −1e4, the other states near 0) gains so much more than every guard that their
# ratios were ≈ 0.03, every guard was waived from the first iteration, and with extra = 2–5 and tol = 1e-3
# a state at −0.5 outside the seed span was missed with passing residuals. Against θ_m a deep ground state
# cannot waive the guards protecting the states above it. The ratio compares a guard with the m-th wanted
# column's own rate, so a counted guard needs at most about 1 / 0.1 = 10 times its iterations, usually far
# fewer; near the cut that is the price of the guards at small `extra` (three oscillators, m = 8,
# extra = 5: 7 iterations, against 2 with no guards). A
# larger fraction is not safe: at 0.5 a weak-filter solve with extra = 2 waived its guard while the column
# carrying the missing state descended through the guard's energy (ratio briefly ≈ 0) and returned a
# wrong ground state; at 0.1 that window is narrow and the solve raises the maxiter error instead.
const _GUARD_GAIN_FRACTION = 0.1

# The filter's log-gain at Ritz value t per unit degree: acosh|x(t)|, zero at or inside the damped interval.
function _log_gain(t::Real, λcut::Real, λmax::Real)
    x = abs((t - (λmax + λcut) / 2) / ((λmax - λcut) / 2))
    return x > 1 ? acosh(x) : zero(x)
end

# The number of leading guard columns m+1 : m+g whose log-gain under the last filter (cut λcut, degree deg)
# is at least `_GUARD_GAIN_FRACTION` times that of the m-th lowest Ritz value; θ ascends over them, so the
# counted ones are a prefix. All g before the first filter (no cut yet; the loop cannot stop then anyway),
# and when the m-th lowest Ritz value itself gains nothing (no reference rate to compare with).
function _counted_guards(θ::AbstractVector, m::Int, g::Int, λcut::Real, λmax::Real, deg::Int)
    (deg > 0 && isfinite(λcut)) || return g
    ref = _log_gain(partialsort(θ, m), λcut, λmax)
    ref > 0 || return g
    k = 0
    for j in m+1:m+g
        _log_gain(θ[j], λcut, λmax) >= _GUARD_GAIN_FRACTION * ref || break
        k += 1
    end
    return k
end

# The product seed `P` plus, column by column, a random vector of norm `_SEED_ADMIXTURE` times the
# column's (a fixed generator, so the seed is reproducible).
function _admixed_seed(T, P)
    X = Matrix{T}(Array(P))
    rng = Random.MersenneTwister(0x4346)
    for j in axes(X, 2)
        c = view(X, :, j)
        r = randn(rng, T, length(c))
        c .+= (_SEED_ADMIXTURE * norm(c) / norm(r)) .* r
    end
    return X
end

# Why the iteration has not stopped, for the maxiter error; `need` is m plus the guard columns.
function _not_done_reason(θ::AbstractVector, res::AbstractVector, nlock::Int, m::Int, tol::Real; need::Int=m)
    nlock < need && return "only $nlock of $need eigenpairs converged ($m wanted and $(need - m) guard columns; largest " *
                           "unconverged residual $(maximum(view(res, nlock+1:length(θ)))) > tol = $tol)" *
                           (nlock >= m ? "; the unconverged columns are guards: raise extra (so the guards lie further " *
                                         "below λ_cut) or maxiter" : "")
    return "the lowest $need columns are locked, but the unlocked Ritz value $(θ[nlock+1]) (residual $(res[nlock+1]) > " *
           "tol = $tol) lies below the $m-th locked energy $(partialsort(θ[1:nlock], m)), a lower state not yet converged"
end

# Below this log-gain of the last filter at the m-th lowest Ritz value, deg · acosh|x(θ_m)|, the maxiter error calls
# the filter weak: the residuals fall by about cosh of it per iteration. Measured (transmon charge bases, three
# oscillators, zero-pi and fluxonium leaves, the weak-filter traps): solves at log-gain 4 to 17 converge in 2 to 9
# iterations, at 2.0 to 2.8 in 14 to 21, at 1.1 to 1.4 in 31 to 52 (the 7999-state transmon leaf at m = 6: 1.13, 52
# iterations against maxiter = 50), and at 0.3 to 0.75 they fail within maxiter = 50; every maxiter error at a
# log-gain above 4 came from a small maxiter (1 to 3).
const _WEAK_FILTER_GAIN = 2.0

# For the maxiter error, when the last filter (cut λcut, degree deg, not lowered by the cap) was weak.
function _weak_filter_hint(s, θ::AbstractVector, m::Int, λcut::Real, λmax::Real, deg::Int)
    deg == s.degree || return ""
    gain = deg * _log_gain(partialsort(θ, m), λcut, λmax)
    gain < _WEAK_FILTER_GAIN || return ""
    sig(v) = round(v; sigdigits=3)
    return "; the filter is weak: its log-gain at the $m-th lowest Ritz value is degree·acosh|x| = $(sig(gain)) " *
           "(λ_cut = $(sig(λcut)) against λ_max = $(sig(λmax))), so the residuals fell by only about " *
           "cosh($(sig(gain))) ≈ $(sig(cosh(gain))) per iteration; raise " *
           (s.degree < _MAX_DEGREE ? "degree (at most $_MAX_DEGREE, now $(s.degree)) or maxiter" : "maxiter") *
           (s.bound === :gershgorin ? "" : ", lower bound = $(s.bound) toward the largest eigenvalue of H") *
           ", or use ShiftInvert on the CPU"
end

# Stop once the lowest `need` (m plus guards) columns are locked and no unlocked Ritz value lies below the
# m-th locked energy.
function _chebyshev_done(θ::AbstractVector, nlock::Int, m::Int, need::Int=m)
    nlock >= need || return false
    nlock == length(θ) && return true
    return θ[nlock+1] >= partialsort(θ[1:nlock], m)
end

"""
    ChebyshevFilterEigen(; tol=1e-8, degree=2000, extra=40, maxiter=50, rescale_every=20, ortho=:cholqr,
                         bound=:gershgorin, seed=:product, on=Array, callback=nothing)

Chebyshev-filtered subspace iteration as a LinearSolve eigenvalue algorithm, a subtype of
`LinearSolve.AbstractEigenvalueAlgorithm`. It is the implementation behind [`ChebyshevFilter`](@ref), which
documents the method, the options it shares with this type, the stop rule and the references.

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
  An operator with no product structure starts from a random block.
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
polish_rounds)`. A solve that does not converge raises an error, as `ChebyshevFilter` does, so a returned solution
always has the return code `Success`.
"""
struct ChebyshevFilterEigen <: LinearSolve.AbstractEigenvalueAlgorithm
    tol::Float64
    degree::Int
    extra::Int
    maxiter::Int
    rescale_every::Int
    ortho::Symbol
    bound::Union{Symbol,Float64}
    seed::Any
    on::Any
    callback::Any
    function ChebyshevFilterEigen(tol::Real, degree::Integer, extra::Integer, maxiter::Integer, rescale_every::Integer,
                                  ortho::Symbol, bound::Union{Symbol,Real}, seed, on, callback)
        _check_chebyshev_options(tol, degree, extra, maxiter, rescale_every, ortho, bound)
        seed isa Symbol && !(seed in (:product, :random)) &&
            throw(ArgumentError("ChebyshevFilter: seed must be :product, :random, a matrix or a function A -> block, got $(repr(seed))"))
        return new(tol, degree, extra, maxiter, rescale_every, ortho, bound isa Real ? Float64(bound) : bound, seed, on, callback)
    end
end
ChebyshevFilterEigen(; tol=1e-8, degree=2000, extra=40, maxiter=50, rescale_every=20, ortho=:cholqr, bound=:gershgorin,
                     seed=:product, on=Array, callback=nothing) =
    ChebyshevFilterEigen(tol, degree, extra, maxiter, rescale_every, ortho, bound, seed, on, callback)
ChebyshevFilterEigen(s::ChebyshevFilter) =
    ChebyshevFilterEigen(s.tol, s.degree, s.extra, s.maxiter, s.rescale_every, s.ortho, s.bound, s.seed, s.on, s.callback)

# What the iteration asks of an operator beyond `size`, `eltype` and `mul!` on blocks. Each has a fallback for any
# operator and a method for the package operator. A fused recurrence step is a method of `_chebyshev_step!`.

# An upper bound on the largest eigenvalue, or `nothing` when the operator type offers none.
_chebyshev_upper_bound(H::KronFreeOperator) = gershgorin_bound(H)
_chebyshev_upper_bound(A::AbstractMatrix) = maximum(sum(abs, A; dims=2))
_chebyshev_upper_bound(A) = nothing

# Raises when the storage `on` cannot hold the operator's block.
function _chebyshev_check_storage(::KronFreeOperator, on)
    if on !== Array && Base.get_extension(KronFreeCircuits, :KronFreeCircuitsCUDAExt) === nothing
        throw(ArgumentError("ChebyshevFilter(on=$on) needs `using CUDA, cuTENSOR` so the KronFreeCircuits CUDA extension " *
                            "loads; without it the device path falls back to allocating methods"))
    end
    return nothing
end
_chebyshev_check_storage(A, on) = nothing

# The operator stored as `on`, ready to apply blocks of `nb` columns.
function _chebyshev_operator(H::KronFreeOperator, on, nb::Int)
    H = _on_storage(H, on; capacity=max(nb, _block_capacity(H)))             # the operator lives with the block
    _block_capacity(H) < nb && (H = with_block_capacity(H, nb))
    return H
end
_chebyshev_operator(A, on, nb::Int) = adapt(on, A)

# The start block of `seed = :product` on the host, or `nothing` when the operator has no product seed.
# The product seed gets a random admixture (`_SEED_ADMIXTURE`): its span can be
# exactly invariant under H and miss a low state entirely, which no filter could then amplify.
# The product seed diagonalizes every axis densely, which on one large axis is the whole problem (a single-mode
# leaf of 8000 grid points took 37 s there and 16000 points 4.5 minutes), so above `_SEED_AXIS_MAX` it is random.
_chebyshev_product_start(H::KronFreeOperator, ::Type{T}, nb::Int) where {T} =
    maximum(H.dims) <= _SEED_AXIS_MAX ? _admixed_seed(T, product_seed(H, nb)) : nothing
_chebyshev_product_start(A, ::Type, nb::Int) = nothing

# The host start block of `nb` columns: the warm start `X0` when given, else the algorithm's seed. A given block of k
# columns is used as it stands, cut to the block width or filled up to it with columns k+1 to nb of the product start
# (random columns for an operator without one). Random filling columns put the block's top Ritz value in the middle
# of the spectrum, and the high cut then weakens the filter (three oscillators, m = 8 of 20 columns warm from the
# converged vectors, 5 iterations against 3 from the product seed).
function _chebyshev_start(s, A, ::Type{T}, N::Int, nb::Int, X0, rng) where {T}
    seed = X0 !== nothing ? X0 : s.seed isa Union{Symbol,AbstractMatrix} ? s.seed : s.seed(A)
    if seed === :product
        P = _chebyshev_product_start(A, T, nb)
        return P === nothing ? randn(rng, T, N, nb) : P
    end
    seed === :random && return randn(rng, T, N, nb)
    seed isa AbstractMatrix ||
        throw(ArgumentError("ChebyshevFilter: the start block must be a matrix, got a $(typeof(seed))"))
    size(seed, 1) == N ||
        throw(ArgumentError("ChebyshevFilter: the start block has $(size(seed, 1)) rows, the operator dimension is $N"))
    k = min(size(seed, 2), nb)
    X = Matrix{T}(undef, N, nb)
    copyto!(view(X, :, 1:k), Array(view(seed, :, 1:k)))
    if k < nb
        P = _chebyshev_product_start(A, T, nb)
        copyto!(view(X, :, k+1:nb), P === nothing ? randn(rng, T, N, nb - k) : view(P, :, k+1:nb))
    end
    return X
end

# True residual norms ‖H v_j − E_j v_j‖ of the columns of `V` (host vector), with a fresh application of `H`.
function _true_residuals(H, E::AbstractVector, V::AbstractMatrix)
    R = mul!(similar(V), H, V)
    R .-= V .* _to_storage(V, reshape(E, 1, :))
    return vec(Array(_colnorms(R)))
end

"""
    solve(prob::EigenvalueProblem, alg::ChebyshevFilterEigen; X0=nothing) -> EigenvalueSolution

The lowest `prob.num_eigenpairs` eigenpairs of the Hermitian operator `prob.A` by Chebyshev-filtered subspace
iteration. See [`ChebyshevFilterEigen`](@ref) for the options, the start block and the solution's fields.
"""
function LinearSolve.SciMLBase.solve(prob::LinearSolve.EigenvalueProblem, alg::ChebyshevFilterEigen, args...; kwargs...)
    prob.B === nothing ||
        throw(ArgumentError("ChebyshevFilterEigen solves the standard problem only, got a generalized one (B is given)"))
    prob.shift === nothing ||
        throw(ArgumentError("ChebyshevFilterEigen has no shift-and-invert, got shift = $(prob.shift)"))
    prob.eigentarget == LinearSolve.EigenvalueTarget.SmallestRealPart ||
        throw(ArgumentError("ChebyshevFilterEigen computes the lowest eigenpairs only, pass " *
                            "eigentarget = EigenvalueTarget.SmallestRealPart, got $(prob.eigentarget)"))
    A = prob.A
    hasmethod(ishermitian, Tuple{typeof(A)}) && !ishermitian(A) &&
        throw(ArgumentError("ChebyshevFilterEigen needs a Hermitian operator, and ishermitian(A) is false"))
    kw = (; prob.kwargs..., kwargs...)
    unknown = setdiff(keys(kw), (:X0,))
    isempty(unknown) || throw(ArgumentError("ChebyshevFilterEigen: unknown keyword arguments $(Tuple(unknown)), the " *
                                            "only one read is X0, and the options belong to the algorithm"))
    X0 = get(kw, :X0, prob.u0)
    m = prob.num_eigenpairs === nothing ? min(size(A, 1), 6) : Int(prob.num_eigenpairs)
    E, V, resid, stats = _chebyshev_solve(alg, A, m, X0)
    return LinearSolve.SciMLBase.build_eigenvalue_solution(prob, alg, E, V; resid, stats)
end

# The iteration behind `ChebyshevFilterEigen`, on a block of `nb = min(m + s.extra, N)` columns stored as `s.on`.
# Returns the energies, the vectors (host arrays), the true residual norms and the statistics.
function _chebyshev_solve(s::ChebyshevFilterEigen, op, m::Int, warm)
    _chebyshev_check_storage(op, s.on)
    N = size(op, 1)
    m >= 1 || throw(ArgumentError("ChebyshevFilter requires m >= 1, got $m"))
    m <= N || throw(ArgumentError("ChebyshevFilter: m = $m exceeds the operator dimension $N"))
    nb = min(m + s.extra, N)
    T = eltype(op)
    R = real(T)
    rng = Random.default_rng()
    ub = _chebyshev_upper_bound(op)
    s.bound === :gershgorin && ub === nothing &&
        throw(ArgumentError("ChebyshevFilter: no spectral bound is known for an operator of type $(typeof(op)), pass " *
                            "bound = an upper bound on its largest eigenvalue"))
    λmax = R(s.bound === :gershgorin ? ub : s.bound)
    hbound = ub === nothing ? λmax : ub                                         # for the roundoff floor, whatever the bound
    X0 = _chebyshev_start(s, op, T, N, nb, warm, rng)                             # host data either way
    g = max(min(_chebyshev_guards(s.extra), nb - 1 - m), 0)                      # guards stay below the top column
    H = _chebyshev_operator(op, s.on, nb)

    # Block, image and three scratch blocks of nb columns, all on s.on.
    bufs = [adapt(s.on, Matrix{T}(X0))]
    append!(bufs, [similar(bufs[1]) for _ in 1:2])
    X = similar(bufs[1])
    HX = similar(bufs[1])
    none = view(X, :, 1:0)

    # The seed's Rayleigh–Ritz.
    W, S = bufs[2], bufs[3]
    _normalize_columns!(bufs[1])
    _orthonormalize!(s, W, bufs[1], none, S, rng)
    mul!(bufs[1], H, W)
    matvecs = nb
    θ = Vector{R}(_rayleigh_ritz!(X, HX, W, bufs[1]))
    _check_bound(s, θ, λmax)

    res = fill(R(Inf), nb)
    prev = fill(R(Inf), nb)
    nlock = 0
    it = 0
    λcut = R(NaN)
    deg = 0
    need = m
    while true
        act = nlock+1:nb
        prev[act] .= view(res, act)
        res[act] .= _residual_norms!(view(bufs[1], :, 1:length(act)), view(X, :, act), view(HX, :, act), view(θ, act))
        # The seed's Rayleigh–Ritz is never trusted: every column is filtered at least once before it can
        # lock, so a small component along a state outside the seed's span is amplified first. A block
        # spanning the whole space (nb = N) is exact as it stands.
        filtered = it >= 1 || nb == N
        floor = _residual_floor(hbound, minimum(θ))
        lockable(j) = res[j] <= _lock_threshold(s.tol, floor) ||
                      (_floor_bound(s.tol, floor) && deg > 0 &&
                       _stalled(res[j], prev[j], floor, deg * _log_gain(θ[j], λcut, λmax)))
        while filtered && nlock < nb && lockable(nlock + 1)
            nlock += 1
        end
        s.callback === nothing ||
            s.callback((; iteration=it, λ=copy(θ), residuals=copy(res), n_locked=nlock, λ_cut=λcut, λ_max=λmax, degree=deg))
        need = m + _counted_guards(θ, m, g, λcut, λmax, deg)                     # m plus the counted guards
        _chebyshev_done(θ, nlock, m, need) && break
        it >= s.maxiter &&
            error("ChebyshevFilter: within maxiter = $(s.maxiter) iterations " * _not_done_reason(θ, res, nlock, m, s.tol; need=need) *
                  (_floor_bound(s.tol, floor) ?
                       "; columns lock below $(_FLOOR_LOCK) times the roundoff floor 10 eps·‖H‖ = $floor, above tol / 2" : "") *
                  (0 < deg < s.degree ? "; the last filter ran at degree $deg of $(s.degree), lowered by the amplification " *
                                        "cap 1/√eps (a narrow spectrum), so more iterations may be needed" : "") *
                  _weak_filter_hint(s, θ, m, λcut, λmax, deg))
        it += 1
        act = nlock+1:nb
        na = length(act)
        λcut = _chebyshev_cut(θ, m, λmax)
        λcut < λmax || error("ChebyshevFilter: the block's largest Ritz value $(θ[nb]) reaches the upper end λ_max = $λmax " *
                             "of the filter interval ($(_bound_name(s))); the block spans the top of the spectrum " *
                             "(nb = $nb of N = $N), use Dense()")
        A, B, C = (view(b, :, 1:na) for b in bufs)
        deg = _chebyshev_degree(s.degree, minimum(θ), λcut, λmax)
        Z = _chebyshev_filter!(A, B, C, H, view(X, :, act), λcut, λmax, deg, s.rescale_every)
        all(isfinite, Z) ||
            error("ChebyshevFilter: the filtered block is not finite: the upper end λ_max = $λmax of the filter interval " *
                  "($(_bound_name(s))) is below the true largest eigenvalue, so the filter amplifies the top of the " *
                  "spectrum; use bound=:gershgorin")
        Wv, Sv = Z === A ? (B, C) : Z === B ? (C, A) : (A, B)    # the two scratch blocks the result is not in
        _normalize_columns!(Z)
        _orthonormalize!(s, Wv, Z, view(X, :, 1:nlock), Sv, rng)
        HZ = mul!(Z, H, Wv)                                       # Z is free after orthonormalization
        matvecs += (deg + 1) * na
        θ[act] .= _rayleigh_ritz!(view(X, :, act), view(HX, :, act), Wv, HZ)
        _check_bound(s, view(θ, act), λmax)
    end

    # The lowest m locked pairs, checked again with a fresh application of the operator.
    idx = sortperm(view(θ, 1:nlock))[1:m]
    E = θ[idx]
    Vs = X[:, idx]
    resid = _true_residuals(H, E, Vs)
    worst, jw = findmax(resid)
    floor = _residual_floor(hbound, E[1])
    polish_rounds = 0
    for _ in 1:_POLISH_ROUNDS
        worst <= max(s.tol, floor) && break
        E, Vs = _polish_pairs(s, H, E, Vs, rng)
        resid = _true_residuals(H, E, Vs)
        worst, jw = findmax(resid)
        polish_rounds += 1
    end
    matvecs += m + 4m * polish_rounds
    bound = floor > s.tol ? "the roundoff floor 10 eps‖H‖ = $floor (above tol = $(s.tol))" : "tol = $(s.tol)"
    worst <= max(s.tol, floor) ||
        error("ChebyshevFilter: the true residual ‖H v − E v‖ = $worst of pair $jw exceeds $bound on return")
    worst > s.tol && @debug "ChebyshevFilter: the true residual $worst of pair $jw exceeds tol = $(s.tol) and is accepted " *
                            "at the roundoff floor 10 eps‖H‖ = $floor"
    stats = (; converged=m, iterations=it, matvecs, locked=nlock, guards=need - m, degree=deg, λ_cut=λcut, λ_max=λmax,
             floor, polish_rounds)
    return Vector{R}(E), Matrix{T}(Array(Vs)), resid, stats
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

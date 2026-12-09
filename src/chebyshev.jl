# ChebyshevFilter is Chebyshev-filtered block subspace iteration (Zhou–Saad ChFSI) on the package operator, host or
# device. The block, its image under H and the recurrence scratch stay on the solver's storage. Only nb × nb matrices
# and 1 × nb rows cross to the host, plus the seed going in and the result coming out. Acceptance is the true
# residual against the package operator.

# Relative eigenvalue cutoff of the unit-diagonal Gram matrix in SVQB.
const _SVQB_CUTOFF = 1e-12

# Columns lock below this fraction of tol, leaving the fresh acceptance residual a margin over the Rayleigh–Ritz one.
const _LOCK_FRACTION = 0.5

# Columns also lock below this multiple of the roundoff floor 10 eps·‖H‖. A block vector carries rounding of a few
# eps along the high end of the spectrum, which alone gives a residual of several eps·‖H‖ (7 to 11 on the 8000-point
# fluxonium grid, against 5.3 for LAPACK's own eigenvectors). Pairs locked at the floor are polished before acceptance.
const _FLOOR_LOCK = 2
_lock_threshold(tol::Real, floor::Real) = max(_LOCK_FRACTION * tol, _FLOOR_LOCK * floor)
_floor_bound(tol::Real, floor::Real) = _FLOOR_LOCK * floor > _LOCK_FRACTION * tol

# When the floor sets the lock threshold, a column also locks once its residual has stalled, below `_STALL_LOCK`
# floors and less than halved by a filter whose log-gain at its Ritz value promised at least `_STALL_GAIN` (a factor
# of about 10). A weak filter's slow but steady progress is not a stall (the 7999-state transmon leaf at degree 100
# gains 1.7 per iteration). The stall level grows with the grid (about 1, 4.5, 9 and 20 eps·‖H‖ on the 1000- to
# 16000-point fluxonium grids). A stalled column the polish cannot bring under the floor raises at return.
const _STALL_LOCK = 100
const _STALL_GAIN = 3.0
_stalled(r::Real, rprev::Real, floor::Real, gain::Real) = gain >= _STALL_GAIN && r <= _STALL_LOCK * floor && r > rprev / 2

# Polish rounds tried at return while a fresh residual exceeds max(tol, floor).
const _POLISH_ROUNDS = 3

# The smoothing filter of the polish damps everything above this fraction of the spectrum (from the lowest energy to
# λ_max, or above the solve's last cut if that is higher), at this degree. The wanted pairs lie far below the cut, so
# twenty steps amplify them by about 1e5 over the top of the spectrum.
const _SMOOTH_FRACTION = 0.1
const _SMOOTH_DEGREE = 20

# One polish round of the converged pairs (E, V). A column at the roundoff floor carries two errors. One is rounding
# along the high end of the spectrum, which a filter with its cut near the block does not outgrow. The smoothing
# filter, with its cut far above the block, removes it in a few steps. The other is what a column locked on a stalled
# residual still lacks along the states next to the block. A filter at the solve's last cut `λcut` and degree `deg`
# on the columns `sel` (none leaves it out) reduces that one first. Rayleigh–Ritz is then done in the block's own m
# dimensions, where no direction has a large energy that rounding could mix in (Rayleigh–Ritz on span[V, H V − V E]
# returned residuals of 5e-3 on the 16001-state transmon leaf in one solve of twelve). On the 16000-point fluxonium
# grid (residuals of 10 to 21 eps·‖H‖ at lock) the smoothing filter alone left 10 to 13 on one or two columns, and
# both filters 0.5 to 0.6 on all. Returns E, V and the column applies.
function _polish_pairs(s, H, E::AbstractVector, V::AbstractMatrix, rng, λcut::Real, λmax::Real, deg::Int, sel::AbstractVector{Int})
    m, k = size(V, 2), length(sel)
    bufs = (similar(V), similar(V), similar(V))
    Y = copy(V)
    if deg > 0 && k > 0
        Y[:, sel] = first(_filter!(s, map(b -> view(b, :, 1:k), bufs), H, V[:, sel], λcut, λmax, deg))
    else
        k = 0
    end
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
# residual exceeds max(tol, floor). The first polish round is the smoothing filter alone. The later ones first filter
# the columns still within a factor 10 of the threshold at the solve's last cut. A round that does not lower the worst
# residual is dropped. Returns E, V (on the storage), the residuals, the floor, the rounds and the column applies.
function _chebyshev_accept(s, H, θ::AbstractVector, X::AbstractMatrix, m::Int, hbound::Real, λcut::Real, λmax::Real, deg::Int, rng)
    idx = sortperm(θ)[1:m]
    E, V = θ[idx], X[:, idx]
    resid = _true_residuals(H, E, V)
    floor = _residual_floor(hbound, E[1])
    limit = max(s.tol, floor)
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
    worst, jw = findmax(resid)
    worst <= limit ||
        error("ChebyshevFilter: the true residual ‖H v − E v‖ = $worst of pair $jw exceeds " *
              (floor > s.tol ? "the roundoff floor 10 eps‖H‖ = $floor (above tol = $(s.tol))" : "tol = $(s.tol)") * " on return")
    worst > s.tol && @debug "ChebyshevFilter: the true residual $worst of pair $jw exceeds tol = $(s.tol) and is accepted " *
                            "at the roundoff floor 10 eps‖H‖ = $floor"
    return E, V, resid, floor, rounds, applies
end

# The Gram matrix Z'Z on Z's storage. The CUDA extension computes it with `gemm`, since cuBLAS `syrk` and `herk`, which
# `Z' * Z` calls, are far slower there (A4500, 72541 rows, real, 22.5 ms against 0.4 ms at 16 columns and 90 against
# 60 ms at 340, and complex 78 against 0.9 ms at 16 columns).
_gram(Z::AbstractMatrix) = Z' * Z

# Frees a block's memory at once where the storage has a pool to return it to (a device), and does nothing otherwise.
_release!(X) = nothing

# The Hermitian part of a small matrix, on the host.
_host_hermitian(G::AbstractMatrix) = (Gh = Array(G); Hermitian((Gh + Gh') / 2))

# Divide every column of `Z` by its norm (a zero column stays zero).
function _normalize_columns!(Z::AbstractMatrix)
    Z ./= max.(_colnorms(Z), floatmin(real(eltype(Z))))
    return Z
end

# One step of the three-term recurrence T_{k+1} = 2 x T_k − T_{k−1} with x = (H − c) / e, `C ← (2/e)(H B − c B) − A`.
# An operator stored as fused bands does the step in one pass (`_cheb_bands!`), which on the coupled zero-pi leaf took
# the CPU solve from 13.8 to 8.1 s and the A4500 solve from 2.98 to 2.70 s. Any other operator does one `mul!` and
# one broadcast. An operator type with a fused step adds a method.
function _chebyshev_step!(C::AbstractMatrix, H::KronFreeOperator, B::AbstractMatrix, A::AbstractMatrix, c::Real, e::Real)
    H.bands !== nothing && eltype(C) == eltype(H) && return _cheb_bands!(C, H.bands, B, A, 2 / e, 2c / e)
    return _chebyshev_step_generic!(C, H, B, A, c, e)
end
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

# The filtered image of X with unit columns, and the two of the scratch blocks `bufs` it is not in. A filtered block
# that is not finite proves the spectral bound wrong.
function _filter!(s, bufs, H, X, λcut::Real, λmax::Real, deg::Int)
    A, B, C = bufs
    Z = _chebyshev_filter!(A, B, C, H, X, λcut, λmax, deg, s.rescale_every)
    all(isfinite, Z) ||
        error("ChebyshevFilter: the filtered block is not finite: the upper end λ_max = $λmax of the filter interval " *
              "($(_bound_name(s))) is below the true largest eigenvalue, so the filter amplifies the top of the " *
              "spectrum; use bound=:gershgorin")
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

# One SVQB pass. The Gram matrix of Z with unit diagonal, its eigendecomposition on the host, and the directions
# with eigenvalue above `_SVQB_CUTOFF` times the largest, written orthonormal into the first k columns of W.
# Returns k (0 for an all-zero block).
function _svqb_pass!(W::AbstractMatrix, Z::AbstractMatrix)
    size(Z, 2) == 0 && return 0
    R = real(eltype(Z))
    G = _host_hermitian(_gram(Z))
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

# SVQB of Z against the locked columns L into W (same width as Z), two passes. Dropped directions are refilled with
# random vectors orthogonalized the same way. A random column that loses all but a √eps fraction of its norm to the
# projections has no room left and is zeroed, and after 10 refill rounds short of the width the solve raises. A final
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
    R = real(eltype(Z))
    src = Z
    for dst in (S, W)
        F = cholesky(_host_hermitian(_gram(src)); check=false)
        issuccess(F) || return _svqb!(W, Z, L, S, rng)
        d = abs.(diag(F.U))
        (minimum(d) > 0 && maximum(d) / minimum(d) <= _cholqr_limit(R)) || return _svqb!(W, Z, L, S, rng)
        mul!(dst, src, _to_storage(src, inv(F.U)))
        src = dst
    end
    _project_out!(W, L; passes)             # round-off the U⁻¹ scaling amplified along L
    return W
end

_orthonormalize!(s, W, Z, L, S, rng; passes::Int=2, pre=(L,)) =
    s.ortho === :svqb ? _svqb!(W, Z, L, S, rng) : _cholqr!(W, Z, L, S, rng; passes, pre)

# Rayleigh–Ritz on the orthonormal block W with HW = H W. The Ritz vectors and their images are written into Xa and
# HXa (which must not alias W, HW). Returns the ascending Ritz values (host).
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

# The lower end of the damped interval is the largest Ritz value θ_nb of the block (Zhou–Saad's choice). Every block
# direction is then amplified, the lowest m the most. A cut at θ_{m+1} took 2 to 3 times the iterations on the
# zero-pi leaf, since it leaves the extra columns in the damped interval. A block that reaches the top of the
# spectrum (nb close to N) can hold Ritz values at λ_max up to round-off, so the cut is the largest Ritz value
# clearly below λ_max, and the filter leaves the top columns unamplified (T_d(1) = 1).
function _chebyshev_cut(θ::AbstractVector, m::Int, λmax::Real)
    k = findlast(<(λmax - 1000 * eps(typeof(λmax)) * max(abs(λmax), one(λmax))), θ)
    return k === nothing ? θ[end] : θ[k]
end

# The degree applied in one iteration is `degree`, lowered so that the filter amplifies the lowest Ritz value θ_1
# at most 1/√eps over the cut, cosh(d acosh|x(θ_1)|) ≤ 1/√eps. Past that the filtered block's condition number
# exceeds 1/√eps, Cholesky-QR breaks down and SVQB's truncation stalls the lowest residuals near √eps ‖H‖. On a
# narrow spectrum the cap binds hard (three oscillators, λ_max ≈ 17 against a ground state at 0.46, degree 14 of
# 100), and on a grid leaf moderately (the small zero-pi leaf runs at degree 65 to 81 of 100).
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

# Above this axis dimension `seed = :product` falls back to a random seed. The product seed diagonalizes every axis
# densely, which on one large axis is the whole problem (a single-mode leaf of 8000 grid points took 37 s there).
const _SEED_AXIS_MAX = 2000

# The relative size of the random block added to the product seed, whose span can be exactly invariant under H and
# miss a low state. A filter step's gain is capped at about 1/√eps ≈ 7e7 over λ_cut, so a component of relative size
# δ along a missed state reaches O(1) after about log(1/δ) / log(7e7) filter steps beyond the first. At δ = √eps it
# is still ≈ 1e-8 after one step, below the lowest columns, which are then exact and lock at once. At δ = 1e-2 it
# dominates a column within the first iteration or two.
const _SEED_ADMIXTURE = 1e-2

# The guard columns beyond m that must also lock before the iteration stops, as LOBPCG's `n_conv_check = m + g`, up
# to `_CHEBYSHEV_GUARDS` and always one fewer than `extra`. The top column of the block sets λ_cut = θ_nb, where the
# filter separates nothing, so a guard there would never converge.
const _CHEBYSHEV_GUARDS = 4
_chebyshev_guards(extra::Int) = min(extra - 1, _CHEBYSHEV_GUARDS)

# A guard column counts only while the last filter's log-gain at its Ritz value, deg · acosh|x(θ_j)|, is at least this
# fraction of the log-gain at the m-th lowest Ritz value θ_m. A column's residual falls by about exp(−log-gain) per
# iteration. A guard (near-)degenerate with the top column, which sets the cut, has log-gain ≈ 0, would never lock
# and is waived. Under a filter that is weak everywhere the ratios stay near 1 and the guards are kept (a test on
# the absolute gain waived them all there and accepted a block that had not yet surfaced a missing low state). The
# reference is θ_m and not θ_1, since a ground state far below the rest (θ_1 = −1e4, the others near 0) gave every
# guard a ratio of ≈ 0.03 and a state at −0.5 outside the seed span was missed with passing residuals. A counted
# guard needs at most about 10 times the iterations of the m-th column (three oscillators, m = 8, extra = 5, 7
# iterations against 2 with no guards). A larger fraction is not safe. At 0.5 a weak-filter solve with extra = 2
# waived its guard while the column carrying the missing state descended through the guard's energy and returned a
# wrong ground state, and at 0.1 that solve raises the maxiter error instead.
const _GUARD_GAIN_FRACTION = 0.1

# The filter's log-gain at Ritz value t per unit degree, acosh|x(t)|, zero at or inside the damped interval.
function _log_gain(t::Real, λcut::Real, λmax::Real)
    x = abs((t - (λmax + λcut) / 2) / ((λmax - λcut) / 2))
    return x > 1 ? acosh(x) : zero(x)
end

# The number of leading guard columns m+1 : m+g whose log-gain under the last filter (cut λcut, degree deg) is at
# least `_GUARD_GAIN_FRACTION` times that of the m-th lowest Ritz value. θ ascends over them, so the counted ones
# are a prefix. All g count before the first filter and when the m-th lowest Ritz value itself gains nothing.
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

# Why the iteration has not stopped, for the maxiter error. `need` is m plus the guard columns.
function _not_done_reason(θ::AbstractVector, res::AbstractVector, nlock::Int, m::Int, tol::Real; need::Int=m)
    nlock < need && return "only $nlock of $need eigenpairs converged ($m wanted and $(need - m) guard columns; largest " *
                           "unconverged residual $(maximum(view(res, nlock+1:length(θ)))) > tol = $tol)" *
                           (nlock >= m ? "; the unconverged columns are guards: raise extra (so the guards lie further " *
                                         "below λ_cut) or maxiter" : "")
    return "the lowest $need columns are locked, but the unlocked Ritz value $(θ[nlock+1]) (residual $(res[nlock+1]) > " *
           "tol = $tol) lies below the $m-th locked energy $(partialsort(θ[1:nlock], m)), a lower state not yet converged"
end

# Below this log-gain of the last filter at the m-th lowest Ritz value the maxiter error calls the filter weak. The
# residuals fall by about cosh of it per iteration. Measured, solves at log-gain 4 to 17 converge in 2 to 9
# iterations, at 2.0 to 2.8 in 14 to 21, at 1.1 to 1.4 in 31 to 52, and at 0.3 to 0.75 they fail within maxiter = 50.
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
that does not converge raises an error, as `ChebyshevFilter` does, so a returned solution always has the return code
`Success`.
"""
struct ChebyshevFilterEigen <: LinearSolve.AbstractEigenvalueAlgorithm
    solver::ChebyshevFilter
    seed::Any
    function ChebyshevFilterEigen(solver::ChebyshevFilter, seed=solver.seed)
        seed isa Symbol && !(seed in (:product, :random)) &&
            throw(ArgumentError("ChebyshevFilter: seed must be :product, :random, a matrix or a function A -> block, got $(repr(seed))"))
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
    if on !== Array && Base.get_extension(KronFreeCircuits, :KronFreeCircuitsCUDAExt) === nothing
        throw(ArgumentError("ChebyshevFilter(on=$on) needs `using CUDA, cuTENSOR` so the KronFreeCircuits CUDA extension " *
                            "loads; without it the device path falls back to allocating methods"))
    end
    H = _on_storage(H, on; capacity=max(nb, _block_capacity(H)))             # the operator lives with the block
    _block_capacity(H) < nb && (H = with_block_capacity(H, nb))
    return H
end
_chebyshev_operator(A, on, nb::Int) = adapt(on, A)

# The lowest `nb` orthonormal product states on the storage `on`, or `nothing` when the operator has none.
_product_block(H::KronFreeOperator, on, nb::Int) = maximum(H.dims) <= _SEED_AXIS_MAX ? _product_seed_on(H, nb, on) : nothing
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
# columns for an operator without one). Random filling columns put the block's top Ritz value in the middle of the
# spectrum, and the high cut then weakens the filter (three oscillators, m = 8 of 20 columns warm from the converged
# vectors, 5 iterations against 3 from the product seed).
function _chebyshev_start(A, ::Type{T}, N::Int, nb::Int, start, rng) where {T}
    start isa Union{Symbol,AbstractMatrix} ||
        throw(ArgumentError("ChebyshevFilter: the start block must be a matrix, got a $(typeof(start))"))
    start isa Symbol || size(start, 1) == N ||
        throw(ArgumentError("ChebyshevFilter: the start block has $(size(start, 1)) rows, the operator dimension is $N"))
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
# (`_krylov_cycle!`) and finishes with the filter steps of subspace iteration. A cycle builds a Krylov space of about
# `_KRYLOV_NCV` times the unlocked columns from a narrow start block, so it needs far fewer filter applications than a
# filter step on the whole block needs to reach the same residuals. On the A4500 the coupled zero-pi leaf (54300
# states, m = 300) went from 111962 column applies in 8 filter steps to about 40000 in one cycle.

# The seed of the generator behind the cycles' start blocks. It is local to a solve, so a default solve is repeatable
# and leaves the global random stream alone.
const _KRYLOV_RNG_SEED = 0x4b52594c

# Gram–Schmidt passes of a new Krylov block against the earlier ones, before and after its Cholesky-QR. The filtered
# image of block i lies along blocks i − 1, i and the new one up to round-off (block Lanczos, p(H) being Hermitian),
# and along the locked columns. So it is projected against the locked columns and the last two blocks before
# Cholesky-QR, and against every earlier column once after it. Two passes against everything before and after, as a
# filter step makes them, cost 0.39 s of the 1.12 s the coupled zero-pi leaf (m = 300) took on the A4500, against 0.14 s.
const _KRYLOV_PASSES = 1

# The Krylov dimension of a cycle over the number of unlocked columns (1.3 and 1.8 measured within noise of 1.5).
const _KRYLOV_NCV = 1.5

# The start block of a cycle has a twelfth of the block's columns, between 16 and 32. A narrow block gives a deep
# Krylov space (zero-pi m = 300, 340 columns, 1.0 to 1.4 s at widths 16 to 32 against 1.7 at 43 and 1.8 at 64). The
# width is also the largest multiplicity of a level a cycle resolves (see `_krylov_wide_level`).
_krylov_block(nb::Int) = min(nb, clamp(cld(nb, 12), 16, 32))

# The filter steps an invariant seed is given before a Krylov cycle runs after all. An exact seed is done in two,
# and one with a wide level or a hidden state in three (three identical oscillators, 4877 column applies, against
# 6417 when a cycle ran after two steps).
const _KRYLOV_HOLD = 3

# Whether the orthonormal block P with image HP and G = P'HP spans an invariant subspace, HP = P G. The squared
# norm of the residual HP − P G is ‖HP‖² − ‖G‖², known to about eps ‖HP‖², so the test reads a relative residual
# below `_SEED_INVARIANT`, well above that noise of √eps, as invariant.
const _SEED_INVARIANT = 1e-6
function _seed_invariant(G::AbstractMatrix, HP::AbstractMatrix)
    h2 = sum(abs2, Array(_colnorms(HP)))
    return h2 - sum(abs2, G) <= _SEED_INVARIANT^2 * h2
end

# The width of the cycles' start block and the block count of the first cycle, or `nothing` when no cycle runs. The
# cycles need a block of at least two start blocks (32 columns) and room, 4 times the Krylov dimension, so a small
# block or a small operator runs the filter steps alone.
function _krylov_plan(s, N::Int, nb::Int)
    s.krylov > 0 || return nothing
    b = _krylov_block(nb)
    nb >= 2b || return nothing
    q = max(cld(ceil(Int, _KRYLOV_NCV * nb), b), 2)
    4 * q * b <= N || return nothing
    return b, q
end

# Whether a cluster of `b` or more Ritz values within `δ` of their neighbours starts among the lowest `m`, as many
# copies of one level as a cycle can hold. The level may then have more copies than the block found, or be complete
# (`_window_incomplete` tells which).
function _krylov_wide_level(E::AbstractVector, m::Int, b::Int, δ::Real)
    start = 1
    for k in 2:length(E)+1
        if k > length(E) || E[k] - E[k-1] > δ
            k - start >= b && start <= m && return true
            start = k
        end
    end
    return false
end

# Whether a state below `Etop − δ` lies outside the span of the converged columns `L`, tested directly. The start
# block of a solve without cycles (the product seed with its admixture, which holds every copy of a level the seed
# has) is projected against `L`, filtered once at the cut `λcut` and Rayleigh–Ritz is done on it in the complement of
# `L`. Its Ritz values are upper bounds on eigenvalues outside `L`, so one below `Etop − δ` is a missed state. `bufs`
# and `S` are scratch blocks (`S` receives the seed). Returns the verdict and the column applies. A wide level that
# is complete costs one filter pass here, against a whole second solve (three identical oscillators of 12 states,
# m = 60 with a 21-fold level, 22093 column applies with the second solve against 8760 without cycles).
function _window_incomplete(s, op, H, L::AbstractMatrix, Etop::Real, δ::Real, λcut::Real, λmax::Real, deg::Int, bufs, S, rng)
    copyto!(S, _product_start(op, eltype(S), size(S, 2)))
    _project_out!(S, L)
    _normalize_columns!(S)
    Z, W, Sv = _filter!(s, bufs, H, S, λcut, λmax, deg)
    _orthonormalize!(s, W, Z, L, Sv, rng)
    return eigmin(_host_hermitian(W' * mul!(Z, H, W))) < Etop - δ, (deg + 1) * size(S, 2)
end

# One block Krylov cycle on the unlocked columns `act = nlock+1:nb`. The start block of `b` columns is in the first
# columns of `bufs[1]`. Q receives the locked columns and then an orthonormal basis of the block Krylov space of p(H)
# on the start block, with p the Chebyshev filter cut at `λcut`. Every block after the first is a filtered image,
# orthogonalized against the locked columns and all earlier blocks. The unlocked (X, HX, θ) are replaced by the lowest
# Ritz pairs of H in the Krylov space. Returns the degree, the column applies and whether the cycle was accepted.
# A cycle restarts from fewer columns than the block holds, so its space need not contain the block it replaces, and
# under a weak filter it can be worse (a 601-state transmon leaf with `bound = 1e9` came back with residuals of 8600).
# A better space has lower Ritz values, so the cycle is rejected, leaving (X, HX, θ) as they were, when one of its
# lowest `nwant` Ritz values lies more than `δ` above the reference `θref` (the Ritz values it would replace).
function _krylov_cycle!(s, H, X, HX, θ, nlock::Int, bufs, Q, HQ, λcut::Real, λmax::Real, b::Int, rng,
                        θref::AbstractVector, nwant::Int, δ::Real)
    nb = size(X, 2)
    act = nlock+1:nb
    na = length(act)
    q = min(max(cld(ceil(Int, _KRYLOV_NCV * na), b), 2), (size(Q, 2) - nlock) ÷ b, size(HQ, 2) ÷ b)
    ncv = q * b
    ncv >= na || return 0, 0, false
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
    any(k -> F.values[k] > θref[k] + δ, 1:min(nwant, na)) && return deg, applies, false
    mul!(view(X, :, act), Qk, _to_storage(X, F.vectors[:, 1:na]))
    θ[act] .= view(F.values, 1:na)
    # The images of the Ritz vectors by a fresh application of H, which costs less than rotating HQ (zero-pi leaf,
    # m = 300 on the A4500, 340 column applies in 2 ms against 55 ms for the product of 54300 × 522 by 522 × 340).
    mul!(view(HX, :, act), H, view(X, :, act))
    return deg, applies + na, true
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
    start = X0 !== nothing ? X0 : alg.seed isa Union{Symbol,AbstractMatrix} ? alg.seed : alg.seed(A)
    m = prob.num_eigenpairs === nothing ? min(size(A, 1), 6) : Int(prob.num_eigenpairs)
    E, V, resid, stats = _chebyshev_solve(alg.solver, A, m, start)
    return LinearSolve.SciMLBase.build_eigenvalue_solution(prob, alg, E, V; resid, stats)
end

# The iteration behind `ChebyshevFilterEigen`, on a block of `nb = min(m + s.extra, N)` columns stored as `s.on`, from
# the start block `start` (`:product`, `:random` or a matrix). Returns the energies, the vectors (host arrays), the
# true residual norms and the statistics.
function _chebyshev_solve(s::ChebyshevFilter, op, m::Int, start)
    N = size(op, 1)
    m >= 1 || throw(ArgumentError("ChebyshevFilter requires m >= 1, got $m"))
    m <= N || throw(ArgumentError("ChebyshevFilter: m = $m exceeds the operator dimension $N"))
    nb = min(m + s.extra, N)
    T = eltype(op)
    R = real(T)
    ub = _chebyshev_upper_bound(op)
    s.bound === :gershgorin && ub === nothing &&
        throw(ArgumentError("ChebyshevFilter: no spectral bound is known for an operator of type $(typeof(op)), pass " *
                            "bound = an upper bound on its largest eigenvalue"))
    λmax = R(s.bound === :gershgorin ? ub : s.bound)
    hbound = ub === nothing ? λmax : ub                                         # for the roundoff floor, whatever the bound
    g = max(min(_chebyshev_guards(s.extra), nb - 1 - m), 0)                      # guards stay below the top column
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
        mul!(bufs[2], H, P)
        G = _host_hermitian(P' * bufs[2])
        if _seed_invariant(G, bufs[2])
            # Product states that span an invariant subspace (uncoupled modes, a diagonal operator) are the solution
            # already unless a state hides outside them, and filter steps from the admixed seed settle that in an
            # iteration or two. The cycles are held back for `_KRYLOV_HOLD` filter steps and run from the block as it
            # stands only if the solve is not done by then (a hidden state under a weak filter).
            θseed = Vector{R}(eigvals(G))
            kfrom = _KRYLOV_HOLD + 1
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

    res = fill(R(Inf), nb)
    prev = fill(R(Inf), nb)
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
        # The seed's Rayleigh–Ritz is never trusted. Every column is filtered at least once before it can lock, so
        # a small component along a state outside the seed's span is amplified first. A block spanning the whole
        # space (nb = N) is exact as it stands.
        floor = _residual_floor(hbound, minimum(θ))
        lockable(j) = res[j] <= _lock_threshold(s.tol, floor) ||
                      (_floor_bound(s.tol, floor) && _stalled(res[j], prev[j], floor, deg * _log_gain(θ[j], λcut, λmax)))
        while (deg > 0 || nb == N) && nlock < nb && lockable(nlock + 1)
            nlock += 1
        end
        s.callback === nothing ||
            s.callback((; iteration=it, λ=copy(θ), residuals=copy(res), n_locked=nlock, λ_cut=λcut, λ_max=λmax, degree=deg))
        need = m + _counted_guards(θ, m, g, λcut, λmax, deg)                     # m plus the counted guards
        if _chebyshev_done(θ, nlock, m, need)
            (cycles == 0 || fallback) && break
            # A Krylov space holds at most as many copies of a degenerate level as its start block has columns, so a
            # block that cycles built is checked before it is accepted. An energy above the product seed's Ritz value
            # of the same index, which bounds that eigenvalue from above, shows a missing state for certain. A level
            # of `kb` or more copies is tested for completeness.
            Es = sort(θ)
            δ = 10 * max(s.tol, floor)
            lacking = any(k -> Es[k] > θseed[k] + δ, 1:m)
            if !lacking && _krylov_wide_level(Es, m, kb, δ)
                checked = true
                cut = _chebyshev_cut(θ, m, λmax)
                lacking, mv = _window_incomplete(s, op, H, view(X, :, 1:nlock), sort(view(θ, 1:nlock))[m], δ, cut, λmax,
                                                 _chebyshev_degree(s.degree, minimum(θ), cut, λmax), bufs, HX, rng)
                matvecs += mv
            end
            lacking || break
            it += 1
            restart!()
            continue
        end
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
        # A Krylov cycle while wanted columns are unlocked, at most `s.krylov` of them, then filter steps. The first
        # iteration that could be a cycle and is not one ends them.
        if kleft > 0 && it >= kfrom
            if (cycles == 0 || nlock < m) && na >= kb
                Q === nothing && (Q = similar(X, N, kq * kb); HQ = similar(Q))
                S0 = view(bufs[1], :, 1:kb)
                fromseed ? copyto!(S0, view(X, :, 1:kb)) : mul!(S0, view(X, :, act), _to_storage(X, randn(rng, T, na, kb)))
                kdeg, mv, accepted = _krylov_cycle!(s, H, X, HX, θ, nlock, bufs, Q, HQ, λcut, λmax, kb, rng,
                                                    fromseed ? θseed : θ[act], max(m - nlock, 0), 10 * max(s.tol, floor))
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
    foreach(_release!, (Q, HQ, bufs..., X, HX, V))               # the work blocks go back to the device's pool at once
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

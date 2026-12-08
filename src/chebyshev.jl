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
# eps·‖H‖ on the 1000- to 16000-point fluxonium grids), and the polish takes it below the floor (16000 points: 10 to 21
# down to 0.5 eps·‖H‖). A stalled column the polish cannot bring under the floor raises at return.
const _STALL_LOCK = 100
const _STALL_GAIN = 3.0
_stalled(r::Real, rprev::Real, floor::Real, gain::Real) = gain >= _STALL_GAIN && r <= _STALL_LOCK * floor && r > rprev / 2

# Polish rounds tried at return while a fresh residual exceeds max(tol, floor). The first is the smoothing filter
# alone, the later ones a filter at the solve's last cut and degree before it.
const _POLISH_ROUNDS = 3

# The smoothing filter of the polish damps everything above this fraction of the spectrum (from the lowest energy
# to λ_max, or above the solve's last cut if that is higher), at this degree. The wanted pairs lie far below the
# cut, so twenty steps amplify them by about 1e5 over the top of the spectrum.
const _SMOOTH_FRACTION = 0.1
const _SMOOTH_DEGREE = 20

# One polish round of the converged pairs (E, V). A column at the roundoff floor carries two errors. One is
# rounding along the high end of the spectrum, which a filter step leaves behind: with the cut near the block a step
# of the recurrence amplifies the wanted states by a factor barely above one, so the rounding of about the last
# thousand steps is not outgrown. The other is what the column still lacks along the states next to the block,
# hidden below the first when the column locked on a stalled residual. The smoothing filter, with its cut far above
# the block, removes the first in a few steps. A filter at the solve's last cut `λcut` and degree `deg` before it,
# on the columns `sel` alone (none leaves it out), reduces the second. Then the block is orthonormalized and
# Rayleigh–Ritz is done in its
# own m dimensions, where no direction has a large energy that rounding in the basis could mix in. On the
# 16000-point fluxonium grid (m = 8, tol = 1e-8, residuals of 10 to 21 eps·‖H‖ at lock) the smoothing filter alone
# left 0.5 eps·‖H‖ on most columns and 10 to 13 on one or two, and both filters left 0.5 to 0.6 on all.
# The polish this replaces did Rayleigh–Ritz on span[V, H V − V E]. A residual at rounding level lies partly along
# V and has a large energy, and the 16001-state transmon leaf (m = 50, one column at 1.1e-6 and the others at 1e-12)
# came back from it with residuals of 5e-3 in about one solve of twelve. Returns E, V and the column applies.
function _polish_pairs(s, H, E::AbstractVector, V::AbstractMatrix, rng, λcut::Real, λmax::Real, deg::Int, sel::AbstractVector{Int})
    m = size(V, 2)
    A, B, C = similar(V), similar(V), similar(V)
    applies = 0
    Y = copy(V)
    if deg > 0 && !isempty(sel)
        k = length(sel)
        Zs = _chebyshev_filter!(view(A, :, 1:k), view(B, :, 1:k), view(C, :, 1:k), H, V[:, sel], λcut, λmax, deg, s.rescale_every)
        all(isfinite, Zs) || return E, V, deg * k
        _normalize_columns!(Zs)
        Y[:, sel] = Zs
        applies += deg * k
    end
    E1 = minimum(E)
    λs = max(E1 + _SMOOTH_FRACTION * (λmax - E1), λcut)
    ds = min(_SMOOTH_DEGREE, _chebyshev_degree(s.degree, E1, λs, λmax))
    Z = _chebyshev_filter!(A, B, C, H, Y, λs, λmax, ds, s.rescale_every)
    applies += ds * m
    all(isfinite, Z) || return E, V, applies                    # a wrong bound: the pairs stay as they are
    _normalize_columns!(Z)
    W, S = Z === A ? (B, C) : Z === B ? (C, A) : (A, B)
    _orthonormalize!(s, W, Z, view(V, :, 1:0), S, rng)
    HW = mul!(Y, H, W)
    applies += m
    F = eigen(_host_hermitian(W' * HW))
    Vp = W * _to_storage(W, F.vectors)
    foreach(_release!, (A, B, C, Y))
    return F.values, Vp, applies
end

# The Gram matrix Z'Z on Z's storage. The CUDA extension computes it with `gemm`, since cuBLAS `syrk` and `herk`, which
# `Z' * Z` calls, are far slower there (A4500, 72541 rows, real: 22.5 ms against 0.4 ms at 16 columns, 22.6 against
# 5.3 ms at 90 and 90 against 60 ms at 340, and complex 78 against 0.9 ms at 16 columns).
_gram(Z::AbstractMatrix) = Z' * Z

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

# Z ← Z − L (L' Z), `passes` times (classical Gram–Schmidt against the orthonormal columns of L, repeated).
function _project_out!(Z::AbstractMatrix, L::AbstractMatrix; passes::Int=2)
    size(L, 2) == 0 && return Z
    for _ in 1:passes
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

# `passes` is the number of Gram–Schmidt passes before and after Cholesky-QR, before against the blocks `pre` and
# after against L (SVQB always makes two against L).
_orthonormalize!(s, W, Z, L, S, rng; passes::Int=2, pre=(L,)) =
    s.ortho === :svqb ? _svqb!(W, Z, L, S, rng) : _cholqr!(W, Z, L, S, rng; passes, pre)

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
                         bound=:gershgorin, seed=:product, on=Array, callback=nothing, krylov=2)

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

`krylov` is the largest number of block Krylov cycles that start a solve from the `:product` seed (see the Krylov
cycles section of [`ChebyshevFilter`](@ref)). `krylov=0` runs the filter iterations alone. A warm start, a matrix or
function seed and `seed=:random` never run cycles. Product states that span an invariant subspace run them only
when three filter iterations have not finished the solve.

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
polish_rounds, krylov, seconds)`. `seconds` holds the wall time of each phase (`seed` is the start block built on
the host, `start` its move to the solver's storage with the operator, and `download` the vectors' move back). `krylov` is `nothing` when no cycle
could run, and otherwise `(; block, cycles, rejected, matvecs, fallback, checked)` with the start block's width, the
cycles accepted and rejected, their column applies, whether the solve started again with filter iterations alone and
whether a wide level was tested for completeness. After such a second start `iterations`, `matvecs` and `seconds` cover both attempts. A solve
that does not converge raises an error, as `ChebyshevFilter` does, so a returned solution always has the return code
`Success`.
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
    krylov::Int
    function ChebyshevFilterEigen(tol::Real, degree::Integer, extra::Integer, maxiter::Integer, rescale_every::Integer,
                                  ortho::Symbol, bound::Union{Symbol,Real}, seed, on, callback, krylov::Integer=_KRYLOV_CYCLES)
        _check_chebyshev_options(tol, degree, extra, maxiter, rescale_every, ortho, bound)
        krylov >= 0 || throw(ArgumentError("ChebyshevFilter: krylov must be at least 0, got $krylov"))
        seed isa Symbol && !(seed in (:product, :random)) &&
            throw(ArgumentError("ChebyshevFilter: seed must be :product, :random, a matrix or a function A -> block, got $(repr(seed))"))
        return new(tol, degree, extra, maxiter, rescale_every, ortho, bound isa Real ? Float64(bound) : bound, seed, on, callback, krylov)
    end
end
ChebyshevFilterEigen(; tol=1e-8, degree=2000, extra=40, maxiter=50, rescale_every=20, ortho=:cholqr, bound=:gershgorin,
                     seed=:product, on=Array, callback=nothing, krylov=_KRYLOV_CYCLES) =
    ChebyshevFilterEigen(tol, degree, extra, maxiter, rescale_every, ortho, bound, seed, on, callback, krylov)
ChebyshevFilterEigen(s::ChebyshevFilter) =
    ChebyshevFilterEigen(s.tol, s.degree, s.extra, s.maxiter, s.rescale_every, s.ortho, s.bound, s.seed, s.on, s.callback, s.krylov)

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
function _chebyshev_product_start(A, ::Type{T}, nb::Int) where {T}
    P = _chebyshev_product_block(A, T, nb)
    return P === nothing ? nothing : _admixed_seed(T, P)
end
# The orthonormal product states themselves, with no admixture, or `nothing`.
_chebyshev_product_block(H::KronFreeOperator, ::Type, nb::Int) = maximum(H.dims) <= _SEED_AXIS_MAX ? product_seed(H, nb) : nothing
_chebyshev_product_block(A, ::Type, nb::Int) = nothing
# The same block on the storage `on`.
_chebyshev_product_block(H::KronFreeOperator, on, ::Type, nb::Int) = maximum(H.dims) <= _SEED_AXIS_MAX ? _product_seed_on(H, nb, on) : nothing
_chebyshev_product_block(A, on, ::Type, nb::Int) = nothing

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

# Waits for the kernels queued on the storage of `X` (nothing to wait for on the host).
_device_wait(X::AbstractArray) = KernelAbstractions.synchronize(get_backend(X))

# True residual norms ‖H v_j − E_j v_j‖ of the columns of `V` (host vector), with a fresh application of `H`.
function _true_residuals(H, E::AbstractVector, V::AbstractMatrix)
    R = mul!(similar(V), H, V)
    R .-= V .* _to_storage(V, reshape(E, 1, :))
    return vec(Array(_colnorms(R)))
end

# Krylov cycles. From the default product seed the solve starts with block Krylov cycles on the filtered operator
# (`_krylov_cycle!`) and finishes with the filter steps of subspace iteration. A cycle builds a Krylov space of about
# `_KRYLOV_NCV` times the unlocked columns from a narrow start block, so it needs far fewer filter applications than a
# filter step on the whole block needs to reach the same residuals. On the A4500 the coupled zero-pi leaf (54300
# states, m = 300) went from 111962 column applies in 8 filter steps to about 40000 in one cycle.

# The default number of cycles, `_KRYLOV_CYCLES`, is defined with `ChebyshevFilter`.

# The seed of the generator behind the cycles' start blocks. It is local to a solve, so a default solve is repeatable
# and leaves the global random stream alone, like the product seed's admixture (`_admixed_seed`).
const _KRYLOV_RNG_SEED = 0x4b52594c

# Gram–Schmidt passes of a new Krylov block against the earlier ones, before and after its Cholesky-QR. One pass
# each is enough here. The filtered image of block i lies along blocks i − 1, i and the new one, up to round-off
# (the three-term recurrence of block Lanczos, p(H) being Hermitian), and along the locked columns. So it is projected
# against the locked columns and the last two blocks before Cholesky-QR, and against every earlier column once after
# it, which removes what the factor's inverse amplified. Two passes against everything before and after, as a filter
# step makes them, cost 0.39 s of the 1.12 s the coupled zero-pi leaf (m = 300) took on the A4500, against 0.14 s.
const _KRYLOV_PASSES = 1

# The Krylov dimension of a cycle over the number of unlocked columns (1.3 and 1.8 measured within noise of 1.5).
const _KRYLOV_NCV = 1.5

# The start block of a cycle has a twelfth of the block's columns, between 16 and 32. A narrow block gives a deep
# Krylov space (zero-pi m = 300, 340 columns, 1.0 to 1.4 s at widths 16 to 32 against 1.7 at 43 and 1.8 at 64). A
# Krylov space holds at most as many copies of a degenerate level as its start block has columns, so the width is
# also the largest multiplicity a cycle resolves (see `_krylov_wide_level`).
_krylov_block(nb::Int) = min(nb, clamp(cld(nb, 12), 16, 32))

# Whether the orthonormal block P with image HP and G = P'HP spans an invariant subspace, HP = P G. The squared
# norm of the residual HP − P G is ‖HP‖² − ‖G‖², known to about eps ‖HP‖², so the test reads a relative residual
# below `_SEED_INVARIANT`, well above that noise of √eps, as invariant.
const _SEED_INVARIANT = 1e-6

# The filter steps an invariant seed is given before a Krylov cycle runs after all. An exact seed is done in two,
# and one with a wide level or a hidden state in three (three identical oscillators, 4877 column applies, against
# 6417 when a cycle ran after two steps).
const _KRYLOV_HOLD = 3
function _seed_invariant(G::AbstractMatrix, HP::AbstractMatrix)
    h2 = sum(abs2, Array(_colnorms(HP)))
    return h2 - sum(abs2, G) <= _SEED_INVARIANT^2 * h2
end

# The block width and the block count of the first Krylov cycle, or `nothing` when no cycle runs. The cycles need
# a block of at least two start blocks (32 columns) and room, 4 times the Krylov dimension, so a small block or a
# small operator runs the filter steps alone.
function _krylov_plan(s, N::Int, nb::Int)
    s.krylov > 0 || return nothing
    b = _krylov_block(nb)
    nb >= 2b || return nothing
    q = max(cld(ceil(Int, _KRYLOV_NCV * nb), b), 2)
    4 * q * b <= N || return nothing
    return (; block=b, blocks=q)
end

# A Krylov space holds at most as many copies of a degenerate level as its start block has columns, so the converged
# block of a solve that ran cycles is checked in two steps before it is accepted.

# Whether one of the lowest `m` energies `E` (ascending) lies above the product seed's Ritz value of the same index,
# which bounds that eigenvalue from above. The block then lacks a state for certain.
_krylov_above_seed(E::AbstractVector, θseed::AbstractVector, m::Int, δ::Real) = any(k -> E[k] > θseed[k] + δ, 1:m)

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
function _window_incomplete(s, op, H, L::AbstractMatrix, Etop::Real, δ::Real, λcut::Real, λmax::Real, deg::Int, bufs, S, rng, lap!)
    A, B, C = bufs
    copyto!(S, _chebyshev_product_start(op, eltype(S), size(S, 2)))
    _project_out!(S, L)
    _normalize_columns!(S)
    lap!(:check, S)
    Z = _chebyshev_filter!(A, B, C, H, S, λcut, λmax, deg, s.rescale_every)
    all(isfinite, Z) || return true, (deg + 1) * size(S, 2)
    Wv, Sv = Z === A ? (B, C) : Z === B ? (C, A) : (A, B)
    _normalize_columns!(Z)
    _orthonormalize!(s, Wv, Z, L, Sv, rng)
    HZ = mul!(Z, H, Wv)
    low = eigmin(_host_hermitian(Wv' * HZ))
    lap!(:check, S)
    return low < Etop - δ, (deg + 1) * size(S, 2)
end

# Frees a block's memory at once where the storage has a pool to return it to (a device), and does nothing otherwise.
_release!(X) = nothing

# What an attempt with Krylov cycles hands to the attempt with filter steps alone that replaces it. The count of
# iterations so far, the column applies, the phase timers and the cycle statistics carry on, so the callback, the
# `maxiter` budget and the returned statistics cover the solve as a whole. The operator copy and the work blocks
# are used again, so the second attempt allocates nothing on the solver's storage.
struct _ChebyshevRetry
    iterations::Int
    matvecs::Int
    seconds::Dict{Symbol,Float64}
    krylov::Any
    H::Any
    bufs::Any
    X::Any
    HX::Any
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
function _krylov_cycle!(s, H, X, HX, θ, nlock::Int, bufs, Q, HQ, λcut::Real, λmax::Real, b::Int, rng, lap!,
                        θref::AbstractVector, nwant::Int, δ::Real)
    N, nb = size(X)
    act = nlock+1:nb
    na = length(act)
    q = min(max(cld(ceil(Int, _KRYLOV_NCV * na), b), 2), (size(Q, 2) - nlock) ÷ b, size(HQ, 2) ÷ b)
    ncv = q * b
    ncv >= na || return 0, 0, false
    deg = _chebyshev_degree(s.degree, minimum(θ), λcut, λmax)
    applies = (q - 1) * b * deg + ncv
    A, B, C = (view(u, :, 1:b) for u in bufs)
    copyto!(view(Q, :, 1:nlock), view(X, :, 1:nlock))
    _normalize_columns!(A)
    _orthonormalize!(s, view(Q, :, nlock+1:nlock+b), A, view(Q, :, 1:nlock), B, rng)
    lap!(:ortho, X)
    for i in 1:q-1
        Z = _chebyshev_filter!(A, B, C, H, view(Q, :, nlock+(i-1)*b+1:nlock+i*b), λcut, λmax, deg, s.rescale_every)
        all(isfinite, Z) ||
            error("ChebyshevFilter: the filtered block is not finite: the upper end λ_max = $λmax of the filter interval " *
                  "($(_bound_name(s))) is below the true largest eigenvalue, so the filter amplifies the top of the " *
                  "spectrum; use bound=:gershgorin")
        Sv = Z === A ? B : A
        lap!(:filter, X)
        _normalize_columns!(Z)
        near = (view(Q, :, 1:nlock), view(Q, :, nlock+max(i-2, 0)*b+1:nlock+i*b))   # locked, and the last two blocks
        _orthonormalize!(s, view(Q, :, nlock+i*b+1:nlock+(i+1)*b), Z, view(Q, :, 1:nlock+i*b), Sv, rng;
                         passes=_KRYLOV_PASSES, pre=near)
        lap!(:ortho, X)
    end
    Qk = view(Q, :, nlock+1:nlock+ncv)
    HQk = view(HQ, :, 1:ncv)
    for j in 1:nb:ncv
        r = j:min(j + nb - 1, ncv)
        mul!(view(HQk, :, r), H, view(Qk, :, r))
    end
    lap!(:apply, X)
    F = eigen(_host_hermitian(Qk' * HQk))
    if any(k -> F.values[k] > θref[k] + δ, 1:min(nwant, na))
        lap!(:rayleigh_ritz, X)
        return deg, applies, false
    end
    Y = _to_storage(X, F.vectors[:, 1:na])
    mul!(view(X, :, act), Qk, Y)
    θ[act] .= view(F.values, 1:na)
    lap!(:rayleigh_ritz, X)
    # The images of the Ritz vectors by a fresh application of H, which costs less than rotating HQ (zero-pi leaf,
    # m = 300 on the A4500, 340 column applies in 2 ms against 55 ms for the product of 54300 × 522 by 522 × 340).
    mul!(view(HX, :, act), H, view(X, :, act))
    lap!(:apply, X)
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
    m = prob.num_eigenpairs === nothing ? min(size(A, 1), 6) : Int(prob.num_eigenpairs)
    E, V, resid, stats = _chebyshev_solve(alg, A, m, X0)
    return LinearSolve.SciMLBase.build_eigenvalue_solution(prob, alg, E, V; resid, stats)
end

# The iteration behind `ChebyshevFilterEigen`, on a block of `nb = min(m + s.extra, N)` columns stored as `s.on`.
# Returns the energies, the vectors (host arrays), the true residual norms and the statistics.
function _chebyshev_solve(s::ChebyshevFilterEigen, op, m::Int, warm)
    r = _chebyshev_attempt(s, op, m, warm, nothing)
    r isa _ChebyshevRetry || return r
    # The Krylov start could not be trusted. The same solve with filter steps alone, which keep the whole seed block.
    plain = ChebyshevFilterEigen(s.tol, s.degree, s.extra, s.maxiter, s.rescale_every, s.ortho, s.bound, s.seed, s.on, s.callback, 0)
    return _chebyshev_attempt(plain, op, m, warm, r)
end

# One attempt of the solve. Returns the result, or a `_ChebyshevRetry` when the attempt ran Krylov cycles and their
# block was rejected. `carry` is `nothing`, or the `_ChebyshevRetry` of the attempt this one replaces.
function _chebyshev_attempt(s::ChebyshevFilterEigen, op, m::Int, warm, carry)
    _chebyshev_check_storage(op, s.on)
    N = size(op, 1)
    m >= 1 || throw(ArgumentError("ChebyshevFilter requires m >= 1, got $m"))
    m <= N || throw(ArgumentError("ChebyshevFilter: m = $m exceeds the operator dimension $N"))
    nb = min(m + s.extra, N)
    T = eltype(op)
    R = real(T)
    rng = Random.default_rng()
    # Wall time per phase. `lap!` waits for the device, so each phase is charged its own kernels.
    seconds = carry === nothing ? Dict{Symbol,Float64}(k => 0.0 for k in (:seed, :start, :filter, :ortho, :apply, :rayleigh_ritz, :residuals, :check, :accept, :download)) :
              carry.seconds
    base = carry === nothing ? 0 : carry.iterations              # iterations counted before this attempt
    tick = Ref(time_ns())
    lap!(phase, like) = (like === nothing || _device_wait(like); t = time_ns(); seconds[phase] += (t - tick[]) * 1e-9; tick[] = t; nothing)
    ub = _chebyshev_upper_bound(op)
    s.bound === :gershgorin && ub === nothing &&
        throw(ArgumentError("ChebyshevFilter: no spectral bound is known for an operator of type $(typeof(op)), pass " *
                            "bound = an upper bound on its largest eigenvalue"))
    λmax = R(s.bound === :gershgorin ? ub : s.bound)
    hbound = ub === nothing ? λmax : ub                                         # for the roundoff floor, whatever the bound
    g = max(min(_chebyshev_guards(s.extra), nb - 1 - m), 0)                      # guards stay below the top column
    # Krylov cycles run from the default product seed only. The product states then start the solve as they stand.
    plan = warm === nothing && s.seed === :product ? _krylov_plan(s, N, nb) : nothing
    P = plan === nothing ? nothing : _chebyshev_product_block(op, s.on, T, nb)   # on s.on already
    lazy = P !== nothing
    lazy || (plan = nothing)
    X0 = lazy ? P : _chebyshev_start(s, op, T, N, nb, warm, rng)               # host data
    lap!(:seed, lazy ? P : nothing)
    # The operator on s.on, and the block, its image and three scratch blocks of nb columns, all on s.on.
    if carry === nothing
        H = _chebyshev_operator(op, s.on, nb)
        bufs = [lazy ? P : adapt(s.on, convert(Matrix{T}, X0))]
        append!(bufs, [similar(bufs[1]) for _ in 1:2])
        X = similar(bufs[1])
        HX = similar(bufs[1])
    else
        H, bufs, X, HX = carry.H, carry.bufs, carry.X, carry.HX
        copyto!(bufs[1], Matrix{T}(X0))
    end
    lazy && (rng = Random.Xoshiro(_KRYLOV_RNG_SEED))
    none = view(X, :, 1:0)
    lap!(:start, X)
    matvecs = nb + (carry === nothing ? 0 : carry.matvecs)
    θseed = nothing
    G = nothing
    hold = false                                                 # whether the cycles wait for the filter steps
    if lazy
        # The product states are orthonormal. When they span an invariant subspace (uncoupled modes, a diagonal
        # operator) they are the solution already unless a state hides outside them, and filter steps from the
        # admixed seed settle that in an iteration or two, where a cycle would start over from a narrow block.
        # The cycles are then held back for `_KRYLOV_HOLD` filter steps, and run from the block as it stands
        # only if the solve is not done by then (a hidden state under a weak filter, which filter steps alone
        # can fail to resolve within `maxiter`).
        mul!(bufs[2], H, bufs[1])
        lap!(:apply, X)
        G = _host_hermitian(bufs[1]' * bufs[2])
        if _seed_invariant(G, bufs[2])
            lazy = false
            hold = true
            θseed = Vector{R}(eigvals(G))
            copyto!(bufs[1], _chebyshev_product_start(op, T, nb))
            matvecs += nb
        end
    end
    if lazy
        # Their Ritz values place the first filter, and the first Krylov cycle starts from `plan.block` random
        # combinations of their Ritz vectors, kept in the first columns of X, each with the random admixture of the
        # product seed (`_SEED_ADMIXTURE`).
        F = eigen(G)
        θ = Vector{R}(F.values)
        θseed = copy(θ)
        V = view(X, :, 1:plan.block)
        mul!(V, bufs[1], _to_storage(X, F.vectors * randn(rng, T, nb, plan.block)))
        Rn = _to_storage(X, randn(rng, T, N, plan.block))
        V .+= (_SEED_ADMIXTURE .* _colnorms(V) ./ _colnorms(Rn)) .* Rn
    else
        # The seed's Rayleigh–Ritz.
        W, S = bufs[2], bufs[3]
        _normalize_columns!(bufs[1])
        _orthonormalize!(s, W, bufs[1], none, S, rng)
        lap!(:ortho, X)
        mul!(bufs[1], H, W)
        lap!(:apply, X)
        θ = Vector{R}(_rayleigh_ritz!(X, HX, W, bufs[1]))
    end
    _check_bound(s, θ, λmax)
    lap!(:rayleigh_ritz, X)

    res = fill(R(Inf), nb)
    prev = fill(R(Inf), nb)
    nlock = 0
    it = 0
    λcut = R(NaN)
    deg = 0
    need = m
    cycles = 0
    kmatvecs = 0
    checked = false
    rejected = 0
    # Hands the solve to an attempt with filter steps alone, which numbers its iterations from `next`.
    function retry(next::Int)
        Q === nothing || (_release!(Q); _release!(HQ))
        return _ChebyshevRetry(next, matvecs, seconds, (; block=plan.block, cycles, rejected, matvecs=kmatvecs, fallback=true, checked),
                               H, bufs, X, HX)
    end
    stallok = false                                              # whether the last step was a filter step (see below)
    kstop = false
    Q = HQ = nothing
    while true
        act = nlock+1:nb
        if !(lazy && it == 0)                                    # the lazy start has no Ritz vectors yet
            prev[act] .= view(res, act)
            res[act] .= _residual_norms!(view(bufs[1], :, 1:length(act)), view(X, :, act), view(HX, :, act), view(θ, act))
        end
        # The seed's Rayleigh–Ritz is never trusted: every column is filtered at least once before it can
        # lock, so a small component along a state outside the seed's span is amplified first. A block
        # spanning the whole space (nb = N) is exact as it stands.
        filtered = it >= 1 || nb == N
        floor = _residual_floor(hbound, minimum(θ))
        lockable(j) = res[j] <= _lock_threshold(s.tol, floor) ||
                      (_floor_bound(s.tol, floor) && deg > 0 && stallok &&
                       _stalled(res[j], prev[j], floor, deg * _log_gain(θ[j], λcut, λmax)))
        while filtered && nlock < nb && lockable(nlock + 1)
            nlock += 1
        end
        lap!(:residuals, X)
        s.callback === nothing ||
            s.callback((; iteration=base + it, λ=copy(θ), residuals=copy(res), n_locked=nlock, λ_cut=λcut, λ_max=λmax, degree=deg))
        need = m + _counted_guards(θ, m, g, λcut, λmax, deg)                     # m plus the counted guards
        _chebyshev_done(θ, nlock, m, need) && break
        base + it >= s.maxiter &&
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
        # A Krylov cycle while wanted columns are unlocked, at most `s.krylov` of them, then filter steps.
        # A cycle restarts from fewer columns than the block holds, so it can leave a column's residual higher than
        # it found it. The stall rule, which reads an unhalved residual as a column at the roundoff floor, therefore
        # applies after filter steps only (on the 16001-state transmon leaf on the A4500, stall locks after a cycle
        # raised the residual error at return in 7 of 12 solves).
        held = hold && it <= _KRYLOV_HOLD
        if plan !== nothing && !kstop && !held && cycles < s.krylov && (cycles == 0 || nlock < m) && na >= plan.block
            kb = plan.block
            if Q === nothing
                Q = similar(X, N, plan.blocks * kb)
                HQ = similar(X, N, plan.blocks * kb)
            end
            A = view(bufs[1], :, 1:kb)
            if cycles == 0 && !hold
                copyto!(A, view(X, :, 1:kb))
            else
                mul!(A, view(X, :, act), _to_storage(X, randn(rng, T, na, kb)))
            end
            kdeg, mv, accepted = _krylov_cycle!(s, H, X, HX, θ, nlock, bufs, Q, HQ, λcut, λmax, kb, rng, lap!,
                                                cycles == 0 && !hold ? θseed : θ[act], max(m - nlock, 0), 10 * max(s.tol, floor))
            kmatvecs += mv
            matvecs += mv
            if accepted
                deg = kdeg
                cycles += 1
                stallok = false
                _check_bound(s, view(θ, act), λmax)
                continue
            end
            rejected += 1
            # The product states were never rotated into X. The rejected cycle was iteration `base + it`, and the
            # seed's Rayleigh–Ritz of the next attempt takes its number.
            cycles == 0 && !hold && return retry(base + it)
        end
        held || (kstop = true)                                   # filter steps from here on, and no further cycle
        Q === nothing || (_release!(Q); _release!(HQ); Q = HQ = nothing)
        A, B, C = (view(b, :, 1:na) for b in bufs)
        deg = _chebyshev_degree(s.degree, minimum(θ), λcut, λmax)
        Z = _chebyshev_filter!(A, B, C, H, view(X, :, act), λcut, λmax, deg, s.rescale_every)
        all(isfinite, Z) ||
            error("ChebyshevFilter: the filtered block is not finite: the upper end λ_max = $λmax of the filter interval " *
                  "($(_bound_name(s))) is below the true largest eigenvalue, so the filter amplifies the top of the " *
                  "spectrum; use bound=:gershgorin")
        Wv, Sv = Z === A ? (B, C) : Z === B ? (C, A) : (A, B)    # the two scratch blocks the result is not in
        lap!(:filter, X)
        _normalize_columns!(Z)
        _orthonormalize!(s, Wv, Z, view(X, :, 1:nlock), Sv, rng)
        lap!(:ortho, X)
        HZ = mul!(Z, H, Wv)                                       # Z is free after orthonormalization
        matvecs += (deg + 1) * na
        lap!(:apply, X)
        θ[act] .= _rayleigh_ritz!(view(X, :, act), view(HX, :, act), Wv, HZ)
        _check_bound(s, view(θ, act), λmax)
        stallok = true
        lap!(:rayleigh_ritz, X)
    end
    if cycles > 0
        # The converged block against the seed's upper bounds, and a wide level tested for completeness.
        Es = sort(θ)
        δ = 10 * max(s.tol, _residual_floor(hbound, minimum(θ)))
        _krylov_above_seed(Es, θseed, m, δ) && return retry(base + it + 1)
        if _krylov_wide_level(Es, m, plan.block, δ)
            checked = true
            Etop = sort(view(θ, 1:nlock))[m]
            cut = _chebyshev_cut(θ, m, λmax)
            incomplete, mv = _window_incomplete(s, op, H, view(X, :, 1:nlock), Etop, δ, cut, λmax,
                                                _chebyshev_degree(s.degree, minimum(θ), cut, λmax), bufs, HX, rng, lap!)
            matvecs += mv
            incomplete && return retry(base + it + 1)
        end
    end
    krylov = carry !== nothing ? carry.krylov :
             plan === nothing || (hold && cycles + rejected == 0) ? nothing : (; block=plan.block, cycles, rejected, matvecs=kmatvecs, fallback=false, checked)

    # The lowest m locked pairs, checked again with a fresh application of the operator.
    idx = sortperm(view(θ, 1:nlock))[1:m]
    E = θ[idx]
    Vs = X[:, idx]
    resid = _true_residuals(H, E, Vs)
    worst, jw = findmax(resid)
    floor = _residual_floor(hbound, E[1])
    polish_rounds = 0
    matvecs += m
    for rnd in 1:_POLISH_ROUNDS
        (worst <= max(s.tol, floor) || deg == 0) && break         # deg = 0: no filter ran (nb = N), nothing to polish
        # The filter at the solve's cut is for the columns the smoothing round left near the threshold or above.
        sel = rnd == 1 ? Int[] : findall(>(max(s.tol, floor) / 10), resid)
        Ep, Vp, mv = _polish_pairs(s, H, E, Vs, rng, λcut, λmax, _chebyshev_degree(s.degree, minimum(E), λcut, λmax), sel)
        rp = _true_residuals(H, Ep, Vp)
        matvecs += mv + m
        polish_rounds += 1
        maximum(rp) < worst || continue                          # a round that does not help is dropped
        _release!(Vs)
        E, Vs, resid = Ep, Vp, rp
        worst, jw = findmax(resid)
    end
    bound = floor > s.tol ? "the roundoff floor 10 eps‖H‖ = $floor (above tol = $(s.tol))" : "tol = $(s.tol)"
    worst <= max(s.tol, floor) ||
        error("ChebyshevFilter: the true residual ‖H v − E v‖ = $worst of pair $jw exceeds $bound on return")
    worst > s.tol && @debug "ChebyshevFilter: the true residual $worst of pair $jw exceeds tol = $(s.tol) and is accepted " *
                            "at the roundoff floor 10 eps‖H‖ = $floor"
    lap!(:accept, X)
    Eh, Vh = convert(Vector{R}, E), convert(Matrix{T}, Vs isa Array ? Vs : Array(Vs))   # no second host copy
    lap!(:download, X)
    Q === nothing || (_release!(Q); _release!(HQ))               # the work blocks go back to the device's pool at once
    foreach(_release!, bufs)
    _release!(X)
    _release!(HX)
    stats = (; converged=m, iterations=base + it, matvecs, locked=nlock, guards=need - m, degree=deg, λ_cut=λcut, λ_max=λmax,
             floor, polish_rounds, krylov, seconds=(; seconds...))
    return Eh, Vh, resid, stats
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

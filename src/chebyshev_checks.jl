# The validators of ChebyshevFilter. The solver in chebyshev.jl is the algorithm (filter, Krylov cycle, Rayleigh–Ritz,
# orthonormalization, polish, start block), and every test that decides whether its output can be trusted is here.
# Each one says what it guards against and which test or probe exercises it. Test names are testsets of
# test/test_solvers.jl and test/test_chebyshev_eigen.jl, and p1 to p11 are the reviewer probes (cheb_review).
# Two of the Krylov checks are optional, the completeness test and the invariant-seed hold. Each is reached through
# one line of `_chebyshev_solve` marked `optional`, and deleting that line and the functions named there removes it.

# Options and problem

"""
    _check_chebyshev_options(tol, degree, extra, maxiter, rescale_every, ortho, bound, seed, krylov)

Raises an `ArgumentError` for an option of `ChebyshevFilter` outside its range. It guards against settings the
iteration cannot run with, such as `extra = 1`, which leaves no column to serve as a guard. Exercised by the
`@test_throws` lines of "ChebyshevFilter equals Dense; seeds; bound safety" and of "ChebyshevFilterEigen: Krylov
cycles from the product seed".
"""
function _check_chebyshev_options(tol, degree, extra, maxiter, rescale_every, ortho, bound, seed, krylov)
    tol > 0 && isfinite(tol) || throw(ArgumentError("ChebyshevFilter: tol must be positive and finite, got $tol"))
    1 <= degree <= _MAX_DEGREE || throw(ArgumentError("ChebyshevFilter: degree must lie in 1:$_MAX_DEGREE, got $degree"))
    extra >= 2 || throw(ArgumentError("ChebyshevFilter: extra must be at least 2 so at least one column serves as a convergence " *
                                      "guard; the top column sets the filter cut and cannot be one, got $extra"))
    maxiter >= 1 || throw(ArgumentError("ChebyshevFilter: maxiter must be at least 1, got $maxiter"))
    rescale_every >= 1 || throw(ArgumentError("ChebyshevFilter: rescale_every must be at least 1, got $rescale_every"))
    ortho in (:svqb, :cholqr) || throw(ArgumentError("ChebyshevFilter: ortho must be :svqb or :cholqr, got $(repr(ortho))"))
    bound === :gershgorin || (bound isa Real && isfinite(bound)) ||
        throw(ArgumentError("ChebyshevFilter: bound must be :gershgorin or a finite number, got $(repr(bound))"))
    seed in (:product, :random) || throw(ArgumentError("ChebyshevFilter: seed must be :product or :random, got $(repr(seed))"))
    krylov >= 0 || throw(ArgumentError("ChebyshevFilter: krylov must be at least 0, got $krylov"))
    return nothing
end

"""
    _check_eigen_seed(seed)

Raises an `ArgumentError` for a `seed` symbol of `ChebyshevFilterEigen` other than `:product` and `:random`.
Exercised by "ChebyshevFilterEigen through LinearSolve's EigenvalueProblem".
"""
_check_eigen_seed(seed) = seed isa Symbol && !(seed in (:product, :random)) &&
    throw(ArgumentError("ChebyshevFilter: seed must be :product, :random, a matrix or a function A -> block, got $(repr(seed))"))

"""
    _check_eigen_problem(prob, kw)

Raises an `ArgumentError` for an `EigenvalueProblem` the algorithm does not solve, which is a generalized problem, a
shift, a target other than the smallest real part, an operator that reports itself as not Hermitian, or a keyword
other than `X0`. It guards against a silent answer to a different problem. Exercised by "ChebyshevFilterEigen
through LinearSolve's EigenvalueProblem".
"""
function _check_eigen_problem(prob, kw)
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
    unknown = setdiff(keys(kw), (:X0,))
    isempty(unknown) || throw(ArgumentError("ChebyshevFilterEigen: unknown keyword arguments $(Tuple(unknown)), the " *
                                            "only one read is X0, and the options belong to the algorithm"))
    return nothing
end

"""
    _check_solve(s, op, m, ub)

Raises an `ArgumentError` when `m` lies outside `1:N` or when `bound = :gershgorin` is asked of an operator type that
offers no spectral bound (`ub` is `nothing`). Exercised by "ChebyshevFilterEigen through LinearSolve's
EigenvalueProblem" on a plain matrix.
"""
function _check_solve(s, op, m::Int, ub)
    N = size(op, 1)
    m >= 1 || throw(ArgumentError("ChebyshevFilter requires m >= 1, got $m"))
    m <= N || throw(ArgumentError("ChebyshevFilter: m = $m exceeds the operator dimension $N"))
    s.bound === :gershgorin && ub === nothing &&
        throw(ArgumentError("ChebyshevFilter: no spectral bound is known for an operator of type $(typeof(op)), pass " *
                            "bound = an upper bound on its largest eigenvalue"))
    return nothing
end

"""
    _check_start_block(start, N)

Raises an `ArgumentError` for a start block that is neither a seed symbol nor a matrix of `N` rows. Exercised by
the `X0 = randn(5, 3)` line of "ChebyshevFilterEigen through LinearSolve's EigenvalueProblem".
"""
function _check_start_block(start, N::Int)
    start isa Union{Symbol,AbstractMatrix} ||
        throw(ArgumentError("ChebyshevFilter: the start block must be a matrix, got a $(typeof(start))"))
    start isa Symbol || size(start, 1) == N ||
        throw(ArgumentError("ChebyshevFilter: the start block has $(size(start, 1)) rows, the operator dimension is $N"))
    return nothing
end

# The spectral bound

_bound_name(s) = s.bound === :gershgorin ? "the Gershgorin bound" : "the user bound bound = $(s.bound)"

"""
    _check_bound(s, θ, λmax)

Raises when a Ritz value lies above `λmax`. Any Rayleigh quotient above the upper end of the filter interval proves
the bound wrong (θ ≤ λ_max(H) ≤ bound for a valid one), and a filter on a wrong interval amplifies the top of the
spectrum. Exercised by the user bound of half the true one in "ChebyshevFilter equals Dense; seeds; bound safety".
"""
function _check_bound(s, θ::AbstractVector, λmax::Real)
    slack = sqrt(eps(typeof(λmax))) * max(abs(λmax), one(λmax))
    top = maximum(θ)
    top <= λmax + slack ||
        error("ChebyshevFilter: a Ritz value $top exceeds the upper end λ_max = $λmax of the filter interval " *
              "($(_bound_name(s))), so the bound is below the true largest eigenvalue; use bound=:gershgorin")
    return nothing
end

"""
    _check_finite(s, Z, λmax)

Raises when the filtered block `Z` is not finite, which a bound below the true largest eigenvalue causes before any
Ritz value shows it. No test reaches it, since `_check_bound` fires first on the tested wrong bounds.
"""
_check_finite(s, Z, λmax::Real) = all(isfinite, Z) ||
    error("ChebyshevFilter: the filtered block is not finite: the upper end λ_max = $λmax of the filter interval " *
          "($(_bound_name(s))) is below the true largest eigenvalue, so the filter amplifies the top of the " *
          "spectrum; use bound=:gershgorin")

"""
    _check_cut(s, θ, λcut, λmax, N)

Raises when the cut reaches `λmax`, so that the damped interval is empty. The block then spans the top of the
spectrum and a dense solve is the right tool. No test reaches it.
"""
_check_cut(s, θ::AbstractVector, λcut::Real, λmax::Real, N::Int) = λcut < λmax ||
    error("ChebyshevFilter: the block's largest Ritz value $(θ[end]) reaches the upper end λ_max = $λmax " *
          "of the filter interval ($(_bound_name(s))); the block spans the top of the spectrum " *
          "(nb = $(length(θ)) of N = $N), use Dense()")

# Locking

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

"""
    _lockable(s, r, rprev, floor, gain)

Whether a column with residual `r` (`rprev` one iteration earlier) may lock, given the last filter's log-gain at its
Ritz value. It locks below the lock threshold, or at the roundoff floor once its residual has stalled. The rule
guards against two failures, a column filtered forever at a floor it cannot pass and a column locked while it still
converges. Exercised by "ChebyshevFilter accepts by ShiftInvert's rule", by "ChebyshevFilter on stiff leaves" and by
the stiff survey on the 16000-point fluxonium grid and the 16001-state transmon.
"""
_lockable(s, r::Real, rprev::Real, floor::Real, gain::Real) =
    r <= _lock_threshold(s.tol, floor) || (_floor_bound(s.tol, floor) && _stalled(r, rprev, floor, gain))

# The stop rule

# The guard columns beyond m that must also lock before the iteration stops, as LOBPCG's `n_conv_check = m + g`, up
# to `_CHEBYSHEV_GUARDS` and always one fewer than `extra`. The top column of the block sets λ_cut = θ_nb, where the
# filter separates nothing, so a guard there would never converge.
const _CHEBYSHEV_GUARDS = 4
_chebyshev_guards(extra::Int) = min(extra - 1, _CHEBYSHEV_GUARDS)

# A guard column counts only while the last filter's log-gain at its Ritz value, deg · acosh|x(θ_j)|, is at least this
# fraction of the log-gain at the m-th lowest Ritz value θ_m. A guard (near-)degenerate with the top column, which
# sets the cut, has log-gain ≈ 0, would never lock and is waived. Under a filter that is weak everywhere the ratios
# stay near 1 and the guards are kept (a test on the absolute gain waived them all there and accepted a block that
# had not yet surfaced a missing low state). The reference is θ_m and not θ_1, since a ground state far below the
# rest gave every guard a ratio of ≈ 0.03 and a state outside the seed span was missed with passing residuals. A
# larger fraction is not safe. At 0.5 a weak-filter solve with extra = 2 waived its guard while the column carrying
# the missing state descended through the guard's energy, and returned a wrong ground state.
const _GUARD_GAIN_FRACTION = 0.1

"""
    _counted_guards(θ, m, g, λcut, λmax, deg)

The number of leading guard columns `m+1 : m+g` whose log-gain under the last filter (cut `λcut`, degree `deg`) is at
least `_GUARD_GAIN_FRACTION` times that of the `m`-th lowest Ritz value. `θ` ascends over them, so the counted ones
are a prefix. All `g` count before the first filter and when the `m`-th lowest Ritz value itself gains nothing. The
guards protect against a stop before a state missing from the block has surfaced. Exercised by the three guard
testsets ("guard columns degenerate with the top column", "a uniformly weak filter", "a deep ground state").
"""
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

"""
    _chebyshev_done(θ, nlock, m, need=m)

Whether the iteration may stop. The lowest `need` columns (`m` plus the counted guards) are locked and no unlocked
Ritz value lies below the `m`-th locked energy. The second condition guards against returning the lowest states
found while a lower one is still converging. Exercised by "a lower state outside an invariant seed span", by "an
exactly invariant product seed that excludes the ground state" and by probes p2 and p10.
"""
function _chebyshev_done(θ::AbstractVector, nlock::Int, m::Int, need::Int=m)
    nlock >= need || return false
    nlock == length(θ) && return true
    return θ[nlock+1] >= partialsort(θ[1:nlock], m)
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

"""
    _maxiter_error(s, θ, res, nlock, m, need, floor, λcut, λmax, deg)

Raises the error of a solve that has not stopped within `maxiter` iterations, with what is missing and why (guards,
a lower state still converging, the roundoff floor, a degree lowered by the cap, a weak filter). A solve never
returns unconverged pairs. Exercised by "ChebyshevFilter: the maxiter error names a weak filter" and by the raises
of probe p10.
"""
_maxiter_error(s, θ, res, nlock::Int, m::Int, need::Int, floor::Real, λcut::Real, λmax::Real, deg::Int) =
    error("ChebyshevFilter: within maxiter = $(s.maxiter) iterations " * _not_done_reason(θ, res, nlock, m, s.tol; need=need) *
          (_floor_bound(s.tol, floor) ?
               "; columns lock below $(_FLOOR_LOCK) times the roundoff floor 10 eps·‖H‖ = $floor, above tol / 2" : "") *
          (0 < deg < s.degree ? "; the last filter ran at degree $deg of $(s.degree), lowered by the amplification " *
                                "cap 1/√eps (a narrow spectrum), so more iterations may be needed" : "") *
          _weak_filter_hint(s, θ, m, λcut, λmax, deg))

"""
    _check_accepted(s, resid, floor)

Raises when a true residual of the returned pairs exceeds `max(tol, floor)`, the acceptance rule shared with
`ShiftInvert`. It is the last line of defence, on residuals from a fresh application of the operator, so no
returned pair depends on the Rayleigh–Ritz residuals the locks used. Exercised by "ChebyshevFilter accepts by
ShiftInvert's rule" and by the stiff survey.
"""
function _check_accepted(s, resid::AbstractVector, floor::Real)
    worst, jw = findmax(resid)
    worst <= max(s.tol, floor) ||
        error("ChebyshevFilter: the true residual ‖H v − E v‖ = $worst of pair $jw exceeds " *
              (floor > s.tol ? "the roundoff floor 10 eps‖H‖ = $floor (above tol = $(s.tol))" : "tol = $(s.tol)") * " on return")
    worst > s.tol && @debug "ChebyshevFilter: the true residual $worst of pair $jw exceeds tol = $(s.tol) and is accepted " *
                            "at the roundoff floor 10 eps‖H‖ = $floor"
    return nothing
end

# Krylov cycles

"""
    _cycle_worse(values, θref, nwant, δ)

The rejection rule. Whether one of the lowest `nwant` Ritz values of a Krylov cycle lies more than `δ` above the
value `θref` it would replace. A cycle restarts from fewer columns than the block holds, so under a weak filter
its space can be worse than the block (a 601-state transmon leaf with `bound = 1e9` came back with residuals of
8600). Exercised by the rejected first cycle and the rejected later cycle of "ChebyshevFilterEigen: Krylov cycles
from the product seed" and by the weak-filter solve of the device tests.
"""
_cycle_worse(values::AbstractVector, θref::AbstractVector, nwant::Int, δ::Real) = any(k -> values[k] > θref[k] + δ, 1:nwant)

"""
    _above_seed(E, θseed, m, δ)

The interlacing check on a block that cycles built. Whether one of the lowest `m` converged energies `E` (ascending)
lies more than `δ` above the product seed's Ritz value of the same index. That value bounds the eigenvalue from
above, so the block then lacks a state for certain and the solve starts again with filter iterations alone. It
guards against a Krylov space that missed copies of a degenerate level. No test asserts it alone. Probes p1 and p7
(clusters wider than the start block) are built to reach it.
"""
_above_seed(E::AbstractVector, θseed::AbstractVector, m::Int, δ::Real) = any(k -> E[k] > θseed[k] + δ, 1:m)

"""
    _krylov_wide_level(E, m, b, δ)

The cluster check on a block that cycles built. Whether a cluster of `b` or more energies within `δ` of their
neighbours starts among the lowest `m`. A Krylov space holds at most as many copies of a degenerate level as its
start block has columns (`b`), so such a level may have more copies than the block found. The solve then starts
again with filter iterations alone, unless the completeness test clears the level. Exercised by the coupled 21-fold
levels of "ChebyshevFilterEigen: Krylov cycles from the product seed" and by probes p1, p4 and p7.
"""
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

# Optional check 1, the completeness test (`_completeness_test` and `_window_incomplete`). It spares a wide level
# that is complete the second solve. Without it every wide level takes the fallback restart.

"""
    _completeness_test(s, op, H, X, HX, bufs, θ, nlock, m, δ, λmax, rng) -> (incomplete, applies)

Whether the converged block lacks a state below its `m`-th energy, for a block with a wide level
(`_krylov_wide_level`). It places the cut and the degree as the next filter step would and calls
`_window_incomplete`. `HX` and `bufs` are consumed as scratch, so the caller either stops or starts again.
Exercised by the coupled 21-fold levels of "ChebyshevFilterEigen: Krylov cycles from the product seed", which
asserts `stats.krylov.checked`, and by the same operator in the device tests.
"""
function _completeness_test(s, op, H, X, HX, bufs, θ::AbstractVector, nlock::Int, m::Int, δ::Real, λmax::Real, rng)
    cut = _chebyshev_cut(θ, m, λmax)
    return _window_incomplete(s, op, H, view(X, :, 1:nlock), sort(view(θ, 1:nlock))[m], δ, cut, λmax,
                              _chebyshev_degree(s.degree, minimum(θ), cut, λmax), bufs, HX, rng)
end

"""
    _window_incomplete(s, op, H, L, Etop, δ, λcut, λmax, deg, bufs, S, rng) -> (incomplete, applies)

Whether a state below `Etop − δ` lies outside the span of the converged columns `L`. The start block of a solve
without cycles (the admixed product seed, which holds every copy of a level the seed has) is projected against `L`
and filtered once at the cut `λcut`. Its Ritz values in the complement of `L` are upper bounds on the eigenvalues
outside `L`, so one below `Etop − δ` is a missed state. `bufs` and `S` are scratch (`S` receives the seed). A
complete wide level costs one filter pass here, against a second solve. Exercised directly, on complete and
incomplete sets of exact eigenvectors, in "ChebyshevFilterEigen: Krylov cycles from the product seed".
"""
function _window_incomplete(s, op, H, L::AbstractMatrix, Etop::Real, δ::Real, λcut::Real, λmax::Real, deg::Int, bufs, S, rng)
    copyto!(S, _product_start(op, eltype(S), size(S, 2)))
    _project_out!(S, L)
    _normalize_columns!(S)
    Z, W, Sv = _filter!(s, bufs, H, S, λcut, λmax, deg)
    _orthonormalize!(s, W, Z, L, Sv, rng)
    return eigmin(_host_hermitian(W' * mul!(Z, H, W))) < Etop - δ, (deg + 1) * size(S, 2)
end

# Optional check 2, the invariant-seed hold (`_krylov_hold`, `_seed_invariant`, `_KRYLOV_HOLD`, `_SEED_INVARIANT`).
# Without it the cycles start at iteration 1 from every product seed.

# The filter steps an invariant seed is given before a Krylov cycle runs after all. An exact seed is done in two,
# and one with a wide level or a hidden state in three (three identical oscillators, 4877 column applies, against
# 6417 when a cycle ran after two steps).
const _KRYLOV_HOLD = 3

# The relative residual of HP = P G below which the product states count as invariant. The squared residual norm is
# ‖HP‖² − ‖G‖², known to about eps ‖HP‖², so the threshold lies well above that noise of √eps.
const _SEED_INVARIANT = 1e-6

"""
    _seed_invariant(G, HP)

Whether the orthonormal block `P` with image `HP` and `G = P'HP` spans an invariant subspace, `HP = P G`.
Exercised through `_krylov_hold`.
"""
function _seed_invariant(G::AbstractMatrix, HP::AbstractMatrix)
    h2 = sum(abs2, Array(_colnorms(HP)))
    return h2 - sum(abs2, G) <= _SEED_INVARIANT^2 * h2
end

"""
    _krylov_hold(G, HP)

The first iteration that may be a Krylov cycle, 1 for a coupled product seed and `_KRYLOV_HOLD + 1` for product
states that span an invariant subspace (uncoupled modes, a diagonal operator). Such a seed is the solution already
unless a state hides outside it, and filter iterations from the admixed seed settle that in an iteration or two,
where a cycle would start over from a narrow block. The cycles then run only if the solve is not done after the
hold (a hidden state under a weak filter). Exercised by the uncoupled oscillators, the hidden states at `ε = 0` and
the held solve at degree 30 of "ChebyshevFilterEigen: Krylov cycles from the product seed", and by probes p2 and p10.
"""
_krylov_hold(G::AbstractMatrix, HP::AbstractMatrix) = _seed_invariant(G, HP) ? _KRYLOV_HOLD + 1 : 1

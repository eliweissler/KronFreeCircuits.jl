# A check for pulses that the solver steps over (docstring in src/timeevolution/quantumtoolbox.jl).
#
# A solver sees a drive only at a few times in each step. Where nothing else moves the state, its error estimate is zero and
# its steps grow without limit, so a pulse between those times is lost without a trace. A solver of order p integrates a
# drive exactly when it is a polynomial of degree below p in the step. With Πf the least squares fit by such a polynomial,
#     U = 2π ‖P‖ ∫ |f − Πf| dt
# bounds in rad how far the part of the drive f P that the solver may not have seen could turn the state in that step. ‖P‖ takes
# an SVD, so a step is first judged by a cheap upper bound of it, and by ‖P‖ itself only if that fails.

const UNSEEN = 1e-3                                                        # rad, the least that counts as a skipped pulse
const SAMPLES = 20_000                                                     # in the whole solve, without shortest_feature

function skipped_pulse_check(H::AbstractQuantumObject; shortest_feature=nothing)
    shortest_feature === nothing || shortest_feature isa Real && 0 < shortest_feature < Inf ||
        throw(ArgumentError("shortest_feature must be a positive and finite time in ns, got $(repr(shortest_feature))"))
    drives = _drives(H.data, _size_bound); exact = Ref{Any}(nothing); building = ReentrantLock()
    function check(u, _, solve)
        from, to = minmax(solve.tprev, solve.t)
        spacing = shortest_feature === nothing ? abs(-(solve.sol.prob.tspan...)) / SAMPLES : shortest_feature / 4
        limit = max(UNSEEN, 100 * minimum(solve.opts.reltol))
        order = max(2, floor(Int, _solver_order(solve.alg)))               # any solver sees both ends of a step
        for (k, (f, bound)) in enumerate(drives)
            unseen = _unseen(f, solve.p, from, to, order, spacing)
            bound * unseen <= limit && continue
            strengths = @lock building (exact[] = @something exact[] last.(_drives(H.data, _size)))      # tasks may share this check
            U = strengths[k] * unseen
            U <= limit || iszero(u) || _skipped_pulse(k, f, from, to, U)   # a state of zero stays zero under any drive
        end
        return false                                                       # so the solve goes on untouched
    end
    function cap(callback, u, t, solve)
        SciMLBase.INITIALIZE_DEFAULT(callback, u, t, solve)
        shortest_feature === nothing || (solve.opts.dtmax = solve.tdir * min(abs(solve.opts.dtmax), shortest_feature / 3))
    end
    return SciMLBase.DiscreteCallback(check, Returns(nothing); initialize=cap, save_positions=(false, false))
end

@noinline _skipped_pulse(k, f, from, to, U) =
    error("the solver may have stepped over a pulse. Between t = $from and t = $to it can have missed up to " *
          "$(round(U; sigdigits=2)) rad of drive $k$(_drive_name(f)). Give shortest_feature, the " *
          "length in ns of the shortest pulse or gap in the drives, or a smaller one, or put tstops at both edges of the pulse")

_drive_name(f) = f isa AnyDrive ? _drive_name(f.f) : f isa RealCoefficient ? ", $(f.name)" : ""

# ∫ |f − Πf| dt from a to b, with four Gauss points in each panel and the points at most `spacing` apart on average
function _unseen(f, p, a, b, order, spacing)
    points = collect(_gauss_points(a, b, max(cld(order + 1, 2), ceil(Int, (b - a) / 4spacing)), FOUR_POINTS))
    return _misfit(_values(f, p, first.(points)), points, a, b, order)     # with the type of the values, which is not known here
end
function _misfit(values, points, a, b, order)
    rest = values
    for k in 0:order-1
        L = [_legendre(k, (2t - a - b) / (b - a)) for (t, _) in points]
        rest = rest .- (2k + 1) / (b - a) * sum(w * l * v for ((_, w), l, v) in zip(points, L, values)) .* L
    end
    return sum(w * abs(r) for ((_, w), r) in zip(points, rest))
end
const FOUR_POINTS = _gauss_rule(4)
_legendre(k, x) = k == 0 ? one(x) : k == 1 ? x : ((2k - 1) * x * _legendre(k - 1, x) - (k - 1) * _legendre(k - 2, x)) / k

# The drives in an operator, as pairs of f(p, t) and 2π ‖P‖, twice that for a commutator with a density. `size_of` gives ‖P‖
_drives(::Union{AbstractArray,KronFreeApply}, size_of) = []
_drives(L::KronFreeSciMLOperator, size_of) = _drives(L.op, size_of)
_drives(A::Union{InteractionApply,DressedInteraction}, size_of) = _drives(A.fs, A.ops, 1, size_of)
_drives(A::DressedLiouvillian, size_of) = _drives(A.fs, A.ops, 2, size_of)
_drives(A::BareLiouvillian, size_of) = _drives(A.fs, A.ops, 4π, size_of)   # its operators come without the 2π
_drives(A::DressedCollapse, size_of) = _drives(A.tables, size_of)
_drives(A::BareFast, size_of) = _drives(A.ref, size_of)
_drives(fs::Tuple, ops::Tuple, scale, size_of) = Any[f => scale * size_of(P) for (f, P) in zip(fs, ops)]
# QuantumToolbox's own operators, sums of matrices with coefficients
function _drives(A::SMO.AbstractSciMLOperator, size_of)
    SMO.isconstant(A) && return []
    A isa SMO.AddedOperator && return reduce(vcat, map(O -> _drives(O, size_of), A.ops))
    if A isa SMO.TensorProductOperator && count(!SMO.isconstant, A.ops) == 1             # P ⊗ 1, one side of a commutator
        return Any[f => strength * prod(size_of, filter(SMO.isconstant, A.ops)) for O in A.ops for (f, strength) in _drives(O, size_of)]
    elseif A isa SMO.ScaledOperator && SMO.isconstant(A.λ)
        return Any[f => abs(convert(Number, A.λ)) * strength for (f, strength) in _drives(A.L, size_of)]
    elseif A isa SMO.ScaledOperator && A.L isa Union{SMO.MatrixOperator,KronFreeSciMLOperator} && SMO.isconstant(A.L)
        return Any[((p, t) -> convert(Number, SMO.update_coefficients(A.λ, nothing, p, t))) => size_of(A.L)]
    end
    throw(ArgumentError("the drives in this object cannot be read, so skipped pulses would stay unnoticed. Build it with " *
                        "drive_hamiltonian or drive_liouvillian, or solve without the check by sesolve or mesolve"))
end

# The operator norm, or an upper bound where the norm itself would cost much
_size(L::SMO.MatrixOperator) = _size(L.A)
_size(L::KronFreeSciMLOperator) = _size(L.op)
_size(A::KronFreeApply) = A.scale * (_size(A.H) + abs(A.shift))
_size(H::KronFreeOperator) = sum(KronFreeCircuits._axis_terms(H); init=0.0) do t
    abs(t.coeff) * prod(_size(KronFreeCircuits.dense(op)) for (_, op) in t.factors; init=1.0)
end
_size(P::AbstractMatrix) = _takes_svd(P) ? opnorm(Array(P)) : sqrt(opnorm(P, 1) * opnorm(P, Inf))
_takes_svd(P) = P isa AbstractMatrix && !KronFreeCircuits.issparse(P) && size(P, 1) <= 1000

# An upper bound for a dense matrix, whose norm takes an SVD, and `_size` for all else. Where the two are equal, rounding put the
# bound below the computed norm in 10% of the matrices tried, by up to 2e-14 of it, hence the margin. The roots are taken apart
# so that a tiny matrix does not underflow to zero.
_size_bound(P) = _takes_svd(P) ? sqrt(opnorm(P, 1)) * sqrt(opnorm(P, Inf)) * (1 + 1e-10) : _size(P)
_size_bound(L::SMO.MatrixOperator) = _size_bound(L.A)

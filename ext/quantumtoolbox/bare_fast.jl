# ---- kernels=:fast, the bare master equation with faster kernels. `BareFast` holds a `BareLiouvillian` of
# bare_liouvillian.jl, the reference, and applies through it what has no faster form here. Its terms add to the same Z
# by the same rule. ρr is Hermitian to the bit, every term adds to Z a part that gives the term with its own adjoint, and
# the output is Z + Z† in conjugate pairs. The part is half of the term, or its upper triangle with half of the diagonal.
#
# Local collapse operators `child => M` are taken by axis. With exact zeros of M after its conversion to ComplexF64,
# - a diagonal M = diag(m) is a damping on its axis, m_i m̄_j − ½ (|m_i|² + |m_j|²) on (i_a, j_a), complex in general
#   and Hermitian as a matrix, so the table takes it in its damping table,
# - an M with one nonzero entry c at (l, s), l ≠ s, is a jump of rate |c|² from s to l, a table entry like `jumps`,
# - an M with few bands, such as a, a† or a + a† of a resonator, takes the one pass of `_bare_banded_noise!`, together
#   with every KronFreeOperator in `c_ops` that has few bands on the node's flat index, such as a loss shared by two
#   modes. L = Σ_b diag(W_b) shift(o_b) is taken whole, so the cross terms between its bands and modes are all there. The
#   bands are the diagonals with an entry that is not exactly zero. An operator with entries of rounding size off its
#   bands is dense, since a threshold cannot tell them from a weak channel.
# - every other M is dense. It adds ½ M ρr M† to Z with two mode products, and K_a = Σ M†M of the dense operators of
#   axis a is summed at build. A diagonal K_a joins the damping table (−½ (k_i + k_j)), any other is one product.
# `jumps` and `dephasing` join the same table, which the out kernel applies. The route is chosen on M as given, and
# every route then takes M as stored, its real part when its imaginary parts are under the threshold of `_isrealish`.
#
# Products. The commutator and every local product are mode products of src/bare_fast_kernels.jl, with no call of the
# core `mul!`. Off the host a term is a chain of fiber products on its row axes, whatever the sizes of its factors. On
# the host axis 1 is taken from the left and the others from the right, using ρr Hermitian. That is one gemm for axis 1
# and for the last axis, and one for each slab of an axis between them. A term c F ρr adds the same to Z + Z† as its
# adjoint c̄ ρr F†, and (I ⊗ R) ρr = [ρr (I ⊗ R†)]†. A factor with few bands is a banded product on either side, on the
# host and off it. The separable diagonal of H0 goes to the out kernel as r = 2π diag(H0) − Ω (Ω = 0 in the lab frame).
# An operator stored as global bands (raw axes, every drive port with a diagonal among them), and a KronFreeOperator in
# `c_ops` with more bands than the one pass takes, are applied as in the reference, into the same Z.
#
# A part of the answer far smaller than the rest that passes through a complex factor is right to rounding of its own
# size on the host and in the products made here. On the device the reference path gets it right only to rounding of the
# size of all terms at some shapes with more than 16 levels, where cuTENSOR forms the product in the Gauss form (measured
# on an A4500 with cuTENSOR.jl 6).
# `:fast` takes that path too, for a KronFreeOperator in `c_ops` with too many bands for the one pass. Operators stored
# as global bands have a kernel of their own and do not reach cuTENSOR.

# One step of a program, a mode product src ×mid G into dst (`_MODE`) or dst = src† (`_ADJOINT`, an adjoint pass). The
# buffers are ρr, Z and the scratch S1 and S2. Into Z the coefficient is α·f, f the program's runtime multiplier. The
# drives ks that ride on a step give τ = Σ_i αs[i]·f_{ks[i]}, f_k their coefficients. The step adds τ to its
# coefficient, or with `fold` adds τ times its source, dst += α src ×mid G + τ src, the product by α G + τ I.
const _MODE = 1; const _ADJOINT = 2
const _RHO = 0; const _Z = 1; const _S1 = 2; const _S2 = 3
struct _Step{MC,MR,I}
    kind::Int
    src::Int
    dst::Int
    G::MC           # complex, for BLAS and for a complex factor in the fiber kernel (its transpose when `left`)
    left::Bool      # a gemm from the left on (1, n, Q), G stored as its transpose so that BLAS takes it untransposed
    Gr::MR          # real (0×0 when the factor is complex), what the fiber kernel takes for a real factor
    os::I           # the bands of a banded product, G and Gr then hold their weights (n × bands), empty for a dense one
    P::Int
    n::Int
    Q::Int
    α::ComplexF64
    ks::Vector{Int}             # the drives that ride on the step
    αs::Vector{ComplexF64}      # their shares before f_k, each −2πi c of the drive's own term or its conjugate
    fold::Bool                  # τ times the source is added to the product instead of τ to the coefficient
    Gs::MC                      # on the host, α G + τ I formed per call (0×0 when not `fold`, off the host or banded)
end

mutable struct BareFast{B<:BareLiouvillian,S,M,V,T,D}
    ref::B                  # ρr, Z, phases, coefficients, the fallback operators and collapse operators
    H0::Union{Nothing,Vector{S}}            # the commutator's program of H0, nothing to apply H0 as the reference
    drives::Vector{Union{Nothing,Vector{S}}}    # the same for each drive port, multiplied by f_k
    noise::Vector{S}        # the dense local operators and the K products
    banded::D               # the arguments of `_bare_banded_noise!`, nothing without such an operator
    S1::M
    S2::M
    r::V                    # 2π diag(H0) − Ω (interaction) or 2π diag(H0) (lab), length 0 when zero
    tab::T                  # the table arguments of the out kernel
    ndense::Int             # dense local operators, for introspection
    nK::Int                 # axes with a K product, for introspection
    nbanded::Int            # collapse operators in `banded`, for introspection
end

_update!(F::BareFast, p, t) = (_update!(F.ref, p, t); F)
_own_coefficients(F::BareFast) = (B = _shallow(F); B.ref = _own_coefficients(F.ref); B)

_fast_buffer(F::BareFast, k::Int) = k == _RHO ? F.ref.ρr : k == _Z ? F.ref.Z : k == _S1 ? F.S1 : F.S2

# The part of a step's coefficient that the drives riding on it give, Σ_i αs[i] f_{ks[i]}.
function _ride_coefficient(F::BareFast, s)
    c = zero(ComplexF64)
    for i in eachindex(s.ks)
        c += s.αs[i] * F.ref.c[s.ks[i]]
    end
    return c
end

# α G + τ I in the step's host buffer.
function _shifted(s, α, τ)
    s.Gs .= α .* s.G
    for i in 1:s.n
        s.Gs[i, i] += τ
    end
    return s.Gs
end

# Run a program, f the runtime multiplier of the steps into Z. Returns whether Z still has to be written first.
function _fast_run!(F::BareFast, prog, f, fresh::Bool)
    m = _width(F.ref)
    for s in prog
        X = _fast_buffer(F, s.src); Y = _fast_buffer(F, s.dst)
        toz = s.dst == _Z
        τ = isempty(s.ks) ? zero(ComplexF64) : _ride_coefficient(F, s)
        α = toz ? s.α * f : s.α
        isempty(s.ks) || s.fold || (α += τ; τ = zero(ComplexF64))
        β = toz && !fresh ? 1.0 : 0.0
        if s.kind == _ADJOINT
            KronFreeCircuits._bare_dagger!(Y, X)
        elseif !isempty(s.os)
            KronFreeCircuits._bare_band!(Y, X, isempty(s.Gr) ? s.G : s.Gr, s.os, s.P, s.n, s.Q * m, α, β, τ)
        elseif KronFreeCircuits._bare_fibers(Y)
            KronFreeCircuits._bare_mode!(Y, X, isempty(s.Gr) ? s.G : s.Gr, s.P, s.n, s.Q * m, α, β, τ)
        elseif iszero(τ)
            s.left ? KronFreeCircuits._bare_left!(Y, X, s.G, s.n, s.Q * m, α, β) : KronFreeCircuits._bare_mode!(Y, X, s.G, s.P, s.n, s.Q * m, α, β)
        else
            G = _shifted(s, α, τ)
            s.left ? KronFreeCircuits._bare_left!(Y, X, G, s.n, s.Q * m, 1.0, β) : KronFreeCircuits._bare_mode!(Y, X, G, s.P, s.n, s.Q * m, 1.0, β)
        end
        toz && (fresh = false)
    end
    return fresh
end

_op_storage(F::BareFast) = F.ref.ρr
function _fit!(F::BareFast, m::Int)
    m == _width(F.ref) && return F
    F.S1 = _widened(F.S1, _width(F.ref), m); F.S2 = _widened(F.S2, _width(F.ref), m)
    _fit!(F.ref, m)
    return F
end

function _apply!(F::BareFast, w, v, α, β)
    L = F.ref
    N = length(L.Ω)
    ρ = reshape(v, N, :); W = reshape(w, N, :)
    _fit!(F, size(ρ, 2) ÷ N)
    KronFreeCircuits._bare_density_in!(L.ph, L.ρr, L.xr, ρ, L.Ω, L.t, L.interaction, L.pack)
    # H0 writes Z first, through the reference or through its program, which has a step into Z (checked at build).
    # Every later term adds to Z.
    if F.H0 === nothing
        _bare_term!(L, L.H0, -2π * im, true)
    else
        _fast_run!(F, F.H0, 1.0, true)
    end
    for k in eachindex(F.drives)
        f = L.c[k]
        iszero(f) && continue
        prog = F.drives[k]
        prog === nothing ? _bare_term!(L, L.ops[k], -2π * im * f, false) : _fast_run!(F, prog, f, false)
    end
    isempty(L.cops) || _bare_collapse!(L, L.cops)
    _fast_run!(F, F.noise, 1.0, false)
    F.banded === nothing || KronFreeCircuits._bare_banded_noise!(L.Z, L.ρr, F.banded)
    KronFreeCircuits._bare_fast_out!(W, L.Z, L.ρr, L.ph, F.r, F.tab, true, !isempty(F.r), L.interaction, α, β)
    return w
end

# What a local operator M is, decided on its exact zeros. (:diagonal, 0, 0), (:jump, l, s) with its one nonzero entry
# off the diagonal, (:banded, 0, 0) for one of few bands, or (:dense, 0, 0).
function _local_kind(M::AbstractMatrix)
    isdiag(M) && return (:diagonal, 0, 0)
    nz = findall(!iszero, M)
    length(nz) == 1 && return (:jump, Tuple(only(nz))...)
    return (length(_offsets(M)) <= _max_noise_bands(size(M, 1)) ? :banded : :dense, 0, 0)
end

# The bands of a matrix, F[i, i + o] = W[i, b] for o = os[b], over the diagonals with an entry that is not exactly
# zero. W is zero where i + o leaves the axis.
_offsets(F) = sort!(unique!([I[2] - I[1] for I in findall(!iszero, F)]))
function _matrix_bands(F::AbstractMatrix)
    n = size(F, 1); os = _offsets(F)
    return os, [1 <= i + o <= n ? F[i, i+o] : zero(eltype(F)) for i in 1:n, o in os]
end

# The most bands with which an operator takes a banded form, timed on 8 threads and on an RTX A4500. A factor of n
# levels in a coupling or a drive, a local collapse operator of n levels, and a KronFreeOperator in c_ops, which the
# reference path applies faster when it is stored as global bands itself.
_max_factor_bands(n::Int) = min(n ÷ 2, max(2, n ÷ 8))
_max_noise_bands(n::Int) = clamp(n ÷ 4, 2, 4)
_max_noise_bands(O::KronFreeOperator) = O.bands === nothing ? 4 : 2

# The operator diag(d) + Σ c ⊗_a F_a, its terms given as (; coeff, factors) with factors (a, F_a, _), as bands of the
# flat index, (offsets, weights) for `_bare_banded_noise!`. Nothing when it has more than `most`, or a weight outside
# 1e-150 to 1e150, whose products in K = L†L could overflow or vanish where L†(L ρr) does not.
function _noise_bands(dims, d, terms, most)
    function banded(F)
        F isa KronFreeCircuits.DenseOp || return F
        os, W = _matrix_bands(F.M)
        return KronFreeCircuits.BandedOp(size(W, 1), os, collect.(eachcol(W)))
    end
    ts = [(; t.coeff, factors=[(a, banded(F), nothing) for (a, F, _) in t.factors]) for t in terms]
    B = KronFreeCircuits._fused_bands(Array, dims, d, ts)
    B === nothing && return nothing
    used = [b for b in eachindex(B.offsets) if any(!iszero, view(B.W, :, b))]
    W = B.W[:, used]
    length(used) <= most && all(w -> iszero(w) || 1e-150 <= abs(w) <= 1e150, W) || return nothing
    return Int[B.offsets[b] for b in used], W
end

# The arguments of `_bare_banded_noise!` for the operators `ops`, each (offsets, weights), real when every weight is.
function _banded_noise(ops, N::Int, on)
    isempty(ops) && return nothing
    T = all(((_, W),) -> isreal(W), ops) ? Float64 : ComplexF64
    lo = Int[]; hi = Int[]; kd = zeros(N); K = Dict{Int,Vector{T}}()
    for (os, W) in ops
        append!(lo, fill(length(lo) + 1, length(os))); append!(hi, fill(length(lo), length(os)))
        for (b, o) in enumerate(os), (c, o2) in enumerate(os), i in 1:N    # row i of L adds conj(L[i, k]) L[i, l] to K[k, l]
            (iszero(W[i, b]) || iszero(W[i, c])) && continue
            if b == c
                kd[i+o] -= abs2(W[i, b]) / 2
            else
                get!(() -> zeros(T, N), K, o2 - o)[i+o] -= T(conj(W[i, b]) * W[i, c]) / 2
            end
        end
    end
    ks = sort!(collect(keys(K)))
    V = T[K[k][i] for i in 1:N, k in ks]
    W = Matrix{T}(reduce(hcat, last.(ops)))
    return map(x -> adapt(on, x), (; W, os=reduce(vcat, first.(ops)), lo, hi, V, ks, kd))
end

# The axis and the host matrix of a local operator, from its one-factor operator.
_local_axis(C::LocalCollapse) = first(only(only(C.M.terms).factors))
_local_matrix(C::LocalCollapse) = only(only(C.M.terms).factors)[2].M

# The steps of the programs, on `on`, for a node of axis sizes `dims`.
struct _Plan{On}
    on::On
    dims::Vector{Int}
    N::Int
    fiber::Bool             # off the host (`_bare_fibers`), where a product with a dense factor is a fiber kernel
end
_rowgeom(p::_Plan, a) = (prod(p.dims[1:a-1]), p.dims[a], prod(p.dims[a+1:end]) * p.N)
_colgeom(p::_Plan, a) = (p.N * prod(p.dims[1:a-1]), p.dims[a], prod(p.dims[a+1:end]))
# An operator as the caller gives it (a port, a term factor, a drive operator, a collapse operator M) is real
# when its imaginary parts are all at most eps(Float64)² max|G|, the threshold of the `kernels` docstring, and is then
# stored as its real part. A product formed here, K = Σ M†M of the operators as stored, is stored real only when every
# imaginary part is exactly zero. A threshold on K would act on the square of the span of M, and drop imaginary parts
# of K that carry the answer when one entry of M is far larger than the others. A real factor is stored as its real
# part on both paths, so the fiber kernel and BLAS apply the same matrix.
_isrealish(G) = maximum(z -> abs(imag(z)), G; init=0.0) <= eps(Float64)^2 * maximum(abs, G; init=0.0)
# G as stored, complex, its real part when `re`
_stored(G, re=_isrealish(G)) = re ? Matrix{ComplexF64}(real.(G)) : Matrix{ComplexF64}(G)
_none(p::_Plan) = adapt(p.on, zeros(ComplexF64, 0, 0))
function _prod(p::_Plan, src, dst, G, geom, α; exact=false)
    P, n, Q = geom
    re = exact ? isreal(G) : _isrealish(G)
    Gc = _stored(G, re)
    os = Int[]
    _few_bands(G) && ((os, Gc) = _matrix_bands(transpose(Gc)))         # G[j + o, j] in row j
    left = P == 1 && !p.fiber && isempty(os)
    return _Step(_MODE, src, dst, adapt(p.on, left ? permutedims(Gc) : Gc), left, adapt(p.on, re ? real.(Gc) : zeros(0, 0)),
                 adapt(p.on, os), P, n, Q, ComplexF64(α), Int[], ComplexF64[], false, _none(p))
end
_few_bands(F) = 1 <= length(_offsets(F)) <= _max_factor_bands(size(F, 1))
_adj(p::_Plan, src, dst) = _Step(_ADJOINT, src, dst, _none(p), false, adapt(p.on, zeros(0, 0)), adapt(p.on, Int[]), 0, 0, 0,
                                 ComplexF64(1), Int[], ComplexF64[], false, _none(p))
# s with the drives ks riding on it, their τ added to its coefficient or, with `fold`, τ times its source added
_ridden(p::_Plan, s::_Step, ks, αs, fold) =
    _Step(s.kind, s.src, s.dst, s.G, s.left, s.Gr, s.os, s.P, s.n, s.Q, s.α, ks, αs, fold,
          fold && !p.fiber && isempty(s.os) ? copy(s.G) : _none(p))
_other(k) = k == _S1 ? _S2 : _S1                # the scratch that is not k

# The product with F from the left on row axis a, or with F† from the right on column axis a.
_row(p, src, dst, a, F, α; exact=false) = _prod(p, src, dst, transpose(F), _rowgeom(p, a), α; exact)
_col(p, src, dst, a, F, α; exact=false) = _prod(p, src, dst, F', _colgeom(p, a), α; exact)

# A term κ ⊗_a F_a applied to ρr, added to Z (through Z + Z†, so its adjoint serves as well). `fs` is [(a, F_a)],
# axes increasing. A factor keeps its element type, so a real F gives a real G for the fiber kernel. The products
# commute, so their order is free. With `lead = j` the factor fs[j] goes first, by the same step that a one-factor term
# of it takes. On the host the factor on axis 1 otherwise goes last. A change between the left products of axis 1 and
# the right products of the other axes takes an adjoint pass, as in (F_1 ⊗ R) ρr = (F_1 ⊗ I) [ρr (I ⊗ R†)]†. A banded
# factor works on either side and joins the left products when the term has a dense factor on axis 1.
function _term_steps(p::_Plan, fs, κ; exact=false, lead=0)
    banded = [_few_bands(F) for (_, F) in fs]
    dense1 = any(k -> fs[k][1] == 1 && !banded[k], eachindex(fs))
    onrow(k) = p.fiber || (banded[k] ? dense1 : fs[k][1] == 1)
    rank(k) = k == lead ? 0 : !p.fiber && onrow(k) ? 2 : 1
    order = sortperm([rank(k) for k in eachindex(fs)])             # stable, equal ranks keep their order
    steps = []; src = _RHO; left = true
    for (i, k) in enumerate(order)
        a, F = fs[k]
        row = onrow(k)
        if i > 1 && row != left
            push!(steps, _adj(p, src, _other(src)))
            src = _other(src)
        end
        left = row
        final = i == length(order)
        dst = final ? _Z : _other(src)
        α = !final ? 1 : row ? κ : conj(κ)
        push!(steps, (row ? _row : _col)(p, src, dst, a, F, α; exact))
        src = dst
    end
    return steps
end

# ½ M ρr M† for a local M on axis a. On the host it is ½ M (M ρr)† or ½ (ρr M†)† M† for an M that is not banded.
function _local_steps(p::_Plan, a, M)
    (p.fiber || _few_bands(M)) && return [_row(p, _RHO, _S1, a, M, 1), _col(p, _S1, _Z, a, M, 0.5)]
    side = a == 1 ? _row : _col
    return [side(p, _RHO, _S1, a, M, 1), _adj(p, _S1, _S2), side(p, _S2, _Z, a, M, 0.5)]
end

# Whether O has a program here. Not when O is stored as global bands, when its separable diagonal is not exactly real,
# or for a drive port with a diagonal (a port is a diagonal only on a raw axis, which is stored as bands).
function _has_program(O::KronFreeOperator, drive::Bool)
    O.bands === nothing || return false
    d = Array(O.diag)
    return all(iszero, d) || (!drive && isreal(d))
end

# The steps of the term t of H0 with its factor j first, and how drives ride on it. `:join` for a one-factor term, the
# drives add τ = Σ κ_k f_k to the term's coefficient, κ_k = −2πi c_k of a drive's own term. `:fold` for two factors,
# where the second step, Z += κ' S ×mid A for the partner A, becomes Z += κ' S ×mid A + τ S. S is the first product read
# directly, or after an adjoint pass, ρr being Hermitian. The third value says whether the last step is on a column
# axis, where S = ρr F_j† and the shares are conj(κ_k). On a row axis S = F_j ρr. Nothing is divided. The shares are
# summed before they meet the density, and the host forms κ' A + τ I entry by entry, so these must stay finite where the
# reference, which applies one drive after the other, can stay finite for a small density. A host fold whose κ' max|A|
# is not finite does not ride, which the build can tell. Three factors or more give `:none`, the drive keeps its own
# product since any other form costs at least the product it saves.
function _ride_form(p::_Plan, t, j)
    fs = [(a, KronFreeCircuits.dense(op)) for (a, op, _) in t.factors]
    ts = _term_steps(p, fs, -2π * im * t.coeff; lead=j)
    s1 = ts[1]; L = ts[end]
    oncol = !p.fiber && L.P >= p.N         # off the host every product is on a row axis, where P = N for a last mode of one level
    length(ts) == 1 && return ts, :join, oncol
    p.fiber || isfinite(abs(L.α) * maximum(abs, L.G; init=0.0)) || return ts, :none, false
    length(ts) == 2 && L.src == s1.dst && return ts, :fold, oncol
    length(ts) == 3 && ts[2].kind == _ADJOINT && ts[2].src == s1.dst && L.src == ts[2].dst && return ts, :fold, oncol
    return ts, :none, false
end

# The programs store −2πi c for each term of coefficient c, and 2π times the diagonal of H0. Where that is not finite
# `:fast` refuses O at build, naming it, since its answer would be NaN. `:reference` forms these products later and
# takes such an O.
function _check_finite(O::KronFreeOperator, what)
    for (i, t) in enumerate(O.terms)
        isfinite(-2π * im * t.coeff) && continue
        axes = join(sort!(unique(first.(t.factors))), ", ")
        throw(ArgumentError("kernels=:fast cannot take term $i of $what, the term on the children of axes $axes of the " *
                            "node (their order in node.children), of coefficient $(t.coeff). Its product with 2π is not " *
                            "finite. kernels=:reference takes it"))
    end
    d = Array(O.diag)
    all(z -> isfinite(2π * real(z)), d) ||
        throw(ArgumentError("kernels=:fast cannot take the diagonal of $what. Its product with 2π is not finite. " *
                            "kernels=:reference takes it"))
    return nothing
end

# The program of −2πi O (H0, or a drive port before its f_k) with the diagonal it leaves to r, or nothing to apply O as
# the reference does. `rides` maps a term i of O to (j, ks, αs, form), the drives ks that ride on its factor j with the
# coefficients αs = −2πi c_k of their own terms, and the term's `_ride_form`.
function _operator_program(p::_Plan, O::KronFreeOperator, drive::Bool, rides=Dict{Int,Any}())
    _has_program(O, drive) || return nothing, nothing
    d = Array(O.diag)
    steps = []
    for (i, t) in enumerate(O.terms)
        if haskey(rides, i)
            j, ks, αs, (ts, form, conjugate) = rides[i]
            k = form === :join ? 1 : length(ts)
            ts[k] = _ridden(p, ts[k], ks, conjugate ? conj.(αs) : αs, form === :fold)
            append!(steps, ts)
        else
            append!(steps, _term_steps(p, [(a, KronFreeCircuits.dense(op)) for (a, op, _) in t.factors], -2π * im * t.coeff))
        end
    end
    return steps, all(iszero, d) ? nothing : 2π .* real.(d)
end

# A drive port that is one factor B on axis a rides on a term of H0 that has a factor on axis a equal to B and can
# host it (`_ride_form`). Equal is `isequal` entry by entry on the matrices as stored (`_stored`), after the eps² rule
# has replaced an operator by its real part, so B and B + 1e-40i X are equal, B and B + 1e-20i X are not, and 0.0 and
# -0.0 are not. Equal stored matrices give the same step. A term hosts the drives of one of its factors, the first one
# a drive asks for, several drives on that factor share it, and a drive takes the first term in the order of H0 that
# can host it. A drive with no such term keeps its own program. Returns the rides and the drives' programs with an
# empty one for every drive that rides. A term's form is built once per factor asked for.
function _drive_rides(p::_Plan, H0::KronFreeOperator, ops, drv)
    rides = Dict{Int,Any}()
    forms = Dict{Tuple{Int,Int},Any}()
    tf = [[(a, _stored(KronFreeCircuits.dense(op))) for (a, op, _) in t.factors] for t in H0.terms]
    drv = copy(drv)
    for (k, O) in enumerate(ops)
        prog = drv[k]
        (prog === nothing || length(O.terms) != 1 || length(only(O.terms).factors) != 1 || length(prog) != 1) && continue
        a, op, _ = only(only(O.terms).factors)
        B = _stored(KronFreeCircuits.dense(op))
        for (i, fs) in enumerate(tf)
            j = findfirst(f -> f[1] == a && isequal(f[2], B), fs)
            (j === nothing || (haskey(rides, i) && rides[i][1] != j)) && continue
            form = get!(() -> _ride_form(p, H0.terms[i], j), forms, (i, j))
            form[2] === :none && continue
            r = get!(rides, i, (j, Int[], ComplexF64[], form))
            push!(r[2], k); push!(r[3], -2π * im * only(O.terms).coeff)
            drv[k] = empty(prog)
            break
        end
    end
    return rides, drv
end

# The fast object from the parts of a `BareLiouvillian`, on a node of axis sizes `dims`, stored as `on`. D and R hold the
# damping and the rates of the tables per axis (`_axis_tables`), and the local collapse operators add theirs. A table
# that came out exactly zero is left out.
function _bare_fast(Ω, interaction::Bool, H0, ops, fs, cops, D, R, dims::Vector{Int}, on)
    locals = [C for C in cops if C isa LocalCollapse]
    rest = Tuple(C for C in cops if !(C isa LocalCollapse))
    na = length(dims); N = length(Ω)
    Ks = Vector{Union{Nothing,Matrix{ComplexF64}}}(nothing, na)
    Da(a) = (D[a] === nothing && (D[a] = zeros(ComplexF64, dims[a], dims[a])); D[a])
    Ra(a) = (R[a] === nothing && (R[a] = zeros(dims[a], dims[a])); R[a])
    dense = Tuple{Int,Matrix{ComplexF64}}[]
    banded = []                                            # the operators of the one pass, as bands
    onepass(d, terms, most) = (B = _noise_bands(dims, d, terms, most); B === nothing || push!(banded, B); B !== nothing)
    rest = filter(rest) do C
        c = sqrt(C.s)
        return !onepass(c .* Array(C.O.diag), [(; coeff=c * t.coeff, t.factors) for t in C.O.terms], _max_noise_bands(C.O))
    end
    for C in locals
        a = _local_axis(C); M = _local_matrix(C)
        kind, l, s = _local_kind(M)                        # the route by the exact zeros of M as given
        M = _stored(M)                                     # M as stored on every route, and K of it
        if kind === :diagonal
            _add_diagonal_damping!(Da(a), diag(M))
        elseif kind === :jump
            r = abs2(M[l, s])
            Ra(a)[l, s] += r
            Da(a)[s, :] .-= r / 2; Da(a)[:, s] .-= r / 2
        elseif kind === :banded &&
               onepass(zeros(ComplexF64, N), [(; coeff=1.0, factors=[(a, KronFreeCircuits.DenseOp(M), nothing)])], _max_noise_bands(dims[a]))
            continue
        else
            push!(dense, (a, M))
            Ks[a] = Ks[a] === nothing ? M' * M : Ks[a] + M' * M
        end
    end
    for a in 1:na                                          # a diagonal K_a is damping, −½ (k_i + k_j)
        (Ks[a] === nothing || !isdiag(Ks[a])) && continue
        k = diag(Ks[a])
        Da(a) .-= (k .+ transpose(k)) ./ 2
        Ks[a] = nothing
    end
    for a in 1:na                                          # the sums over the local operators of an axis
        ok = (D[a] === nothing || all(isfinite, D[a])) && (R[a] === nothing || all(isfinite, R[a])) &&
             (Ks[a] === nothing || all(isfinite, Ks[a]))
        ok || throw(ArgumentError("kernels=:fast cannot take the local operators of c_ops on axis $a. The damping, rates or " *
                                  "sum of M†M it forms from them is not finite. kernels=:reference takes them"))
    end
    for tables in (D, R)                                   # an axis whose table is exactly zero has none
        replace!(X -> X !== nothing && iszero(X) ? nothing : X, tables)
    end
    p = _Plan(on, dims, N, KronFreeCircuits._bare_fibers(Ω))
    # the commutator
    for (k, O) in enumerate(ops)
        _has_program(O, true) && _check_finite(O, "the port of drive $k")
    end
    _has_program(H0, false) && _check_finite(H0, "H₀")
    drv = [first(_operator_program(p, O, true)) for O in ops]
    rides = Dict{Int,Any}()                                # the drives that ride on a term of H0
    _has_program(H0, false) && ((rides, drv) = _drive_rides(p, H0, ops, drv))
    H0prog, h0d = _operator_program(p, H0, false, rides)
    H0prog === nothing || any(s -> s.dst == _Z, H0prog) ||
        error("internal error of kernels=:fast, the program of H₀ has no step into Z")
    r = zeros(N); hasr = false
    h0d === nothing || (r .+= h0d; hasr = true)
    interaction && (r .-= Array(Ω); hasr = true)
    # the noise
    noise = []
    for (a, M) in dense
        append!(noise, _local_steps(p, a, M))
    end
    for a in 1:na
        Ks[a] === nothing || append!(noise, _term_steps(p, [(a, Ks[a])], -0.5; exact=true))
    end
    allsteps = [something(H0prog, []); (something(s, []) for s in drv)...; noise]
    S = isempty(allsteps) ? typeof(_adj(p, _S1, _S2)) : typeof(first(allsteps))
    named(k) = any(s -> s.src == k || s.dst == k, allsteps)
    scratch(k) = similar(Ω, ComplexF64, named(k) ? N : 0, named(k) ? N : 0)
    # An operator with a program is never applied through the core again, so it keeps scratch for one column only (a
    # KronFreeOperator in c_ops that shared its scratch holds its own reference to it).
    fallback = [O for (O, prog) in ((H0, H0prog), zip(ops, drv)...) if prog === nothing]
    thin(O, prog) = prog === nothing ? O : KronFreeCircuits.with_block_capacity(O, 1)
    ref = BareLiouvillian(Ω, interaction, thin(H0, H0prog), map(thin, ops, Tuple(drv)), fs, rest; applied=fallback)
    flat = _flat_tables(D, R, dims)                        # the arguments of the out kernels, na = 0 without any table
    rates = NTuple{3,Int}[(flat.roff[a], dims[a], flat.st[a]) for a in 1:na if flat.roff[a] > 0]
    tab = (; map(x -> adapt(on, x), flat)..., na=any(!isnothing, D) || any(!isnothing, R) ? na : 0, rates)
    return BareFast(ref, H0prog === nothing ? nothing : Vector{S}(H0prog),
                    Union{Nothing,Vector{S}}[s === nothing ? nothing : Vector{S}(s) for s in drv], Vector{S}(noise),
                    _banded_noise(banded, N, on), scratch(_S1), scratch(_S2), adapt(on, hasr ? r : zeros(0)), tab, length(dense),
                    count(!isnothing, Ks), length(banded))
end

# The damping of diag(m) on its axis, m_i m̄_j − ½ (|m_i|² + |m_j|²) = −½ |m_i − m_j|² + i Im((m_i − m_j) m̄_j), in the
# second form, which has no cancellation for M near c·1 with c complex (its error is of the size of |m_i − m_j| |m_j|).
# Formed for i < j and conjugated into (j, i), so the table is Hermitian to the bit, the diagonal exactly zero, and the
# imaginary part exactly zero for a real m.
function _add_diagonal_damping!(Da, m)
    for j in eachindex(m), i in 1:j-1
        x, y = m[i], m[j]
        z = complex(-abs2(x - y) / 2, imag((x - y) * conj(y)))
        Da[i, j] += z
        Da[j, i] += conj(z)
    end
    return Da
end

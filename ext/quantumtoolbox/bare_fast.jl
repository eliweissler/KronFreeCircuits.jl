# ---- kernels=:fast, the bare master equation with faster kernels (approach C). The reference `BareLiouvillian` of
# bare_liouvillian.jl stays the oracle. `BareFast` holds one built the reference way, with the same checks, and takes
# from it what it has no faster form for. Its parts honour the reference's accumulator contract (ρr Hermitian to the
# bit in, every term adds half of itself to Z, the output is Z + Z† in conjugate pairs).
#
# Local collapse operators `child => M` are taken by axis. With exact zeros of M after its conversion to ComplexF64,
# - a diagonal M = diag(m) is a damping on its axis, m_i m̄_j − ½ (|m_i|² + |m_j|²) on (i_a, j_a), complex in general
#   and Hermitian as a matrix, so the table takes it in its damping table,
# - an M with one nonzero entry c at (l, s), l ≠ s, is a jump of rate |c|² from s to l, a table entry like `jumps`,
# - every other M is dense. It adds ½ M ρr M† to Z with two mode products, and K_a = Σ M†M of the dense operators of
#   axis a is summed at build. A diagonal K_a joins the damping table (−½ (k_i + k_j)), any other is one product.
# `jumps` and `dephasing` join the same table, which the out kernel applies. The route is chosen on M as given, and
# every route then takes M as stored, its real part when its imaginary parts are under the threshold of `_isrealish`.
#
# Products. The commutator and every local product are mode products of src/bare_fast_kernels.jl, with no call of the
# core `mul!`. Off the host a term is a chain of fiber products on its row axes, whatever the sizes of its factors. On
# the host each axis is taken where one gemm does it, axis 1 from the left and the others from the right, using ρr
# Hermitian. A term c F ρr adds the same to Z + Z† as its adjoint c̄ ρr F†, and (I ⊗ R) ρr = [ρr (I ⊗ R†)]†. The
# separable diagonal of H0 goes to the out kernel as r = 2π diag(H0) − Ω (Ω = 0 in the lab frame). An operator stored
# as global bands (raw axes, every drive port with a diagonal among them), and the KronFreeOperator collapse operators,
# are applied as in the reference, into the same Z.

# One step of a program, a mode product src ×mid G into dst (`_MODE`) or dst = src† (`_ADJOINT`, an adjoint pass). The
# buffers are ρr, Z and the scratch S1 and S2. Into Z the coefficient is α·f, f the program's runtime multiplier. The
# drives ks that ride on a step give τ = Σ_i αs[i]·f_{ks[i]}, f_k their coefficients. The step adds τ to its
# coefficient, or with `fold` adds τ times its source, dst += α src ×mid G + τ src, the product by α G + τ I.
const _MODE = 1; const _ADJOINT = 2
const _RHO = 0; const _Z = 1; const _S1 = 2; const _S2 = 3
struct _Step{MC,MR}
    kind::Int
    src::Int
    dst::Int
    G::MC           # complex, for BLAS and for a complex factor in the fiber kernel (its transpose when `left`)
    left::Bool      # a gemm from the left on (1, n, Q), G stored as its transpose so that BLAS takes it untransposed
    Gr::MR          # real (0×0 when the factor is complex), what the fiber kernel takes for a real factor
    P::Int
    n::Int
    Q::Int
    α::ComplexF64
    ks::Vector{Int}             # the drives that ride on the step
    αs::Vector{ComplexF64}      # their shares before f_k, each the coefficient of the drive's own step or its conjugate
    fold::Bool                  # τ times the source is added to the product instead of τ to the coefficient
    Gs::MC                      # on the host, α G + τ I formed per call (0×0 when not `fold` or off the host)
end

mutable struct BareFast{B<:BareLiouvillian,S,M,V,T}
    ref::B                  # ρr, Z, phases, coefficients, the fallback operators and collapse operators
    H0::Union{Nothing,Vector{S}}            # the commutator's program of H0, nothing to apply H0 as the reference
    drives::Vector{Union{Nothing,Vector{S}}}    # the same for each drive port, multiplied by f_k
    noise::Vector{S}        # the dense local operators and the K products
    S1::M
    S2::M
    r::V                    # 2π diag(H0) − Ω (interaction) or 2π diag(H0) (lab), length 0 when zero
    tab::T                  # the table arguments of the out kernel
    ndense::Int             # dense local operators, for introspection
    nK::Int                 # axes with a K product, for introspection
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
    for s in prog
        X = _fast_buffer(F, s.src); Y = _fast_buffer(F, s.dst)
        toz = s.dst == _Z
        τ = isempty(s.ks) ? zero(ComplexF64) : _ride_coefficient(F, s)
        α = toz ? s.α * f : s.α
        isempty(s.ks) || s.fold || (α += τ; τ = zero(ComplexF64))
        β = toz && !fresh ? 1.0 : 0.0
        if s.kind == _ADJOINT
            KronFreeCircuits._bare_dagger!(Y, X)
        elseif KronFreeCircuits._bare_fibers(Y)
            KronFreeCircuits._bare_mode!(Y, X, isempty(s.Gr) ? s.G : s.Gr, s.P, s.n, s.Q, α, β, τ)
        elseif iszero(τ)
            s.left ? KronFreeCircuits._bare_left!(Y, X, s.G, s.n, s.Q, α, β) : KronFreeCircuits._bare_mode!(Y, X, s.G, s.P, s.n, s.Q, α, β)
        else
            G = _shifted(s, α, τ)
            s.left ? KronFreeCircuits._bare_left!(Y, X, G, s.n, s.Q, 1.0, β) : KronFreeCircuits._bare_mode!(Y, X, G, s.P, s.n, s.Q, 1.0, β)
        end
        toz && (fresh = false)
    end
    return fresh
end

_op_storage(F::BareFast) = F.ref.ρr

function _apply!(F::BareFast, w, v, α, β)
    L = F.ref
    N = length(L.Ω)
    ρ = reshape(v, N, N); W = reshape(w, N, N)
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
    KronFreeCircuits._bare_fast_out!(W, L.Z, L.ρr, L.ph, F.r, F.tab, true, !isempty(F.r), L.interaction, α, β)
    return w
end

# What a local operator M is, decided on its exact zeros: (:diagonal, 0, 0), (:jump, l, s) with its one nonzero entry
# off the diagonal, or (:dense, 0, 0).
function _local_kind(M::AbstractMatrix)
    isdiag(M) && return (:diagonal, 0, 0)
    nz = findall(!iszero, M)
    length(nz) == 1 && return (:jump, Tuple(only(nz))...)
    return (:dense, 0, 0)
end

# The axis and the host matrix of a local operator, from its one-factor operator.
_local_axis(C::LocalCollapse) = first(only(only(C.M.terms).factors))
_local_matrix(C::LocalCollapse) = only(only(C.M.terms).factors)[2].M

# The steps of the programs, on `on`, for a node of axis sizes `dims`.
struct _Plan{On}
    on::On
    dims::Vector{Int}
    N::Int
    fiber::Bool             # off the host (`_bare_fibers`), where every product is a fiber kernel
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
_isreal_exact(G) = all(z -> iszero(imag(z)), G)
# G as stored, complex, its real part when `re`
_stored(G, re=_isrealish(G)) = re ? Matrix{ComplexF64}(real.(G)) : Matrix{ComplexF64}(G)
_none(p::_Plan) = adapt(p.on, zeros(ComplexF64, 0, 0))
function _prod(p::_Plan, src, dst, G, geom, α; exact=false)
    P, n, Q = geom
    re = exact ? _isreal_exact(G) : _isrealish(G)
    Gc = _stored(G, re)
    left = P == 1 && !p.fiber
    return _Step(_MODE, src, dst, adapt(p.on, left ? permutedims(Gc) : Gc), left,
                 adapt(p.on, re ? Matrix{Float64}(real.(G)) : zeros(0, 0)), P, n, Q, ComplexF64(α), Int[], ComplexF64[], false, _none(p))
end
_adj(p::_Plan, src, dst) = _Step(_ADJOINT, src, dst, _none(p), false, adapt(p.on, zeros(0, 0)), 0, 0, 0, ComplexF64(1), Int[],
                                 ComplexF64[], false, _none(p))
# s with the drives ks riding on it, their τ added to its coefficient or, with `fold`, τ times its source added
_ridden(p::_Plan, s::_Step, ks, αs, fold) =
    _Step(s.kind, s.src, s.dst, s.G, s.left, s.Gr, s.P, s.n, s.Q, s.α, ks, αs, fold, fold && !p.fiber ? copy(s.G) : _none(p))
_other(k) = k == _S1 ? _S2 : _S1                # the scratch that is not k

# A term κ ⊗_a F_a applied to ρr, added to Z (through Z + Z†, so its adjoint serves as well). `fs` is [(a, F_a)],
# axes increasing. A factor keeps its element type, so a real F gives a real G for the fiber kernel. With `lead = j`
# the factor fs[j] is applied first, from ρr, by the same step that a one-factor term of it takes. The other products
# commute with it, so only their order changes.
function _term_steps(p::_Plan, fs, κ; exact=false, lead=0)
    lead == 0 || length(fs) == 1 || return _term_steps_lead(p, fs, κ, lead; exact)
    steps = []
    if p.fiber
        src = _RHO
        for (k, (a, F)) in enumerate(fs)
            dst = k == length(fs) ? _Z : _other(src)
            push!(steps, _prod(p, src, dst, transpose(F), _rowgeom(p, a), k == length(fs) ? κ : 1; exact))
            src = dst
        end
    elseif length(fs) == 1 && fs[1][1] == 1
        push!(steps, _prod(p, _RHO, _Z, transpose(fs[1][2]), _rowgeom(p, 1), κ; exact))
    elseif fs[1][1] != 1
        src = _RHO
        for (k, (a, F)) in enumerate(fs)
            dst = k == length(fs) ? _Z : _other(src)
            push!(steps, _prod(p, src, dst, F', _colgeom(p, a), k == length(fs) ? conj(κ) : 1; exact))
            src = dst
        end
    else                                          # (F_1 ⊗ R) ρr = (F_1 ⊗ I) [ρr (I ⊗ R†)]†
        src = _RHO
        for (a, F) in fs[2:end]
            dst = _other(src)
            push!(steps, _prod(p, src, dst, F', _colgeom(p, a), 1; exact))
            src = dst
        end
        push!(steps, _adj(p, src, _other(src)))
        push!(steps, _prod(p, _other(src), _Z, transpose(fs[1][2]), _rowgeom(p, 1), κ; exact))
    end
    return steps
end

function _term_steps_lead(p::_Plan, fs, κ, j; exact=false)
    rest = [fs[k] for k in eachindex(fs) if k != j]
    p.fiber && return _term_steps(p, [fs[j]; rest], κ; exact)
    fs[j][1] != 1 && return _term_steps(p, fs[1][1] == 1 ? [fs[1]; fs[j]; rest[2:end]] : [fs[j]; rest], κ; exact)
    # F_j on axis 1 first, (F_1 ⊗ R) ρr = [(F_1 ρr)† (I ⊗ R†)]†, so the column products follow an adjoint pass
    steps = Any[_prod(p, _RHO, _S1, transpose(fs[j][2]), _rowgeom(p, 1), 1; exact), _adj(p, _S1, _S2)]
    src = _S2
    for (k, (a, F)) in enumerate(rest)
        dst = k == length(rest) ? _Z : _other(src)
        push!(steps, _prod(p, src, dst, F', _colgeom(p, a), k == length(rest) ? conj(κ) : 1; exact))
        src = dst
    end
    return steps
end

# ½ M ρr M† for a dense local M on axis a.
function _local_steps(p::_Plan, a, M)
    if p.fiber
        return [_prod(p, _RHO, _S1, transpose(M), _rowgeom(p, a), 1), _prod(p, _S1, _Z, M', _colgeom(p, a), 0.5)]
    elseif a == 1                                 # M (M ρr)†
        return [_prod(p, _RHO, _S1, transpose(M), _rowgeom(p, 1), 1), _adj(p, _S1, _S2),
                _prod(p, _S2, _Z, transpose(M), _rowgeom(p, 1), 0.5)]
    else                                          # (ρr M†)† M†
        return [_prod(p, _RHO, _S1, M', _colgeom(p, a), 1), _adj(p, _S1, _S2), _prod(p, _S2, _Z, M', _colgeom(p, a), 0.5)]
    end
end

# Whether O has a program here. Not when O is stored as global bands, when its separable diagonal is not exactly real,
# or for a drive port with a diagonal (a port is a diagonal only on a raw axis, which is stored as bands).
function _has_program(O::KronFreeOperator, drive::Bool)
    O.bands === nothing || return false
    d = Array(O.diag)
    return all(iszero, d) || (!drive && all(z -> iszero(imag(z)), d))
end

# The steps of the term t of H0 with its factor j first, and how drives ride on it. `:join` for a one-factor term, the
# drives add τ = Σ α_k f_k to the term's coefficient, α_k the coefficient of a drive's own step. `:fold` for two
# factors, where the second step, Z += κ' S ×mid A for the partner A, becomes Z += κ' S ×mid A + τ S. S is the first
# product (F_j ρr) read directly, or S1† after an adjoint pass, ρr being Hermitian, and then τ = Σ conj(α_k) f_k. Nothing
# is divided. The shares are summed before they meet the density, and the host forms κ' A + τ I entry by entry, so these
# must stay finite where the reference, which applies one drive after the other, can stay finite for a small density.
# A host fold whose κ' max|A| is not finite does not ride, which the build can tell. Three factors or more give `:none`,
# the drive keeps its own product since any other form costs at least the product it saves. The third value says
# whether the shares are conjugated.
function _ride_form(p::_Plan, t, j)
    fs = [(a, KronFreeCircuits.dense(op)) for (a, op, _) in t.factors]
    ts = _term_steps(p, fs, -2π * im * t.coeff; lead=j)
    length(ts) == 1 && return ts, :join, false
    s1 = ts[1]; L = ts[end]
    p.fiber || isfinite(abs(L.α) * maximum(abs, L.G; init=0.0)) || return ts, :none, false
    length(ts) == 2 && L.src == s1.dst && return ts, :fold, false
    length(ts) == 3 && ts[2].kind == _ADJOINT && ts[2].src == s1.dst && L.src == ts[2].dst && return ts, :fold, true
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
# coefficients αs of their own steps, and the term's `_ride_form`.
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
            push!(r[2], k); push!(r[3], only(prog).α)
            drv[k] = empty(prog)
            break
        end
    end
    return rides, drv
end

# The fast object over the reference `A` on a node of axis sizes `dims`, stored as `on`. Per-axis matrices are made
# only for an axis with table data or a dense operator, and a table that came out exactly zero is left out.
function _bare_fast(A::BareLiouvillian, dims::Vector{Int}, on)
    locals = [C for C in A.cops if C isa LocalCollapse]
    tabs = [C for C in A.cops if C isa TableCollapse]
    rest = Tuple(C for C in A.cops if !(C isa Union{LocalCollapse,TableCollapse}))
    na = length(dims); N = length(A.Ω)
    D = Union{Nothing,Matrix{ComplexF64}}[nothing for _ in 1:na]; R = Union{Nothing,Matrix{Float64}}[nothing for _ in 1:na]
    Ks = Union{Nothing,Matrix{ComplexF64}}[nothing for _ in 1:na]
    Da(a) = (D[a] === nothing && (D[a] = zeros(ComplexF64, dims[a], dims[a])); D[a])
    Ra(a) = (R[a] === nothing && (R[a] = zeros(dims[a], dims[a])); R[a])
    for T in tabs                                          # at most one, the reference's tables
        doff = Array(T.doff); roff = Array(T.roff); dt = Array(T.dtab); rt = Array(T.rtab)
        for a in 1:na
            n2 = dims[a]^2
            doff[a] > 0 && (Da(a) .+= reshape(dt[doff[a]:doff[a]+n2-1], dims[a], dims[a]))
            roff[a] > 0 && (Ra(a) .+= reshape(rt[roff[a]:roff[a]+n2-1], dims[a], dims[a]))
        end
    end
    dense = Tuple{Int,Matrix{ComplexF64}}[]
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
    for a in 1:na                                          # an axis whose table is exactly zero has none
        D[a] !== nothing && all(iszero, D[a]) && (D[a] = nothing)
        R[a] !== nothing && all(iszero, R[a]) && (R[a] = nothing)
    end
    p = _Plan(on, dims, N, KronFreeCircuits._bare_fibers(A.ρr))
    # the commutator
    for (k, O) in enumerate(A.ops)
        _has_program(O, true) && _check_finite(O, "the port of drive $k")
    end
    _has_program(A.H0, false) && _check_finite(A.H0, "H₀")
    drv = [first(_operator_program(p, O, true)) for O in A.ops]
    rides = Dict{Int,Any}()                                # the drives that ride on a term of H0
    _has_program(A.H0, false) && ((rides, drv) = _drive_rides(p, A.H0, A.ops, drv))
    H0prog, h0d = _operator_program(p, A.H0, false, rides)
    H0prog === nothing || any(s -> s.dst == _Z, H0prog) ||
        error("internal error of kernels=:fast, the program of H₀ has no step into Z")
    r = zeros(N); hasr = false
    h0d === nothing || (r .+= h0d; hasr = true)
    A.interaction && (r .-= Array(A.Ω); hasr = true)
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
    S1 = similar(A.ρr, named(_S1) ? N : 0, named(_S1) ? N : 0)
    S2 = similar(A.ρr, named(_S2) ? N : 0, named(_S2) ? N : 0)
    # the reference's scratch for what stays with it
    isop(C) = C isa Union{OperatorCollapse,GeneralCollapse}
    fallback = KronFreeOperator[O for (O, prog) in ((A.H0, H0prog), zip(A.ops, drv)...) if prog === nothing]
    cr = any(C -> isop(C) && eltype(C.O) <: Real, rest)
    cc = any(C -> isop(C) && !(eltype(C.O) <: Real), rest)
    pack = cr || any(O -> eltype(O) <: Real, fallback)
    cplx = cc || any(O -> !(eltype(O) <: Real), fallback)
    yc = cplx ? A.yc : similar(A.ρr, 0, 0)
    cx = cc ? A.cx : similar(A.ρr, 0, 0)
    xr = pack ? A.xr : similar(A.xr, 0, 0)
    # an operator with a program is never applied through the core again, so it keeps scratch for one column only (a
    # KronFreeOperator in c_ops that shared its scratch holds its own reference to it)
    thin(O, prog) = prog === nothing ? O : KronFreeCircuits.with_block_capacity(O, 1)
    H0 = thin(A.H0, H0prog)
    ops = Tuple(thin(O, prog) for (O, prog) in zip(A.ops, drv))
    ref = BareLiouvillian(A.Ω, A.interaction, H0, ops, A.fs, rest, pack, A.ph, A.ρr, A.Z, yc, xr,
                          pack ? A.yr : similar(A.yr, 0, 0), cx, cr ? A.cxr : similar(A.cxr, 0, 0), A.c, A.names, A.t)
    tab = _fast_table_args(D, R, dims, on)
    return BareFast(ref, H0prog === nothing ? nothing : Vector{S}(H0prog),
                    Union{Nothing,Vector{S}}[s === nothing ? nothing : Vector{S}(s) for s in drv], Vector{S}(noise),
                    S1, S2, adapt(on, hasr ? r : zeros(0)), tab, length(dense), count(!isnothing, Ks))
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

# The table arguments of the out kernels, by name, for every axis with data: the damping D[a] (complex only when some
# entry is, else real) and the jump rates R[a], at the offsets of `_bare_tables`, na = 0 without any.
function _fast_table_args(D, R, dims, on)
    na = length(dims)
    if all(isnothing, D) && all(isnothing, R)
        e = adapt(on, zeros(Int, 0))
        return (; idx=adapt(on, zeros(Int32, 0, 0)), dims=e, st=e, doff=e, roff=e, dtab=adapt(on, zeros(0)), rtab=adapt(on, zeros(0)),
                na=0, rates=NTuple{3,Int}[])
    end
    cplx = any(a -> D[a] !== nothing && any(z -> !iszero(imag(z)), D[a]), 1:na)
    doff = zeros(Int, na); roff = zeros(Int, na)
    dtab = cplx ? ComplexF64[] : Float64[]; rtab = Float64[]
    for a in 1:na
        D[a] === nothing && R[a] === nothing && continue
        doff[a] = length(dtab) + 1
        Da = something(D[a], zeros(ComplexF64, dims[a], dims[a]))
        append!(dtab, cplx ? vec(Da) : vec(real.(Da)))
        R[a] === nothing && continue
        roff[a] = length(rtab) + 1
        append!(rtab, vec(R[a]))
    end
    st = [prod(dims[1:a-1]) for a in 1:na]
    idx = Int32[mod(div(i - 1, st[a]), dims[a]) for i in 1:prod(dims), a in 1:na]
    rates = NTuple{3,Int}[(roff[a], dims[a], st[a]) for a in 1:na if roff[a] > 0]
    return (; idx=adapt(on, idx), dims=adapt(on, dims), st=adapt(on, st), doff=adapt(on, doff), roff=adapt(on, roff),
            dtab=adapt(on, dtab), rtab=adapt(on, rtab), na, rates)
end

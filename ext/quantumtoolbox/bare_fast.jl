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
# `jumps` and `dephasing` join the same table, which the out kernel applies.
#
# Products. The commutator and every local product are mode products of src/bare_fast_kernels.jl, with no call of the
# core `mul!`. Off the host with every factor n ≤ 32 a term is a chain of fiber products on its row axes. Otherwise each
# axis is taken where one gemm does it, axis 1 from the left and the others from the right, using ρr Hermitian. A term
# c F ρr adds the same to Z + Z† as its adjoint c̄ ρr F†, and (I ⊗ R) ρr = [ρr (I ⊗ R†)]†. The separable diagonal of
# H0 goes to the out kernel as r = 2π diag(H0) − Ω (Ω = 0 in the lab frame). An operator stored as global bands (raw
# axes, every drive port with a diagonal among them), and the KronFreeOperator collapse operators, are applied as in the
# reference, into the same Z.

# One step of a program. kind 1 a mode product src ×mid G into dst, 2 dst = src† (adjoint pass). Buffers 0 ρr, 1 Z,
# 2 and 3 the scratch S1 and S2. Into Z the coefficient is α·f, f the term's runtime multiplier.
struct _Step{MC,MR}
    kind::Int
    src::Int
    dst::Int
    G::MC           # complex, for every path (its transpose when `left`)
    left::Bool      # a gemm from the left on (1, n, Q), G stored as its transpose so that BLAS takes it untransposed
    Gr::MR          # real (0×0 when the factor is complex), for the fiber kernel
    P::Int
    n::Int
    Q::Int
    α::ComplexF64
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

_fast_buffer(F::BareFast, k::Int) = k == 0 ? F.ref.ρr : k == 1 ? F.ref.Z : k == 2 ? F.S1 : F.S2

# Run a program, f the runtime multiplier of the steps into Z. Returns whether Z still has to be written first.
function _fast_run!(F::BareFast, prog, f, fresh::Bool)
    for s in prog
        X = _fast_buffer(F, s.src); Y = _fast_buffer(F, s.dst)
        toz = s.dst == 1
        α = toz ? s.α * f : s.α
        β = toz && !fresh ? 1.0 : 0.0
        if s.kind == 1 && s.left
            KronFreeCircuits._bare_gemm!(reshape(Y, s.n, s.Q), s.G, reshape(X, s.n, s.Q), α, β)
        elseif s.kind == 1
            usereal = !isempty(s.Gr) && s.n <= KronFreeCircuits._BARE_FIBER_MAX &&
                      !(get_backend(Y) isa KernelAbstractions.CPU)
            KronFreeCircuits._bare_mode!(Y, X, usereal ? s.Gr : s.G, s.P, s.n, s.Q, α, β)
        elseif s.kind == 2
            KronFreeCircuits._bare_dagger!(Y, X)
        end
        toz && (fresh = false)
    end
    return fresh
end

function _apply!(F::BareFast, w, v, α, β)
    L = F.ref
    N = length(L.Ω)
    ρ = reshape(v, N, N); W = reshape(w, N, N)
    KronFreeCircuits._bare_density_in!(L.ph, L.ρr, L.xr, ρ, L.Ω, L.t, L.interaction, L.pack)
    fresh = true
    if F.H0 === nothing
        _bare_term!(L, L.H0, -2π * im, true); fresh = false
    else
        fresh = _fast_run!(F, F.H0, 1.0, fresh)
    end
    for k in eachindex(F.drives)
        f = L.c[k]
        iszero(f) && continue
        prog = F.drives[k]
        if prog === nothing
            _bare_term!(L, L.ops[k], -2π * im * f, fresh); fresh = false
        else
            fresh = _fast_run!(F, prog, f, fresh)
        end
    end
    if !isempty(L.cops)
        fresh && fill!(L.Z, 0)
        _bare_collapse!(L, L.cops); fresh = false
    end
    fresh = _fast_run!(F, F.noise, 1.0, fresh)
    KronFreeCircuits._bare_fast_out!(W, L.Z, L.ρr, L.ph, F.r, F.tab, !fresh, !isempty(F.r), L.interaction, α, β)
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
    fiber::Bool             # off the host, where the fiber kernel serves n ≤ 32
end
_rowgeom(p::_Plan, a) = (prod(p.dims[1:a-1]), p.dims[a], prod(p.dims[a+1:end]) * p.N)
_colgeom(p::_Plan, a) = (p.N * prod(p.dims[1:a-1]), p.dims[a], prod(p.dims[a+1:end]))
# Item 3. An operator as the caller gives it (a port, a term factor, a drive operator, a collapse operator M) is real
# when its imaginary parts are all at most eps(Float64)² max|G|, the threshold of the `kernels` docstring, and is then
# stored as its real part. A product formed here, K = Σ M†M of the operators as stored, is stored real only when every
# imaginary part is exactly zero. A threshold on K would act on the square of the span of M, and drop imaginary parts
# of K that carry the answer when one entry of M is far larger than the others. A real factor is stored as its real
# part on both paths, so the fiber kernel and BLAS apply the same matrix.
_isrealish(G) = maximum(z -> abs(imag(z)), G; init=0.0) <= eps(Float64)^2 * maximum(abs, G; init=0.0)
_isreal_exact(G) = all(z -> iszero(imag(z)), G)
function _prod(p::_Plan, src, dst, G, geom, α; exact=false)
    P, n, Q = geom
    real = exact ? _isreal_exact(G) : _isrealish(G)
    Gc = real ? Matrix{ComplexF64}(Base.real.(G)) : Matrix{ComplexF64}(G)
    left = P == 1 && !(p.fiber && n <= KronFreeCircuits._BARE_FIBER_MAX)
    return _Step(1, src, dst, adapt(p.on, left ? permutedims(Gc) : Gc), left,
                 adapt(p.on, real ? Matrix{Float64}(Base.real.(G)) : zeros(0, 0)), P, n, Q, ComplexF64(α))
end
_adj(p::_Plan, src, dst) = _Step(2, src, dst, adapt(p.on, zeros(ComplexF64, 0, 0)), false, adapt(p.on, zeros(0, 0)), 0, 0, 0,
                                 ComplexF64(1))
_other(k) = k == 2 ? 3 : 2

# A term κ ⊗_a F_a applied to ρr, added to Z (through Z + Z†, so its adjoint serves as well). `fs` is [(a, F_a)],
# axes increasing. A factor keeps its element type, so a real F gives a real G for the fiber kernel.
function _term_steps(p::_Plan, fs, κ; exact=false)
    steps = []
    if p.fiber && all(((a, F),) -> p.dims[a] <= KronFreeCircuits._BARE_FIBER_MAX, fs)
        src = 0
        for (k, (a, F)) in enumerate(fs)
            dst = k == length(fs) ? 1 : (src == 2 ? 3 : 2)
            push!(steps, _prod(p, src, dst, transpose(F), _rowgeom(p, a), k == length(fs) ? κ : 1; exact))
            src = dst
        end
    elseif length(fs) == 1 && fs[1][1] == 1
        push!(steps, _prod(p, 0, 1, transpose(fs[1][2]), _rowgeom(p, 1), κ; exact))
    elseif fs[1][1] != 1
        src = 0
        for (k, (a, F)) in enumerate(fs)
            dst = k == length(fs) ? 1 : (src == 2 ? 3 : 2)
            push!(steps, _prod(p, src, dst, F', _colgeom(p, a), k == length(fs) ? conj(κ) : 1; exact))
            src = dst
        end
    else                                          # (F_1 ⊗ R) ρr = (F_1 ⊗ I) [ρr (I ⊗ R†)]†
        src = 0
        for (a, F) in fs[2:end]
            dst = src == 2 ? 3 : 2
            push!(steps, _prod(p, src, dst, F', _colgeom(p, a), 1; exact))
            src = dst
        end
        push!(steps, _adj(p, src, _other(src)))
        push!(steps, _prod(p, _other(src), 1, transpose(fs[1][2]), _rowgeom(p, 1), κ; exact))
    end
    return steps
end

# ½ M ρr M† for a dense local M on axis a.
function _local_steps(p::_Plan, a, M)
    if p.fiber && p.dims[a] <= KronFreeCircuits._BARE_FIBER_MAX
        return [_prod(p, 0, 2, transpose(M), _rowgeom(p, a), 1), _prod(p, 2, 1, M', _colgeom(p, a), 0.5)]
    elseif a == 1                                 # M (M ρr)†
        return [_prod(p, 0, 2, transpose(M), _rowgeom(p, 1), 1), _adj(p, 2, 3), _prod(p, 3, 1, transpose(M), _rowgeom(p, 1), 0.5)]
    else                                          # (ρr M†)† M†
        return [_prod(p, 0, 2, M', _colgeom(p, a), 1), _adj(p, 2, 3), _prod(p, 3, 1, M', _colgeom(p, a), 0.5)]
    end
end

# The program of −2πi O (H0, or a drive port before its f_k) with the diagonal it leaves to r, or nothing to apply O as
# the reference does. That is when O is stored as global bands, when its separable diagonal is not exactly real, and
# for a drive port with a diagonal (a port is a diagonal only on a raw axis, which is stored as bands).
function _operator_program(p::_Plan, O::KronFreeOperator, drive::Bool)
    O.bands === nothing || return nothing, nothing
    d = Array(O.diag)
    all(iszero, d) || (!drive && all(z -> iszero(imag(z)), d)) || return nothing, nothing
    steps = []
    for t in O.terms
        fs = [(a, KronFreeCircuits.dense(op)) for (a, op, _) in t.factors]
        append!(steps, _term_steps(p, fs, -2π * im * t.coeff))
    end
    return steps, all(iszero, d) ? nothing : 2π .* real.(d)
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
        kind, l, s = _local_kind(M)
        if kind === :diagonal
            _add_diagonal_damping!(Da(a), diag(M))
        elseif kind === :jump
            r = abs2(M[l, s])
            Ra(a)[l, s] += r
            Da(a)[s, :] .-= r / 2; Da(a)[:, s] .-= r / 2
        else
            _isrealish(M) && (M = complex.(real.(M)))           # M as stored, and K of it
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
    for a in 1:na                                          # an axis whose table is exactly zero has none
        D[a] !== nothing && all(iszero, D[a]) && (D[a] = nothing)
        R[a] !== nothing && all(iszero, R[a]) && (R[a] = nothing)
    end
    p = _Plan(on, dims, N, !(adapt(on, zeros(1)) isa Array))
    # the commutator
    H0prog, h0d = _operator_program(p, A.H0, false)
    drv = [first(_operator_program(p, O, true)) for O in A.ops]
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
    S = isempty(allsteps) ? typeof(_adj(p, 2, 3)) : typeof(first(allsteps))
    scratch = any(s -> s.src >= 2 || s.dst >= 2, allsteps)
    S1 = similar(A.ρr, scratch ? N : 0, scratch ? N : 0); S2 = similar(S1)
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
    ref = BareLiouvillian(A.Ω, A.interaction, A.H0, A.ops, A.fs, rest, pack, A.ph, A.ρr, A.Z, yc, xr,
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

# The table arguments of the out kernels for every axis with data: the damping D[a] (complex only when some entry is,
# else real) and the jump rates R[a], at the offsets of `_bare_tables`, na = 0 without any.
function _fast_table_args(D, R, dims, on)
    na = length(dims)
    if all(isnothing, D) && all(isnothing, R)
        e = adapt(on, zeros(Int, 0))
        return (adapt(on, zeros(Int32, 0, 0)), e, e, e, e, adapt(on, zeros(0)), adapt(on, zeros(0)), 0, NTuple{3,Int}[])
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
    return (adapt(on, idx), adapt(on, dims), adapt(on, st), adapt(on, doff), adapt(on, roff), adapt(on, dtab), adapt(on, rtab), na,
            rates)
end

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

# One step of a program, a mode product src ×mid G into dst (`_MODE`), dst = src† (`_ADJOINT`, an adjoint pass) or
# dst += src times a coefficient (`_AXPY`). The buffers are ρr, Z and the scratch S1 and S2. Into Z the coefficient is
# α·f + Σ_i αs[i]·f_{ks[i]}, f the program's runtime multiplier and f_k the coefficients of the drives that ride on
# the step (item 4), none for most steps.
const _MODE = 1; const _ADJOINT = 2; const _AXPY = 3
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
    αs::Vector{ComplexF64}      # their coefficients before f_k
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

# Run a program, f the runtime multiplier of the steps into Z. Returns whether Z still has to be written first.
function _fast_run!(F::BareFast, prog, f, fresh::Bool)
    for s in prog
        X = _fast_buffer(F, s.src); Y = _fast_buffer(F, s.dst)
        toz = s.dst == _Z
        α = toz ? (isempty(s.ks) ? s.α * f : s.α * f + _ride_coefficient(F, s)) : s.α
        β = toz && !fresh ? 1.0 : 0.0
        if s.kind == _AXPY
            iszero(α) && continue                          # every drive on it off, Z untouched
            KronFreeCircuits._bare_axpy!(Y, X, α, β)
        elseif s.kind == _ADJOINT
            KronFreeCircuits._bare_dagger!(Y, X)
        elseif s.left
            KronFreeCircuits._bare_left!(Y, X, s.G, s.n, s.Q, α, β)
        else
            G = !isempty(s.Gr) && KronFreeCircuits._bare_fibers(Y) ? s.Gr : s.G
            KronFreeCircuits._bare_mode!(Y, X, G, s.P, s.n, s.Q, α, β)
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
    fiber::Bool             # off the host (`_bare_fibers`), where every product is a fiber kernel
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
    re = exact ? _isreal_exact(G) : _isrealish(G)
    Gc = re ? Matrix{ComplexF64}(real.(G)) : Matrix{ComplexF64}(G)
    left = P == 1 && !p.fiber
    return _Step(_MODE, src, dst, adapt(p.on, left ? permutedims(Gc) : Gc), left,
                 adapt(p.on, re ? Matrix{Float64}(real.(G)) : zeros(0, 0)), P, n, Q, ComplexF64(α), Int[], ComplexF64[])
end
_adj(p::_Plan, src, dst) = _Step(_ADJOINT, src, dst, adapt(p.on, zeros(ComplexF64, 0, 0)), false, adapt(p.on, zeros(0, 0)), 0, 0,
                                 0, ComplexF64(1), Int[], ComplexF64[])
_axpy(p::_Plan, src, ks, αs) = _Step(_AXPY, src, _Z, adapt(p.on, zeros(ComplexF64, 0, 0)), false, adapt(p.on, zeros(0, 0)), 0, 0,
                                     0, zero(ComplexF64), ks, αs)
_ridden(s::_Step, ks, αs) = _Step(s.kind, s.src, s.dst, s.G, s.left, s.Gr, s.P, s.n, s.Q, s.α, ks, αs)
_other(k) = k == _S1 ? _S2 : _S1                # the scratch that is not k

# A term κ ⊗_a F_a applied to ρr, added to Z (through Z + Z†, so its adjoint serves as well). `fs` is [(a, F_a)],
# axes increasing. A factor keeps its element type, so a real F gives a real G for the fiber kernel. With `first = j`
# the factor fs[j] is applied first, from ρr, by the same step that a one-factor term of it takes (item 4). The other
# products commute with it, so only their order changes.
function _term_steps(p::_Plan, fs, κ; exact=false, first=0)
    first == 0 || length(fs) == 1 || return _term_steps_first(p, fs, κ, first)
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

function _term_steps_first(p::_Plan, fs, κ, j)
    rest = [fs[k] for k in eachindex(fs) if k != j]
    p.fiber && return _term_steps(p, [fs[j]; rest], κ)
    fs[j][1] != 1 && return _term_steps(p, fs[1][1] == 1 ? [fs[1]; fs[j]; rest[2:end]] : [fs[j]; rest], κ)
    # F_j on axis 1 first, (F_1 ⊗ R) ρr = [(F_1 ρr)† (I ⊗ R†)]†, so the column products follow an adjoint pass
    steps = Any[_prod(p, _RHO, _S1, transpose(fs[j][2]), _rowgeom(p, 1), 1), _adj(p, _S1, _S2)]
    src = _S2
    for (k, (a, F)) in enumerate(rest)
        dst = k == length(rest) ? _Z : _other(src)
        push!(steps, _prod(p, src, dst, F', _colgeom(p, a), k == length(rest) ? conj(κ) : 1))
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

# The program of −2πi O (H0, or a drive port before its f_k) with the diagonal it leaves to r, or nothing to apply O as
# the reference does. That is when O is stored as global bands, when its separable diagonal is not exactly real, and
# for a drive port with a diagonal (a port is a diagonal only on a raw axis, which is stored as bands).
# `rides` maps a term i of O to (j, ks, αs), the drives ks that ride on its factor j with their coefficients αs.
function _operator_program(p::_Plan, O::KronFreeOperator, drive::Bool, rides=Dict{Int,Any}())
    O.bands === nothing || return nothing, nothing
    d = Array(O.diag)
    all(iszero, d) || (!drive && all(z -> iszero(imag(z)), d)) || return nothing, nothing
    steps = []
    for (i, t) in enumerate(O.terms)
        fs = [(a, KronFreeCircuits.dense(op)) for (a, op, _) in t.factors]
        if haskey(rides, i)
            j, ks, αs = rides[i]
            ts = _term_steps(p, fs, -2π * im * t.coeff; first=j)
            s1 = ts[1]
            if s1.dst == _Z                                # a one-factor term, the drives join its coefficient
                ts[1] = _ridden(s1, ks, αs)
            else                                           # S = F_j ρr, Z += (Σ α_k f_k) S before S is overwritten
                insert!(ts, 2, _axpy(p, s1.dst, ks, αs))
            end
            append!(steps, ts)
        else
            append!(steps, _term_steps(p, fs, -2π * im * t.coeff))
        end
    end
    return steps, all(iszero, d) ? nothing : 2π .* real.(d)
end

# Item 4. A drive port that is one factor B on axis a rides on a term of H0 that has a factor on axis a equal to B. The
# term then applies that factor first, from ρr, and the drive adds f_k α_k times that product to Z instead of a product
# of its own. Equal is `==` on the matrices as stored, that is after the eps² rule of `_isrealish` has replaced an
# operator by its real part, so B and B + 1e-40i X are equal and B and B + 1e-20i X are not. Both then give the same
# step from ρr. A term hosts the drives of one of its factors, several drives on that factor share one step, and a
# drive takes the first term in the order of H0 that can host it. A drive with no such term keeps its own program.
# Returns the rides of `_operator_program` and the drives' programs with an empty one for every drive that rides.
function _drive_rides(p::_Plan, H0::KronFreeOperator, ops, drv)
    rides = Dict{Int,Any}()
    stored(F) = (G = Matrix{ComplexF64}(F); _isrealish(G) ? complex.(real.(G)) : G)
    tf = [[(a, stored(KronFreeCircuits.dense(op))) for (a, op, _) in t.factors] for t in H0.terms]
    drv = copy(drv)
    for (k, O) in enumerate(ops)
        prog = drv[k]
        (prog === nothing || length(O.terms) != 1 || length(only(O.terms).factors) != 1 || length(prog) != 1) && continue
        a, op, _ = only(only(O.terms).factors)
        B = stored(KronFreeCircuits.dense(op))
        for (i, fs) in enumerate(tf)
            j = findfirst(f -> f[1] == a && f[2] == B, fs)
            (j === nothing || (haskey(rides, i) && rides[i][1] != j)) && continue
            r = get!(rides, i, (j, Int[], ComplexF64[]))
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
        _isrealish(M) && (M = complex.(real.(M)))           # M as stored on every route, and K of it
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
    for a in 1:na                                          # an axis whose table is exactly zero has none
        D[a] !== nothing && all(iszero, D[a]) && (D[a] = nothing)
        R[a] !== nothing && all(iszero, R[a]) && (R[a] = nothing)
    end
    p = _Plan(on, dims, N, KronFreeCircuits._bare_fibers(A.ρr))
    # the commutator
    drv = [first(_operator_program(p, O, true)) for O in A.ops]
    H0prog, h0d = _operator_program(p, A.H0, false)
    if H0prog !== nothing                                  # the drives that ride on a term of H0 (item 4)
        rides, drv = _drive_rides(p, A.H0, A.ops, drv)
        isempty(rides) || ((H0prog, h0d) = _operator_program(p, A.H0, false, rides))
    end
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
    scratch = any(s -> s.src >= _S1 || s.dst >= _S1, allsteps)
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

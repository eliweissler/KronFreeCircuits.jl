# ---- kernels=:fast, the bare master equation with faster kernels (approach C). The reference `BareLiouvillian` of
# bare_liouvillian.jl stays the oracle. `BareFast` holds one built the reference way, with the same checks, and takes
# from it what it has no faster form for. Its parts honour the reference's accumulator contract (ρr Hermitian to the
# bit in, every term adds half of itself to Z, the output is Z + Z† in conjugate pairs), so the in and out kernels are
# the reference's.
#
# Local collapse operators `child => M` are taken by axis. With exact zeros of M after its conversion to ComplexF64,
# - a diagonal M = diag(m) is a damping on its axis, m_i m̄_j − ½ (|m_i|² + |m_j|²) on (i_a, j_a), complex in general
#   and Hermitian as a matrix, so the table kernel takes it in its damping table,
# - an M with one nonzero entry c at (l, s), l ≠ s, is a jump of rate |c|² from s to l, a table entry like `jumps`,
# - every other M is dense. It adds ½ M ρr M† to Z with two products, and K_a = Σ M†M of the dense operators of axis a
#   is summed at build and applied once per call for all axes together (−½ Σ_a K_a ρr).
# `jumps` and `dephasing` join the same table. The KronFreeOperator collapse operators (`O`, `(O, c)`) and the
# commutator are applied as in the reference.
mutable struct BareFast{B<:BareLiouvillian,D<:AbstractVector,K}
    ref::B          # the commutator, the scratch, and the KronFreeOperator collapse operators and the table, as cops
    dense::D        # the dense local operators M, one-factor KronFreeOperators on the scratch of the reference
    K::K            # Σ_a K_a as one KronFreeOperator of single-axis terms, or nothing without a dense local operator
end

_update!(F::BareFast, p, t) = (_update!(F.ref, p, t); F)
_own_coefficients(F::BareFast) = BareFast(_own_coefficients(F.ref), F.dense, F.K)

function _apply!(F::BareFast, w, v, α, β)
    L = F.ref
    N = length(L.Ω)
    ρ = reshape(v, N, N); W = reshape(w, N, N)
    KronFreeCircuits._bare_density_in!(L.ph, L.ρr, L.xr, ρ, L.Ω, L.t, L.interaction, L.pack)
    _bare_commutator!(L)
    _bare_collapse!(L, L.cops)
    _fast_dense_local!(L, F.dense, F.K)
    KronFreeCircuits._bare_density_out!(W, L.Z, ρ, L.ph, L.Ω, L.interaction, α, β)
    return w
end

# Z += ½ M ρr M† for each dense local M, with M ρr M† = M (M ρr)† for ρr Hermitian, then Z −= ½ K ρr with K = Σ_a K_a.
function _fast_dense_local!(L::BareLiouvillian, dense, K)
    for M in dense
        mul!(L.yc, M, L.ρr)
        KronFreeCircuits._bare_adjoint!(L.cx, L.cxr, L.yr, L.yc, false, false)
        mul!(L.yc, M, L.cx)
        KronFreeCircuits._bare_accumulate!(L.Z, L.yr, L.yc, 0.5, false, false)
    end
    if K !== nothing
        mul!(L.yc, K, L.ρr)
        KronFreeCircuits._bare_accumulate!(L.Z, L.yr, L.yc, -0.5, false, false)
    end
    return L.Z
end

# What a local operator M is, decided on its exact zeros: (:diagonal, 0, 0), (:jump, l, s) with its one nonzero entry
# off the diagonal, or (:dense, 0, 0).
function _local_kind(M::AbstractMatrix)
    isdiag(M) && return (:diagonal, 0, 0)
    nz = findall(!iszero, M)
    length(nz) == 1 && return (:jump, Tuple(only(nz))...)
    return (:dense, 0, 0)
end

# The fast object over the reference `A` on a node of axis sizes `dims`, stored as `on`. Per-axis matrices are made
# only for an axis with table data or a dense operator, and a table that came out exactly zero is left out.
function _bare_fast(A::BareLiouvillian, dims::Vector{Int}, on)
    locals = [C for C in A.cops if C isa LocalCollapse]
    tabs = [C for C in A.cops if C isa TableCollapse]
    rest = Tuple(C for C in A.cops if !(C isa Union{LocalCollapse,TableCollapse}))
    na = length(dims)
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
    dense = [C.M for C in locals if first(_local_kind(_local_matrix(C))) === :dense]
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
            Ks[a] = Ks[a] === nothing ? M' * M : Ks[a] + M' * M
        end
    end
    for a in 1:na                                          # an axis whose table is exactly zero has none
        D[a] !== nothing && all(iszero, D[a]) && (D[a] = nothing)
        R[a] !== nothing && all(iszero, R[a]) && (R[a] = nothing)
    end
    tab = any(!isnothing, D) || any(!isnothing, R) ? (_fast_table(D, R, dims, on),) : ()
    # the scratch the remaining operators read, as the reference sizes it, the rest 0×0
    isop(C) = C isa Union{OperatorCollapse,GeneralCollapse}
    cc = !isempty(dense) || any(C -> isop(C) && !(eltype(C.O) <: Real), rest)
    cplx = cc || any(O -> !(eltype(O) <: Real), (A.H0, A.ops...))
    yc = cplx ? A.yc : similar(A.ρr, 0, 0)
    cx = cc ? A.cx : similar(A.ρr, 0, 0)
    ref = BareLiouvillian(A.Ω, A.interaction, A.H0, A.ops, A.fs, (rest..., tab...), A.pack, A.ph, A.ρr, A.Z, yc, A.xr,
                          A.yr, cx, A.cxr, A.c, A.names, A.t)
    K = nothing
    if any(!isnothing, Ks)
        factor(X) = isdiag(X) ? KronFreeCircuits.DiagonalOp(diag(X)) : KronFreeCircuits.DenseOp(X)
        terms = [KronFreeCircuits.AxisTerm(1.0, [(a, factor(Ks[a]))]) for a in 1:na if Ks[a] !== nothing]
        K = _sharing_scratch(KronFreeOperator(dims, terms; on, hermitian=true), first(dense))
    end
    return BareFast(ref, dense, K)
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

# The axis and the host matrix of a local operator, from its one-factor operator.
_local_axis(C::LocalCollapse) = first(only(only(C.M.terms).factors))
_local_matrix(C::LocalCollapse) = only(only(C.M.terms).factors)[2].M

# One table for every axis with data: the damping D[a] (complex only when some entry is, else real as in the reference)
# and the jump rates R[a], at the offsets of `_bare_tables`, nothing for none.
function _fast_table(D, R, dims, on)
    na = length(dims)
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
    return TableCollapse(adapt(on, idx), adapt(on, dims), adapt(on, st), adapt(on, doff), adapt(on, roff), adapt(on, dtab),
                         adapt(on, rtab))
end

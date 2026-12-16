# ---- kernels=:fast, the bare master equation with faster kernels (approach C). The reference `BareLiouvillian` of
# bare_liouvillian.jl stays the oracle. `BareFast` holds one built the reference way, with the same checks, and takes
# from it what it has no faster form for. Its parts honour the reference's accumulator contract (ρr Hermitian to the
# bit in, every term adds half of itself to Z, the output is Z + Z† in conjugate pairs), so the in and out kernels are
# the reference's.
#
# Local collapse operators `child => M` are taken by axis. With exact zeros of M as given,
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

# The fast object over the reference `A` on a node of axis sizes `dims`, stored as `on`.
function _bare_fast(A::BareLiouvillian, dims::Vector{Int}, on)
    locals = [C for C in A.cops if C isa LocalCollapse]
    tabs = [C for C in A.cops if C isa TableCollapse]
    rest = Tuple(C for C in A.cops if !(C isa Union{LocalCollapse,TableCollapse}))
    na = length(dims)
    D = [zeros(ComplexF64, n, n) for n in dims]; R = [zeros(n, n) for n in dims]
    Ks = [zeros(ComplexF64, n, n) for n in dims]
    hasd = falses(na); hasr = falses(na); hask = falses(na)
    for T in tabs                                          # at most one, the reference's tables
        doff = Array(T.doff); roff = Array(T.roff); dt = Array(T.dtab); rt = Array(T.rtab)
        for a in 1:na
            n2 = dims[a]^2
            doff[a] > 0 && (D[a] .+= reshape(dt[doff[a]:doff[a]+n2-1], dims[a], dims[a]); hasd[a] = true)
            roff[a] > 0 && (R[a] .+= reshape(rt[roff[a]:roff[a]+n2-1], dims[a], dims[a]); hasr[a] = true)
        end
    end
    dense = [C.M for C in locals if first(_local_kind(_local_matrix(C))) === :dense]
    for C in locals
        a = _local_axis(C); M = _local_matrix(C)
        kind, l, s = _local_kind(M)
        if kind === :diagonal
            m = diag(M)
            D[a] .+= m .* transpose(conj.(m)) .- (abs2.(m) .+ transpose(abs2.(m))) ./ 2
            hasd[a] = true
        elseif kind === :jump
            r = abs2(M[l, s])
            R[a][l, s] += r
            D[a][s, :] .-= r / 2; D[a][:, s] .-= r / 2
            hasd[a] = true; hasr[a] = true
        else
            Ks[a] .+= M' * M
            hask[a] = true
        end
    end
    tab = any(hasd) || any(hasr) ? (_fast_table(D, R, hasd, hasr, dims, on),) : ()
    ref = BareLiouvillian(A.Ω, A.interaction, A.H0, A.ops, A.fs, (rest..., tab...), A.pack, A.ph, A.ρr, A.Z, A.yc, A.xr,
                          A.yr, A.cx, A.cxr, A.c, A.names, A.t)
    K = nothing
    if any(hask)
        factor(X) = isdiag(X) ? KronFreeCircuits.DiagonalOp(diag(X)) : KronFreeCircuits.DenseOp(X)
        terms = [KronFreeCircuits.AxisTerm(1.0, [(a, factor(Ks[a]))]) for a in 1:na if hask[a]]
        K = _sharing_scratch(KronFreeOperator(dims, terms; on, hermitian=true), first(dense))
    end
    return BareFast(ref, dense, K)
end

# The axis and the host matrix of a local operator, from its one-factor operator.
_local_axis(C::LocalCollapse) = first(only(only(C.M.terms).factors))
_local_matrix(C::LocalCollapse) = only(only(C.M.terms).factors)[2].M

# One table for every axis: the damping D[a] (complex only when some entry is, else real as in the reference) and the
# jump rates R[a], at the offsets of `_bare_tables`.
function _fast_table(D, R, hasd, hasr, dims, on)
    na = length(dims)
    cplx = any(a -> hasd[a] && any(z -> !iszero(imag(z)), D[a]), 1:na)
    doff = zeros(Int, na); roff = zeros(Int, na)
    dtab = cplx ? ComplexF64[] : Float64[]; rtab = Float64[]
    for a in 1:na
        hasd[a] || hasr[a] || continue
        doff[a] = length(dtab) + 1
        append!(dtab, cplx ? vec(D[a]) : vec(real.(D[a])))
        hasr[a] && any(!iszero, R[a]) || continue
        roff[a] = length(rtab) + 1
        append!(rtab, vec(R[a]))
    end
    st = [prod(dims[1:a-1]) for a in 1:na]
    idx = Int32[mod(div(i - 1, st[a]), dims[a]) for i in 1:prod(dims), a in 1:na]
    return TableCollapse(adapt(on, idx), adapt(on, dims), adapt(on, st), adapt(on, doff), adapt(on, roff), adapt(on, dtab),
                         adapt(on, rtab))
end

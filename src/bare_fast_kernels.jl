# ---- Kernels of the bare master equation with `kernels=:fast` (approach C). They sit beside the reference kernels of
# liouvillian.jl and keep their accumulator contract. ρr is Hermitian to the bit, every term adds half of itself to Z,
# and the output is formed from Z + Z† in conjugate pairs.
#
# A mode product treats an N×N array X as a (P, n, Q) array and multiplies its middle index from the right,
# Y[p, :, q] = α X[p, :, q] G + β Y[p, :, q]. A factor F on row axis a of the node's product basis (axis 1 fastest) is
# G = transpose(F) with P = prod(dims[1:a-1]) and Q = prod(dims[a+1:end]) N. The right product X (I ⊗ G ⊗ I) on column
# axis a has P = N prod(dims[1:a-1]) and Q = prod(dims[a+1:end]).

# One work item per entry (p, j, q) of Y, p fastest so neighbouring items read and write neighbouring entries (or one
# broadcast entry of X when P == 1). The fiber X[p, :, q] is shared through the cache by the n items of its row. G may
# be real (a real factor on complex X). β == 0 does not read Y. X and Y must not alias.
@kernel function _bare_fiber_kernel!(Y, @Const(X), @Const(G), P::Int, α, β, ::Val{n}) where {n}
    t = @index(Global, Linear) - 1
    p = t % P
    r = t ÷ P
    j = r % n + 1
    q = r ÷ n
    base = p + q * P * n + 1
    acc = zero(ComplexF64)
    for k in 1:n
        acc += @inbounds(X[base+(k-1)*P]) * @inbounds(G[k, j])
    end
    @inbounds Y[t+1] = iszero(β) ? α * acc : α * acc + β * Y[t+1]
end

const _BARE_FIBER_MAX = 32          # the largest n of the fiber kernel, BLAS above (n FMAs per entry beyond pays less than a gemm)

# Y = α X ×mid G + β Y on (P, n, Q). The fiber kernel off the host for n ≤ 32, else BLAS: one gemm when P == 1 (a left
# product, G^T X) or Q == 1 (a right product, X G), a gemm per q otherwise. G must be complex on the BLAS path.
function _bare_mode!(Y::AbstractMatrix, X::AbstractMatrix, G::AbstractMatrix, P::Int, n::Int, Q::Int, α, β)
    backend = get_backend(Y)
    if !(backend isa KernelAbstractions.CPU) && n <= _BARE_FIBER_MAX
        _bare_fiber_kernel!(backend, 256)(Y, X, G, P, ComplexF64(α), ComplexF64(β), Val(n); ndrange=P * n * Q)
        _density_sync(backend)
    elseif P == 1
        mul!(reshape(Y, n, Q), transpose(G), reshape(X, n, Q), α, β)
    elseif Q == 1
        mul!(reshape(Y, P, n), reshape(X, P, n), G, α, β)
    else
        X3 = reshape(X, P, n, Q); Y3 = reshape(Y, P, n, Q)
        for q in 1:Q
            mul!(view(Y3, :, :, q), view(X3, :, :, q), G, α, β)
        end
    end
    return Y
end

# Y = X† on N×N arrays (X and Y must not alias).
@kernel function _bare_dagger_kernel!(Y, @Const(X))
    i, j = @index(Global, NTuple)
    @inbounds Y[i, j] = conj(X[j, i])
end

function _bare_dagger!(Y, X)
    backend = get_backend(Y)
    _bare_dagger_kernel!(backend)(Y, X; ndrange=size(Y))
    _density_sync(backend)
    return Y
end

# The out kernel of the fast path. With Y = Z + Z† (if `hasz`), the tables of `_bare_table_kernel!` on ρr (if na > 0,
# their whole term, since the damping is Hermitian per axis and the rates real), and the residual diagonal of the
# commutator −i (r_i − r_j) ρr[i, j] (if `hasr`), T = Y in the lab frame and D Y D† in the interaction frame. In the
# interaction frame r = 2π diag(H) − Ω, so the frame term i (Ω_i − Ω_j) ρh and the separable diagonal of H0 are one term
# with no cancellation. W = α T + β W in conjugate pairs as in `_bare_out_kernel!`. Reads only Z and ρr, so W may be ρ.
@kernel function _bare_fast_out_kernel!(W, @Const(Z), @Const(ρr), @Const(ph), @Const(r), @Const(idx), @Const(dims),
                                        @Const(st), @Const(doff), @Const(roff), @Const(dtab), @Const(rtab), na::Int,
                                        hasz::Bool, hasr::Bool, interaction::Bool, α, β)
    i, j = @index(Global, NTuple)
    @inbounds if i <= j
        y = hasz ? Z[i, j] + conj(Z[j, i]) : zero(ComplexF64)
        if na > 0
            dm = zero(eltype(dtab))
            g = zero(ComplexF64)
            for a in 1:na
                n = dims[a]
                ia = Int(idx[i, a]); ja = Int(idx[j, a])
                o = doff[a]
                o > 0 && (dm += dtab[o + ia + n * ja])
                ro = roff[a]
                if ro > 0 && ia == ja
                    sa = st[a]
                    for s in 0:n-1
                        k = (s - ia) * sa
                        g += rtab[ro + ia + n * s] * ρr[i + k, j + k]
                    end
                end
            end
            y += dm * ρr[i, j] + g
        end
        hasr && i != j && (y -= im * (r[i] - r[j]) * ρr[i, j])
        if i == j
            y = complex(real(y))
        elseif interaction
            y = ph[i] * y * conj(ph[j])
        end
        wij = α * y
        iszero(β) || (wij += β * W[i, j])
        if i == j
            W[i, j] = wij
        else
            wji = α * conj(y)
            iszero(β) || (wji += β * W[j, i])
            W[i, j] = wij
            W[j, i] = wji
        end
    end
end

function _bare_fast_out!(W, Z, ρr, ph, r, tab, hasz::Bool, hasr::Bool, interaction::Bool, α, β)
    n = size(W, 1)
    backend = get_backend(W)
    idx, dims, st, doff, roff, dtab, rtab, na = tab
    _bare_fast_out_kernel!(backend)(W, Z, ρr, ph, r, idx, dims, st, doff, roff, dtab, rtab, na, hasz, hasr, interaction,
                                    ComplexF64(α), ComplexF64(β); ndrange=(n, n))
    _density_sync(backend)
    return W
end

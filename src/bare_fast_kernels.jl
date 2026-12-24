# ---- Kernels of the bare master equation with `kernels=:fast`. They sit beside the reference kernels of
# liouvillian.jl and keep their accumulator contract. ρr is Hermitian to the bit, every term adds to Z a part whose sum
# with its own adjoint is the term, and the output is formed from Z + Z† in conjugate pairs. That part is half of the
# term, −i H ρr for the commutator, or the upper triangle with half of the diagonal (`_bare_banded_noise!`).
#
# A mode product treats an N×N array X as a (P, n, Q) array and multiplies its middle index from the right,
# Y[p, :, q] = α X[p, :, q] G + β Y[p, :, q]. For a stack of densities Q counts the slabs of all of them. A factor F on row axis a of the node's product basis (axis 1 fastest) is
# G = transpose(F) with P = prod(dims[1:a-1]) and Q = prod(dims[a+1:end]) N. The right product X (I ⊗ G ⊗ I) on column
# axis a has P = N prod(dims[1:a-1]) and Q = prod(dims[a+1:end]).

# acc + x g with fused multiply-adds, two for a real g and four for a complex one. It is written out because
# `acc += x * g` compiles to six floating point operations per complex term on the device, where these operations are
# what a product costs. A real g keeps the real and the imaginary part of x apart.
@inline _bare_fma(x::ComplexF64, g::Real, acc::ComplexF64) =
    complex(muladd(real(x), g, real(acc)), muladd(imag(x), g, imag(acc)))
@inline _bare_fma(x::ComplexF64, g::Complex, acc::ComplexF64) =
    complex(muladd(-imag(x), imag(g), muladd(real(x), real(g), real(acc))),
            muladd(imag(x), real(g), muladd(real(x), imag(g), imag(acc))))

# The fiber kernel, one work item per entry (p, j, q) of Y on a 3-d grid, Y and X as their (P, n, Q) views. An item
# has its indices from the grid, without a division. The fiber X[p, :, q] is shared through the cache by the items of
# its work group. G may be real (a real factor on complex X). Y = α X ×mid G + τ X + β Y, τ complex, or `nothing` for
# none, which compiles the kernel without it. β == 0 does not read Y. X and Y must not alias.
@kernel function _bare_fiber_kernel!(Y, @Const(X), @Const(G), α, β, τ, ::Val{n}) where {n}
    p, j, q = @index(Global, NTuple)
    acc = zero(ComplexF64)
    for k in 1:n
        acc = _bare_fma(@inbounds(X[p, k, q]), @inbounds(G[k, j]), acc)
    end
    y = τ === nothing ? α * acc : α * acc + τ * @inbounds(X[p, j, q])
    @inbounds Y[p, j, q] = iszero(β) ? y : y + β * Y[p, j, q]
end

# The work group (a, b, c) of the fiber kernel along (p, j, q), at most 256 items. Along the contiguous index p it has
# 8 items where 8 divides P or P is long, else the largest divisor of P up to 8, so that no group is ragged along a
# short P. Then as many outputs j of a fiber as fit, then slabs q (64 is the device's limit on the third index). A
# group under 64 items on a long P is widened along p in steps of 8, to between 40 and 64 items. Tuning constants of the device, measured on an RTX A4500 with
# bench/master_equation/profile/kernel_layout.jl (ragged or tiny groups cost up to 2 and 6 times, larger ones nothing).
function _bare_fiber_groups(P::Int, n::Int, Q::Int)
    a = P <= 8 ? P : (P % 8 == 0 || P >= 256) ? 8 : maximum(d -> P % d == 0 ? d : 1, 2:8)
    b = min(n, 256 ÷ a)
    c = min(Q, 256 ÷ (a * b), 64)
    a * b * c < 64 && P >= 256 && (a = 8 * (64 ÷ (8 * b * c)))
    return (a, b, c)
end

# The same product for a G with few diagonals. Entry G[j + os[b], j] is W[j, b], zero where j + os[b] leaves 1:n, so
# the index is clamped and not tested. τ is the coefficient of X itself, on the host as well.
@kernel function _bare_band_kernel!(Y, @Const(X), @Const(W), @Const(os), α, β, τ)
    p, j, q = @index(Global, NTuple)
    acc = zero(ComplexF64)
    @inbounds for b in 1:length(os)
        acc = _bare_fma(X[p, clamp(j + os[b], 1, size(X, 2)), q], W[j, b], acc)
    end
    y = τ === nothing ? α * acc : α * acc + τ * @inbounds(X[p, j, q])
    @inbounds Y[p, j, q] = iszero(β) ? y : y + β * Y[p, j, q]
end

function _bare_band!(Y::AbstractMatrix, X::AbstractMatrix, W::AbstractMatrix, os, P::Int, n::Int, Q::Int, α, β, τ=zero(ComplexF64))
    _bare_band_kernel!(get_backend(Y))(reshape(Y, P, n, Q), reshape(X, P, n, Q), W, os, ComplexF64(α), ComplexF64(β),
                                       iszero(τ) ? nothing : ComplexF64(τ); ndrange=(P, n, Q),
                                       workgroupsize=_bare_fibers(Y) ? _bare_fiber_groups(P, n, Q) : nothing)
    return Y
end

# Whether the mode products of arrays like A are fiber kernels (off the host) or BLAS (on it). The one test of the
# programs' builder and of the products themselves.
_bare_fibers(A) = !(get_backend(A) isa KernelAbstractions.CPU)

# Y = α X ×mid G + τ X + β Y on (P, n, Q), τ zero unless given. Off the host the fiber kernel at every n, with a real
# or a complex G and a complex τ. On the host τ must be zero (the caller forms α G + τ I itself), and
# BLAS, one gemm when P == 1 (a left product, G^T X) or Q == 1 (a right product, X G), a gemm per q otherwise. The
# programs hand the host the complex copy of a factor (`s.G`). A real G gives the same result there, more slowly
# (`mul!` leaves BLAS for it unless both coefficients are real).
function _bare_mode!(Y::AbstractMatrix, X::AbstractMatrix, G::AbstractMatrix, P::Int, n::Int, Q::Int, α, β, τ=zero(ComplexF64))
    if _bare_fibers(Y)
        _bare_fiber_kernel!(get_backend(Y))(reshape(Y, P, n, Q), reshape(X, P, n, Q), G, ComplexF64(α), ComplexF64(β),
                                            iszero(τ) ? nothing : ComplexF64(τ), Val(n);
                                            ndrange=(P, n, Q), workgroupsize=_bare_fiber_groups(P, n, Q))
    elseif !iszero(τ)
        throw(ArgumentError("a share τ X is for the fiber kernel only"))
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

# The left product of the host programs, Y = α Gt X + β Y on (n, Q) with the factor stored transposed (Gt = G^T) so
# that BLAS takes it as it is.
_bare_left!(Y::AbstractMatrix, X::AbstractMatrix, Gt::AbstractMatrix, n::Int, Q::Int, α, β) =
    mul!(reshape(Y, n, Q), Gt, reshape(X, n, Q), α, β)

# Y = X† on N×N arrays (X and Y must not alias).
@kernel function _bare_dagger_kernel!(Y, @Const(X))
    i, j, b = @index(Global, NTuple)
    o = size(X, 1) * (b - 1)
    @inbounds Y[i, o+j] = conj(X[j, o+i])
end

function _bare_dagger!(Y, X)
    _bare_dagger_kernel!(get_backend(Y))(Y, X; ndrange=_stack(Y))
    return Y
end

# The dissipators of the collapse operators of few bands, in one pass. Operator m has the bands
# L_m[i, i + os[c]] = W[i, c] of the flat index i, c in its range lo[c]:hi[c]. K = Σ_m L_m† L_m is stored times −½, its
# diagonal in kd and the others in K[i, i + ks[d]] = V[i, d]. With T = Σ_m L_m ρr L_m† − ½ (K ρr + ρr K), Hermitian, Z
# gains T above the diagonal, ½ T on it and nothing below it, so Z + Z† gains T. A weight is zero where its band leaves
# an axis, so the indices are clamped and not tested. The sum over the rows' weights comes first, since a product of
# two weights can overflow where L (L ρr)† does not.
@kernel function _bare_banded_noise_kernel!(Z, @Const(ρr), @Const(W), @Const(os), @Const(lo), @Const(hi), @Const(V), @Const(ks), @Const(kd))
    i, j, q = @index(Global, NTuple)
    @inbounds if i <= j
        N = size(ρr, 1); o = N * (q - 1)
        y = _bare_fma(ρr[i, o+j], kd[i] + kd[j], zero(ComplexF64))
        for d in 1:length(ks)
            y = _bare_fma(ρr[clamp(i + ks[d], 1, N), o+j], V[i, d], y)
            y = _bare_fma(ρr[i, o+clamp(j + ks[d], 1, N)], conj(V[j, d]), y)
        end
        for c in 1:length(os)
            l = o + clamp(j + os[c], 1, N)
            u = zero(ComplexF64)
            for b in lo[c]:hi[c]
                u = _bare_fma(ρr[clamp(i + os[b], 1, N), l], W[i, b], u)
            end
            y = _bare_fma(u, conj(W[j, c]), y)
        end
        Z[i, o+j] += i == j ? 0.5 * y : y
    end
end

function _bare_banded_noise!(Z, ρr, B)
    _bare_banded_noise_kernel!(get_backend(Z))(Z, ρr, B.W, B.os, B.lo, B.hi, B.V, B.ks, B.kd; ndrange=_stack(Z))
    return Z
end

# The out kernel of the fast path. With Y = Z + Z† (if `hasz`), the damping tables on ρr (if na > 0, their whole term,
# since the damping is Hermitian per axis) and the residual diagonal of the commutator −i (r_i − r_j) ρr[i, j] (if
# `hasr`), T = Y in the lab frame and D Y D† in the interaction frame. In the interaction frame r = 2π diag(H) − Ω, so
# the frame term i (Ω_i − Ω_j) ρh and the separable diagonal of H0 are one term with no cancellation. W = α T + β W in
# conjugate pairs as in `_bare_out_kernel!`. Reads only Z and ρr, so W may be ρ. The jump rates follow in
# `_bare_fast_rates_kernel!`, one launch per axis that has them.
@kernel function _bare_fast_out_kernel!(W, @Const(Z), @Const(ρr), @Const(ph), @Const(r), @Const(idx), @Const(dims),
                                        @Const(doff), @Const(dtab), na::Int, hasz::Bool, hasr::Bool, interaction::Bool,
                                        α, β)
    i, j, b = @index(Global, NTuple)
    o = size(ρr, 1) * (b - 1)
    @inbounds if i <= j
        y = hasz ? Z[i, o+j] + conj(Z[j, o+i]) : zero(ComplexF64)
        if na > 0
            dm = zero(eltype(dtab))
            for a in 1:na
                u = doff[a]
                u > 0 && (dm += dtab[u + Int(idx[i, a]) + dims[a] * Int(idx[j, a])])
            end
            y += dm * ρr[i, o+j]
        end
        hasr && i != j && (y -= im * (r[i] - r[j]) * ρr[i, o+j])
        if i == j
            y = complex(real(y))
        elseif interaction
            y = ph[i] * y * conj(ph[j])
        end
        wij = α * y
        iszero(β) || (wij += β * W[i, o+j])
        if i == j
            W[i, o+j] = wij
        else
            wji = α * conj(y)
            iszero(β) || (wji += β * W[j, o+i])
            W[i, o+j] = wij
            W[j, o+i] = wji
        end
    end
end

# The jump rates of axis a (size n, stride sa, rates R = rtab[ro .+ (0:n²-1)] column-major) added to W after the out
# kernel. Entry (i, j) with i_a = j_a = l gains g = Σ_s R[l, s] ρr at (i, j) with axis a moved to s, inside the phases,
# α g at (i, j) and α ḡ at (j, i) (the real part on the diagonal). One work item per (i, the rest of j), so only the
# N²/n entries with i_a = j_a are visited, and neighbouring items read neighbouring rows.
@kernel function _bare_fast_rates_kernel!(W, @Const(ρr), @Const(ph), @Const(rtab), ro::Int, n::Int, sa::Int,
                                          interaction::Bool, α)
    i, jr, b = @index(Global, NTuple)
    o = size(ρr, 1) * (b - 1)
    @inbounds begin
        l = ((i - 1) ÷ sa) % n
        jr0 = jr - 1
        j = jr0 % sa + l * sa + (jr0 ÷ sa) * sa * n + 1
        if i <= j
            g = zero(ComplexF64)
            for s in 0:n-1
                k = (s - l) * sa
                g += rtab[ro + l + n * s] * ρr[i + k, o + j + k]
            end
            if i == j
                W[i, o+i] += α * real(g)
            else
                interaction && (g = ph[i] * g * conj(ph[j]))
                W[i, o+j] += α * g
                W[j, o+i] += α * conj(g)
            end
        end
    end
end

function _bare_fast_out!(W, Z, ρr, ph, r, tab, hasz::Bool, hasr::Bool, interaction::Bool, α, β)
    N = size(W, 1)
    backend = get_backend(W)
    (; idx, dims, doff, dtab, rtab, na, rates) = tab
    _bare_fast_out_kernel!(backend)(W, Z, ρr, ph, r, idx, dims, doff, dtab, na, hasz, hasr, interaction,
                                    ComplexF64(α), ComplexF64(β); ndrange=_stack(W))
    for (ro, n, sa) in rates
        _bare_fast_rates_kernel!(backend)(W, ρr, ph, rtab, ro, n, sa, interaction, ComplexF64(α); ndrange=(N, N ÷ n, size(W, 2) ÷ N))
    end
    return W
end

# Elementwise passes of the master equations (`drive_liouvillian`, QuantumToolbox extension), as KernelAbstractions
# kernels on `get_backend(ρ)`, so the host and the device share one source. The products between them are BLAS or cuBLAS
# in the dressed basis. In the bare basis they are the `mul!` of a `KronFreeOperator` or the kernels of
# bare_fast_kernels.jl. No launch is followed by a synchronization, since a host kernel returns when it is done and
# device kernels on one stream stay in order with each other and with the library calls. Conventions of the extension: n
# states, Ω in rad/ns, ph = e^{iΩt}, ρ_I = D ρ D† with D = diag ph.
#
# Every pass takes a stack of densities, side by side as an n×nb matrix (b = 1 for one density), in a single launch.
# Density b has the columns o .+ (1:n) with o = n (b − 1). A packed block [Re | Im] holds the real parts of the whole
# stack in its first m = nb columns and the imaginary parts in the next m. The comments below write one density.
_stack(ρ) = (size(ρ, 1), size(ρ, 1), size(ρ, 2) ÷ size(ρ, 1))

# ph = e^{iΩt} (interaction only) and pop = Re diag ρ, in one launch.
@kernel function _density_prep_kernel!(ph, pop, @Const(ρ), @Const(Ω), t, interaction::Bool)
    i, b = @index(Global, NTuple)
    o = length(ph) * (b - 1)
    @inbounds begin
        interaction && b == 1 && (ph[i] = cis(Ω[i] * t))
        pop[o+i] = real(ρ[i, o+i])
    end
end

function _density_prep!(ph, pop, ρ, Ω, t, interaction::Bool)
    _density_prep_kernel!(get_backend(pop))(ph, pop, ρ, Ω, Float64(t), interaction; ndrange=(length(ph), length(pop) ÷ length(ph)))
    return pop
end

# xr = [Re ρr | Im ρr] with ρr = D† ρ D (interaction) or ρ (lab). With `keep`, also ρr itself, for complex ports.
@kernel function _density_pack_kernel!(xr, ρr, @Const(ρ), @Const(ph), interaction::Bool, keep::Bool, n::Int, m::Int)
    i, j, b = @index(Global, NTuple)
    o = n * (b - 1)
    @inbounds begin
        z = ρ[i, o+j]
        if interaction
            z = conj(ph[i]) * z * ph[j]
        end
        xr[i, o+j] = real(z)
        xr[i, m+o+j] = imag(z)
        keep && (ρr[i, o+j] = z)
    end
end

function _density_pack!(xr, ρr, ρ, ph, interaction::Bool, keep::Bool)
    n = size(ρ, 1)
    _density_pack_kernel!(get_backend(xr))(xr, ρr, ρ, ph, interaction, keep, n, size(ρ, 2); ndrange=_stack(ρ))
    return xr
end

# W = α (−i T + damp ∘ ρ + diag gain) + β W, with Y = (yr[:, 1:n] + i yr[:, n+1:2n]) (+ Yc) the drive applied to
# ρr, C = Y − Y†, T = D C D† (interaction) or (Ω_i − Ω_j) ρ + C (lab). One work item takes the pair (i, j), (j, i) for i ≤ j, so each
# Y entry is read once and C_ji = −conj C_ij comes free. β == 0 does not read W.
@kernel function _density_rhs_kernel!(W, @Const(ρ), @Const(yr), @Const(Yc), @Const(damp), @Const(ph), @Const(Ω),
                                      @Const(gain), interaction::Bool, hasc::Bool, α, β, n::Int, m::Int)
    i, j, b = @index(Global, NTuple)
    o = n * (b - 1)
    if i <= j
        @inbounds begin
            yij = complex(yr[i, o+j], yr[i, m+o+j])
            yji = complex(yr[j, o+i], yr[j, m+o+i])
            if hasc
                yij += Yc[i, o+j]; yji += Yc[j, o+i]
            end
            cij = yij - conj(yji)
            if interaction
                tij = ph[i] * cij * conj(ph[j])
                tji = -conj(tij)
            else
                tij = (Ω[i] - Ω[j]) * ρ[i, o+j] + cij
                tji = (Ω[j] - Ω[i]) * ρ[j, o+i] - conj(cij)
            end
            wij = α * (-im * tij + damp[i, j] * ρ[i, o+j])
            iszero(β) || (wij += β * W[i, o+j])
            if i == j
                W[i, o+j] = wij + α * gain[o+i]
            else
                wji = α * (-im * tji + damp[j, i] * ρ[j, o+i])
                iszero(β) || (wji += β * W[j, o+i])
                W[i, o+j] = wij
                W[j, o+i] = wji
            end
        end
    end
end

function _density_rhs!(W, ρ, yr, Yc, damp, ph, Ω, gain, interaction::Bool, hasc::Bool, α, β)
    n = size(ρ, 1)
    _density_rhs_kernel!(get_backend(W))(W, ρ, yr, Yc, damp, ph, Ω, gain, interaction, hasc, ComplexF64(α),
                                         ComplexF64(β), n, size(ρ, 2); ndrange=_stack(ρ))
    return W
end

# ---- the bare master equation (`drive_liouvillian(...; basis=:bare)`): N product states, Ω the subsystem frame,
# ph = e^{iΩt}. The operators act on the lab-frame density ρr, and the generator is accumulated as Z with
# dρr/dt = Z + Z† (Z = −i H ρr for the commutator, with ρ Hermitian).

# ρr = D† ρh D (interaction) or ρh (lab), ρh = (ρ + ρ†)/2 the Hermitian part of ρ, and with `pack` also
# xr = [Re ρr | Im ρr] for the real operators. ρr is Hermitian to the bit, so an anti-Hermitian part of ρ (from the
# solver's rounding, or in the start state) never reaches the operators, and for a ρ that is Hermitian to the bit
# ρh = ρ. The interaction frame works in conjugate pairs, the item with i ≤ j writes (i, j) and (j, i). The lab frame
# has each item write its own entry from (ρ[i, j] + conj ρ[j, i])/2, which is the conjugate of what item (j, i) writes
# since the sum commutes, so its writes stay in order. The diagonal is real.
@kernel function _bare_in_kernel!(ρr, xr, @Const(ρ), @Const(ph), interaction::Bool, pack::Bool, n::Int, m::Int)
    i, j, b = @index(Global, NTuple)
    o = n * (b - 1)
    @inbounds if !interaction
        z = i == j ? complex(real(ρ[i, o+i])) : (ρ[i, o+j] + conj(ρ[j, o+i])) / 2
        ρr[i, o+j] = z
        if pack
            xr[i, o+j] = real(z)
            xr[i, m+o+j] = imag(z)
        end
    elseif i <= j
        z = i == j ? complex(real(ρ[i, o+i])) : conj(ph[i]) * ((ρ[i, o+j] + conj(ρ[j, o+i])) / 2) * ph[j]
        ρr[i, o+j] = z
        ρr[j, o+i] = conj(z)
        if pack
            xr[i, o+j] = real(z)
            xr[i, m+o+j] = imag(z)
            xr[j, o+i] = real(z)
            xr[j, m+o+i] = -imag(z)
        end
    end
end

function _bare_density_in!(ph, ρr, xr, ρ, Ω, t, interaction::Bool, pack::Bool)
    n = size(ρ, 1)
    interaction && (ph .= cis.(Ω .* Float64(t)))
    _bare_in_kernel!(get_backend(ρr))(ρr, xr, ρ, ph, interaction, pack, n, size(ρ, 2); ndrange=_stack(ρ))
    return ρr
end

# Z = c Y (overwrite) or Z + c Y, with Y = yr[:, 1:n] + i yr[:, n+1:2n] (a real operator on the packed block) or yc.
@kernel function _bare_acc_kernel!(Z, @Const(yr), @Const(yc), c, packed::Bool, overwrite::Bool, m::Int)
    i, j = @index(Global, NTuple)
    @inbounds begin
        y = packed ? complex(yr[i, j], yr[i, m+j]) : yc[i, j]
        Z[i, j] = overwrite ? c * y : Z[i, j] + c * y
    end
end

function _bare_accumulate!(Z, yr, yc, c, packed::Bool, overwrite::Bool)
    _bare_acc_kernel!(get_backend(Z))(Z, yr, yc, ComplexF64(c), packed, overwrite, size(Z, 2); ndrange=size(Z))
    return Z
end

# X = A† − A (`sub`) or X = A†, with A = yr[:, 1:n] + i yr[:, n+1:2n] and X into xr = [Re X | Im X] (`packed`), or A = yc
# and X into xc. A collapse operator applies this to its first product with ρr (bare_liouvillian.jl).
@kernel function _bare_adj_kernel!(xc, xr, @Const(yr), @Const(yc), packed::Bool, sub::Bool, n::Int, m::Int)
    i, j, b = @index(Global, NTuple)
    o = n * (b - 1)
    @inbounds begin
        aij = packed ? complex(yr[i, o+j], yr[i, m+o+j]) : yc[i, o+j]
        aji = packed ? complex(yr[j, o+i], yr[j, m+o+i]) : yc[j, o+i]
        x = sub ? conj(aji) - aij : conj(aji)
        if packed
            xr[i, o+j] = real(x)
            xr[i, m+o+j] = imag(x)
        else
            xc[i, o+j] = x
        end
    end
end

function _bare_adjoint!(xc, xr, yr, yc, packed::Bool, sub::Bool)
    n = packed ? size(yr, 1) : size(yc, 1)
    m = packed ? size(yr, 2) ÷ 2 : size(yc, 2)
    _bare_adj_kernel!(get_backend(packed ? yr : yc))(xc, xr, yr, yc, packed, sub, n, m; ndrange=(n, n, m ÷ n))
    return packed ? xr : xc
end

# W = α T + β W with T = Z + Z† (lab) or D (Z + Z†) D† + i (Ω_i − Ω_j) ρh (interaction, ρh the Hermitian part of
# ρ = ρ_I). β == 0 does not read W. The item i ≤ j forms T[i, j] and writes its conjugate as T[j, i], with a real
# diagonal, so for a real α the solver's state stays Hermitian to the bit. W may be ρ itself, since each item reads its
# entries before it writes them, and so ρ is not marked @Const.
@kernel function _bare_out_kernel!(W, @Const(Z), ρ, @Const(ph), @Const(Ω), interaction::Bool, α, β)
    i, j, b = @index(Global, NTuple)
    o = size(Z, 1) * (b - 1)
    @inbounds if i <= j
        d = Z[i, o+j] + conj(Z[j, o+i])
        if i == j
            d = complex(real(d))
        elseif interaction
            d = ph[i] * d * conj(ph[j]) + im * (Ω[i] - Ω[j]) * ((ρ[i, o+j] + conj(ρ[j, o+i])) / 2)
        end
        wij = α * d
        iszero(β) || (wij += β * W[i, o+j])
        if i == j
            W[i, o+j] = wij
        else
            wji = α * conj(d)
            iszero(β) || (wji += β * W[j, o+i])
            W[i, o+j] = wij
            W[j, o+i] = wji
        end
    end
end

function _bare_density_out!(W, Z, ρ, ph, Ω, interaction::Bool, α, β)
    _bare_out_kernel!(get_backend(W))(W, Z, ρ, ph, Ω, interaction, ComplexF64(α), ComplexF64(β); ndrange=_stack(Z))
    return W
end

# Z += ½ (damp ∘ ρr + transfers), the per-subsystem tables of the bare basis (bare_liouvillian.jl). The node's product
# basis has axes of `dims` (axis 1 fastest, stride st[a]), and idx[i, a] is the 0-based index on axis a of product
# state i. Axis a with a table has its n_a×n_a damping matrix at dtab[doff[a]:...] and its rates R_a (from state s to
# state l at R_a[l, s], zero diagonal) at rtab[roff[a]:...], column major, an offset 0 meaning none. Entry (i, j) gets
# Σ_a damp_a[i_a, j_a] ρr[i, j] and, where i_a = j_a = l, Σ_s R_a[l, s] times the entry of ρr with axis a of both
# indices at s. With damp_a symmetric and ρr Hermitian, Z + Z† is the whole term. Each work item writes its own entry
# and reads only ρr, so the damping of every axis is one pass with no N×N table.
@kernel function _bare_table_kernel!(Z, @Const(ρr), @Const(idx), @Const(dims), @Const(st), @Const(doff), @Const(roff),
                                     @Const(dtab), @Const(rtab), na::Int)
    i, j, b = @index(Global, NTuple)
    o = size(Z, 1) * (b - 1)
    @inbounds begin
        d = 0.0
        g = zero(ComplexF64)
        for a in 1:na
            n = dims[a]
            ia = Int(idx[i, a]); ja = Int(idx[j, a])
            u = doff[a]
            u > 0 && (d += dtab[u + ia + n * ja])
            r = roff[a]
            if r > 0 && ia == ja
                sa = st[a]
                for s in 0:n-1
                    k = (s - ia) * sa
                    g += rtab[r + ia + n * s] * ρr[i + k, o + j + k]
                end
            end
        end
        Z[i, o+j] += (d * ρr[i, o+j] + g) / 2
    end
end

function _bare_tables!(Z, ρr, idx, dims, st, doff, roff, dtab, rtab)
    _bare_table_kernel!(get_backend(Z))(Z, ρr, idx, dims, st, doff, roff, dtab, rtab, length(dims); ndrange=_stack(Z))
    return Z
end

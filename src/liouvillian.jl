# Elementwise passes of the dressed master equation (`drive_liouvillian`, QuantumToolbox extension), as
# KernelAbstractions kernels on `get_backend(ρ)`, so the host and the device share one source. The products between
# them stay BLAS/cuBLAS. Conventions of the extension: n states, Ω in rad/ns, ph = e^{iΩt}, ρ_I = D ρ D† with D = diag ph.

# ph = e^{iΩt} (interaction only) and pop = Re diag ρ, in one launch.
@kernel function _density_prep_kernel!(ph, pop, @Const(ρ), @Const(Ω), t, interaction::Bool)
    i = @index(Global, Linear)
    @inbounds begin
        interaction && (ph[i] = cis(Ω[i] * t))
        pop[i] = real(ρ[i, i])
    end
end

# Device kernels on one stream need no synchronization between them (no host reads); the host backend waits.
_density_sync(backend) = backend isa KernelAbstractions.CPU && KernelAbstractions.synchronize(backend)

function _density_prep!(ph, pop, ρ, Ω, t, interaction::Bool)
    backend = get_backend(pop)
    _density_prep_kernel!(backend)(ph, pop, ρ, Ω, Float64(t), interaction; ndrange=length(pop))
    _density_sync(backend)
    return pop
end

# xr = [Re ρr | Im ρr] with ρr = D† ρ D (interaction) or ρ (lab). With `keep`, also ρr itself, for complex ports.
@kernel function _density_pack_kernel!(xr, ρr, @Const(ρ), @Const(ph), interaction::Bool, keep::Bool, n::Int)
    i, j = @index(Global, NTuple)
    @inbounds begin
        z = ρ[i, j]
        if interaction
            z = conj(ph[i]) * z * ph[j]
        end
        xr[i, j] = real(z)
        xr[i, n+j] = imag(z)
        keep && (ρr[i, j] = z)
    end
end

function _density_pack!(xr, ρr, ρ, ph, interaction::Bool, keep::Bool)
    n = size(ρ, 1)
    backend = get_backend(xr)
    _density_pack_kernel!(backend)(xr, ρr, ρ, ph, interaction, keep, n; ndrange=(n, n))
    _density_sync(backend)
    return xr
end

# W = α (−i T + damp ∘ ρ + diag gain) + β W, with Y = (yr[:, 1:n] + i yr[:, n+1:2n]) (+ Yc) the drive applied to
# ρr, C = Y − Y†, T = D C D† (interaction) or (Ω_i − Ω_j) ρ + C (lab). One work item takes the pair (i, j), (j, i) for i ≤ j, so each
# Y entry is read once and C_ji = −conj C_ij comes free. β == 0 does not read W.
@kernel function _density_rhs_kernel!(W, @Const(ρ), @Const(yr), @Const(Yc), @Const(damp), @Const(ph), @Const(Ω),
                                      @Const(gain), interaction::Bool, hasc::Bool, α, β, n::Int)
    i, j = @index(Global, NTuple)
    if i <= j
        @inbounds begin
            yij = complex(yr[i, j], yr[i, n+j])
            yji = complex(yr[j, i], yr[j, n+i])
            if hasc
                yij += Yc[i, j]; yji += Yc[j, i]
            end
            cij = yij - conj(yji)
            if interaction
                tij = ph[i] * cij * conj(ph[j])
                tji = -conj(tij)
            else
                tij = (Ω[i] - Ω[j]) * ρ[i, j] + cij
                tji = (Ω[j] - Ω[i]) * ρ[j, i] - conj(cij)
            end
            wij = α * (-im * tij + damp[i, j] * ρ[i, j])
            iszero(β) || (wij += β * W[i, j])
            if i == j
                W[i, j] = wij + α * gain[i]
            else
                wji = α * (-im * tji + damp[j, i] * ρ[j, i])
                iszero(β) || (wji += β * W[j, i])
                W[i, j] = wij
                W[j, i] = wji
            end
        end
    end
end

function _density_rhs!(W, ρ, yr, Yc, damp, ph, Ω, gain, interaction::Bool, hasc::Bool, α, β)
    n = size(ρ, 1)
    backend = get_backend(W)
    _density_rhs_kernel!(backend)(W, ρ, yr, Yc, damp, ph, Ω, gain, interaction, hasc, ComplexF64(α), ComplexF64(β), n;
                                  ndrange=(n, n))
    _density_sync(backend)
    return W
end

# ---- the bare master equation (`drive_liouvillian(...; basis=:bare)`): N product states, Ω the subsystem frame,
# ph = e^{iΩt}. The operators act on the lab-frame density ρr, and the generator is accumulated as Z with
# dρr/dt = Z + Z† (Z = −i H ρr for the commutator, with ρ Hermitian).

@kernel function _phase_kernel!(ph, @Const(Ω), t)
    i = @index(Global, Linear)
    @inbounds ph[i] = cis(Ω[i] * t)
end

# ρr = D† ρh D (interaction) or ρh (lab), ρh = (ρ + ρ†)/2 the Hermitian part of ρ, and with `pack` also
# xr = [Re ρr | Im ρr] for the real operators. ρr is Hermitian to the bit, so an anti-Hermitian part of ρ (from the
# solver's rounding, or in the start state) never reaches the operators, and for a ρ that is Hermitian to the bit
# ρh = ρ. The interaction frame works in conjugate pairs, the item with i ≤ j writes (i, j) and (j, i). The lab frame
# has each item write its own entry from (ρ[i, j] + conj ρ[j, i])/2, which is the conjugate of what item (j, i) writes
# since the sum commutes, so its writes stay in order. The diagonal is real.
@kernel function _bare_in_kernel!(ρr, xr, @Const(ρ), @Const(ph), interaction::Bool, pack::Bool, n::Int)
    i, j = @index(Global, NTuple)
    @inbounds if !interaction
        z = i == j ? complex(real(ρ[i, i])) : (ρ[i, j] + conj(ρ[j, i])) / 2
        ρr[i, j] = z
        if pack
            xr[i, j] = real(z)
            xr[i, n+j] = imag(z)
        end
    elseif i <= j
        z = i == j ? complex(real(ρ[i, i])) : conj(ph[i]) * ((ρ[i, j] + conj(ρ[j, i])) / 2) * ph[j]
        ρr[i, j] = z
        ρr[j, i] = conj(z)
        if pack
            xr[i, j] = real(z)
            xr[i, n+j] = imag(z)
            xr[j, i] = real(z)
            xr[j, n+i] = -imag(z)
        end
    end
end

function _bare_density_in!(ph, ρr, xr, ρ, Ω, t, interaction::Bool, pack::Bool)
    n = size(ρ, 1)
    backend = get_backend(ρr)
    interaction && _phase_kernel!(backend)(ph, Ω, Float64(t); ndrange=n)
    _bare_in_kernel!(backend)(ρr, xr, ρ, ph, interaction, pack, n; ndrange=(n, n))
    _density_sync(backend)
    return ρr
end

# Z = c Y (overwrite) or Z + c Y, with Y = yr[:, 1:n] + i yr[:, n+1:2n] (a real operator on the packed block) or yc.
@kernel function _bare_acc_kernel!(Z, @Const(yr), @Const(yc), c, packed::Bool, overwrite::Bool, n::Int)
    i, j = @index(Global, NTuple)
    @inbounds begin
        y = packed ? complex(yr[i, j], yr[i, n+j]) : yc[i, j]
        Z[i, j] = overwrite ? c * y : Z[i, j] + c * y
    end
end

function _bare_accumulate!(Z, yr, yc, c, packed::Bool, overwrite::Bool)
    n = size(Z, 1)
    backend = get_backend(Z)
    _bare_acc_kernel!(backend)(Z, yr, yc, ComplexF64(c), packed, overwrite, n; ndrange=(n, n))
    _density_sync(backend)
    return Z
end

# X = A† − A (`sub`) or X = A†, with A = yr[:, 1:n] + i yr[:, n+1:2n] and X into xr = [Re X | Im X] (`packed`), or A = yc
# and X into xc. A collapse operator applies this to its first product with ρr (bare_liouvillian.jl).
@kernel function _bare_adj_kernel!(xc, xr, @Const(yr), @Const(yc), packed::Bool, sub::Bool, n::Int)
    i, j = @index(Global, NTuple)
    @inbounds begin
        aij = packed ? complex(yr[i, j], yr[i, n+j]) : yc[i, j]
        aji = packed ? complex(yr[j, i], yr[j, n+i]) : yc[j, i]
        x = sub ? conj(aji) - aij : conj(aji)
        if packed
            xr[i, j] = real(x)
            xr[i, n+j] = imag(x)
        else
            xc[i, j] = x
        end
    end
end

function _bare_adjoint!(xc, xr, yr, yc, packed::Bool, sub::Bool)
    n = packed ? size(yr, 1) : size(yc, 1)
    backend = get_backend(packed ? yr : yc)
    _bare_adj_kernel!(backend)(xc, xr, yr, yc, packed, sub, n; ndrange=(n, n))
    _density_sync(backend)
    return packed ? xr : xc
end

# W = α T + β W with T = Z + Z† (lab) or D (Z + Z†) D† + i (Ω_i − Ω_j) ρh (interaction, ρh the Hermitian part of
# ρ = ρ_I). β == 0 does not read W. T is formed in Hermitian pairs, bitwise. The work item with i ≤ j forms T[i, j] and
# writes conj(T[i, j]) as T[j, i], and the diagonal is real (in the interaction frame it is that of Z + Z†, the phases
# cancel). So with a real α the solver's state stays Hermitian to the bit in both frames. W may be ρ itself (w === v).
# The item reads ρ and W at (i, j) and (j, i) before it writes them, and no other item touches either entry. ρ is not
# marked @Const, since it may alias W.
@kernel function _bare_out_kernel!(W, @Const(Z), ρ, @Const(ph), @Const(Ω), interaction::Bool, α, β)
    i, j = @index(Global, NTuple)
    @inbounds if i <= j
        d = Z[i, j] + conj(Z[j, i])
        if i == j
            d = complex(real(d))
        elseif interaction
            d = ph[i] * d * conj(ph[j]) + im * (Ω[i] - Ω[j]) * ((ρ[i, j] + conj(ρ[j, i])) / 2)
        end
        wij = α * d
        iszero(β) || (wij += β * W[i, j])
        if i == j
            W[i, j] = wij
        else
            wji = α * conj(d)
            iszero(β) || (wji += β * W[j, i])
            W[i, j] = wij
            W[j, i] = wji
        end
    end
end

function _bare_density_out!(W, Z, ρ, ph, Ω, interaction::Bool, α, β)
    n = size(Z, 1)
    backend = get_backend(W)
    _bare_out_kernel!(backend)(W, Z, ρ, ph, Ω, interaction, ComplexF64(α), ComplexF64(β); ndrange=(n, n))
    _density_sync(backend)
    return W
end

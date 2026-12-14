# Elementwise passes of the dressed master equation (`drive_liouvillian`, QuantumToolbox extension), as
# KernelAbstractions kernels on `get_backend(ρ)`, so the host and the device share one source. The products between
# them stay BLAS/cuBLAS. Conventions of the extension: n states, Ω in rad/ns, ph = e^{iΩt}, ρ_I = D ρ D† with D = diag ph.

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
    KernelAbstractions.synchronize(backend)
    return xr
end

# W = α (−i T + damp ∘ ρ) + β W, with Y = (yr[:, 1:n] + i yr[:, n+1:2n]) (+ Yc) the drive applied to ρr, C = Y − Y†,
# T = D C D† (interaction) or (Ω_i − Ω_j) ρ + C (lab). One work item takes the pair (i, j), (j, i) for i ≤ j, so each
# Y entry is read once and C_ji = −conj C_ij comes free. β == 0 does not read W.
@kernel function _density_rhs_kernel!(W, @Const(ρ), @Const(yr), @Const(Yc), @Const(damp), @Const(ph), @Const(Ω),
                                      interaction::Bool, hasc::Bool, α, β, n::Int)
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
                W[i, j] = wij
            else
                wji = α * (-im * tji + damp[j, i] * ρ[j, i])
                iszero(β) || (wji += β * W[j, i])
                W[i, j] = wij
                W[j, i] = wji
            end
        end
    end
end

function _density_rhs!(W, ρ, yr, Yc, damp, ph, Ω, interaction::Bool, hasc::Bool, α, β)
    n = size(ρ, 1)
    backend = get_backend(W)
    _density_rhs_kernel!(backend)(W, ρ, yr, Yc, damp, ph, Ω, interaction, hasc, ComplexF64(α), ComplexF64(β), n;
                                  ndrange=(n, n))
    KernelAbstractions.synchronize(backend)
    return W
end

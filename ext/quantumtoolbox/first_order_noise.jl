# The error that rate tables add to a gate, to first order in the rates, for evolution_gradient (docstring in
# src/quantumtoolbox.jl).
#
# A collapse operator L takes a state ψ_c out of its path at the rate ⟨ψ_c|L†L|ψ_c⟩ − |⟨ψ_c|L|ψ_c⟩|². Averaged over all
# normalized ψ_c in the space of the m starts, with D = ψψ†, s = diag(D) and c = 1/(m(m + 1)), the operators
# √R_ij |i⟩⟨j| and √(2g_l) |l⟩⟨l| give
#     n(ψ) = Σ_ij R_ij [s_j/m − c(|D_ij|² + s_i s_j)] + Σ_l 2g_l [s_l/m − 2c s_l²].
# The integral of n over the evolution without noise is the added average gate infidelity. The cotangent y of the states
# then obeys dy/dt = −iH y − ∂n/∂ψ. The phases of a frame drop out of n, so it is the same in both frames.

struct FirstOrderNoise{A}
    rates::Matrix{Float64}                # R, zero diagonal
    both::Matrix{Float64}                 # R + Rᵀ
    linear::Vector{Float64}               # Σ_i R_il + 2g_l, the factor of s_l/m
    g::Vector{Float64}
    ψ::A                                  # work space for the states and for ψψ†
    D::Matrix{ComplexF64}
    dR::Matrix{Float64}                   # ∂J/∂R and ∂J/∂g so far
    dg::Vector{Float64}
end

function _first_order_noise(jumps, dephasing, ψ0)
    jumps === nothing && dephasing === nothing && return nothing
    n = size(ψ0.data, 1)
    _check_dressed_table(jumps, :jumps); _check_dressed_table(dephasing, :dephasing)
    R, damp = _rate_tables(jumps, dephasing, n)
    g = dephasing === nothing ? zeros(n) : Vector{Float64}(_real_rates(dephasing, "dephasing"))
    X = reshape(ψ0.data, n, :)
    X' * X ≈ I || throw(ArgumentError("jumps and dephasing average the error over the space of the start states, so these must be orthonormal"))
    return FirstOrderNoise(R, R .+ R', .-diag(damp) .+ 2 .* g, g, zeros(ComplexF64, size(ψ0.data)), zeros(ComplexF64, n, n), zeros(n, n), zeros(n))
end

# D and s for the states ψ, and the factors 1/m and c
function _spread!(noise::FirstOrderNoise, ψ)
    m = size(ψ, 2)
    mul!(noise.D, ψ, ψ')
    return real.(diag(noise.D)), 1 / m, 1 / (m * (m + 1))
end

# dy .-= scale ∂n/∂ψ
function _subtract_noise!(dy, noise::FirstOrderNoise, ψ, scale)
    s, a, c = _spread!(noise, ψ)
    ν = a .* noise.linear .- c .* (noise.both * s) .- 8c .* noise.g .* s
    noise.D .*= noise.both
    mul!(dy, noise.D, ψ, 2c * scale, true)
    dy .-= (2 * scale) .* ν .* ψ
    return dy
end

# n(ψ), and w times its derivatives along the rates added to the sums
function _add_noise!(noise::FirstOrderNoise, ψ, w)
    s, a, c = _spread!(noise, ψ)
    along = a .* s' .- c .* (abs2.(noise.D) .+ s .* s')
    along[diagind(along)] .= 0
    alongg = 2 .* (a .* s .- 2c .* s .^ 2)
    noise.dR .+= w .* along; noise.dg .+= w .* alongg
    return dot(noise.rates, along) + dot(noise.g, alongg)
end
_total(noise::FirstOrderNoise) = dot(noise.rates, noise.dR) + dot(noise.g, noise.dg)
const FIRST_ORDER = 0.1                    # the second order is about the square

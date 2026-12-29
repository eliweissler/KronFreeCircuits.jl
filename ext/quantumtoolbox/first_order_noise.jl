# The error that rate tables add to a gate, to first order in the rates, for evolution_gradient (docstring in
# src/timeevolution/quantumtoolbox.jl).
#
# A collapse operator L takes a state ψ_c out of its path at the rate ⟨ψ_c|L†L|ψ_c⟩ − |⟨ψ_c|L|ψ_c⟩|². Averaged over all
# normalized ψ_c in the space of the m starts, with D = ψψ†, s = diag(D) and c = 1/(m(m + 1)), the operators
# √R_ij |i⟩⟨j| and √(2g_l) |l⟩⟨l| give
#     n(ψ) = Σ_ij R_ij [s_j/m − c(|D_ij|² + s_i s_j)] + Σ_l 2g_l [s_l/m − 2c s_l²].
# The integral of n over the evolution without noise is the added average gate infidelity. The cotangent y of the states
# then obeys dy/dt = −iH y − ∂n/∂ψ. The phases of a frame drop out of n, so it is the same in both frames.
#
# D has rank m, so for a narrow stack it is never formed. With z_ab = conj(ψ_a) ∘ ψ_b for the states a and b, and B = R + Rᵀ,
#     [(B∘D) ψ]_b = Σ_a ψ_a ∘ (B z_ab),    B s = Σ_a B z_aa,    |D_ij|² = Re Σ_ab conj(z_ab,i) z_ab,j.
# As Re z_ab is symmetric in a and b and Im z_ab is antisymmetric, the m² real columns Q_ab = Re z_ab − Im z_ab have it all,
#     |D|² = Q Qᵀ entry by entry,    z_ab = [(1 − i) Q_ab + (1 + i) Q_ba]/2,    Q_aa = z_aa.
# They cost one real product and one update of rank m². A wide stack is cheaper through D itself.

struct FirstOrderNoise{M,V,A,T,C}
    rates::M                              # R, zero diagonal
    both::M                               # R + Rᵀ
    linear::V                             # Σ_i R_il + 2g_l, the factor of s_l/m
    g::V
    ψ::A                                  # work space for the states
    Q::T                                  # Q[:, a, b] = Q_ab, empty for a wide stack
    BQ::T
    D::C                                  # ψψ†, empty for a narrow stack
    squares::M                            # Σ w (|D|² + s sᵀ) over the points so far
    s::V                                  # Σ w s and Σ w s²
    s²::V
end
const NARROW = 6                          # states, timed on 9 to 300 levels
_narrow(noise::FirstOrderNoise) = isempty(noise.D)

function _first_order_noise(jumps, dephasing, ψ0, on=Array)
    jumps === nothing && dephasing === nothing && return nothing
    n = size(ψ0.data, 1)
    _check_dressed_table(jumps, :jumps); _check_dressed_table(dephasing, :dephasing)
    R, damp = _rate_tables(jumps, dephasing, n)
    g = dephasing === nothing ? zeros(n) : Vector{Float64}(_real_rates(dephasing, "dephasing"))
    X = reshape(Array(ψ0.data), n, :); m = size(X, 2); narrow = m <= NARROW
    X' * X ≈ I || throw(ArgumentError("jumps and dephasing average the error over the space of the start states, so these must be orthonormal"))
    Q = zeros(n, narrow ? m : 0, narrow ? m : 0); d = narrow ? 0 : n
    return FirstOrderNoise(map(x -> adapt(on, x), (R, R .+ R', .-diag(damp) .+ 2 .* g, g, zeros(ComplexF64, size(ψ0.data)), Q, copy(Q),
                                                   zeros(ComplexF64, d, d), zeros(n, n), zeros(n), zeros(n)))...)
end
_stack_factors(ψ) = (m = size(ψ, 2); (1 / m, 1 / (m * (m + 1))))         # 1/m and c

# The columns Q_ab of each point, where ψ is n×m or n×m×K for K points
function _pairs!(Q, ψ)
    n, m = size(ψ, 1), size(ψ, 2)
    Q .= _pair.(reshape(ψ, n, m, 1, :), reshape(ψ, n, 1, m, :))
    return Q
end
_pair(a, b) = (z = conj(a) * b; real(z) - imag(z))
_columns(Q) = reshape(Q, size(Q, 1), :)
_diagonal_sum(Q) = vec(sum(view(_columns(Q), :, 1:size(Q, 2)+1:size(Q, 2)^2); dims=2))      # Σ_a Q_aa

# dy .-= scale ∂n/∂ψ
function _subtract_noise!(dy, noise::FirstOrderNoise, ψ, scale)
    a, c = _stack_factors(ψ)
    if _narrow(noise)
        Q, BQ = _pairs!(noise.Q, ψ), noise.BQ
        mul!(_columns(BQ), noise.both, _columns(Q))
        s, Bs = _diagonal_sum(Q), _diagonal_sum(BQ)
        for a in axes(ψ, 2)
            dy .+= (c * scale) .* ((1 - im) .* view(BQ, :, a, :) .+ (1 + im) .* view(BQ, :, :, a)) .* view(ψ, :, a)
        end
    else
        D = mul!(noise.D, ψ, ψ'); s = real.(diag(D)); Bs = noise.both * s
        D .*= noise.both
        mul!(dy, D, ψ, 2c * scale, true)
    end
    ν = a .* noise.linear .- c .* Bs .- 8c .* noise.g .* s
    dy .-= (2 * scale) .* ν .* ψ
    return dy
end

# n(ψ)
function _noise_rate(noise::FirstOrderNoise, ψ)
    a, c = _stack_factors(ψ); D = ψ * ψ'; s = real.(diag(D))
    return dot(noise.rates, a .* s' .- c .* (abs2.(D) .+ s .* s')) + dot(noise.g, 2 .* (a .* s .- 2c .* s .^ 2))
end

# The states at K points, n×m×K, with the weights w, added to the sums that the derivatives along the rates need
function _add_noise!(noise::FirstOrderNoise, ψ, w)
    n, m = size(noise.ψ, 1), size(noise.ψ, 2); ψ = reshape(ψ, n, m, :); K = size(ψ, 3)
    s = reshape(sum(abs2, ψ; dims=2), n, K); wᵀ = copyto!(similar(noise.s, 1, K), w)
    if _narrow(noise)
        weighed(A) = reshape(reshape(A, :, K) .* sqrt.(wᵀ), n, :)
        columns = hcat(weighed(_pairs!(similar(s, n, m, m, K), ψ)), weighed(s))
        mul!(noise.squares, columns, transpose(columns), true, true)
    else
        for k in 1:K
            D = mul!(noise.D, view(ψ, :, :, k), view(ψ, :, :, k)')
            noise.squares .+= w[k] .* (abs2.(D) .+ view(s, :, k) .* view(s, :, k)')
        end
    end
    noise.s .+= vec(sum(s .* wᵀ; dims=2)); noise.s² .+= vec(sum(s .^ 2 .* wᵀ; dims=2))
    return nothing
end

# ∂J/∂R and ∂J/∂g from the sums, and the noise part of J. It is linear in the rates, so it is their product with these
function _rate_derivatives(noise::FirstOrderNoise)
    a, c = _stack_factors(noise.ψ)
    dR = a .* noise.s' .- c .* noise.squares
    dR[diagind(dR)] .= 0
    dg = 2 .* (a .* noise.s .- 2c .* noise.s²)
    return dR, dg, dot(noise.rates, dR) + dot(noise.g, dg)
end

# A size for y when the loss gives none, T times the largest source over the states at the steps of the forward solve. One time
# would not do, since the source is zero for a state that has no loss
_source_size(noise::FirstOrderNoise, states, T) = T * maximum(ψ -> norm(_subtract_noise!(zero(ψ), noise, ψ, 1.0)), states)

const FIRST_ORDER = 0.1                    # the second order is about the square

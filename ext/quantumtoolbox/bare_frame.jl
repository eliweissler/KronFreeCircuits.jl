# ---- the bare interaction frame: that of the individual subsystems. The frequency of a product state is the sum over
# the axes of a per-axis frequency, Ω[i₁, i₂, …] = Σ_a ω_a[i_a], so the frame separates over the children. Whatever
# of H0 it does not hold (the couplings, their diagonal included, and the off-diagonal part of a raw axis's own terms)
# stays in the interaction Hamiltonian as a static term (`InteractionApply` applies 2π(H0 − E₀) − diag Ω).

# The per-axis frequencies (rad/ns) of `node`'s product basis, one vector per child in axis order, each shifted so
# that its minimum is zero. A node or given child contributes its kept energies. A raw basis axis contributes the
# diagonal of the part of `H0` that acts on that axis alone, the single-factor terms on it, fused or not. `H0` is
# `node`'s operator, passed when the caller has it already.
function _axis_frequencies(sys::System, node::Node, H0::KronFreeOperator=operator(sys, node))
    mn = materialized(sys, node)
    ωs = Vector{Vector{Float64}}(undef, length(mn.children))
    for (a, ch) in enumerate(mn.children)
        e = ch isa MaterializedNode ? Vector{Float64}(ch.energies) : _single_axis_diagonal(H0, a)
        length(e) == H0.dims[a] ||
            error("axis $a of the node's operator has $(H0.dims[a]) states but its child gives $(length(e)) frequencies")
        ωs[a] = 2π .* (e .- minimum(e))
    end
    return ωs
end

# The real diagonal of the terms of `H` with a single factor, on axis `a`: those fused into `H.diag` and those kept in
# the contraction sum (a single-axis matrix that is not a `DiagonalOp` contributes its diagonal too).
function _single_axis_diagonal(H::KronFreeOperator, a::Int)
    d = zeros(H.dims[a])
    for t in H.diagterms
        length(t.factors) == 1 && first(only(t.factors)) == a && (d .+= real.(t.coeff .* diagonal(only(t.factors)[2])))
    end
    for t in H.terms
        length(t.factors) == 1 && first(only(t.factors)) == a && (d .+= real.(t.coeff .* diagonal(only(t.factors)[2])))
    end
    return d
end

# The Kronecker sum of the per-axis frequencies, axis 1 fastest: Ω[i₁ + n₁ (i₂ − 1) + …] = Σ_a ωs[a][i_a].
function _bare_frequencies(ωs::AbstractVector{<:AbstractVector{<:Real}})
    Ω = [0.0]
    for ω in ωs
        Ω = vec(Ω .+ transpose(ω))
    end
    return Ω
end

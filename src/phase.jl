"""
    fix_phases!(V, convention, mask, reference)

Fix the global phase of each column of `V` in place and return `V`.
`:positive_sector` makes the largest-modulus entry among `mask` real and positive
(falling back to the global largest entry, with a warning, if the column has no weight on `mask`).
`:follow` makes the overlap with the matching `reference` column real and positive.
On real `V` both reduce to signs. The peak entry is made positive, and the column is multiplied by the
sign of the real part of the overlap (`+1` when it is zero), so real vectors stay real. `reference` may be of either
element type.
"""
function fix_phases!(V::AbstractMatrix, convention::Symbol, mask::AbstractVector{Bool}, reference)
    if convention === :positive_sector
        length(mask) == size(V, 1) ||
            throw(ArgumentError("mask has length $(length(mask)) but vectors have $(size(V, 1)) rows"))
        sector = findall(mask)
        for j in axes(V, 2)
            col = view(V, :, j)
            istar, fellback = _sector_peak(col, sector)
            fellback && @warn "fix_phases!: column $j has no weight on the phase mask; using its largest entry"
            col .*= _unphase(eltype(V), col[istar])
        end
    elseif convention === :follow
        reference === nothing && throw(ArgumentError("phase convention :follow needs a reference"))
        for j in axes(V, 2)
            col = view(V, :, j)
            col .*= _unphase(eltype(V), dot(view(reference, :, j), col))
        end
    else
        throw(ArgumentError("unknown phase convention :$convention"))
    end
    return V
end

# The unit factor that makes the amplitude `x` of a vector of element type `T` real and nonnegative: on real vectors the
# sign of `real(x)` (`+1` at zero), on complex ones `exp(-i angle(x))`.
_unphase(::Type{<:Real}, x::Number) = real(x) < 0 ? -1.0 : 1.0
_unphase(::Type{<:Complex}, x::Number) = exp(-im * angle(x))

# The index of the largest-modulus entry of `col` among `sector`, and whether it fell back to the
# global largest entry because `col` has no weight on `sector`.
function _sector_peak(col::AbstractVector, sector::AbstractVector{Int})
    istar = isempty(sector) ? 0 : sector[argmax(abs.(col[sector]))]
    (istar == 0 || abs(col[istar]) < 1e-14) && return argmax(abs.(col)), true
    return istar, false
end

# Σ_{i₁…iₙ} X[i₁, …, iₙ, :] rows[1][i₁] ⋯ rows[n][iₙ] (no conjugation), axis 1 fastest: one
# contraction per axis, never forming the product of the rows.
function _contract_rows(X::AbstractArray, rows)
    Y = vec(X)
    for r in rows
        Y = transpose(reshape(Y, length(r), :)) * r
    end
    return Y
end

# The exact full-space amplitude at the joint peak of component `comp = (a*, b*, …)` of `C`, a kept vector of a branch
# node reshaped to the node's `dims`, that is Σ C[a, b, …] amps[1][a*, a] amps[2][b*, b] ⋯. For a node child
# `amps[k][p, i]` is the amplitude of its kept state `i` at the peak point of its kept state `p`, and for a basis child
# `amps[k]` is the identity. The branch rule of `:positive_sector` makes this amplitude real and positive for the
# dominant component (`_sector_peak`). A phase change of a child state cancels between `C` and `amps`, so the rule does
# not depend on the phase conventions of the children.
function _joint_peak_amplitude(C::AbstractArray{<:Number}, amps::AbstractVector{<:AbstractMatrix}, comp::Int)
    ci = CartesianIndices(C)[comp]
    return ComplexF64(_contract_rows(C, [view(amps[a], ci[a], :) for a in 1:ndims(C)])[1])
end

# The amplitude the dominant product component alone contributes at its joint peak,
# |C[comp]| ∏_a |amps[a][a*, a*]| (1 on a basis child's axis); |α| divided by it is near 1 for a
# weakly hybridized state.
function _peak_denominator(C::AbstractArray{<:Number}, amps::AbstractVector{<:AbstractMatrix}, comp::Int)
    ci = CartesianIndices(C)[comp]
    return abs(C[comp]) * prod(abs(amps[a][ci[a], ci[a]]) for a in 1:ndims(C))
end

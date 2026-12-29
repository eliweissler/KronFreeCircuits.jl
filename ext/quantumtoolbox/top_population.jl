# The population in the highest quarter of the kept states (docstring in src/timeevolution/quantumtoolbox.jl), the sign
# that a node keeps too few of them. The last few states alone can miss it, since a drive may not couple to them by
# symmetry.

const TOP_POPULATION = 1e-4                                                # evolution_gradient warns above this

function top_population(sys::System, ψ::QuantumObject, node::Node=sys.root.node; density=nothing)
    _check_node(sys, node)
    TimeEvolution._check_density_kw(density)
    _check_state_type(ψ, "top_population")
    n = size(ψ.data, 1); E = energies(sys, node)
    n <= length(E) || throw(DimensionMismatch("top_population takes states on the $(length(E)) kept dressed states, " *
                                              "got $n rows. `to_dressed` converts a state of the bare basis"))
    if isoper(ψ) && size(ψ.data, 2) == n && density === nothing
        throw(ArgumentError("top_population: an Operator of size $n×$n may be a density or $n kets. Pass density=true or density=false"))
    end
    top = _top_states(E[1:n]); data = Array(ψ.data)
    return density === true ? sum(real(data[i, i]) for i in top) : _top_population(data, top)
end
top_population(sys::System, states::AbstractVector{<:QuantumObject}, node::Node=sys.root.node; kwargs...) =
    maximum(ψ -> top_population(sys, ψ, node; kwargs...), states)

_top_states(E) = partialsortperm(E, 1:max(1, length(E) ÷ 4); rev=true)
_top_population(ψ, top) = maximum(_top_populations(ψ, top))
# of each ket, at each point along the last dimension. A check of the indices would wait for a device.
_top_populations(ψ, top) = sum(abs2, @inbounds(view(ψ, top, :, :)); dims=1)

# `KronFreeCircuits.Experimental.dmrg_levels`: the lowest levels of an MPO by ITensorMPS's DMRG, ground state first, then
# each excited state with the earlier ones as overlap penalties. A thin wrapper: the MPO and its sites are the caller's.
# `KronFreeCircuits.Experimental.tree_mpo`: a materialized node's operator as an MPO, one site per child.
module KronFreeCircuitsITensorMPSExt

using KronFreeCircuits
using ITensorMPS: ITensorMPS, MPO, MPS, OpSum, Sweeps, dmrg, inner, random_mps, siteinds
using ITensors: Index, dim
using LinearAlgebra: I
import KronFreeCircuits.Experimental: dmrg_levels, tree_mpo

# The start of level `k` from `init`: nothing (random), an MPS, state names, or a function of `k` returning one of these.
function _start(init, k::Int, H::MPO)
    s = init isa Function ? init(k) : init
    s === nothing && return random_mps(siteinds(first, H; plev=0); linkdims=10)
    s isa MPS && return s
    return MPS(siteinds(first, H; plev=0), s)
end

function dmrg_levels(H::MPO; nlevels::Integer=1, weight::Union{Nothing,Real}=nothing, init=nothing,
                     sweeps::Union{Nothing,Sweeps}=nothing, observer=nothing, kwargs...)
    observer === nothing || observer isa Function || throw(ArgumentError(
        "observer must be a function k -> observer (got a $(typeof(observer))): an observer keeps the energies it has " *
        "seen, and one shared by the levels would stop the excited solves early"))
    nlevels >= 1 || throw(ArgumentError("nlevels must be at least 1, got $nlevels"))
    if nlevels > 1
        weight === nothing && throw(ArgumentError(
            "dmrg_levels needs `weight` for nlevels > 1: the penalty on overlapping the states already found, larger " *
            "than the gaps to the states it should not fall back to and on the scale of H (see its docstring)"))
        weight > 0 && isfinite(weight) || throw(ArgumentError("weight must be positive and finite, got $weight"))
    end
    states, observers = MPS[], Any[]
    for k in 1:nlevels
        ψ0 = _start(init, k, H)
        obs = observer === nothing ? nothing : observer(k)
        push!(observers, obs)
        kw = obs === nothing ? kwargs : (; kwargs..., observer=obs)
        sw = sweeps === nothing ? () : (sweeps,)
        _, ψ = k == 1 ? dmrg(H, ψ0, sw...; kw...) : dmrg(H, states, ψ0, sw...; weight, kw...)
        push!(states, ψ)
    end
    # energies and variances of the states themselves (dmrg's returned energy at k > 1 includes the penalty)
    norms = [real(inner(ψ, ψ)) for ψ in states]
    energies = [real(inner(ψ', H, ψ)) / n for (ψ, n) in zip(states, norms)]
    variances = [real(inner(H, ψ, H, ψ)) / n - E^2 for (ψ, n, E) in zip(states, norms, energies)]
    overlaps = [i == j ? 0.0 : abs(inner(states[i], states[j])) / sqrt(norms[i] * norms[j]) for i in 1:nlevels, j in 1:nlevels]
    return (; energies, states, variances, overlaps, observers)
end

# Each term of the node's operator, `coeff ⊗_a M_a`, as an OpSum entry of dense site matrices. The diagonal terms (the
# children's energies, and the constant as a term with no factors) are kept by the operator in `diagterms`, the others
# in `terms`.
function tree_mpo(sys::KronFreeCircuits.System, node::KronFreeCircuits.Node=sys.root.node; sites=nothing)
    H = KronFreeCircuits.operator(sys, node)
    dims = H.dims
    sites = sites === nothing ? [Index(d, "Site,n=$a") for (a, d) in enumerate(dims)] : sites
    length(sites) == length(dims) && all(dim.(sites) .== dims) || throw(DimensionMismatch(
        "tree_mpo: the sites have dimensions $(dim.(sites)), the children of the node $(dims)"))
    os = OpSum()
    add!(coeff, factors) = iszero(coeff) || (os += (coeff, Iterators.flatten((KronFreeCircuits.dense(op), a)
                                                                             for (a, op) in factors)...))
    for t in H.diagterms
        isempty(t.factors) ? (iszero(t.coeff) || (os += (t.coeff, Matrix(1.0I, dims[1], dims[1]), 1))) :
                             add!(t.coeff, t.factors)
    end
    for t in H.terms
        add!(t.coeff, [(a, op) for (a, op, _) in t.factors])
    end
    return (; H=MPO(os, sites), sites)
end

end # module

# Spike, experiment 2: general frames x = S y (any invertible S, columns normalized; no mode of this circuit is
# compact, so every invertible S is admissible) in which the junction cosines spread over several coordinates,
# cos(Σ_k S_bk y_k + θ_b), with leaves built either bare or from the mean-field states of the solutions within 0.5 GHz
# of the lowest (the KITE recipe: union of the solutions' states, `augment`).
# Every mode is on a Fock basis (the junction-carrying ones with more levels): a grid would have to follow the frame.

include(joinpath(@__DIR__, "frame.jl"))
include(joinpath(@__DIR__, "compare.jl"))
using Logging
global_logger(ConsoleLogger(stderr, Logging.Error))

const GNFOCK = Dict(:q1 => 60, :q2 => 60, :c => 60, :f1 => 40, :f2 => 30, :f3 => 30)

"The general frame of the 36 parameters `p` (S = I + reshape(p, 6, 6), columns normalized), applied to local coordinates."
function gframe(p)
    S = Matrix{Float64}(I, 6, 6) .+ reshape(p, 6, 6)
    S ./= norm.(eachcol(S))'
    Si = inv(S)
    EC, EL = Si * LC.EC * Si', S' * LC.EL * S
    EC, EL = (EC + EC') / 2, (EL + EL') / 2
    σ = (8 .* diag(EC) ./ diag(EL)) .^ (1 / 4) ./ sqrt(2)
    return (; S, EC, EL, σ, names=LC.names)
end

"The parameters of a junction-preserving frame (frame.jl's 18) as a general frame's 36."
function general_params(p18)
    B = frame(p18)
    S = copy(B.S)
    # gframe normalizes every column; the junction columns of a junction-preserving S have norm ≥ 1, and their scale is
    # a gauge here too (the Fock basis follows σ), so normalizing them changes the coordinates, not the physics
    return vec(S - I)
end

"Terms in the frame: junction b's cosine on every mode k with S_bk ≠ 0, as a product of expiphi(S_bk) factors."
gterms(B) = hamiltonian_terms(B.names, B.EC, B.EL, Dict(:q1 => B.S[1, :], :q2 => B.S[2, :], :c => B.S[3, :]);
                              cosfactor=(b, μ, s) -> Factor(B.names[μ], expiphi(s * Dict(:q1 => B.S[1, :], :q2 => B.S[2, :], :c => B.S[3, :])[b][μ])))

"Leaf nodes of the frame, one per mode, keeping `k1j` (junction-carrying modes q1, q2, c) or `k1f` states."
function gleaves(B; k1j=24, k1f=16)
    Dict(m => Node([m => FockBasis(GNFOCK[m]; phi_zpf=B.σ[i])]; solver=Dense(), compute=(m in (:q1, :q2, :c) ? k1j : k1f),
                   keep=lowest(m in (:q1, :q2, :c) ? k1j : k1f)) for (i, m) in enumerate(B.names))
end

"The benchmark's binary tree over `leaves`: pairs (c, f1), (q1, f3), (q2, f2) keeping k2, M keeping kM, root."
function gtree(leaves; k2=60, kM=120, compute=8, dense=false)
    solver(d) = dense || d <= 4000 ? Dense() : LOBPCG(; tol=1e-7, maxiter=3000, guard=4)
    kept(n::Node) = n.compute
    pair(a, b) = (d = kept(leaves[a]) * kept(leaves[b]); k = min(k2, d);
                  Node([leaves[a], leaves[b]]; solver=solver(d), compute=k, keep=lowest(k)))
    P1, P2, P3 = pair(:c, :f1), pair(:q1, :f3), pair(:q2, :f2)
    M = Node([P1, P2]; solver=solver(P1.compute * P2.compute), compute=kM, keep=lowest(kM))
    return Node([M, P3]; solver=solver(kM * P3.compute), compute, keep=lowest(compute))
end

"""
Mean-field leaves: the solutions of the six leaves under one parent at θ, those within `window` of the lowest (at most
`maxsol`), and for each leaf the union of each solution's lowest states, as many as the leaf keeps; `augment` presents
each leaf through it. Returns the `AugmentedChild`ren and the number of solutions used.
"""
function mf_leaves(leaves, B, terms, θ; window=0.5, maxsol=4, starts=nothing)
    parent = Node([leaves[m] for m in B.names]; solver=Dense(), compute=1, keep=lowest(1))
    bares = IdDict{Node,KronFreeCircuits.MaterializedNode}(ch => KronFreeCircuits.bare_child(parent, terms, θ, ch)
                                                           for ch in parent.children)
    st = starts === nothing ? Any[nothing; [Dict(:q1 => a, :q2 => b) for a in (0.0, π, -π) for b in (0.0, π, -π)]] : starts
    sols = KronFreeCircuits.mean_field_solutions(parent, terms, θ; starts=st, bare=bares, tol=1e-10, maxiter=400)
    used = first([i for i in eachindex(sols) if sols[i].energy - sols[1].energy <= window], maxsol)
    aug = KronFreeCircuits.AugmentedChild[]
    for ch in parent.children
        m = ch.compute
        sources = KronFreeCircuits.BasisSource[]
        for i in used
            s = sols[i].children[ch].solved
            k = min(m, size(s.vectors, 2))
            push!(sources, KronFreeCircuits.BasisSource("solution $i", s.vectors[:, 1:k], s.energies[1:k]))
        end
        U, rep = KronFreeCircuits.union_basis(sources; m, allow_fewer=true)
        push!(aug, KronFreeCircuits.augment(parent, terms, θ, ch, bares[ch], U, rep))
    end
    return aug, length(used), sols[1].energy
end

"Lowest eight levels of the tree in frame `B` at coupler flux `fc`, leaves bare or mean-field."
function glevels(B; fc, meanfield, k1j=24, k1f=16, k2=60, kM=120, dense=false)
    terms = gterms(B)
    leaves = gleaves(B; k1j, k1f)
    root = gtree(leaves; k2, kM, dense)
    θ = θ_at(fc)
    if meanfield
        aug, nsol, Ep = mf_leaves(leaves, B, terms, θ)
        return energies(materialize(root, terms, θ; augmented=aug))[1:8], nsol, Ep
    end
    return energies(materialize(root, terms, θ))[1:8], 0, NaN
end

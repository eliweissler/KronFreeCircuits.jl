# Spike (not part of the benchmark): does optimizing the coordinate frame on the mean-field product energy, as for
# the KITE (bench_archive/kite_meanfield), help the Hensel two-fluxonium trees?
#
# Frames keep every junction cosine single-mode: in the local coordinates x of circuit.jl (q1, q2, c junction phases;
# f1, f2, f3 frame modes), x = S y with S = [I 0; A R]: the junction coordinates stay, the frame modes shear onto the
# junctions (A, 3×3) and mix among themselves (R = I + B, 3×3). The shear of circuit.jl (f2, f3 onto the junctions) is
# one such frame. E_C' = S⁻¹ E_C S⁻ᵀ, E_L' = Sᵀ E_L S, as in `sheared_coordinates`.

using KronFreeCircuits, LinearAlgebra, Printf
const ON = Array
include(joinpath(@__DIR__, "..", "circuit.jl"))
const GRID = PhaseGrid(-3π, 3π, 181; order=8)

# FRAME_NORMALIZE=1: unit-norm frame columns of S (the columns of R), removing the three directions that only rescale a
# frame mode. The junction columns cannot be normalized: their junction block is the identity (unit cosine coefficients).
const NORMALIZE = Ref(get(ENV, "FRAME_NORMALIZE", "0") == "1")

"The frame of the 18 parameters `p`: A = p[1:9], R = I + p[10:18] (column-major 3×3), R's columns unit-norm under NORMALIZE."
function frame(p)
    S = Matrix{Float64}(I, 6, 6)
    S[4:6, 1:3] = reshape(p[1:9], 3, 3)
    R = Matrix{Float64}(I, 3, 3) .+ reshape(p[10:18], 3, 3)
    NORMALIZE[] && (R ./= norm.(eachcol(R))')   # a frame column's scale only rescales its Fock basis: fix it to 1
    S[4:6, 4:6] = R
    Si = inv(S)
    EC, EL = Si * LC.EC * Si', S' * LC.EL * S
    EC, EL = (EC + EC') / 2, (EL + EL') / 2
    σ = (8 .* diag(EC) ./ diag(EL)) .^ (1 / 4) ./ sqrt(2)
    return (; S, EC, EL, σ, names=LC.names)
end

"The parameters of circuit.jl's shear of `frames` (A only, B = 0)."
function shear_params(frames=(:f2, :f3))
    B = sheared_coordinates(frames)
    return vcat(vec(B.S[4:6, 1:3]), zeros(9))
end

"Single-mode leaves (fluxonium grids, Fock bases with the frame's zero-point spreads) under one parent."
function mf_parent(B; nfock=20, nc=30)
    leaf(m) = m in (:q1, :q2) ? Node([m => GRID]; solver=Dense(), compute=4, keep=lowest(4)) :
              Node([m => FockBasis(m === :c ? nc : nfock; phi_zpf=B.σ[findfirst(==(m), B.names)])]; solver=Dense(),
                   compute=4, keep=lowest(4))
    return Node([leaf(m) for m in B.names]; solver=Dense(), compute=1, keep=lowest(1))
end

# Starts: delocalized, and each fluxonium displaced to 0 or ±π (its two wells at half flux are near ±π... and 0 is a
# barrier start), every other mode undisplaced.
const STARTS = Any[nothing; [Dict(:q1 => a, :q2 => b) for a in (0.0, π, -π) for b in (0.0, π, -π)]]

"Lowest mean-field product energy of the frame `B` at coupler flux `fc`, and all distinct solutions."
function product_energy_of(B; fc=0.3, starts=STARTS)
    sols = mean_field_solutions(mf_parent(B), local_terms(B), θ_at(fc); starts, tol=1e-10, maxiter=400)
    return sols[1].energy, sols
end

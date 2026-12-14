# Spike, experiment 1: optimize the junction-preserving frame (frame.jl, unit-norm frame columns) on a tree-aware
# objective: the sum of the lowest eight levels of a small binary tree (k1 40/20, k2 30, kM 60, every node Dense) at
# Φ_c = 0.3. The tree's levels are eigenvalues of H projected on its kept space, so their sum bounds the exact sum from
# above (Ky Fan) and lowering it means the kept space holds more of the low spectrum. Then score the optimum with the
# benchmark tree (compare.jl).
#
#   julia --project=bench/hensel_two_fluxonia/frame_opt -t 8 bench/hensel_two_fluxonia/frame_opt/tree_objective.jl

ENV["FRAME_NORMALIZE"] = "1"
include(joinpath(@__DIR__, "frame.jl"))
include(joinpath(@__DIR__, "compare.jl"))
using Optim, Logging
global_logger(ConsoleLogger(stderr, Logging.Error))
BLAS.set_num_threads(1)

"The benchmark's binary tree with every node Dense (small settings only)."
function small_tree(B; k1q=40, k1f=20, k2=30, kM=60, compute=8)
    idx = Dict(name => i for (i, name) in enumerate(B.names))
    leaf(m) = m in (:q1, :q2) ? Node([m => GRID]; solver=Dense(), compute=k1q, keep=lowest(k1q)) :
              Node([m => FockBasis(NFOCK[m]; phi_zpf=B.σ[idx[m]])]; solver=Dense(), compute=min(k1f, NFOCK[m]),
                   keep=lowest(min(k1f, NFOCK[m])))
    pair(a, b) = Node([leaf(a), leaf(b)]; solver=Dense(), compute=k2, keep=lowest(k2))
    M = Node([pair(:c, :f1), pair(:q1, :f3)]; solver=Dense(), compute=kM, keep=lowest(kM))
    return Node([M, pair(:q2, :f2)]; solver=Dense(), compute, keep=lowest(compute))
end

F(p) = (B = frame(p); sum(energies(materialize(small_tree(B), local_terms(B), θ_at(0.3)))[1:8]))
function grad!(g, p; h=1e-5)
    f0 = F(p)
    Threads.@threads for i in eachindex(p)
        q = copy(p); q[i] += h
        g[i] = (F(q) - f0) / h
    end
    return g
end

t = @elapsed F(shear_params())
@printf("one evaluation: %.2f s (with compilation)\n", t)
opt = Dict{String,Vector{Float64}}()
for (name, p0) in (("from shear f2,f3", shear_params()), ("from unsheared", zeros(18)))
    t = @elapsed res = optimize(F, grad!, p0, LBFGS(), Optim.Options(; iterations=150, g_tol=1e-6, f_reltol=1e-12))
    p = Optim.minimizer(res)
    @printf("%s: sum of 8 lowest %.6f -> %.6f GHz in %d iterations, %.0f s (converged %s)\n", name, F(p0),
            Optim.minimum(res), Optim.iterations(res), t, Optim.converged(res))
    B = frame(p)
    println("   frame rows f1, f2, f3 (q1 q2 c | f1 f2 f3): ", join([join(@sprintf("%.3f", x) for x in r) * "" for r in eachrow(B.S[4:6, :])], "  |  "))
    opt[name] = p
end
open(io -> JSON3.write(io, opt), joinpath(@__DIR__, "optimum_tree.json"), "w")

println("\nbenchmark binary tree (k1 40/20, k2 60): worst transition error vs converged reference (kHz), warm s per point")
rows = [(name, kM -> binary_root(; grid=GRID, nfock=NFOCK, k1q=40, k1f=20, k2=60, kM, compute=8, B=B), local_terms(B))
        for (name, B) in (("shear f2,f3 (benchmark)", frame(shear_params())),
                          ("tree-optimized from shear", frame(opt["from shear f2,f3"])),
                          ("tree-optimized from unsheared", frame(opt["from unsheared"])))]
score(rows)

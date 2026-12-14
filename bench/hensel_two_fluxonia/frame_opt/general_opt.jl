# Spike, experiment 2 driver: optimize a general frame (general.jl) on the tree-aware objective with mean-field leaves
# (sum of the lowest eight levels of the small all-Dense binary tree, k1 24/16, k2 30, kM 60, at Φ_c = 0.3), from the
# shear frame and from the product-energy optimum of experiment 0 (optimum.json), then score: the same tree family
# (k1 24/16, k2 30) at kM 30, 60, 120, every transition among the lowest eight levels at the six fluxes against the
# converged reference, bare and mean-field leaves, shear frame against the optima.
#
#   julia --project=bench/hensel_two_fluxonia/frame_opt -t 8 bench/hensel_two_fluxonia/frame_opt/general_opt.jl

include(joinpath(@__DIR__, "general.jl"))
using Optim
BLAS.set_num_threads(1)

const ITERS = parse(Int, get(ENV, "GENERAL_ITERS", "60"))
G(p) = sum(glevels(gframe(p); fc=0.3, meanfield=true, k2=30, kM=60, dense=true)[1])
function grad!(g, p; h=1e-5)
    f0 = G(p)
    Threads.@threads for i in eachindex(p)
        q = copy(p); q[i] += h
        g[i] = (G(q) - f0) / h
    end
    return g
end

p_shear = general_params(shear_params())
p_prod = general_params(Vector{Float64}(JSON3.read(read(joinpath(@__DIR__, "optimum.json"), String))["from shear f2,f3"]))
t = @elapsed G(p_shear); @printf("one objective evaluation: %.1f s (with compilation)\n", t); flush(stdout)
opt = Dict{String,Vector{Float64}}()
for (name, p0) in (("from shear", p_shear), ("from product optimum", p_prod))
    t = @elapsed res = optimize(G, grad!, p0, LBFGS(), Optim.Options(; iterations=ITERS, g_tol=1e-6, f_reltol=1e-12))
    p = Optim.minimizer(res)
    B = gframe(p)
    @printf("%s: objective %.6f -> %.6f GHz in %d iterations, %.0f s (converged %s)\n", name, G(p0), Optim.minimum(res),
            Optim.iterations(res), t, Optim.converged(res))
    println("   junction rows of S (cosine coefficients on y1..y6): ",
            join([join([@sprintf("%.3f", x) for x in B.S[b, :]], " ") for b in 1:3], "  |  "))
    opt[name] = p; flush(stdout)
end
open(io -> JSON3.write(io, opt), joinpath(@__DIR__, "optimum_general.json"), "w")

println("\nscore: tree k1 24/16, k2 30; worst transition error vs converged reference over six fluxes (kHz), s per point")
@printf("%-42s", "frame, leaves"); for kM in (30, 60, 120) @printf("  %18s", "kM $kM") end; println()
for (name, p) in (("shear", p_shear), ("product-energy optimum", p_prod), ("tree-optimized from shear", opt["from shear"]),
                  ("tree-optimized from product optimum", opt["from product optimum"])), mf in (false, true)
    B = gframe(p)
    @printf("%-42s", name * (mf ? ", mean-field" : ", bare"))
    for kM in (30, 60, 120)
        levels = Dict{Float64,Vector{Float64}}(); ts = Float64[]
        for fc in FLUXES
            push!(ts, @elapsed levels[fc] = glevels(B; fc, meanfield=mf, k2=30, kM)[1])
        end
        @printf("  %10.2f %6.2fs", worst(levels) * 1e6, sum(ts[2:end]) / (length(ts) - 1))
    end
    println(); flush(stdout)
end

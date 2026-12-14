# Spike: optimize the Hensel frame on the mean-field product energy at Φ_c = 0.3 (LBFGS, forward-difference gradient
# over threads), from the unsheared frame and from the benchmark's shear (f2, f3), then solve the benchmark's binary tree
# in each frame on small-to-converged kM and compare every transition among the lowest eight levels, at the six fluxes,
# with the converged flat reference of the 2026-11-11 benchmark run.
#
#   julia --project=bench/hensel_two_fluxonia/frame_opt -t 8 bench/hensel_two_fluxonia/frame_opt/run.jl

include(joinpath(@__DIR__, "frame.jl"))
using Optim, Logging
import KronFreeCircuits.JSON3
global_logger(ConsoleLogger(stderr, Logging.Error))
BLAS.set_num_threads(1)

E(p) = product_energy_of(frame(p); starts=Any[nothing])[1]
function grad!(g, p; h=1e-5)
    f0 = E(p)
    Threads.@threads for i in eachindex(p)
        q = copy(p); q[i] += h
        g[i] = (E(q) - f0) / h
    end
    return g
end

results = Dict{String,Any}()
for (name, p0) in (("from shear f2,f3", shear_params()), ("from unsheared", zeros(18)))
    t = @elapsed res = optimize(E, grad!, p0, LBFGS(), Optim.Options(; iterations=200, g_tol=1e-6, f_reltol=1e-12,
                                                                        show_trace=false))
    p = Optim.minimizer(res)
    @printf("%s: E_prod %.6f -> %.6f GHz in %d iterations, %.0f s (converged %s)\n", name, E(p0), Optim.minimum(res),
            Optim.iterations(res), t, Optim.converged(res))
    B = frame(p)
    println("   A (frame rows f1, f2, f3; columns q1, q2, c): ", join([join(round.(r; digits=3), " ") for r in eachrow(B.S[4:6, 1:3])], " | "))
    println("   R (columns: frame modes): ", join([join(round.(r; digits=3), " ") for r in eachrow(B.S[4:6, 4:6])], " | "))
    println("   E_C diag ", round.(diag(B.EC); digits=4), "  E_L diag ", round.(diag(B.EL); digits=3))
    results[name] = p
end
open(joinpath(@__DIR__, NORMALIZE[] ? "optimum_normalized.json" : "optimum.json"), "w") do io
    JSON3.write(io, Dict(k => v for (k, v) in results))
end

# ---- the tree in each frame against the converged reference --------------------------------------------------------
refrun = JSON3.read(read(joinpath(@__DIR__, "..", "results", "cpu-ladder-20261111-1916", "results.json"), String))
ref = Dict(Float64(p.point) => Vector{Float64}(p.energies) for p in first(r for r in refrun.runs if startswith(r.label, "reference")).points)
const FLUXES = sort(collect(keys(ref)))
function worst(levels)                      # largest error of a transition E_j - E_i, i < j ≤ 8, over the fluxes (GHz)
    w = 0.0
    for (fc, Ev) in levels, i in 1:8, j in i+1:8
        w = max(w, abs((Ev[j] - Ev[i]) - (ref[fc][j] - ref[fc][i])))
    end
    return w
end
nfock = Dict(:c => 30, :f1 => 30, :f2 => 20, :f3 => 20)
frames = [("unsheared", frame(zeros(18))), ("shear f2,f3 (benchmark)", frame(shear_params())),
          ("optimized from shear", frame(results["from shear f2,f3"])), ("optimized from unsheared", frame(results["from unsheared"]))]
println("\nbinary tree k1 40/20, k2 60: worst transition error vs the converged reference over six fluxes (kHz), s per point")
@printf("%-28s", "frame"); for kM in (30, 60, 120, 240) @printf("  %16s", "kM $kM") end; println()
for (name, B) in frames
    @printf("%-28s", name)
    terms = local_terms(B)
    for kM in (30, 60, 120, 240)
        root = binary_root(; grid=GRID, nfock, k1q=40, k1f=20, k2=60, kM, compute=8, B)
        levels = Dict{Float64,Vector{Float64}}()
        prev = nothing; ts = Float64[]
        for fc in FLUXES
            t = @elapsed sys = materialize(root, terms, θ_at(fc); previous=prev)
            push!(ts, t); prev = sys
            levels[fc] = energies(sys)[1:8]
        end
        @printf("  %8.2f %5.2fs", worst(levels) * 1e6, sum(ts[2:end]) / (length(ts) - 1))
    end
    println()
end

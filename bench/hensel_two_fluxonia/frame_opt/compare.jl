# The scoring shared by the frame experiments: the benchmark's binary tree (k1 40/20, k2 60) at kM 30 to 240 in a frame,
# against the converged flat reference of the 2026-11-11 benchmark run, every transition among the lowest eight levels
# at the six coupler fluxes.
import KronFreeCircuits.JSON3
const REFRUN = JSON3.read(read(joinpath(@__DIR__, "..", "results", "cpu-ladder-20261111-1916", "results.json"), String))
const REF = Dict(Float64(p.point) => Vector{Float64}(p.energies)
                 for p in first(r for r in REFRUN.runs if startswith(r.label, "reference")).points)
const FLUXES = sort(collect(keys(REF)))
const NFOCK = Dict(:c => 30, :f1 => 30, :f2 => 20, :f3 => 20)

"Largest error of a transition E_j - E_i (i < j ≤ 8) over the fluxes, GHz."
function worst(levels)
    w = 0.0
    for (fc, Ev) in levels, i in 1:8, j in i+1:8
        w = max(w, abs((Ev[j] - Ev[i]) - (REF[fc][j] - REF[fc][i])))
    end
    return w
end

"""
Score frames: `rows` are (name, root builder kM -> Node, terms); prints the error (kHz) and warm s per point at each kM.
"""
function score(rows; kMs=(30, 60, 120, 240), io=stdout)
    @printf(io, "%-30s", "frame"); for kM in kMs @printf(io, "  %18s", "kM $kM") end; println(io)
    for r in rows
        name, build, terms = r[1], r[2], r[3]
        kw = length(r) >= 4 ? r[4] : (;)
        @printf(io, "%-30s", name)
        for kM in kMs
            root = build(kM)
            levels = Dict{Float64,Vector{Float64}}(); prev = nothing; ts = Float64[]
            for fc in FLUXES
                t = @elapsed sys = materialize(root, terms, θ_at(fc); previous=prev, kw...)
                push!(ts, t); prev = haskey(kw, :augmented) ? nothing : sys
                levels[fc] = energies(sys)[1:8]
            end
            @printf(io, "  %10.2f %6.2fs", worst(levels) * 1e6, sum(ts[2:end]) / (length(ts) - 1))
        end
        println(io); flush(io)
    end
end

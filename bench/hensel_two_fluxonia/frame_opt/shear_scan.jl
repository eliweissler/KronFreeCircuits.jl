# Shear-fraction scans for shear_rule.md: the frame modes sheared onto the junctions by a fraction of the full shear,
# x_f = y_f + Σ_J s_fJ a*_fJ x_J with a* = -E_L[F,F]⁻¹ E_L[F,J] (E_L[F,F] is diagonal, so the fraction is per entry),
# scored on the benchmark binary tree (k1 40/20, k2 60) against the converged flat reference (compare.jl).
#
#   julia --gcthreads=1 -t 8 --project=bench/hensel_two_fluxonia/frame_opt bench/hensel_two_fluxonia/frame_opt/shear_scan.jl [stage ...]
#   stages: binary (default), variational, small, jpair, jpair40

("variational" in ARGS || "small" in ARGS) && (ENV["HENSEL_TOL"] = "1e-8")
include(joinpath(@__DIR__, "frame.jl"))
include(joinpath(@__DIR__, "compare.jl"))
using Logging
global_logger(ConsoleLogger(stderr, Logging.Error))
BLAS.set_num_threads(8)

const ASTAR = -LC.EL[4:6, 4:6] \ LC.EL[4:6, 1:3]            # rows f1 f2 f3, columns q1 q2 c
"Frame with shear matrix `A` (rows f1 f2 f3, columns q1 q2 c), no mixing among the frame modes."
frame_of(A) = frame(vcat(vec(A), zeros(9)))
"Fractions `s` (3×3, or one number per frame mode) of the full shear."
fractions(s::AbstractMatrix) = s .* ASTAR
fractions(s::AbstractVector) = s .* ASTAR

"Three two-mode leaves keeping `k`, root over the three (the archive's `pairs_root`)."
function pairs_root(pairs; k, compute=8, B)
    idx = Dict(name => i for (i, name) in enumerate(B.names))
    basis(m) = m in (:q1, :q2) ? GRID : FockBasis(NFOCK[m]; phi_zpf=B.σ[idx[m]])
    leaves = [Node([a => basis(a), b => basis(b)]; solver=Auto(), compute=k, keep=lowest(k)) for (a, b) in pairs]
    return Node(leaves; solver=root_solver(), compute, keep=lowest(compute))
end

"Worst transition error (kHz) over the six fluxes of the tree `build(B)` in frame `B`, and warm seconds per point."
function tree_error(build, B)
    terms = local_terms(B)
    root = build(B)
    levels = Dict{Float64,Vector{Float64}}(); prev = nothing; ts = Float64[]
    for fc in FLUXES
        t = @elapsed sys = materialize(root, terms, θ_at(fc); previous=prev)
        push!(ts, t); prev = sys
        levels[fc] = energies(sys)[1:8]
    end
    return worst(levels) * 1e6, sum(ts[2:end]) / (length(ts) - 1)
end

function table(title, rows, builders)
    println("\n## ", title)
    @printf("%-34s", "frame"); for (name, _) in builders @printf("  %18s", name) end; println(); flush(stdout)
    for (label, A) in rows
        B = frame_of(A)
        @printf("%-34s", label)
        for (_, build) in builders
            e, t = tree_error(build, B)
            @printf("  %10.2f %6.2fs", e, t); flush(stdout)
        end
        println(); flush(stdout)
    end
end

binary(kM) = B -> binary_root(; grid=GRID, nfock=NFOCK, k1q=40, k1f=20, k2=60, kM, compute=8, B)
const BIN = [("kM $kM", binary(kM)) for kM in (60, 120, 240)]
only_entry(f, J, v; base=[0.0, 1.0, 1.0]) = (s = repeat(base, 1, 3); s[f, J] = v; s)

stages = isempty(ARGS) ? ["binary"] : ARGS
println("full shear a* (rows f1 f2 f3; columns q1 q2 c):"); display(round.(ASTAR; digits=4)); println()
println("columns: worst transition error among the lowest 8 levels over six fluxes (kHz), warm s per point")

if "binary" in stages
    table("binary tree: f3 fraction (f2 full, f1 none)",
          [(@sprintf("s_f3 = %.2f", s), fractions([0.0, 1.0, s])) for s in (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25)], BIN)
    table("binary tree: f3 onto q2 only (across the root cut; f3 onto q1 full)",
          [(@sprintf("s_f3,q2 = %.2f", s), fractions(only_entry(3, 2, s))) for s in (0.0, 0.5, 0.9, 1.1)], BIN)
    table("binary tree: f3 onto q1 only (inside M; f3 onto q2 full)",
          [(@sprintf("s_f3,q1 = %.2f", s), fractions(only_entry(3, 1, s))) for s in (0.0, 0.5, 0.9, 1.1)], BIN)
    table("binary tree: f2 fraction (f3 full, f1 none)",
          [(@sprintf("s_f2 = %.2f", s), fractions([0.0, s, 1.0])) for s in (0.0, 0.5, 1.5)], BIN)
    table("binary tree: f1 fraction onto c (f2, f3 full)",
          [(@sprintf("s_f1 = %.2f", s), fractions([s, 1.0, 1.0])) for s in (0.25, 0.5, 0.75, 1.0)], BIN)
    table("binary tree: f1 onto q1 by a (no direct coupling; the tree-aware optimum has 0.15-0.19)",
          [(@sprintf("a_f1,q1 = %.2f", a), (A = fractions([0.0, 1.0, 1.0]); A[1, 1] = a; A)) for a in (-0.1, 0.1, 0.17, 0.25, 0.4)], BIN)
end
"Sum of the lowest eight levels (GHz) at Φ_c = 0.3: an upper bound of the exact sum (Ky Fan), smooth in the frame."
kyfan(build, B) = sum(energies(materialize(build(B), local_terms(B), θ_at(0.3)))[1:8])
"Print the sums over the grid `vals` (relative to their minimum, kHz) and the minimum of a parabola through the lowest three."
function varscan(title, vals, Aof, builders)
    println("\n## ", title, ": sum of the lowest 8 levels at Φ_c = 0.3 above its minimum over the scan (kHz)")
    @printf("%-12s", "value"); for (name, _) in builders @printf("  %12s", name) end; println(); flush(stdout)
    F = [kyfan(build, frame_of(Aof(v))) for v in vals, (_, build) in builders]
    for (i, v) in enumerate(vals)
        @printf("%-12.3f", v); for j in axes(F, 2) @printf("  %12.3f", (F[i, j] - minimum(F[:, j])) * 1e6) end; println()
    end
    @printf("%-12s", "parabola min")
    for j in axes(F, 2)
        i = clamp(argmin(F[:, j]), 2, length(vals) - 1)
        x, y = collect(vals[i-1:i+1]), F[i-1:i+1, j]
        c = [x .^ 2 x ones(3)] \ y
        @printf("  %12.3f", -c[2] / 2c[1])
    end
    println(); flush(stdout)
end
if "variational" in stages
    B2 = [("kM $kM", binary(kM)) for kM in (120, 240)]
    varscan("binary tree, f3 onto q2 by s a* (f3 onto q1, f2 full; f1 none)", 0.80:0.025:1.10,
            s -> fractions(only_entry(3, 2, s)), B2)
    varscan("binary tree, f2 onto q1 by s a* (f3, f2 onto q2 full; f1 none)", [0.0, 0.5, 0.75, 0.9, 1.0, 1.25, 1.5],
            s -> fractions(only_entry(2, 1, s)), B2)
    varscan("binary tree, f1 onto q1 by a (f2, f3 full; no direct coupling)", -0.05:0.05:0.35,
            a -> (A = fractions([0.0, 1.0, 1.0]); A[1, 1] = a; A), B2)
end
if "small" in stages      # the setting of tree_objective.jl (k2 30, kM 60), where the pair truncation k2 bites
    small = [("k2 30, kM 60", B -> binary_root(; grid=GRID, nfock=NFOCK, k1q=40, k1f=20, k2=30, kM=60, compute=8, B))]
    varscan("small binary tree, f1 onto q1 by a (f2, f3 full)", -0.05:0.05:0.5,
            a -> (A = fractions([0.0, 1.0, 1.0]); A[1, 1] = a; A), small)
    varscan("small binary tree, f3 onto q2 by s a* (f3 onto q1, f2 full; f1 none)", 0.80:0.025:1.10,
            s -> fractions(only_entry(3, 2, s)), small)
end
jp(k) = B -> pairs_root([(:q1, :c), (:q2, :f3), (:f1, :f2)]; k, B)
const F1S = (0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0)
for (stage, k) in (("jpair", 30), ("jpair40", 40))
    stage in stages || continue
    table("junction-pair tree (q1,c), (q2,f3), (f1,f2): f1 fraction onto c (f2, f3 full)",
          [(@sprintf("s_f1 = %.2f", s), fractions([s, 1.0, 1.0])) for s in F1S], [("k $k", jp(k))])
    varscan("junction-pair tree, f1 onto c by s a* (f2, f3 full)", collect(F1S), s -> fractions([s, 1.0, 1.0]), [("k $k", jp(k))])
end

# Dump the local-coordinate matrices, the full shear, and the saved optima (input to shear_rule.py).
include(joinpath(@__DIR__, "frame.jl"))
import KronFreeCircuits.JSON3
show5(M) = (for r in eachrow(M) println("  ", join((@sprintf("%9.4f", x) for x in r), " ")) end)
println("names ", LC.names)
println("LC.EC diag"); println(diag(LC.EC))
println("LC.EL"); show5(LC.EL)
println("LC.σ ", LC.σ)
B = sheared_coordinates((:f1, :f2, :f3))
println("full shear A (rows f1 f2 f3; cols q1 q2 c)"); show5(B.S[4:6, 1:3])
println("full-shear EL"); show5(B.EL); println("full-shear EC"); show5(B.EC)
B = sheared_coordinates((:f2, :f3))
println("shear f2,f3 EL"); show5(B.EL); println("shear f2,f3 EC"); show5(B.EC)
ENV["FRAME_NORMALIZE"] = "1"; NORMALIZE[] = true
for f in ("optimum.json", "optimum_normalized.json", "optimum_tree.json")
    d = JSON3.read(read(joinpath(@__DIR__, f), String))
    println(f, " keys ", keys(d))
end
d = JSON3.read(read(joinpath(@__DIR__, "optimum_tree.json"), String), Dict{String,Vector{Float64}})
for (k, p) in d
    Bo = frame(p); println("tree optimum ", k, ": S rows f1 f2 f3"); show5(Bo.S[4:6, :])
end
open(joinpath(@__DIR__, "shear_matrices.json"), "w") do io
    JSON3.write(io, Dict("EC" => diag(LC.EC), "EL" => [LC.EL[i, :] for i in 1:6], "names" => String.(LC.names)))
end

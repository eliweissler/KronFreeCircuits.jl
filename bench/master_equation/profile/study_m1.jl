# Stage 1 of approach C: the zero-pi study's general kernel (GeneralModel of general_rhs.jl, read from the study folder,
# nothing written there) per density, at m = 10 inputs as the study's table and at m = 1 Hermitian input as the bare
# Liouvillian sees it, so that its milliseconds compare with one call of drive_liouvillian(...; basis=:bare).
#   julia --project=<study>/cz_error_budget/bare/speed/env -t 8 bench/master_equation/profile/study_m1.jl <study speed dir> [n]
dir = ARGS[1]
include(joinpath(dir, "common.jl")); include(joinpath(dir, "general_rhs.jl"))
n = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 24
BLAS.set_num_threads(1)
println("study GeneralModel per density, n = $n per qubit, N = $(n^2), GPU ", CUDA.name(CUDA.device()))
Sh = build(n, 30.0, "full"); t = 13.37
for (m, herm) in ((10, false), (10, true), (1, true), (1, false))
    uh = test_state(n, m)
    hermk = fill(herm, m)
    herm && for k in 1:m
        uh[:, :, k] = (uh[:, :, k] + uh[:, :, k]') / 2
    end
    for force_complex in (false, true)
        M = GeneralModel(Sh; on=CuArray, m, hermk, force_complex)
        u = CuArray(uh); du = similar(u)
        for _ in 1:3
            M(du, u, nothing, t)
        end
        med, mn = bench(M, du, u, t; reps=200)
        println("m = $m  Hermitian inputs $herm  real path $(M.isreal)  median $(round(med; digits=4)) ms  min ",
                "$(round(mn; digits=4)) ms (median of 200 calls)  per density $(round(med / m; digits=4)) ms")
        flush(stdout)
    end
end

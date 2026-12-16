# Stage 1 of approach C: the reference bare Liouvillian per piece, host and GPU.
#   julia --project=test/quantumtoolbox -t 8 bench/master_equation/profile/pieces.jl --inputs DIR [--models m1,m2]
#         [--devices cpu,gpu] [--budget S] [--gpuprof]
# Models: p24 (the packet at N = 576, as rhs_timing.jl), g40 (two given children of 40, complex, N = 1600),
# g3x10 (three given children of 10, complex, N = 1000), g12x30 (two given children of 12 and 30, complex, N = 360, unequal sizes).
# Every figure is the median of the stated number of calls (GPU synchronized after each). A piece is timed alone, so
# on the GPU each piece carries its own launch and synchronization, and the pieces add up to more than the call.
include(joinpath(@__DIR__, "models.jl"))

function args()
    o = Dict("inputs" => "", "models" => "p24,g40,g3x10,g12x30", "devices" => "cpu,gpu", "budget" => "1.5",
             "cases" => "none,tables,local,local1,local_equiv,herm_op,general_op")
    gpuprof = false
    i = 1
    while i <= length(ARGS)
        if ARGS[i] == "--gpuprof"
            gpuprof = true; i += 1
        else
            o[ARGS[i][3:end]] = ARGS[i+1]; i += 2
        end
    end
    return o, gpuprof
end

function model(name, C)
    name == "p24" && return packet(C, 24)
    name == "g40" && return given_model([40, 40])
    name == "g3x10" && return given_model([10, 10, 10])
    name == "g12x30" && return given_model([12, 30])
    error("model $name")
end

function profile_case(io, mname, m, case, dev; budget, gpuprof)
    gpu = dev == "gpu"
    on = gpu ? CuArray : Array
    L, kw = build_case(m, case, on)
    F = L.data
    A = F.op
    N = length(A.Ω)
    ρh = density(N)
    v = gpu ? CuArray(vec(ρh)) : vec(ρh)
    w = similar(v); W = reshape(w, N, N); ρ = reshape(v, N, N)
    t = 20.0
    tag = "$mname $case $dev"
    println(io, "== $tag  N = $N  H0 eltype $(eltype(A.H0))  ports $(map(eltype, A.ops))  pack $(A.pack)  " *
                "cops $(length(A.cops)) $(unique(map(c -> nameof(typeof(c)), A.cops)))")
    println(io, "   H0 terms $(length(A.H0.terms)) (factors $(map(t -> length(t.factors), A.H0.terms))), bands $(A.H0.bands !== nothing)")
    b = parse(Float64, "1") * budget
    row(io, "$tag  call F(w, v, v, p, t)", tm(() -> F(w, v, v, P0, t); gpu, budget=b))
    row(io, "$tag  update_coefficients!", tm(() -> QTExt.SMO.update_coefficients!(F, v, P0, t); gpu, budget=b / 3))
    F(w, v, v, P0, t)
    gpu || println(io, rpad("$tag  host bytes allocated per call", 58), @allocated(F(w, v, v, P0, t)))
    gpu && println(io, rpad("$tag  host bytes allocated per call", 58), @allocated(CUDA.@sync F(w, v, v, P0, t)))
    row(io, "$tag  in (phases, Hermitian part, pack)",
        tm(() -> KF._bare_density_in!(A.ph, A.ρr, A.xr, ρ, A.Ω, A.t, A.interaction, A.pack); gpu, budget=b / 3))
    real0 = eltype(A.H0) <: Real
    row(io, "$tag  H0 mul! alone", tm(() -> real0 ? mul!(A.yr, A.H0, A.xr) : mul!(A.yc, A.H0, A.ρr); gpu, budget=b / 2))
    row(io, "$tag  accumulate pass alone",
        tm(() -> KF._bare_accumulate!(A.Z, A.yr, A.yc, -2π * im, real0, true); gpu, budget=b / 3))
    for (k, O) in enumerate(A.ops)
        r = eltype(O) <: Real
        row(io, "$tag  drive $k mul! alone", tm(() -> r ? mul!(A.yr, O, A.xr) : mul!(A.yc, O, A.ρr); gpu, budget=b / 2))
    end
    row(io, "$tag  commutator (H0 + drives, with accumulates)", tm(() -> QTExt._bare_commutator!(A); gpu, budget=b / 2))
    for (k, C) in enumerate(A.cops)
        k > 3 && break
        nm = nameof(typeof(C))
        row(io, "$tag  cop $k $nm whole", tm(() -> QTExt._bare_dissipator!(A, C); gpu, budget=b / 2))
        if C isa QTExt.LocalCollapse
            row(io, "$tag  cop $k   mul! M (one-factor operator)", tm(() -> mul!(A.yc, C.M, A.ρr); gpu, budget=b / 3))
            row(io, "$tag  cop $k   adjoint pass", tm(() -> KF._bare_adjoint!(A.cx, A.cxr, A.yr, A.yc, false, false); gpu, budget=b / 3))
        end
    end
    length(A.cops) > 3 && row(io, "$tag  all $(length(A.cops)) cops", tm(() -> QTExt._bare_collapse!(A, A.cops); gpu, budget=b))
    row(io, "$tag  out (Z + Z†, phases, frame term)",
        tm(() -> KF._bare_density_out!(W, A.Z, ρ, A.ph, A.Ω, A.interaction, 1.0, 0.0); gpu, budget=b / 3))
    if gpu && gpuprof
        println(io, "-- CUDA.@profile of 20 calls, $tag")
        p = CUDA.@profile trace = false begin
            for _ in 1:20
                F(w, v, v, P0, t)
            end
            CUDA.synchronize()
        end
        show(io, MIME"text/plain"(), p); println(io)
    end
    flush(io)
    L = nothing; F = nothing; A = nothing; GC.gc(); gpu && CUDA.reclaim()
end

function main()
    o, gpuprof = args()
    C = deserialize(joinpath(o["inputs"], "cz_inputs.jls"))
    budget = parse(Float64, o["budget"])
    println("pieces.jl  $(Threads.nthreads()) Julia threads, ", CUDA.functional() ? CUDA.name(CUDA.device()) : "no GPU",
            ", ", Sys.cpu_info()[1].model, ", commit ", readchomp(`git -C $(pkgdir(KronFreeCircuits)) rev-parse --short HEAD`))
    for dev in split(o["devices"], ","), mname in split(o["models"], ",")
        BLAS.set_num_threads(dev == "gpu" ? 1 : 8)
        m = model(mname, C)
        for case in split(o["cases"], ",")
            mname != "p24" && case in ("local_equiv",) && continue
            profile_case(stdout, mname, m, String(case), dev; budget, gpuprof)
        end
    end
end
main()

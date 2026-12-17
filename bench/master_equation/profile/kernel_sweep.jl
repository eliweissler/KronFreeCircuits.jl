# The whole right-hand side call of the bare master equation with kernels=:fast, on the host and on the GPU, against
# the size of the children. Not part of the package.
#
# It is what is left of the sweep that decided the single fiber path on the device. That sweep measured the package
# as it was at commit 7413dc6, with a switch between the fiber kernel and BLAS on the device. The switch is gone, and
# the parts that needed it were removed from this script. The device layout that followed is in kernel_layout.jl.
#
#   julia --project=test/quantumtoolbox -t 8 bench/master_equation/profile/kernel_sweep.jl --out FILE.csv [--tag NAME]
#         [--devices cpu,gpu] [--budget SECONDS] [--smoke]
#
# Part `rhs` (the only one). The whole right-hand side call of `drive_liouvillian(...; basis=:bare, kernels=:fast)` on
# the models of models.jl (`given_model`), without noise and with two local operators per child. Each row names the
# steps the object runs (Fr, Fc a fiber product with a real or complex factor, B a gemm on the column axis, L a gemm
# from the left, A an adjoint pass).
#
# Every figure is over repeats that fill about `budget` seconds (at least 5, three for calls over a second), after two
# warm-up calls (one for calls over two seconds). The GPU is synchronized after every call. The CSV has the median, the minimum and the quartiles.
include(joinpath(@__DIR__, "models.jl"))
using Dates
const KA = KF.KernelAbstractions

function sweep_args(args)
    o = Dict{String,Any}("out" => "", "tag" => "run", "devices" => "cpu,gpu", "parts" => "rhs", "budget" => "0.3",
                         "smoke" => false, "blas" => "8")
    i = 1
    while i <= length(args)
        if args[i] == "--smoke"
            o["smoke"] = true; i += 1
        else
            o[args[i][3:end]] = args[i+1]; i += 2
        end
    end
    isempty(o["out"]) && error("--out FILE.csv is required")
    return o
end

# Median, minimum and quartiles in ms of f() after two warm-up calls.
function tmq(f, gpu::Bool; budget::Float64)
    sync() = gpu && CUDA.synchronize()
    t0 = time_ns(); f(); sync(); first_s = (time_ns() - t0) / 1e9
    first_s > 2 || (f(); sync())
    t0 = time_ns(); f(); sync(); one = (time_ns() - t0) / 1e9
    reps = one > 1 ? 3 : clamp(ceil(Int, budget / max(one, 1e-7)), 5, 300)
    ms = Vector{Float64}(undef, reps)
    for k in 1:reps
        t0 = time_ns(); f(); sync()
        ms[k] = (time_ns() - t0) / 1e6
    end
    sort!(ms)
    return (med=median(ms), min=ms[1], q25=quantile(ms, 0.25; sorted=true), q75=quantile(ms, 0.75; sorted=true), n=reps)
end

const HEADER = "tag,part,device,family,dims,axis,pos,d,N,factor,path,case,P,n,Q,median_ms,min_ms,q25_ms,q75_ms,reps,note"
function emit(io, tag, part, dev, family, dims, axis, pos, d, N, factor, path, case, P, n, Q, r, note)
    f(x) = x === nothing ? "" : x isa AbstractFloat ? @sprintf("%.6g", x) : string(x)
    vals = r === nothing ? ("", "", "", "", "") : (f(r.med), f(r.min), f(r.q25), f(r.q75), f(r.n))
    println(io, join((tag, part, dev, family, join(dims, "x"), f(axis), pos, d, N, factor, path, case, f(P), f(n), f(Q), vals...,
                      replace(note, "," => ";")), ","))
    flush(io)
    r === nothing || @printf("%-6s %-4s %-7s %-10s a%-2s %-8s %-16s %-6s %10.4f ms (min %.4f, %d)  %s\n", part, dev, family,
                             join(dims, "x"), f(axis), factor, path, case, r.med, r.min, r.n, note)
    r === nothing && println("FAILED ", part, " ", dev, " ", join(dims, "x"), " ", path, " ", note)
    flush(stdout)
end

# ---- the whole call ---------------------------------------------------------------------------------------------------

# The steps an object runs, in order (H0, the drives, the noise).
function signature(F, gpu::Bool)
    steps = Any[]
    F.H0 === nothing ? push!(steps, "ref") : append!(steps, F.H0)
    for s in F.drives
        s === nothing ? push!(steps, "ref") : append!(steps, s)
    end
    append!(steps, F.noise)
    lab(s) = s isa String ? s : s.kind == 2 ? "A" : s.left ? "L" : gpu ? (isempty(s.Gr) ? "Fc" : "Fr") : "B"
    return join(map(lab, steps), " ")
end

function rhs_one(m, case::String, gpu::Bool; budget)
    on = gpu ? CuArray : Array
    kw = case == "none" ? (;) : (; c_ops=local_ops(m))
    L, _ = drive_liouvillian(m.sys, m.drives; basis=:bare, on, kernels=:fast, kw...)
    sig = signature(L.data.op, gpu)
    N = prod(m.n)
    v = vec(density(N)); gpu && (v = CuArray(v))
    w = similar(v)
    ts = range(2.0, 48.0; length=97); k = Ref(0)
    r = tmq(() -> (k[] += 1; L.data(w, v, v, P0, ts[mod1(k[], 97)])), gpu; budget)
    return r, sig
end

function rhs_models(smoke::Bool)
    smoke && return [("equal", [6, 6]), ("with8", [34, 3]), ("with44", [3, 34, 2])]
    return [("equal", [16, 16]), ("equal", [24, 24]), ("equal", [32, 32]), ("equal", [40, 40]), ("equal", [48, 48]),
            ("equal", [64, 64]), ("with8", [24, 8]), ("with8", [40, 8]), ("with8", [64, 8]), ("with8", [128, 8]),
            ("with44", [32, 4, 4]), ("with44", [4, 32, 4]), ("with44", [64, 4, 4]), ("with44", [4, 64, 4])]
end

# ---- main ---------------------------------------------------------------------------------------------------------------

const MODELS = Dict{Any,Any}()
model(ns, real) = get!(() -> given_model(ns; real), MODELS, (ns, real))

# One pass over the models per device, the route being the fiber kernel on the device and BLAS on the host.
function rhs_pass(io, plan; smoke, budget, tag, blas)
    for (dev, route) in plan
        gpu = dev == "gpu"
        BLAS.set_num_threads(gpu ? 1 : blas)
        for (family, ns) in rhs_models(smoke), real in (true, false), case in ("none", "local")
            m = model(ns, real)
            r, sig = try
                rhs_one(m, case, gpu; budget=max(budget, 0.5))
            catch e
                nothing, first(sprint(showerror, e), 160)
            end
            emit(io, tag, "rhs", dev, family, ns, nothing, "", maximum(ns), prod(ns), real ? "real" : "complex", route, case,
                 nothing, nothing, nothing, r, sig)
            GC.gc(); gpu && CUDA.reclaim()
        end
    end
    return nothing
end

function sweep_main(args)
    o = sweep_args(args)
    smoke = o["smoke"]; budget = parse(Float64, o["budget"]); tag = o["tag"]; blas = parse(Int, o["blas"])
    parts = String.(split(o["parts"], ",")); devs = String.(split(o["devices"], ","))
    mkpath(dirname(abspath(o["out"])))
    io = open(o["out"], "w")
    println(io, HEADER)
    commit = try readchomp(`git -C $(pkgdir(KronFreeCircuits)) rev-parse --short HEAD`) catch; "unknown" end
    println("kernel_sweep ", tag, " at ", pkgdir(KronFreeCircuits), " ", commit, ", ", now(), ", ", Threads.nthreads(),
            " Julia threads, host BLAS threads ", blas, ", KA host threads ",
            (try KA.KernelInterface.multiprocessor_count(KA.CPU()) catch; "?" end), ", ",
            CUDA.functional() ? CUDA.name(CUDA.device()) : "no GPU", ", ", Sys.cpu_info()[1].model, ", julia ", VERSION,
            ", BLAS ", BLAS.get_config(), ", parts ", parts, ", smoke ", smoke)
    if "rhs" in parts
        plan = Tuple{String,String}[]
        "gpu" in devs && push!(plan, ("gpu", "fiber"))
        "cpu" in devs && push!(plan, ("cpu", "blas"))
        rhs_pass(io, plan; smoke, budget, tag, blas)
    end
    close(io)
    println("wrote ", o["out"])
end

abspath(PROGRAM_FILE) == @__FILE__() && sweep_main(ARGS)

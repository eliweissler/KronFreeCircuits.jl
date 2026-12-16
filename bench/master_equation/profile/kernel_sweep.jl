# The mode product of the bare master equation with kernels=:fast, timed by the fiber kernel and by the BLAS path as
# the package calls them, against the size d of the child whose factor is applied, on the host and on the GPU.
# Not part of the package.
#
# This is the sweep that decided the single fiber path on the device (stage A of the kernel optimisation). It measures
# the package as it was at commit 7413dc6, with the switch `_BARE_FIBER_MAX` between the two paths and the hook
# `_bare_gemm!`. Both are gone since. The parts `micro` and `hostfiber` need that commit. The part `rhs` still runs and
# now times the one path twice, which serves as a check that the whole call did not get slower. The device layout
# that followed is in kernel_layout.jl.
#
#   julia --project=test/quantumtoolbox -t 8 bench/master_equation/profile/kernel_sweep.jl --out FILE.csv [--tag NAME]
#         [--devices cpu,gpu] [--parts micro,rhs,hostfiber] [--budget SECONDS] [--host-fiber-max D] [--smoke]
#
# Part `micro`. One product Y = X ×mid G on raw N×N arrays, for one child of d levels in a node of several children.
#   fiber_row    the fiber kernel on the row axis of the child, (P, n, Q) = (levels below, d, levels above times N)
#   fiber_col    the fiber kernel on the column axis of the child, (N times levels below, d, levels above)
#   blas         the BLAS route of the same child. Axis 1 is one gemm from the left through `_bare_gemm!`, the last axis
#                one gemm from the right on the column axis, a middle axis one gemm per slab of the column axis. On the
#                GPU `_bare_gemm!` is cublasZgemm3m.
#   zgemm        the same route through `mul!` (cuBLAS ZGEMM), GPU only
# The fiber kernel takes a real or a complex factor, BLAS a complex one (a real factor is stored complex for it).
# On the host the package never launches the fiber kernel. It is timed there on KernelAbstractions' CPU backend with the
# workgroup size left to the backend, and in the family `equal` also with the 256 of the device call (`fiber_row_wg256`).
# `--host-fiber-max D` leaves the host fiber rows out above d = D (they take seconds per call from d = 96), for a repeat.
# Families. `equal` two children (d, d). `with8` (d, 8) and (8, d). `with44` (d, 4, 4), (4, d, 4), (4, 4, d).
# `fixedN` N = 1920 as (d, N/d) and (N/d, d), and N = 3840 as (2, d, 1920/d) for the middle axis.
#
# Part `rhs`. The whole right-hand side call of `drive_liouvillian(...; basis=:bare, kernels=:fast)` on the models of
# models.jl (`given_model`), without noise and with two local operators per child, with the switch between the fiber
# kernel and BLAS forced to each side. The script moves the package's constant `_BARE_FIBER_MAX` for that and puts it
# back. Each row names the steps the object runs (Fr, Fc a fiber product with a real or complex factor, B a gemm on the
# column axis, L a gemm from the left, A an adjoint pass).
#
# Part `hostfiber` (last, off by default). The same call on the host with the fiber kernel in place of BLAS. The package
# has no such path, so the script overrides `_bare_mode!`, `_fast_run!` and the plan's device test for it.
#
# Every figure is over repeats that fill about `budget` seconds (at least 5, three for calls over a second), after two
# warm-up calls (one for calls over two seconds). The GPU is synchronized after every call. The CSV has the median, the minimum and the quartiles.
include(joinpath(@__DIR__, "models.jl"))
using Dates
const KA = KF.KernelAbstractions

function sweep_args(args)
    o = Dict{String,Any}("out" => "", "tag" => "run", "devices" => "cpu,gpu", "parts" => "micro,rhs", "budget" => "0.3",
                         "smoke" => false, "blas" => "8", "host-fiber-max" => "0")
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

# ---- micro ------------------------------------------------------------------------------------------------------------

# The fiber kernel as `_bare_mode!` launches it (Val(n) made per call, the 256 of the device call when `wg`).
function fiber!(Y, X, G, P::Int, n::Int, Q::Int, wg::Bool)
    backend = KA.get_backend(Y)
    kern = wg ? KF._bare_fiber_kernel!(backend, 256) : KF._bare_fiber_kernel!(backend)
    kern(Y, X, G, P, ComplexF64(1), ComplexF64(0), Val(n); ndrange=P * n * Q)
    KF._density_sync(backend)
    return Y
end

# The BLAS branches of `_bare_mode!` on the column axis, `gemm!` the package's hook or `mul!`.
function blas_col!(gemm!::F, Y, X, G, P::Int, n::Int, Q::Int) where {F}
    if Q == 1
        gemm!(reshape(Y, P, n), reshape(X, P, n), G, 1.0, 0.0)
    else
        X3 = reshape(X, P, n, Q); Y3 = reshape(Y, P, n, Q)
        for q in 1:Q
            gemm!(view(Y3, :, :, q), view(X3, :, :, q), G, 1.0, 0.0)
        end
    end
    return Y
end
# Axis 1 from the left, as `_fast_run!` calls a `left` step.
blas_left!(gemm!::F, Y, X, G, n::Int, Q::Int) where {F} = gemm!(reshape(Y, n, Q), G, reshape(X, n, Q), 1.0, 0.0)

function micro_configs(smoke::Bool)
    ds = smoke ? [4, 40] : [2, 4, 8, 12, 16, 24, 32, 40, 48, 64, 96, 128]
    dx = smoke ? [4, 40] : [ds; 192; 256]
    NF = smoke ? 240 : 1920
    c = NamedTuple{(:family, :dims, :axis),Tuple{String,Vector{Int},Int}}[]
    for d in ds
        push!(c, (family="equal", dims=[d, d], axis=1), (family="equal", dims=[d, d], axis=2))
    end
    for d in dx
        push!(c, (family="with8", dims=[d, 8], axis=1), (family="with8", dims=[8, d], axis=2))
        push!(c, (family="with44", dims=[d, 4, 4], axis=1), (family="with44", dims=[4, d, 4], axis=2),
              (family="with44", dims=[4, 4, d], axis=3))
    end
    for d in ds
        NF % d == 0 && d < NF || continue
        push!(c, (family="fixedN", dims=[d, NF ÷ d], axis=1), (family="fixedN", dims=[NF ÷ d, d], axis=2),
              (family="fixedN", dims=[2, d, NF ÷ d], axis=2))
    end
    return c
end

function micro!(io, c, dev::String; budget, tag, hostfibermax::Int=0)
    gpu = dev == "gpu"
    dims = c.dims; a = c.axis; N = prod(dims); n = dims[a]
    pos = a == 1 ? "first" : a == length(dims) ? "last" : "middle"
    Pr, Qr = prod(dims[1:a-1]), prod(dims[a+1:end]) * N
    Pc, Qc = N * prod(dims[1:a-1]), prod(dims[a+1:end])
    rng = MersenneTwister(1)
    X = randn(rng, ComplexF64, N, N)
    gpu && (X = CuArray(X))
    Y = fill!(similar(X), 0)
    Fh = randn(rng, ComplexF64, n, n)
    Gc = gpu ? CuArray(Fh) : Fh
    Gr = gpu ? CuArray(real.(Fh)) : real.(Fh)
    function rec(path, factor, P, Q, f)
        r = try
            tmq(f, gpu; budget)
        catch e
            emit(io, tag, "micro", dev, c.family, dims, a, pos, n, N, factor, path, "", P, n, Q, nothing, first(sprint(showerror, e), 120))
            return
        end
        emit(io, tag, "micro", dev, c.family, dims, a, pos, n, N, factor, path, "", P, n, Q, r, "")
    end
    for (factor, G) in (("real", Gr), ("complex", Gc))
        !gpu && 0 < hostfibermax < n && continue
        rec("fiber_row", factor, Pr, Qr, () -> fiber!(Y, X, G, Pr, n, Qr, gpu))
        rec("fiber_col", factor, Pc, Qc, () -> fiber!(Y, X, G, Pc, n, Qc, gpu))
        !gpu && c.family == "equal" && rec("fiber_row_wg256", factor, Pr, Qr, () -> fiber!(Y, X, G, Pr, n, Qr, true))
    end
    for (path, gm) in (gpu ? (("blas", KF._bare_gemm!), ("zgemm", mul!)) : (("blas", KF._bare_gemm!),))
        if a == 1
            rec(path, "complex", 1, Qr, () -> blas_left!(gm, Y, X, Gc, n, Qr))
        else
            rec(path, "complex", Pc, Qc, () -> blas_col!(gm, Y, X, Gc, Pc, n, Qc))
        end
    end
    if gpu
        CUDA.unsafe_free!(X); CUDA.unsafe_free!(Y)
    end
    return nothing
end

# ---- the whole call ---------------------------------------------------------------------------------------------------

const HOSTFIBER = Ref(false)
const FIBER_MAX_NOW = Ref(32)
set_fiber_max!(v::Int) = isdefined(KF, :_BARE_FIBER_MAX) ? (FIBER_MAX_NOW[] == v || Core.eval(KF, :(const _BARE_FIBER_MAX = $v)); FIBER_MAX_NOW[] = v) : v

# The steps an object runs, in order (H0, the drives, the noise).
function signature(F, gpu::Bool)
    mx = isdefined(KF, :_BARE_FIBER_MAX) ? KF._BARE_FIBER_MAX : typemax(Int)      # no switch since the single fiber path
    steps = Any[]
    F.H0 === nothing ? push!(steps, "ref") : append!(steps, F.H0)
    for s in F.drives
        s === nothing ? push!(steps, "ref") : append!(steps, s)
    end
    append!(steps, F.noise)
    lab(s) = s isa String ? s : s.kind == 2 ? "A" : s.left ? "L" : (gpu || HOSTFIBER[]) && s.n <= mx ? (isempty(s.Gr) ? "Fc" : "Fr") : "B"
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

# The script-side host path with the fiber kernel, the package's functions with their device tests opened by HOSTFIBER.
function install_hostfiber!()
    Core.eval(KF, quote
        function _bare_mode!(Y::AbstractMatrix, X::AbstractMatrix, G::AbstractMatrix, P::Int, n::Int, Q::Int, α, β)
            backend = get_backend(Y)
            host = backend isa KernelAbstractions.CPU
            if (!host || $HOSTFIBER[]) && n <= _BARE_FIBER_MAX
                kern = host ? _bare_fiber_kernel!(backend) : _bare_fiber_kernel!(backend, 256)
                kern(Y, X, G, P, ComplexF64(α), ComplexF64(β), Val(n); ndrange=P * n * Q)
                _density_sync(backend)
            elseif P == 1
                mul!(reshape(Y, n, Q), transpose(G), reshape(X, n, Q), α, β)
            elseif Q == 1
                _bare_gemm!(reshape(Y, P, n), reshape(X, P, n), G, α, β)
            else
                X3 = reshape(X, P, n, Q); Y3 = reshape(Y, P, n, Q)
                for q in 1:Q
                    _bare_gemm!(view(Y3, :, :, q), view(X3, :, :, q), G, α, β)
                end
            end
            return Y
        end
    end)
    Core.eval(QTExt, quote
        function _fast_run!(F::BareFast, prog, f, fresh::Bool)
            for s in prog
                X = _fast_buffer(F, s.src); Y = _fast_buffer(F, s.dst)
                toz = s.dst == 1
                α = toz ? s.α * f : s.α
                β = toz && !fresh ? 1.0 : 0.0
                if s.kind == 1 && s.left
                    KronFreeCircuits._bare_gemm!(reshape(Y, s.n, s.Q), s.G, reshape(X, s.n, s.Q), α, β)
                elseif s.kind == 1
                    usereal = !isempty(s.Gr) && s.n <= KronFreeCircuits._BARE_FIBER_MAX &&
                              (!(get_backend(Y) isa KernelAbstractions.CPU) || $HOSTFIBER[])
                    KronFreeCircuits._bare_mode!(Y, X, usereal ? s.Gr : s.G, s.P, s.n, s.Q, α, β)
                elseif s.kind == 2
                    KronFreeCircuits._bare_dagger!(Y, X)
                end
                toz && (fresh = false)
            end
            return fresh
        end
        _Plan(on::Type{<:Array}, dims::Vector{Int}, N::Int, fiber::Bool) = _Plan{typeof(on)}(on, dims, N, fiber || $HOSTFIBER[])
    end)
    return nothing
end

# ---- main ---------------------------------------------------------------------------------------------------------------

const MODELS = Dict{Any,Any}()
model(ns, real) = get!(() -> given_model(ns; real), MODELS, (ns, real))

# One pass over the models with the plan rows (device, route, the constant, host fiber). The moved constant and the
# overrides are newer than this function, so the call is made in the latest world.
function rhs_pass(io, plan; smoke, budget, tag, blas)
    for (dev, route, mx, hf) in plan                       # the constant moves once per plan row (each move recompiles its users)
        gpu = dev == "gpu"
        BLAS.set_num_threads(gpu ? 1 : blas)
        set_fiber_max!(mx); HOSTFIBER[] = hf
        for (family, ns) in rhs_models(smoke), real in (true, false), case in ("none", "local")
            m = model(ns, real)
            r, sig = try
                Base.invokelatest(rhs_one, m, case, gpu; budget=max(budget, 0.5))
            catch e
                nothing, first(sprint(showerror, e), 160)
            end
            emit(io, tag, "rhs", dev, family, ns, nothing, "", maximum(ns), prod(ns), real ? "real" : "complex", route, case,
                 nothing, nothing, nothing, r, sig)
            GC.gc(); gpu && CUDA.reclaim()
        end
    end
    set_fiber_max!(32); HOSTFIBER[] = false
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
    if "micro" in parts
        for dev in devs
            BLAS.set_num_threads(dev == "gpu" ? 1 : blas)
            for c in micro_configs(smoke)
                micro!(io, c, dev; budget, tag, hostfibermax=parse(Int, o["host-fiber-max"]))
                GC.gc(false)
            end
            GC.gc(); dev == "gpu" && CUDA.reclaim()
        end
    end
    if "rhs" in parts
        plan = Tuple{String,String,Int,Bool}[]
        "gpu" in devs && push!(plan, ("gpu", "fiber", 1 << 30, false), ("gpu", "blas", 0, false))
        "cpu" in devs && push!(plan, ("cpu", "blas", 32, false))
        rhs_pass(io, plan; smoke, budget, tag, blas)
    end
    if "hostfiber" in parts                                # last, the package's code is replaced from here on
        install_hostfiber!()
        Base.invokelatest(rhs_pass, io, [("cpu", "hostfiber", 1 << 30, true)]; smoke, budget, tag, blas)
    end
    close(io)
    println("wrote ", o["out"])
end

abspath(PROGRAM_FILE) == @__FILE__() && sweep_main(ARGS)

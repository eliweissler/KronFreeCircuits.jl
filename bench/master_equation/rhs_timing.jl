# Milliseconds per call of the operators of `drive_liouvillian` applied to a density, on the host and on the GPU.
# One call is what `mesolve` asks for per right-hand side, `L.data(w, v, v, p, t)` on `v = vec(ρ)`, coefficients
# updated at `t` and the operator applied. See README.md in this folder for the cases, the inputs and how to run the
# baseline against an older checkout.
#
#   julia --project=test/quantumtoolbox -t 8 bench/master_equation/rhs_timing.jl --inputs DIR [--out FILE]
#         [--cases c1,c2,...] [--devices cpu,gpu] [--smoke] [--budget SECONDS] [--blas N] [--kernels reference|fast]
#
# Cases (all by default):
#   dressed_tables       dressed basis, the X-gate model at K = 300 (the spike's ranked levels), rate tables, one drive.
#                        The only case that an older checkout without c_ops or basis=:bare runs.
#   dressed_cops10/50    dressed basis, the X-gate model at K = 60 (lowest levels), 10 or 50 dense collapse operators.
#   bare_none            bare basis, the packet's two GivenSystem children of 24 states (N = 576), no noise.
#   bare_tables          the same with the per-child tables of the packet's local noise.
#   bare_local4          the same with four local collapse operators (per qubit one decay and one dephasing matrix), a
#                        cost example and not the noise model of the tables.
#   bare_local_equiv     the same noise as bare_tables, every rank-one table entry as its own local collapse operator.
# --kernels chooses the kernels of the bare cases (drive_liouvillian's `kernels`, :reference by default). The dressed
# cases have one set and ignore it.
# --smoke shrinks every case (K = 40, K = 20 with 2 and 5 operators, 6 states per child) to check the script.
using LinearAlgebra, Serialization, Statistics, Random, Dates
using QuantumToolbox, KronFreeCircuits, KronFreeCircuits.TimeEvolution
using KronFreeCircuits: GivenSystem, Term, Factor, Coefficient, Port
using CUDA, cuTENSOR
import JSON3

const ALL_CASES = ["dressed_tables", "dressed_cops10", "dressed_cops50", "bare_none", "bare_tables", "bare_local4",
                   "bare_local_equiv"]

function parse_args(args)
    o = Dict{String,Any}("inputs" => get(ENV, "ME_BENCH_INPUTS", ""), "out" => "", "cases" => join(ALL_CASES, ","),
                         "devices" => "cpu,gpu", "smoke" => false, "budget" => "3", "blas" => "8",
                         "kernels" => "reference")
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--smoke"
            o["smoke"] = true; i += 1
        elseif startswith(a, "--") && i < length(args)
            o[a[3:end]] = args[i+1]; i += 2
        else
            error("unknown argument $a")
        end
    end
    isdir(o["inputs"]) || error("--inputs must name the folder with xgate_inputs.jls and cz_inputs.jls (README.md)")
    o["cases"] = String.(split(o["cases"], ","))
    o["devices"] = String.(split(o["devices"], ","))
    o["kernels"] in ("reference", "fast") || error("--kernels must be reference or fast, got $(o["kernels"])")
    for c in o["cases"]
        c in ALL_CASES || error("unknown case $c, the cases are $(join(ALL_CASES, ", "))")
    end
    return o
end

# ---- the models -----------------------------------------------------------------------------------------------------

const TG = 50.273181
# The X-gate pulse of the zero-pi study in rad/ns (run_gate.jl), given to the library in GHz.
xpulse(t, W1, W2) = (exp(-8t * (t - TG) / TG^2) - 1) * (0.081831cos(W1 * t) + 0.022089cos(W2 * t))

# The X gate on K levels: one GivenSystem under a root that keeps them all, the theta port driven, the paper's noise as
# dressed tables (decay γ|P_ij|² downward with 1/γ(7→4) = 30 µs, the paper's dephasing per label at 30 µs).
function xgate(X, K::Int, ranked::Bool)
    labels = ranked ? sort(X["hspace_reduced"][1:K]) : collect(0:K-1)
    ix = labels .+ 1
    Erad = X["H0diag"][ix]; P = real.(X["drive"][ix, ix])
    p = sortperm(Erad); labels, Erad, P = labels[p], Erad[p], P[p, p]
    gx = GivenSystem(:x; energies=Erad ./ 2π, operators=Dict(:theta => P))
    root = Node([gx]; solver=Dense(), keep=lowest(K), ports=[(:x, Port(:theta, 0))])
    sys = materialize(root, [Term(Coefficient(0.0), [Factor(:x, Port(:theta, 0))])], (;))   # H0 is the energies alone
    γ = 1 / (30e3 * abs2(X["drive"][5, 8]))
    R = [Erad[i] < Erad[j] ? γ * abs2(P[i, j]) : 0.0 for i in 1:K, j in 1:K]
    g = [get(X["paper_g"], l, 0.0) / 30 for l in labels]
    W1 = X["w_trans_1"] + 2π * 0.001944; W2 = X["w_trans_2"] + 2π * 0.003051
    drives = [(:x, Port(:theta, 0)) => ((p, t) -> xpulse(t, W1, W2) / 2π)]
    return (; sys, drives, R, g, K)
end

# The packet's bare model on n positions per qubit: two GivenSystem children (energies in GHz ascending, n_theta
# permuted to match), the coupling g n1 n2, the 91.95 ns pulse on qubit 2's charge port, and the local noise of
# bare_noisy.jl (run "full", T = 30 µs) as per-child tables.
function packet(C, n::Int)
    kids = GivenSystem[]; tabs = Tuple{Matrix{Float64},Vector{Float64}}[]
    for q in (0, 1)
        E = C["E_$q"][1:n]; M = C["n_$q"][1:n, 1:n]; M = (M + M') / 2
        γ = zeros(n); γ[2:n] .= C["dephase_$q"][2:n]
        R = zeros(n, n)
        for row in axes(C["decay_$q"], 1)
            l, s, r = Int(C["decay_$q"][row, 1]) + 1, Int(C["decay_$q"][row, 2]) + 1, C["decay_$q"][row, 3]
            l <= n && s <= n && (R[l, s] += r)
        end
        p = sortperm(E)
        push!(kids, GivenSystem(Symbol("q$(q + 1)"); energies=E[p], operators=Dict(:n => M[p, p])))
        push!(tabs, (R[p, p], γ[p]))
    end
    c1, c2 = kids
    sys = materialize(Node([c1, c2]; solver=Dense(), keep=lowest(n^2)),
                      [Term(Coefficient(C["g"]), [Factor(:q1, Port(:n, 0)), Factor(:q2, Port(:n, 0))])], (;))
    tg, Amp, detune = C["pulse"]; ωd = C["W_20_50"] + 2π * detune
    drives = [(:q2, Port(:n, 0)) => ((p, t) -> 0 <= t <= tg ? Amp * (exp(-8t * (t - tg) / tg^2) - 1) * cos(ωd * t) : 0.0)]
    return (; sys, c1, c2, drives, tabs, n)
end

# Per child, one decay matrix Σ √R_ls |l⟩⟨s| and one dephasing matrix diag √(2γ): four local operators.
local4(m) = [c => M for (c, (R, γ)) in zip((m.c1, m.c2), m.tabs) for M in (ComplexF64.(sqrt.(R)), ComplexF64.(Diagonal(sqrt.(2γ))))]

# Every nonzero entry of the per-child tables as its own local operator, the same noise as the tables.
function local_equiv(m)
    ops = Pair[]
    for (c, (R, γ)) in zip((m.c1, m.c2), m.tabs)
        k = length(γ)
        for s in 1:k, l in 1:k
            l != s && R[l, s] > 0 || continue
            M = zeros(ComplexF64, k, k); M[l, s] = sqrt(R[l, s]); push!(ops, c => M)
        end
        for l in 1:k
            γ[l] > 0 || continue
            M = zeros(ComplexF64, k, k); M[l, l] = sqrt(2γ[l]); push!(ops, c => M)
        end
    end
    return ops
end

# Dense random collapse operators on the K dressed states, seeded, of a size that keeps the solve meaningful.
dense_cops(K, m) = [0.01 .* randn(MersenneTwister(20261215 + k), ComplexF64, K, K) for k in 1:m]

# A random density, Hermitian, unit trace, seeded.
function density(N)
    A = randn(MersenneTwister(7), ComplexF64, N, N)
    ρ = A * A'
    return ρ / tr(ρ)
end

# ---- timing ---------------------------------------------------------------------------------------------------------

const P0 = QuantumToolbox.NullParameters()

# Milliseconds per call of `L.data(w, v, v, p, t)` at times spread over the gate, after warm-up. The GPU is synchronized
# after each call. Repeats fill about `budget` seconds, at least MIN_REPEATS and at most 1000.
const MIN_REPEATS = 15
function time_calls(L, ρ, gpu::Bool; budget::Float64)
    F = L.data
    v = gpu ? CuArray(vec(ComplexF64.(ρ))) : vec(ComplexF64.(ρ))
    w = similar(v)
    sync() = gpu && CUDA.synchronize()
    for k in 1:3
        F(w, v, v, P0, 10.0 + k); sync()
    end
    t0 = time_ns(); F(w, v, v, P0, 20.0); sync(); one = (time_ns() - t0) / 1e9
    reps = clamp(ceil(Int, budget / max(one, 1e-6)), MIN_REPEATS, 1000)
    ms = Float64[]
    for t in range(2.0, 48.0; length=reps)
        t0 = time_ns()
        F(w, v, v, P0, t); sync()
        push!(ms, (time_ns() - t0) / 1e6)
    end
    return Dict{String,Any}("median_ms" => median(ms), "min_ms" => minimum(ms), "repeats" => reps,
                            "finite" => all(isfinite, Array(w)))
end

function build(case, X, C, smoke, on, kernels::Symbol)
    if case == "dressed_tables"
        m = xgate(X, smoke ? 40 : 300, true)
        L, _ = drive_liouvillian(m.sys, m.drives; jumps=m.R, dephasing=m.g, on)
        return L, m.K, Dict("K" => m.K, "levels" => "ranked")
    elseif startswith(case, "dressed_cops")
        k = parse(Int, case[13:end]); K = smoke ? 20 : 60; k = smoke ? (k == 10 ? 2 : 5) : k
        m = xgate(X, K, false)
        L, _ = drive_liouvillian(m.sys, m.drives; c_ops=dense_cops(K, k), on)
        return L, K, Dict("K" => K, "levels" => "lowest", "c_ops" => k)
    end
    m = packet(C, smoke ? 6 : 24)
    N = m.n^2
    kw = case == "bare_none" ? (;) :
         case == "bare_tables" ? (; jumps=[m.c1 => m.tabs[1][1], m.c2 => m.tabs[2][1]],
                                    dephasing=[m.c1 => m.tabs[1][2], m.c2 => m.tabs[2][2]]) :
         case == "bare_local4" ? (; c_ops=local4(m)) : (; c_ops=local_equiv(m))
    L, _ = drive_liouvillian(m.sys, m.drives; basis=:bare, on, kernels, kw...)
    info = Dict{String,Any}("N" => N, "n_per_child" => m.n, "kernels" => String(kernels))
    haskey(kw, :c_ops) && (info["c_ops"] = length(kw.c_ops))
    case == "bare_local4" && (info["note"] = "a cost example, not the noise model of the tables")
    case == "bare_local_equiv" && (info["note"] = "the noise of the tables, one local operator per table entry")
    return L, N, info
end

function main()
    o = parse_args(ARGS)
    smoke = o["smoke"]; budget = parse(Float64, o["budget"])
    X = deserialize(joinpath(o["inputs"], "xgate_inputs.jls"))
    C = deserialize(joinpath(o["inputs"], "cz_inputs.jls"))
    commit = try readchomp(`git -C $(pkgdir(KronFreeCircuits)) rev-parse --short HEAD`) catch; "unknown" end
    meta = Dict{String,Any}("package" => pkgdir(KronFreeCircuits), "commit" => commit, "host" => gethostname(),
                            "date" => string(now()), "julia_threads" => Threads.nthreads(), "blas_threads_cpu" => o["blas"],
                            "smoke" => smoke, "budget_s" => budget, "gpu" => CUDA.functional() ? CUDA.name(CUDA.device()) : "none",
                            "cpu" => Sys.cpu_info()[1].model, "julia" => string(VERSION), "args" => ARGS,
                            "kernels" => o["kernels"])
    println("rhs_timing at $(meta["package"]) $(commit), $(meta["julia_threads"]) Julia threads, smoke $smoke, ",
            "bare kernels :$(o["kernels"])")
    rows = Dict{String,Any}[]
    for dev in o["devices"]
        gpu = dev == "gpu"
        gpu && !CUDA.functional() && (println("no functional GPU, skipping the device runs"); continue)
        BLAS.set_num_threads(gpu ? 1 : parse(Int, o["blas"]))
        on = gpu ? CuArray : Array
        for case in o["cases"]
            L, N, info = build(case, X, C, smoke, on, Symbol(o["kernels"]))
            r = time_calls(L, density(N), gpu; budget)
            merge!(r, info, Dict("case" => case, "device" => dev))
            r["finite"] || error("$case on $dev gave a result that is not finite")
            push!(rows, r)
            println("SUMMARY rhs_ms ", rpad(case, 18), rpad(dev, 4), " median ", round(r["median_ms"]; sigdigits=4),
                    " ms  min ", round(r["min_ms"]; sigdigits=4), " ms  (", r["repeats"], " calls, ",
                    join(("$k = $v" for (k, v) in info), ", "), ")")
            flush(stdout)
            L = nothing; GC.gc(); gpu && CUDA.reclaim()
        end
    end
    # derived figures: the tables as a fraction of the commutator, the same noise as local operators against the tables,
    # and the GPU target of the brief (commutator plus tables at most 5.1 ms per call)
    getrow(case, dev) = (i = findfirst(r -> r["case"] == case && r["device"] == dev, rows); i === nothing ? nothing : rows[i])
    get_ms(case, dev) = (r = getrow(case, dev); r === nothing ? nothing : r["median_ms"])
    # The extra cost of case `a` over case `b`, as a fraction of `b`. It is a difference of two medians, so it is flagged as
    # within the timing scatter when it is not larger than the sum of the two spreads median − minimum.
    function extra(a, b, dev, label)
        ra, rb = getrow(a, dev), getrow(b, dev)
        d = ra["median_ms"] - rb["median_ms"]
        scatter = (ra["median_ms"] - ra["min_ms"]) + (rb["median_ms"] - rb["min_ms"])
        inside = abs(d) <= scatter
        pct = round(100 * d / rb["median_ms"]; digits=1)
        println("SUMMARY bare $label on $dev = ", inside ? "within scatter ($(pct) %, difference $(round(d; sigdigits=3)) ms, " *
                "scatter $(round(scatter; sigdigits=3)) ms)" : "$(pct) % (difference $(round(d; sigdigits=3)) ms, scatter " *
                "$(round(scatter; sigdigits=3)) ms)")
        return Dict("fraction" => d / rb["median_ms"], "difference_ms" => d, "scatter_ms" => scatter, "within_scatter" => inside)
    end
    derived = Dict{String,Any}()
    for dev in o["devices"]
        none, tabs, l4, eq = get_ms("bare_none", dev), get_ms("bare_tables", dev), get_ms("bare_local4", dev),
                             get_ms("bare_local_equiv", dev)
        if none !== nothing && tabs !== nothing
            t = extra("bare_tables", "bare_none", dev, "tables / commutator (the extra cost of the tables over the call without noise)")
            derived["tables_over_commutator_$dev"] = t
            if eq !== nothing
                # the whole call with the same noise as local operators against the whole call with tables, and the
                # noise parts alone, which mean something only where the tables cost more than the timing scatter
                derived["local_equiv_call_over_tables_call_$dev"] = eq / tabs
                println("SUMMARY bare same noise as $(getrow("bare_local_equiv", dev)["c_ops"]) ",
                        "local c_ops / tables on $dev = ", round(eq / tabs; sigdigits=3), "x per call")
                if !t["within_scatter"] && tabs - none > 0.02none
                    derived["local_equiv_noise_over_tables_noise_$dev"] = (eq - none) / (tabs - none)
                    println("SUMMARY bare noise part, local c_ops / tables on $dev = ",
                            round((eq - none) / (tabs - none); sigdigits=3), "x")
                else
                    println("SUMMARY bare noise part, local c_ops / tables on $dev: the tables cost is within the scatter ",
                            "or below 2 % of the commutator here, no ratio of noise parts")
                end
            end
            if l4 !== nothing
                derived["local4_over_commutator_$dev"] = extra("bare_local4", "bare_none", dev,
                    "four local c_ops / commutator (a cost example, not the noise model of the tables)")
            end
        end
    end
    t = get_ms("bare_tables", "gpu")
    if t !== nothing && !smoke
        derived["bare_tables_gpu_target_ms"] = 5.1
        derived["bare_tables_gpu_within_target"] = t <= 5.1
        println("SUMMARY bare_tables gpu ", round(t; sigdigits=4), " ms per call, target 5.1 ms or less: ",
                t <= 5.1 ? "WITHIN" : "MISS")
    end
    out = isempty(o["out"]) ? joinpath(@__DIR__, "results", "$(gethostname())-$(Dates.format(now(), "yyyymmdd-HHMMSS"))",
                                       "rhs_timing.json") : o["out"]
    mkpath(dirname(out))
    open(io -> JSON3.pretty(io, Dict("meta" => meta, "rows" => rows, "derived" => derived)), out, "w")
    println("wrote ", out)
end

main()

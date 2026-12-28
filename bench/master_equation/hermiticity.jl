# How far the solution of a drive_liouvillian object drifts from a Hermitian density at mesolve's default tolerances,
# dressed basis against bare basis. A measurement for the project owner, not a pass or fail.
#
# The problem is the manual's two coupled transmons (six kept states each, the root keeps all 36 product states, so both
# bases describe it), two drives on the charges of the two transmons at their lowest transitions, 20 ns, from a mixed
# start state with coherences. Noise variants, each a row per basis
#   none           no collapse operators
#   cops           per transmon one decay matrix and one dephasing matrix, as local `child => M` in the bare basis and as
#                  their dressed equivalents V' kron(…) V in the dressed basis (the same physics)
#   tables         per-child tables in the bare basis, and in the dressed basis the same noise model, every rank-one
#                  operator of the tables rotated into the dressed basis and given as dressed c_ops (20 of them)
#   dressed_table  the dressed basis only, a dressed table with the same rates between the dressed states of each pair
#                  of product states (the dressed secular model, a different noise model from the per-child tables)
# For each basis, frame (interaction, lab) and variant it solves with mesolve's defaults and with Vern9 at reltol 1e-12,
# abstol 1e-14, and reports the right-hand-side calls of the default solve, the largest entry of the difference of the
# two lab-frame final states, the norm of the anti-Hermitian part ‖ρ − ρ†‖/2 of the default solve's final state and its
# trace error. Then the same dressed default solves with the state made Hermitian after every step by a callback (here,
# not in the package). For those rows the drift is the largest ‖ρ − ρ†‖/2 seen just before a projection.
#
# Right-hand-side calls come in two columns. `rhs_calls` is the solver's own count of function evaluations
# (`stats.nf` of the ODE solution, the problem built by QuantumToolbox's mesolveProblem and solved by SciMLBase.solve, as
# mesolve does). `coefficient_calls` counts the calls of drive 1's coefficient function.
#
#   julia --project=test/quantumtoolbox -t 8 bench/master_equation/hermiticity.jl [--out FILE] [--tend NS]
using LinearAlgebra, Dates, UUIDs
using QuantumToolbox, KronFreeCircuits, KronFreeCircuits.TimeEvolution
import JSON3

# SciMLBase (solve, DiscreteCallback) and OrdinaryDiffEqVerner (Vern9) are dependencies of QuantumToolbox, in the
# environment's manifest but not direct dependencies, so they are loaded by their package ids.
function _load(name, uuid)
    try
        return Base.require(Base.PkgId(UUID(uuid), name))
    catch e
        error("hermiticity.jl needs $name ($uuid) in the environment's manifest, as a dependency of QuantumToolbox. " *
              "Run it with --project=test/quantumtoolbox. Loading failed with $(sprint(showerror, e))")
    end
end
const SB = _load("SciMLBase", "0bca4576-84f4-4d90-8ffe-ffa030f20462")
const Vern9 = _load("OrdinaryDiffEqVerner", "79d7bb75-1356-48c1-b8c0-6832512096c2").Vern9
# mesolve's own defaults, read from QuantumToolbox (its default algorithm is DP5)
const DEFAULT = let d = QuantumToolbox.default_ode_solver_options(ComplexF64)
    (alg=QuantumToolbox.DP5(), reltol=Float64(d.reltol), abstol=Float64(d.abstol))
end
const TIGHT = (alg=Vern9(), reltol=1e-12, abstol=1e-14)

function args()
    o = Dict("out" => "", "tend" => "20")
    for i in 1:2:length(ARGS)
        startswith(ARGS[i], "--") && i < length(ARGS) || error("arguments are --out FILE and --tend NS")
        o[ARGS[i][3:end]] = ARGS[i+1]
    end
    return o
end

function problem()
    spec = load_spec(joinpath(pkgdir(KronFreeCircuits), "test", "fixtures", "generated", "two_transmons.json"))
    leaf(i) = Node([Symbol("phi_$i") => ChargeBasis(15)]; keep=lowest(6), ports=[(Symbol("phi_$i"), nport())])
    t1, t2 = leaf(1), leaf(2)
    root = Node([t1, t2]; solver=Dense(), keep=lowest(36), ports=[(:phi_1, nport()), (:phi_2, nport())])
    sys = materialize(root, spec, (E_J1=30.0, E_C1=1.2, n_g1=0.25, E_J2=25.0, E_C2=1.0, n_g2=0.0, g=0.3))
    e1, e2 = energies(sys, t1), energies(sys, t2)
    calls = Ref(0)
    f1(p, t) = (calls[] += 1; 0.05 * cos(2π * (e1[2] - e1[1]) * t))       # GHz
    f2(p, t) = 0.04 * cos(2π * (e2[2] - e2[1]) * t)
    drives = [(:phi_1, nport()) => f1, (:phi_2, nport()) => f2]
    # per transmon, decay down the ladder and a dephasing that grows with the level (1/ns)
    R = zeros(6, 6); for l in 1:5; R[l, l+1] = 0.05 * l; end
    g = 0.01 .* (0:5)
    M = ComplexF64.(sqrt.(R)); Dg = ComplexF64.(Diagonal(sqrt.(2g)))
    V = eigenvectors(sys); I6 = Matrix{ComplexF64}(I, 6, 6)
    on1(X) = V' * kron(I6, X) * V                                           # axis 1 last in kron
    on2(X) = V' * kron(X, I6) * V
    bare_cops = [t1 => M, t1 => Dg, t2 => M, t2 => Dg]
    dressed_cops = [on1(M), on1(Dg), on2(M), on2(Dg)]
    # the rank-one operators of the per-child tables, rotated into the dressed basis: the same model as the bare tables
    rank1 = Matrix{ComplexF64}[]
    for s in 1:6, l in 1:6
        R[l, s] > 0 || continue
        E = zeros(ComplexF64, 6, 6); E[l, s] = sqrt(R[l, s]); push!(rank1, E)
    end
    for l in 1:6
        g[l] > 0 || continue
        E = zeros(ComplexF64, 6, 6); E[l, l] = sqrt(2g[l]); push!(rank1, E)
    end
    table_cops = vcat([on1(E) for E in rank1], [on2(E) for E in rank1])
    di(l) = dressed_index(sys, l)
    Rd = zeros(36, 36); gd = zeros(36)
    for j in 1:6, l in 1:6, s in 1:6
        R[l, s] > 0 || continue
        Rd[di((l, j)), di((s, j))] += R[l, s]                               # transmon 1 jumps, transmon 2 in j
        Rd[di((j, l)), di((j, s))] += R[l, s]                               # transmon 2 jumps, transmon 1 in j
    end
    for i in 1:6, j in 1:6
        gd[di((i, j))] = g[i] + g[j]
    end
    rows = [("none", :dressed, (;)), ("none", :bare, (;)),
            ("cops", :dressed, (; c_ops=dressed_cops)), ("cops", :bare, (; c_ops=bare_cops)),
            ("tables", :dressed, (; c_ops=table_cops)), ("tables", :bare, (; jumps=[t1 => R, t2 => R], dephasing=[t1 => g, t2 => g])),
            ("dressed_table", :dressed, (; jumps=Rd, dephasing=gd))]
    # a mixed start state with coherences inside each transmon and between them, in the bare basis
    ψ = (qt_ket(sys, (1, 1); basis=:bare) + qt_ket(sys, (2, 1); basis=:bare) + qt_ket(sys, (1, 2); basis=:bare)) / √3
    ρb = 0.8 * ket2dm(ψ) + 0.2 * ket2dm(qt_ket(sys, (2, 2); basis=:bare))
    ρd = to_dressed(sys, ρb; density=true)
    ρd = Qobj((ρd.data + ρd.data') / 2; dims=36)                           # Hermitian to the bit
    return (; sys, drives, rows, ρb, ρd, calls, V, n_table_cops=length(table_cops))
end

# A callback that makes the state Hermitian after every step and records the largest ‖ρ − ρ†‖/2 it removes.
function hermitize_cb(n, drift::Ref{Float64})
    affect!(integ) = begin
        R = reshape(integ.u, n, n)
        drift[] = max(drift[], norm(R - R') / 2)
        R .= (R .+ R') ./ 2
        SB.u_modified!(integ, true)
    end
    return SB.DiscreteCallback((u, t, integ) -> true, affect!; save_positions=(false, false))
end

# One solve through QuantumToolbox's own problem and SciMLBase.solve, as mesolve does, so the solver's statistics are
# kept. Returns the final state as the solver holds it, its time and the number of function evaluations.
function solve_counted(L, ρ0, T, s; kwargs...)
    prob = mesolveProblem(L, ρ0, [0.0, T]; progress_bar=Val(false), reltol=s.reltol, abstol=s.abstol, maxiters=10^8,
                          kwargs...)
    sol = SB.solve(prob.prob, s.alg)
    SB.successful_retcode(sol.retcode) || error("the solve returned $(sol.retcode)")
    n = size(ρ0, 1)
    ρ = Qobj(reshape(Vector(sol.u[end]), n, n); dims=n)
    return ρ, sol.t[end], sol.stats.nf
end

desc(s) = "$(nameof(typeof(s.alg))) reltol $(s.reltol) abstol $(s.abstol)"

function main()
    o = args(); T = parse(Float64, o["tend"])
    P = problem()
    println("default solve: ", desc(DEFAULT), ". Tight solve: ", desc(TIGHT), ". ", P.n_table_cops,
            " dressed c_ops carry the per-child tables in the dressed basis.")
    println("The one '[ Info: to_lab with a bare-basis frame ...' line below is the package's one-time reminder of the ",
            "order of conversions, not a warning.")
    flush(stdout)
    rows = Dict{String,Any}[]
    tight_lab = Dict{Tuple{String,String,String},Matrix{ComplexF64}}()
    for (variant, basis, kw) in P.rows, frame in (:interaction, :lab)
        L, fr = drive_liouvillian(P.sys, P.drives; basis, frame, kw...)
        ρ0 = basis === :bare ? P.ρb : P.ρd
        n = size(ρ0, 1)
        ρt, tt, _ = solve_counted(L, ρ0, T, TIGHT)
        ρtl = to_lab(fr, ρt, tt).data
        tight_lab[(variant, string(basis), string(frame))] = ρtl
        for cb in (basis === :dressed ? (false, true) : (false,))
            drift = Ref(0.0)
            P.calls[] = 0
            ρs, ts, nf = cb ? solve_counted(L, ρ0, T, DEFAULT; callback=hermitize_cb(n, drift)) :
                              solve_counted(L, ρ0, T, DEFAULT)
            x = ρs.data
            r = Dict{String,Any}("variant" => variant, "basis" => string(basis), "frame" => string(frame),
                                 "hermitize_callback" => cb, "rhs_calls" => nf, "coefficient_calls" => P.calls[],
                                 "error_vs_tight" => maximum(abs, to_lab(fr, ρs, ts).data - ρtl),
                                 "final_antihermitian_norm" => norm(x - x') / 2, "trace_error" => abs(tr(x) - 1),
                                 "tight_antihermitian_norm" => norm(ρt.data - ρt.data') / 2)
            # the drift: the final state's for a plain solve, the largest removed by the projections for the callback
            r["drift"] = cb ? drift[] : r["final_antihermitian_norm"]
            push!(rows, r)
            println("SUMMARY hermiticity ", rpad(variant, 14), rpad(string(basis), 8), rpad(string(frame), 12),
                    cb ? "callback  " : "          ", "calls ", lpad(nf, 6), " (coefficient ", lpad(P.calls[], 6), ")",
                    "  error ", round(r["error_vs_tight"]; sigdigits=3),
                    cb ? "  drift before projection " : "  anti-Hermitian ", round(r["drift"]; sigdigits=3),
                    "  trace error ", round(r["trace_error"]; sigdigits=3))
            flush(stdout)
        end
    end
    # the two bases on the same physics (none, cops, tables), tight solves in the dressed basis: a check of the problem
    checks = Dict{String,Any}()
    for variant in ("none", "cops", "tables"), frame in ("interaction", "lab")
        ρb = P.V' * tight_lab[(variant, "bare", frame)] * P.V
        d = maximum(abs, ρb - tight_lab[(variant, "dressed", frame)])
        checks["bare_vs_dressed_$(variant)_$(frame)"] = d
        println("SUMMARY hermiticity check bare against dressed, $variant, $frame: ", round(d; sigdigits=3))
    end
    out = isempty(o["out"]) ? joinpath(@__DIR__, "results", "$(gethostname())-$(Dates.format(now(), "yyyymmdd-HHMMSS"))",
                                       "hermiticity.json") : o["out"]
    mkpath(dirname(out))
    commit = try readchomp(`git -C $(pkgdir(KronFreeCircuits)) rev-parse --short HEAD`) catch; "unknown" end
    meta = Dict("commit" => commit, "date" => string(now()), "tend_ns" => T, "default" => desc(DEFAULT),
                "tight" => desc(TIGHT), "julia_threads" => Threads.nthreads(), "dressed_table_cops" => P.n_table_cops,
                "rhs_calls" => "stats.nf of the ODE solution", "coefficient_calls" => "calls of drive 1's coefficient")
    open(io -> JSON3.pretty(io, Dict("meta" => meta, "rows" => rows, "checks" => checks)), out, "w")
    println("wrote ", out)
end

main()

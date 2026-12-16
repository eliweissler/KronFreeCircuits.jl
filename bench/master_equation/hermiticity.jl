# How far the solution of a drive_liouvillian object drifts from a Hermitian density at mesolve's default tolerances,
# dressed basis against bare basis. A measurement for the project owner, not a pass or fail.
#
# The problem is the manual's two coupled transmons (six kept states each, the root keeps all 36 product states, so both
# bases describe it), two drives on the charges of the two transmons at their lowest transitions, 20 ns, from a mixed
# start state with coherences. Noise in three variants
#   none     no collapse operators
#   cops     per transmon one decay matrix and one dephasing matrix, as local `child => M` in the bare basis and as
#            their dressed equivalents V' kron(…) V in the dressed basis (the same physics)
#   tables   per-child tables in the bare basis, and in the dressed basis a dressed table with the same rates between
#            the dressed states of each pair of product states (a different noise model, see the manual)
# For each basis, frame (interaction, lab) and variant it solves with mesolve's defaults (DP5, reltol 1e-6, abstol 1e-8)
# and with Vern9 at reltol 1e-12, abstol 1e-14, and reports the right-hand-side calls of the default solve, the largest
# entry of the difference of the two lab-frame final states, the norm of the anti-Hermitian part ‖ρ − ρ†‖/2 of the
# default solve's final state and its trace error. Then the same dressed default solves with the state made Hermitian
# after every step by a callback (here, not in the package).
#
#   julia --project=test/quantumtoolbox -t 8 bench/master_equation/hermiticity.jl [--out FILE] [--tend NS]
using LinearAlgebra, Dates
using QuantumToolbox, KronFreeCircuits
import JSON3

const SB = first(m for (id, m) in Base.loaded_modules if id.name == "SciMLBase")
const Vern9 = first(m for (id, m) in Base.loaded_modules if id.name == "OrdinaryDiffEqVerner").Vern9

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
    bare_cops = [t1 => M, t1 => Dg, t2 => M, t2 => Dg]
    dressed_cops = [V' * kron(I6, M) * V, V' * kron(I6, Dg) * V, V' * kron(M, I6) * V, V' * kron(Dg, I6) * V]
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
    variants = Dict(
        "none" => (bare=(;), dressed=(;)),
        "cops" => (bare=(; c_ops=bare_cops), dressed=(; c_ops=dressed_cops)),
        "tables" => (bare=(; jumps=[t1 => R, t2 => R], dephasing=[t1 => g, t2 => g]), dressed=(; jumps=Rd, dephasing=gd)))
    # a mixed start state with coherences inside each transmon and between them, in the bare basis
    ψ = (qt_ket(sys, (1, 1); basis=:bare) + qt_ket(sys, (2, 1); basis=:bare) + qt_ket(sys, (1, 2); basis=:bare)) / √3
    ρb = 0.8 * ket2dm(ψ) + 0.2 * ket2dm(qt_ket(sys, (2, 2); basis=:bare))
    ρd = to_dressed(sys, ρb; density=true)
    ρd = Qobj((ρd.data + ρd.data') / 2; dims=36)                           # Hermitian to the bit
    return (; sys, drives, variants, ρb, ρd, calls, V)
end

hermitize_cb(n) = SB.DiscreteCallback((u, t, integ) -> true,
                                       integ -> (R = reshape(integ.u, n, n); R .= (R .+ R') ./ 2; SB.u_modified!(integ, true));
                                       save_positions=(false, false))

function main()
    o = args(); T = parse(Float64, o["tend"])
    P = problem()
    rows = Dict{String,Any}[]
    tight_lab = Dict{Tuple{String,String,String},Matrix{ComplexF64}}()
    for variant in ("none", "cops", "tables"), basis in (:dressed, :bare), frame in (:interaction, :lab)
        kw = getproperty(P.variants[variant], basis)
        L, fr = drive_liouvillian(P.sys, P.drives; basis, frame, kw...)
        ρ0 = basis === :bare ? P.ρb : P.ρd
        lab(sol) = to_lab(fr, sol.states[end], sol.times_states[end]).data
        tight = mesolve(L, ρ0, [0.0, T]; alg=Vern9(), reltol=1e-12, abstol=1e-14, maxiters=10^8, progress_bar=Val(false))
        ρt = lab(tight)
        tight_lab[(variant, string(basis), string(frame))] = ρt
        for cb in (basis === :dressed ? (false, true) : (false,))
            P.calls[] = 0
            sol = cb ? mesolve(L, ρ0, [0.0, T]; callback=hermitize_cb(size(ρ0, 1)), progress_bar=Val(false)) :
                       mesolve(L, ρ0, [0.0, T]; progress_bar=Val(false))
            ρs = sol.states[end].data                                         # as the solver holds it
            r = Dict{String,Any}("variant" => variant, "basis" => string(basis), "frame" => string(frame),
                                 "hermitize_callback" => cb, "rhs_calls" => P.calls[],
                                 "error_vs_tight" => maximum(abs, lab(sol) - ρt),
                                 "antihermitian_norm" => norm(ρs - ρs') / 2, "trace_error" => abs(tr(ρs) - 1),
                                 "tight_antihermitian_norm" => norm(tight.states[end].data - tight.states[end].data') / 2)
            push!(rows, r)
            println("SUMMARY hermiticity ", rpad(variant, 7), rpad(string(basis), 8), rpad(string(frame), 12),
                    cb ? "callback  " : "          ", "calls ", lpad(r["rhs_calls"], 6),
                    "  error ", round(r["error_vs_tight"]; sigdigits=3), "  anti-Hermitian ",
                    round(r["antihermitian_norm"]; sigdigits=3), "  trace error ", round(r["trace_error"]; sigdigits=3))
            flush(stdout)
        end
    end
    # the two bases on the same physics (none and cops), tight solves in the dressed basis: a check of the problem
    checks = Dict{String,Any}()
    for variant in ("none", "cops"), frame in ("interaction", "lab")
        ρb = P.V' * tight_lab[(variant, "bare", frame)] * P.V
        d = maximum(abs, ρb - tight_lab[(variant, "dressed", frame)])
        checks["bare_vs_dressed_$(variant)_$(frame)"] = d
        println("SUMMARY hermiticity check bare against dressed, $variant, $frame: ", round(d; sigdigits=3))
    end
    out = isempty(o["out"]) ? joinpath(@__DIR__, "results", "$(gethostname())-$(Dates.format(now(), "yyyymmdd-HHMMSS"))",
                                       "hermiticity.json") : o["out"]
    mkpath(dirname(out))
    commit = try readchomp(`git -C $(pkgdir(KronFreeCircuits)) rev-parse --short HEAD`) catch; "unknown" end
    meta = Dict("commit" => commit, "date" => string(now()), "tend_ns" => T, "default" => "DP5 reltol 1e-6 abstol 1e-8",
                "tight" => "Vern9 reltol 1e-12 abstol 1e-14", "julia_threads" => Threads.nthreads())
    open(io -> JSON3.pretty(io, Dict("meta" => meta, "rows" => rows, "checks" => checks)), out, "w")
    println("wrote ", out)
end

main()

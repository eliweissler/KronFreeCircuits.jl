# optimize_pulse with circuit parameters next to the pulse. A fluxonium at half flux whose flux pulse x(t) enters as E_L x φ, and two
# transmons whose first junction gets the flux x(t), as −E_J1 cos(φ + x). The helpers come from the files before this one.
using KronFreeCircuits: augment, bare_child, node_timings, UnionReport

const JO_FLUX, JO_JUNCTION = (:phi_1, phiport()), [(:phi_1, cosphi()), (:phi_1, sinphi())]
const JO_θ, JO_CIRCUIT = (E_J=5.7, E_C=1.4, E_L=0.8, varphi_ext=1.0π), (E_C=(0.8, 2.0), E_L=(0.4, 1.4))
# The grid is wide enough for every circuit within JO_CIRCUIT
jo_leaf(keep=lowest(8)) = Node([:phi_1 => PhaseGrid(-8π, 6π, 211)]; solver=Dense(), compute=12, keep, ports=[JO_FLUX])
jo_solve(node=jo_leaf(), θ=JO_θ; kw...) = materialize(node, EG_FLUXONIUM, θ; kw...)
const JO_SYS, JO_X = jo_solve(), gate_loss(GL_X, [1, 2]; correction=gl_x_phases)
jo_flux(x, θ) = θ.E_L * x
const JO_PULSE = TonePulse(2.5; frequencies=[0.4], cosine=[0.2], sine=[0.1])
const JO_DRIVES = [JO_FLUX => (JO_PULSE, jo_flux)]
jo_run(drives=JO_DRIVES; sys=JO_SYS, max_amplitude=0.5, circuit=JO_CIRCUIT, kw...) = optimize_pulse(JO_X, sys, drives; max_amplitude, circuit, kw...)

# What the solver sees of a run, as a function of its scaled changes u. Those of the circuit are the last ones
function jo_problem(loss, sys, drives, circuit; start=(), free=(:cosine, :frequencies), logarithm=false, kw...)
    moving, parts = OP_X._moving(drives, 0.5, free, (;), false)
    return OP_X.PulseProblem(loss, sys, start, first(moving).start.T, sys.root.node, first.(drives), parts, moving, true, logarithm,
                             (; MG_TIGHT..., kw...), :run, OP_X._circuit_parameters(circuit, sys, first.(drives), parts, :dressed))
end
jo_fd(problem, u, i) = eg_fd(h -> OP_X._evaluate(problem, u .+ h .* (eachindex(u) .== i), false).objective, 2e-4)

const JO_TRANSMONS = eg_solve(Node([Node([:phi_1 => ChargeBasis(8)]; keep=lowest(3), ports=JO_JUNCTION), eg_leaf(2)]; solver=Dense(), keep=lowest(9), ports=JO_JUNCTION))
const JO_JUNCTION_DRIVES = (pulse = TonePulse(4.0; frequencies=[15.7], cosine=[0.15]);
                            [JO_JUNCTION[1] => (pulse, (x, θ) -> θ.E_J1 * (1 - cos(x))), JO_JUNCTION[2] => (pulse, (x, θ) -> θ.E_J1 * sin(x))])
@testset "the gradient along the circuit and the pulse ($name, $noise)" for (name, loss, sys, drives, circuit) in (
            ("a fluxonium", JO_X, JO_SYS, JO_DRIVES, JO_CIRCUIT),
            ("one pulse under two ports", gate_loss(GL_X, MG_LABELS; correction=gl_x_phases), JO_TRANSMONS, JO_JUNCTION_DRIVES, (E_J1=(25.0, 40.0), g=(0.1, 0.4)))),
        (noise, rates) in (("no noise", (;)), ("first order", (1e-3, :first_order)), ("master", (1e-3, :master)))
    n = length(energies(sys))
    kw = isempty(rates) ? (;) : (; jumps=fn_jumps(n, rates[1]), dephasing=fn_dephasing(n, rates[1]), noise=rates[2])
    problem = jo_problem(loss, sys, drives, circuit; kw...); u = [0.1, -0.2, 0.3, -0.4]; r = ps_quietly(() -> OP_X._evaluate(problem, u, true))
    @test r.value ≈ ps_quietly(() -> OP_X._evaluate(problem, u, false)).value rtol = 1e-14
    @test 0.01 < r.value < 0.95
    for i in (1, 3, 4)
        fd = ps_quietly(() -> jo_fd(problem, u, i))
        @test abs(fd) > 0.04
        @test r.gradient[i] ≈ fd atol = 1e-6
    end
end

# θ.E_L x and 0.8x are the same drive at the start, and only the first one moves with E_L
@testset "the part of the gradient that stands in the maps" begin
    problem(map) = jo_problem(JO_X, JO_SYS, [JO_FLUX => (JO_PULSE, map)], JO_CIRCUIT); u = zeros(4)
    follows, stays = (OP_X._evaluate(problem(map), u, true) for map in (jo_flux, (x, θ) -> 0.8x))
    slopes = [OP_X._moved(q, 0.0, true)[2] for q in problem(jo_flux).circuit]
    r = evolution_gradient(JO_X, JO_SYS, [JO_FLUX => (p, t) -> 0.8JO_PULSE(t)], 2.5; wrt=(:E_C, :E_L), MG_TIGHT...)
    explicit = sum(r.drives[:, 1] .* JO_PULSE.(r.times)); @test abs(explicit) > 0.1
    @test stays.gradient[3:4] ./ slopes ≈ collect(r.parameters) rtol = 1e-7
    @test follows.gradient[3:4] ./ slopes ≈ collect(r.parameters) + [0, explicit] rtol = 1e-7
    @test follows.gradient[1:2] ≈ stays.gradient[1:2] rtol = 1e-7
end

@testset "a fixed drive with a map adds its own part" begin
    problem(map) = jo_problem(JO_X, JO_SYS, [JO_DRIVES; JO_FLUX => ((p, t) -> p * sinpi(t / 2.5)^2, map)], JO_CIRCUIT; params=0.1)
    u = [0.1, -0.2, 0.3, -0.4]; a, b = (OP_X._evaluate(problem(map), u, true).gradient for map in (jo_flux, (x, θ) -> x))
    @test a[4] ≈ jo_fd(problem(jo_flux), u, 4) atol = 1e-6
    @test b[4] ≈ jo_fd(problem((x, θ) -> x), u, 4) atol = 1e-6
end

@testset "the result holds its circuit" begin
    r = ps_quietly(() -> jo_run(; maxiters=5))                             # one of the pulses it tries reaches the highest kept states
    @test r.value < r.start_value && keys(r.circuit) == keys(JO_CIRCUIT) && r.circuit != JO_θ[keys(JO_CIRCUIT)]
    @test all(JO_CIRCUIT[k][1] < r.circuit[k] < JO_CIRCUIT[k][2] for k in keys(r.circuit))
    @test r.sys.θ == merge(JO_θ, r.circuit) && r.sys.spec === JO_SYS.spec && energies(r.sys) == energies(jo_solve(JO_SYS.root.node, r.sys.θ))
    @test evolution_gradient(JO_X, r.sys, r.drives, 2.5; reltol=1e-9, alg=QuantumToolbox.Vern7()).value ≈ r.value atol = 1e-7
    @test r.check ≈ r.value rtol = 1e-3
    still = jo_run(; callback=at_once)                                     # nothing moved
    @test still.sys === JO_SYS && still.circuit == JO_θ[keys(JO_CIRCUIT)]
    fixed = optimize_pulse(JO_X, JO_SYS, JO_DRIVES; max_amplitude=0.5, maxiters=2)
    @test fixed.sys === JO_SYS && fixed.circuit === nothing
    tuned = jo_run(; free=(), maxiters=5)                                  # the circuit alone
    @test tuned.pulses[1] === JO_PULSE && tuned.value < tuned.start_value && tuned.circuit != JO_θ[keys(JO_CIRCUIT)]
    edge = jo_run(; circuit=(E_C=(1.4, 2.4),), callback=at_once)           # moved in from its limit by 1% of the range
    @test edge.circuit.E_C ≈ 1.41
    @test edge.start_value ≈ jo_run(; sys=jo_solve(jo_leaf(), eg_shift(JO_θ, :E_C, 0.01)), callback=at_once).start_value rtol = 1e-10
end

# The tree has one node, so node_timings has one record for each circuit that was solved
@testset "a run solves each circuit once" begin
    r, solved = ps_quietly(() -> node_timings(() -> jo_run(; maxiters=6)))
    @test r.solution.stats.gevals > 2 && 1 < length(solved) < length(r.history)      # the first circuit is the one that was given
    run = OP_X.Run(jo_problem(JO_X, JO_SYS, JO_DRIVES, JO_CIRCUIT; reltol=1e-7))
    _, solved = node_timings(() -> foreach(k -> OP_X._visit!(run, [0.1k, 0, 0.2, 0.3], k == 4), 1:4))
    @test length(solved) == 1 && run.visits == 4
end

@testset "a solver without gradients moves the circuit too" begin
    r = jo_run(; solver=ParticleSwarm(), maxiters=20, free=(:cosine,), reltol=1e-6)
    @test r.value < r.start_value && r.circuit != JO_θ[keys(JO_CIRCUIT)]
    @test all(JO_CIRCUIT[k][1] <= r.circuit[k] <= JO_CIRCUIT[k][2] for k in keys(r.circuit))
end

# A gate shorter than a period of the qubit, with a flux of at most 0.01 Φ₀. The pulse alone is too weak
@testset "pulse and circuit find a gate that the pulse alone does not" begin
    start = WaveformPulse(t -> 0.05sinpi(t / 2.5) * cos(2π * 0.37 * (t - 1.25)), 2.5; band=(0, 1.4)); drives = [JO_FLUX => (start, jo_flux)]
    alone, both = (ps_quietly(() -> jo_run(drives; max_amplitude=0.02π, circuit, maxiters=60)) for circuit in (nothing, JO_CIRCUIT))
    @test both.start_value == alone.start_value && both.value < alone.value / 10
end

# The first run raises E_J1 until the first excitation of the first transmon leaves the energy window. Its label then falls on the state of
# the second one. The other two lower E_C until a ninth state comes into the window
jo_window() = eg_solve(Node([eg_leaf(1), eg_leaf(2)]; solver=Dense(), keep=within(14.0), compute=9, ports=EG_KEYS), merge(EG_θ, (; E_J1=24.0)))
jo_lose_label() = optimize_pulse(gate_loss([0 1 0; 1 0 0; 0 0 1], [(1, 1), (2, 1), (1, 2)]; correction=U -> Diagonal(cis.(-angle.([U[1, 2], U[2, 1], U[3, 3]])))),
    jo_window(), [EG_KEYS[1] => (TonePulse(6.0; frequencies=[14.2], cosine=[0.1]), (x, θ) -> x)]; max_amplitude=0.4, free=(), circuit=(E_J1=(22.0, 27.0),))
jo_second(ψ) = (y = zero(ψ); y[2] = -2ψ[2]; (1 - abs2(ψ[2]), y))
@testset "a circuit that fails on the way leaves the best result ($name)" for (name, run, reason, tried) in (
        ("labels", jo_lose_label, "stand for the same dressed state", 2),
        ("ψ0", () -> optimize_pulse(jo_second, jo_solve(jo_leaf(within(25.0))), JO_DRIVES, Qobj(ComplexF64.(1:8 .== 1); dims=8); max_amplitude=0.5, circuit=(E_C=(0.8, 2.0),)),
            "the start state has 8 rows and the node keeps 9 states", 3),
        ("rates", () -> jo_run(; sys=jo_solve(jo_leaf(within(25.0))), circuit=(E_C=(0.8, 2.0),), jumps=fill(1e-5, 8, 8)), "jumps must be 9×9", 3))
    logs, r = Test.collect_test_logs(run); l = last(logs)
    @test occursin("stopped by an error", l.message) && occursin(reason, sprint(showerror, first(l.kwargs[:exception])))
    @test r.value == minimum(r.history) == last(r.history) < r.start_value && length(r.history) == tried
    @test string(r.retcode) == "Failure" && isnan(r.check) && r.solution === nothing
    # the circuit of the best point and not the one that failed
    @test r.sys.θ[keys(r.circuit)] == r.circuit && length(energies(r.sys)) == (name == "labels" ? 3 : 8)
end

@testset "a derivative of the circuit that is not a number" begin
    equal = eg_solve(eg_root(), merge(EG_θ, (E_J2=30.0, E_C2=1.2, n_g1=0.0, n_g2=0.0, g=0.0)))       # the first excitations of the two cross here
    drives = [EG_KEYS[1] => (OP_START, (x, θ) -> x)]; loss = gate_loss(GL_X, [1, 2]; correction=gl_x_phases)
    run(circuit) = ps_quietly(() -> optimize_pulse(loss, equal, drives; max_amplitude=0.4, circuit, maxiters=1))
    @test_throws ["ArgumentError", "derivative along g is NaN", "levels that cross"] run((g=(-0.1, 0.1),))
    @test run((E_C1=(1.0, 1.4),)).value > 0                                # this one does not couple the two
    # the map of a drive can be the reason too
    @test_throws ["ArgumentError", "derivative along E_L is", "map"] jo_run([JO_FLUX => (JO_PULSE, (x, θ) -> θ.E_L * x + 0sqrt(θ.E_L - 0.8))])
end

@testset "requests with circuit that would go wrong" begin
    form = ["ArgumentError", "port => (f, (x, θ) -> "]
    @test_throws form jo_run([JO_FLUX => JO_PULSE])
    @test_throws form jo_run([JO_DRIVES; JO_FLUX => (p, t) -> 0.1])
    @test_throws ["ArgumentError", "E_X", "E_J, E_C, E_L, varphi_ext"] jo_run(; circuit=(E_X=(0.8, 2.0),))
    for limits in ((2.0, 0.8), (0.8, Inf), 1.0, [0.8, 2.0])
        @test_throws ["ArgumentError", "circuit must give a finite (low, high) with low < high for E_C"] jo_run(; circuit=(E_C=limits,))
    end
    for circuit in ((0.8, 2.0), (;), [:E_C])
        @test_throws ["ArgumentError", "circuit must be", "with the comma"] jo_run(; circuit)
    end
    @test_throws ["ArgumentError", "1.4 of E_C", "(1.5, 2.0)"] jo_run(; circuit=(E_C=(1.5, 2.0),))
    @test_throws ["ArgumentError", "wrt", "circuit"] jo_run(; wrt=:E_C)
    @test_throws ["ArgumentError", "basis=:bare", "circuit"] jo_run(; basis=:bare)
    @test_throws ["ArgumentError", "free is empty"] jo_run(; free=(), circuit=nothing)
    @test_throws ["ArgumentError", "no term of the circuit depends on extra"] jo_run(; sys=jo_solve(jo_leaf(), merge(JO_θ, (extra=1.0,))), circuit=(extra=(0.0, 2.0),))
    # Trees that cannot be solved again at another circuit
    sys = eg_solve(eg_root()); root = sys.root.node; leaf = root.children[1]
    run(sys) = optimize_pulse(gate_loss(GL_X, MG_LABELS), sys, [EG_KEYS[1] => (OP_START, (x, θ) -> x)]; max_amplitude=0.4, circuit=(g=(0.1, 0.4),))
    bare = bare_child(root, sys.terms, sys.θ, leaf)
    child = augment(root, sys.terms, sys.θ, leaf, bare, Matrix{ComplexF64}(bare.vectors), UnionReport(["bare"], [3], [0]))
    @test_throws ["ArgumentError", "augmented"] run(materialize(root, load_spec(fixture("two_transmons.json")), EG_θ; augmented=[child]))
    given = Node([eg_leaf(1), eg_leaf(2), GivenSystem(:r; energies=[0.0, 5.0], operators=Dict(:x => [0 1; 1 0]))]; solver=Dense(), keep=lowest(9), ports=EG_KEYS)
    coupling = Term[Term(Coefficient(0.1), [Factor(:phi_1, nport()), Factor(:r, Port(:x, 0))])]
    @test_throws ["ArgumentError", "GivenSystem :r"] run(materialize(given, load_spec(fixture("two_transmons.json")), EG_θ; extra_terms=coupling))
    for kw in ((; phase=:follow), (; keep=follow(), phase=:positive_sector))
        node = Node(root.children; solver=Dense(), keep=lowest(9), ports=EG_KEYS, kw...); spec = load_spec(fixture("two_transmons.json"))
        @test_throws ["ArgumentError", "previous"] run(materialize(node, spec, EG_θ; previous=sys))
    end
end

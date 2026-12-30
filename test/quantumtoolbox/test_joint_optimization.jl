# optimize_pulse with circuit parameters next to the pulse. A fluxonium at half flux whose flux pulse x(t) enters as E_L x φ, and two
# transmons whose first junction gets the flux x(t), as −E_J1 cos(φ + x). The helpers come from the files before this one.
using KronFreeCircuits: augment, bare_child, node_timings, UnionReport, SelectionRule, Solver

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
function jo_problem(loss, sys, drives, circuit; start=(), free=(:cosine, :frequencies), bounds=(;), mapped=true, logarithm=false, kw...)
    moving, parts = OP_X._moving(drives, 0.5, free, bounds, !mapped)
    return OP_X.PulseProblem(loss, sys, start, first(moving).start.T, sys.root.node, first.(drives), parts, moving, mapped, logarithm,
                             (; MG_TIGHT..., kw...), :run, OP_X._circuit_parameters(circuit, sys, first.(drives), parts, :dressed))
end
jo_quiet(logs) = all(l -> occursin("highest quarter", l.message), logs)      # strong pulses reach the highest kept states, and nothing else is wrong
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
    problem = jo_problem(loss, sys, drives, circuit; kw...); u = [0.1, -0.2, 0.3, -0.4]
    logs, r = Test.collect_test_logs(() -> OP_X._evaluate(problem, u, true)); @test jo_quiet(logs)
    @test r.value ≈ ps_quietly(() -> OP_X._evaluate(problem, u, false)).value rtol = 1e-14
    @test 0.01 < r.value < 0.95
    for i in (1, 3, 4)
        fd = ps_quietly(() -> jo_fd(problem, u, i))
        @test abs(fd) > 0.04
        @test r.gradient[i] ≈ fd atol = 1e-6
    end
end

# A loss without a correction sees every phase of the gate
@testset "the gradient with the logarithm, the box of a solver and a loss that sees the phases" begin
    problem = jo_problem(gate_loss([1 -im; -im 1] / sqrt(2), [1, 2]), JO_SYS, JO_DRIVES, JO_CIRCUIT; logarithm=true, mapped=false, bounds=(; frequencies=(-0.2, 0.2)))
    u = [0.1, -0.02, 0.3, -0.4]; r = OP_X._evaluate(problem, u, true)
    @test r.objective ≈ log10(r.value) && problem.latest[].sys.θ[keys(JO_CIRCUIT)] == (E_C=1.4 + 0.6 * 0.3, E_L=0.8 - 0.5 * 0.4)
    @test all(i -> abs(r.gradient[i]) > 0.04 && isapprox(r.gradient[i], jo_fd(problem, u, i); atol=1e-6), 1:4)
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
    logs, r = Test.collect_test_logs(() -> jo_run(; maxiters=5)); @test jo_quiet(logs)
    @test r.value < r.start_value && keys(r.circuit) == keys(JO_CIRCUIT) && r.circuit != JO_θ[keys(JO_CIRCUIT)]
    @test all(JO_CIRCUIT[k][1] < r.circuit[k] < JO_CIRCUIT[k][2] for k in keys(r.circuit))
    @test r.sys.θ == merge(JO_θ, r.circuit) && r.sys.spec === JO_SYS.spec && energies(r.sys) == energies(jo_solve(JO_SYS.root.node, r.sys.θ))
    @test evolution_gradient(JO_X, r.sys, r.drives, 2.5; reltol=1e-9, alg=QuantumToolbox.Vern7()).value ≈ r.value atol = 1e-7
    @test r.check ≈ r.value rtol = 1e-3
    still = jo_run(; callback=at_once)                                     # nothing moved
    @test still.sys === JO_SYS && still.circuit == JO_θ[keys(JO_CIRCUIT)]
    fixed = optimize_pulse(JO_X, JO_SYS, JO_DRIVES; max_amplitude=0.5, maxiters=2)
    @test fixed.sys === JO_SYS && fixed.circuit === nothing
    tuned = @test_logs jo_run(; free=(), maxiters=5)                       # the circuit alone, and nothing to warn about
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

# The first excitations of two transmons cross at E_J1 = 21.6, just above the start. The pulse drives the second transmon, so the loss of the
# kept states 1 and 2 is small on the other side only. In the tree of three the first child holds the two.
const JO_SECOND = TonePulse(6.0; frequencies=[13.056], cosine=[0.12], shape=(sigma=1.5,))
jo_pair(keep=lowest(9); leaf=eg_leaf(1)) = eg_solve(Node([leaf, eg_leaf(2)]; solver=Dense(), keep, ports=EG_KEYS), merge(EG_θ, (; E_J1=21.3, g=0.02)))
function jo_three(keep=lowest(6))
    n(i) = (Symbol("phi_$i"), nport()); leaf(i) = Node([Symbol("phi_$i") => ChargeBasis(8)]; keep=lowest(3), ports=[n(i)])
    root = Node([Node([leaf(1), leaf(2)]; solver=Dense(), keep, ports=[n(1), n(2)]), leaf(3)]; solver=Dense(), keep=lowest(10), ports=[n(1), n(2)])
    return materialize(root, load_spec(fixture("three_transmons.json")), merge(three_transmons_params(g=0.02), (; E_J1=21.3)))
end
jo_cross(loss, sys, start...; key=(:phi_2, nport()), pulse=JO_SECOND, kw...) = Test.collect_test_logs(() -> optimize_pulse(loss, sys, [key => (pulse, (x, θ) -> x)],
    start...; max_amplitude=0.3, free=(), circuit=(E_J1=(18.0, 28.0),), maxiters=10, kw...))
jo_x(labels) = gate_loss(GL_X, labels; correction=gl_x_phases)
jo_down(ψ) = (y = zero(ψ); y[1, 1] = -2ψ[1, 1]; (1 - abs2(ψ[1, 1]), y))    # from the kept state 2 to 1
jo_downρ(ρ) = (y = zero(ρ); y[1, 1, 1] = -1; (1 - real(ρ[1, 1, 1]), y))
# The start is σx and σy of the kept states 1 and 2, with nothing on the diagonal. It is good when σx + iσy = 2|1⟩⟨2| ends as |2⟩⟨1| up to a phase
const JO_σ = [Qobj([(i, j) == (1, 2) ? z : (i, j) == (2, 1) ? conj(z) : 0im for i in 1:9, j in 1:9]; dims=9) for z in (1.0 + 0im, -1.0im)]
jo_swap(ρ) = (z = (ρ[2, 1, 1] + im * ρ[2, 1, 2]) / 2; y = zero(ρ); y[2, 1, 1] = -z; y[2, 1, 2] = im * z; (1 - abs2(z), y))
const JO_OTHER = "at the final circuit there may be other states than in the given system behind"
@testset "states that are others at the final circuit give a warning ($name)" for (name, run, says) in (
        ("an integer label", () -> jo_cross(jo_x([1, 2]), jo_pair()), "$JO_OTHER label 2, "),
        ("rates", () -> jo_cross(jo_x([1, 2]), jo_pair(); jumps=fill(1e-6, 9, 9)), "$JO_OTHER label 2, "),
        ("a crossing inside a child", () -> jo_cross(jo_x([(1, 1), (2, 1)]), jo_three()), "$JO_OTHER label (2, 1), "),
        ("ψ0", () -> jo_cross(jo_down, jo_pair(), Qobj(ComplexF64.(1:9 .== 2); dims=9)), "$JO_OTHER state 2 of ψ0, "),
        ("a density", () -> jo_cross(jo_downρ, jo_pair(), [ket2dm(Qobj(ComplexF64.(1:9 .== 2); dims=9))]; noise=:master), "$JO_OTHER state 2 of ψ0, "),
        ("densities with an empty diagonal", () -> jo_cross(jo_swap, jo_pair(), JO_σ; noise=:master), "$JO_OTHER state 2 of ψ0, "),
        # the given state is number 3 after the crossing, and only two are kept
        ("a crossing with a state that is not kept", () -> jo_cross(jo_x([1, 2]), jo_pair(lowest(2))), "$JO_OTHER label 2, "),
        ("a crossing with a state that a child does not keep", () -> jo_cross(jo_x([(1, 1), (2, 1)]), jo_three(lowest(2))), "$JO_OTHER label (2, 1), "))
    logs, r = run(); l = only(filter(l -> occursin(JO_OTHER, l.message), logs))
    @test r.circuit.E_J1 > 22 && occursin(says, l.message) && occursin("keep=follow(eigenvectors(sys, node))", l.message)
    @test occursin("a state that is not kept, and keeping more states shows which it is", l.message)
    @test occursin("The rates in jumps and dephasing count the kept states too", l.message) == (name == "rates")
end
# The ways out that the warning names. Product labels do not go over at a crossing of two transmons, and a node that follows keeps its order.
@testset "states that stay give no warning ($name)" for (name, loss, sys) in (
        ("product labels", jo_x([(1, 1), (2, 1)]), jo_pair()), ("on the other side of the crossing", jo_x([(1, 1), (1, 2)]), jo_pair()),
        ("a root that follows", jo_x([1, 2]), jo_pair(follow(eigenvectors(jo_pair())))),
        ("a child that follows", jo_x([(1, 1), (2, 1)]), (sys = jo_three(); jo_three(follow(eigenvectors(sys, sys.root.node.children[1]))))))
    logs, r = jo_cross(loss, sys); @test r.sys !== sys && r.value < r.start_value && jo_quiet(logs)
end
# The run ends at the limit just before the crossing, where state 2 is nearly half of the given state 3
@testset "a state that mixes with another kept state gives no warning" begin
    sys = jo_pair(); logs, r = jo_cross(jo_x([1, 2]), sys; circuit=(E_J1=(18.0, 21.57),)); @test jo_quiet(logs) && r.value < r.start_value
    overlaps = abs2.(KronFreeCircuits._child_overlap(sys.root, r.sys.root)[2, :]); @test 0.4 < overlaps[3] < overlaps[2] < 0.6
end
# A drive of the first transmon that fits it on the other side. Its state is number 3 there and has kept its label, but rates stay on number 2
@testset "a product label that crosses with its state gives a warning only for rates" begin
    sys = jo_pair(); pulse = TonePulse(6.0; frequencies=[13.15], cosine=[0.12], shape=(sigma=1.5,))
    logs, r = jo_cross(jo_x([(1, 1), (2, 1)]), sys; key=EG_KEYS[1], pulse); @test isempty(logs)
    @test r.value < r.start_value / 2 && [dressed_index(s, (2, 1)) for s in (sys, r.sys)] == [2, 3]
    for rates in ((; jumps=[(i, j) == (1, 2) ? 1e-5 : 0.0 for i in 1:9, j in 1:9]), (; dephasing=1e-5 * (1:9 .== 2)))
        logs, r = jo_cross(jo_x([(1, 1), (2, 1)]), sys; key=EG_KEYS[1], pulse, rates...); l = only(filter(l -> occursin("optimize_pulse", l.message), logs))
        @test dressed_index(r.sys, (2, 1)) == 3 && !occursin(JO_OTHER, l.message) && !occursin("label (1, 1)", l.message)
        @test all(occursin(l.message), ("label (2, 1) went from 2 to 3", "the same state", "jumps and dephasing", "limits in circuit", "second run"))
    end
end
@testset "states that cannot be compared give a warning" begin
    leaf = Node([:phi_1 => ChargeBasis(8)]; compute=5, keep=within(24.5), ports=[EG_KEYS[1]])      # the third state leaves the window
    logs, r = jo_cross(jo_x([1, 2]), jo_pair(lowest(5); leaf)); l = only(filter(l -> occursin("could not be compared", l.message), logs))
    @test r.sys.root.dims == [2, 3] && l.kwargs[:exception] isa ArgumentError && !any(l -> occursin(JO_OTHER, l.message), logs)
end

# The given system follows `previous` and each new circuit would follow the reference alone, or whatever a rule of the user does without `previous`
struct JOReads <: SelectionRule end
KronFreeCircuits.select(::JOReads, ctx::KronFreeCircuits.SelectionContext) = ctx.previous === nothing ? [1, 2, 3, 4] : [1, 3, 2, 5]
@testset "a system that keeps other states than its new circuits is refused ($(nameof(typeof(keep))))" for keep in (follow(eigenvectors(jo_pair(lowest(4)))), JOReads())
    solve(; kw...) = materialize(Node([eg_leaf(1), eg_leaf(2)]; solver=Dense(), keep, phase=:positive_sector, ports=EG_KEYS), load_spec(fixture("two_transmons.json")),
                                 merge(EG_θ, (; E_J1=21.3, g=0.02)); kw...)
    other = solve(; previous=jo_pair(indices([1, 3, 2, 5]))); @test other.root.kept == [1, 3, 2, 5]
    @test_throws ["ArgumentError", "modes [:phi_1, :phi_2]", "[1, 3, 2, 5]", "[1, 2, 3, 4]", "previous", "follow(eigenvectors(sys, node))"] jo_cross(jo_x([1, 2]), other)
    (_, r), solved = node_timings(() -> jo_cross(jo_x([(1, 1), (2, 1)]), solve(); maxiters=1))      # allowed without `previous`
    @test r.value < r.start_value && length(solved) == 3 * (1 + 1 + length(r.history) - 1)          # the tree of the test, the one at the start and the trials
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

struct JOSolver <: Solver end
KronFreeCircuits.solve(::JOSolver, H, m; kwargs...) = KronFreeCircuits.solve(Dense(), H, m; kwargs...)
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
    run(sys) = optimize_pulse(gate_loss(GL_X, MG_LABELS), sys, [EG_KEYS[1] => (OP_START, (x, θ) -> x)]; max_amplitude=0.4, circuit=(g=(0.1, 0.4),), maxiters=1)
    bare = bare_child(root, sys.terms, sys.θ, leaf)
    child = augment(root, sys.terms, sys.θ, leaf, bare, Matrix{ComplexF64}(bare.vectors), UnionReport(["bare"], [3], [0]))
    @test_throws ["ArgumentError", "augmented"] run(materialize(root, load_spec(fixture("two_transmons.json")), EG_θ; augmented=[child]))
    given = Node([eg_leaf(1), eg_leaf(2), GivenSystem(:r; energies=[0.0, 5.0], operators=Dict(:x => [0 1; 1 0]))]; solver=Dense(), keep=lowest(9), ports=EG_KEYS)
    coupling = Term[Term(Coefficient(0.1), [Factor(:phi_1, nport()), Factor(:r, Port(:x, 0))])]
    @test_throws ["ArgumentError", "GivenSystem :r"] run(materialize(given, load_spec(fixture("two_transmons.json")), EG_θ; extra_terms=coupling))
    for (kw, way) in (((; phase=:follow), "solved without `previous`"), ((; keep=follow(), phase=:positive_sector), "keep=follow(eigenvectors(sys, node))"))
        node = Node(root.children; solver=Dense(), keep=lowest(9), ports=EG_KEYS, kw...); spec = load_spec(fixture("two_transmons.json"))
        @test_throws ["ArgumentError", "followed a previous solution", way] run(materialize(node, spec, EG_θ; previous=sys))
    end
    # A loaded system whose solver is not there
    path = joinpath(mktempdir(), "sys.jld2"); save_system(path, eg_solve(Node(root.children; solver=JOSolver(), compute=9, keep=lowest(9), ports=EG_KEYS)))
    @test_throws ["ArgumentError", "solver JOSolver", "load_system(path; solvers=[JOSolver])"] run(load_system(path))
    r = ps_quietly(() -> run(load_system(path; solvers=[JOSolver]))); @test r.value < r.start_value && r.circuit.g != EG_θ.g
end

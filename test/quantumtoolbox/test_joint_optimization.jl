# optimize_pulse with circuit parameters next to the pulse. A fluxonium at half flux whose flux pulse x(t) enters as E_L x φ, and two
# transmons whose first junction gets the flux x(t), as −E_J1 cos(φ + x). The helpers come from the files before this one.
using KronFreeCircuits: augment, bare_child, node_timings, Derivatives, UnionReport, SelectionRule, Solver

const JO_FLUX, JO_JUNCTION = (:phi_1, phiport()), [(:phi_1, cosphi()), (:phi_1, sinphi())]
const JO_θ, JO_CIRCUIT = (E_J=5.7, E_C=1.4, E_L=0.8, varphi_ext=1.0π), (E_C=(0.8, 2.0), E_L=(0.4, 1.4))
# The grid is wide enough for every circuit within JO_CIRCUIT
jo_leaf(keep=lowest(8); kw...) = Node([:phi_1 => PhaseGrid(-8π, 6π, 211)]; solver=Dense(), compute=12, keep, ports=[JO_FLUX], kw...)
jo_solve(node=jo_leaf(), θ=JO_θ; kw...) = materialize(node, EG_FLUXONIUM, θ; kw...)
const JO_SYS, JO_X = jo_solve(), gate_loss(GL_X, [1, 2]; correction=gl_x_phases)
jo_flux(x, θ) = θ.E_L * x
jo_down1(ψ) = (y = zero(ψ); y[1] = -2ψ[1]; (1 - abs2(ψ[1]), y))            # to the lowest state
const JO_PULSE = TonePulse(2.5; frequencies=[0.4], cosine=[0.2], sine=[0.1])
const JO_DRIVES = [JO_FLUX => (JO_PULSE, jo_flux)]
jo_run(drives=JO_DRIVES; sys=JO_SYS, max_amplitude=0.5, circuit=JO_CIRCUIT, kw...) = optimize_pulse(JO_X, sys, drives; max_amplitude, circuit, kw...)

# What the solver sees of a run, as a function of its scaled changes u. Those of the circuit are the last ones
function jo_problem(loss, sys, drives, circuit; start=(), free=(:cosine, :frequencies), bounds=(;), mapped=true, logarithm=false, penalty=nothing, kw...)
    moving, parts = OP_X._moving(drives, 0.5, free, bounds, !mapped)
    return OP_X.PulseProblem(loss, sys, start, first(moving).start.T, sys.root.node, first.(drives), parts, moving, mapped, logarithm,
                             (; MG_TIGHT..., kw...), :run, OP_X._circuit_parameters(circuit, sys, first.(drives), parts, :dressed), penalty)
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
    # with these limits the smooth map is off in the last digit at the start, and the circuit must be the given one all the same
    off = (E_L=(0.59, 1.7),); q = only(OP_X._circuit_parameters(off, JO_SYS, [JO_FLUX], [(JO_PULSE, jo_flux)], :dressed))
    @test 0 < abs(first(OP_X._moved(q, 0.0, true)) - 0.8) < 1e-15
    same = jo_run(; circuit=off, callback=at_once); @test same.sys === JO_SYS && same.circuit.E_L == 0.8
    fixed = optimize_pulse(JO_X, JO_SYS, JO_DRIVES; max_amplitude=0.5, maxiters=2)
    @test fixed.sys === JO_SYS && fixed.circuit === nothing
    tuned = @test_logs jo_run(; free=(), maxiters=5)                       # the circuit alone, and nothing to warn about
    @test tuned.pulses[1] === JO_PULSE && tuned.value < tuned.start_value && tuned.circuit != JO_θ[keys(JO_CIRCUIT)]
    edge = jo_run(; circuit=(E_C=(1.4, 2.4),), callback=at_once)           # moved in from its limit by 1% of the range
    @test edge.circuit.E_C ≈ 1.41
    @test edge.start_value ≈ jo_run(; sys=jo_solve(jo_leaf(), eg_shift(JO_θ, :E_C, 0.01)), callback=at_once).start_value rtol = 1e-10
end

# The maps of the drives hold the circuit of the result, and next to another one they would drive with the numbers of the first
@testset "the drives of a run belong to the circuit of its result" begin
    gate, given = gate_loss(GL_X, MG_LABELS), JO_TRANSMONS; own(ψ) = (0.0, zero(ψ))
    r = ps_quietly(() -> optimize_pulse(gate, given, JO_JUNCTION_DRIVES; max_amplitude=0.5, free=(:cosine,), maxiters=1, circuit=(E_J1=(25.0, 40.0), g=(0.1, 0.4))))
    a, b = r.circuit, given.θ; @test a.E_J1 != b.E_J1 && a.g != b.g
    says = ["ArgumentError", "$(JO_JUNCTION[1])", "E_J1 = $(a.E_J1) and not $(b.E_J1)", "g = $(a.g) and not $(b.g)",
            "sys of the result", "result.pulses", "map(pulse(t), sys.θ)"]
    byhand = [key => ((p, t) -> d[2](r.pulses[1](t), given.θ)) for (key, d) in JO_JUNCTION_DRIVES]
    for basis in (:dressed, :bare), run in ((sys, drives) -> evolution_gradient(gate, sys, drives, 4.0; basis),
            (sys, drives) -> evolution_gradient(own, sys, drives, qt_ket(sys, MG_LABELS; basis), 4.0; basis),
            (sys, drives) -> MG_TE._loss_value(gate, sys, drives, 4.0; basis), (sys, drives) -> drive_hamiltonian(sys, drives; basis),
            (sys, drives) -> drive_liouvillian(sys, drives; basis))
        @test_throws says run(given, r.drives)
        @test all(((sys, drives),) -> ps_quietly(() -> run(sys, drives)) !== nothing, ((r.sys, r.drives), (given, byhand)))
    end
end

# A parameter that no term uses may be NaN, as a note
@testset "a drive fits its circuit when both have the same NaN" begin
    sys = jo_solve(jo_leaf(), (; JO_θ..., note=NaN, sign=0.0, count=1)); drive(θ) = [JO_FLUX => OP_X.MappedPulse(JO_PULSE, jo_flux, θ)]
    r = ps_quietly(() -> jo_run(; sys, circuit=nothing, maxiters=1))
    @test drive_hamiltonian(sys, r.drives) !== nothing
    @test drive_hamiltonian(sys, drive((; sys.θ..., sign=-0.0, count=1.0))) !== nothing
    @test_throws "note = 1.0 and not NaN" drive_hamiltonian(sys, drive((; sys.θ..., note=1.0)))
    @test_throws "count = NaN and not 1" drive_hamiltonian(sys, drive((; sys.θ..., count=NaN)))
    @test_throws "note = no value and not NaN" drive_hamiltonian(sys, drive(Base.structdiff(sys.θ, (; note=0))))
end

# Each solve of a complex node sets the phases of its states anew. In a real node only a sign can flip
@testset "a run whose loss sees the phases of the states warns once at its start" begin
    phases, stays = [1 1; 1 -1] / √2, U -> norm(U * U' - I) < 1e-13 ? error("no gate is so perfect") : I(2)
    for (basis, kind) in ((PeriodicGrid(32), :complex), (ChargeBasis(10), :real))
        node = Node([:phi_1 => basis]; solver=Dense(), keep=lowest(4), ports=EG_KEYS[1:1])
        sys = materialize(node, load_spec(fixture("transmon.json")), (E_J=20.0, E_C=1.0, n_g=0.3)); @test KronFreeCircuits.arithmetic(sys) === kind
        drives = [EG_KEYS[1] => (TonePulse(4.0; frequencies=[energies(sys)[2] - energies(sys)[1]], cosine=[0.1]), (x, θ) -> x)]
        function warnings(loss, start...; circuit=(E_J=(15.0, 25.0),))
            logs, r = Test.collect_test_logs(() -> optimize_pulse(loss, sys, drives, start...; max_amplitude=0.5, circuit, maxiters=2))
            return length(r.history) > 1 ? [l.message for l in logs if occursin("sets the phases of its states anew", l.message)] : error("no run")
        end
        seen = warnings(gate_loss(phases, [1, 2])); @test length(seen) == (kind === :complex)
        @test all(m -> occursin("can jump by a little from one circuit to the next", m) && occursin("a correction that takes out the relative phases", m), seen)
        @test isempty(warnings(gate_loss(GL_X, [1, 2]; correction=gl_x_phases))) && isempty(warnings(gate_loss(phases, [1, 2]); circuit=nothing))
        # a loss of the user may see them too, and nothing is known about it. A correction may fail at the gate of the test alone
        @test isempty(warnings(jo_down1, qt_ket(sys, 2))) && isempty(warnings(gate_loss(phases, [1, 2]; correction=stays)))
    end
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
    # a drive of an earlier run would keep the numbers of its own circuit while this one moves
    earlier = OP_X.MappedPulse(JO_PULSE, jo_flux, JO_SYS.θ)
    for second in (earlier, (earlier, (x, θ) -> x))
        @test_throws ["ArgumentError", "$JO_FLUX", "has a map already", "result.pulses", "port => (pulse, (x, θ) -> value)"] jo_run([JO_DRIVES; JO_FLUX => second]; maxiters=1)
    end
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

# A penalty of the user on the first transition of the fluxonium, which stands at JO_F01 at the start
jo_f01(sys) = (E = energies(sys); E[2] - E[1])
const JO_F01 = jo_f01(JO_SYS)
jo_hold(D) = (d = jo_f01(D.sys) - JO_F01; s(x) = (e = energies(D, x); e[2] - e[1]); (1e2 * d^2, (E_C=2e2 * d * s(:E_C), E_L=2e2 * d * s(:E_L))))
@testset "the gradient with a penalty of the user (logarithm=$logarithm, $limits)" for logarithm in (true, false),
        (limits, mapped, bounds) in (("the smooth map", true, (;)), ("the box of a solver", false, (; frequencies=(-0.2, 0.2))))
    make(penalty) = jo_problem(JO_X, JO_SYS, JO_DRIVES, JO_CIRCUIT; penalty, logarithm, mapped, bounds); problem = make(jo_hold)
    u = [0.9, -0.02, 0.3, 0.2]; r = OP_X._evaluate(problem, u, true); alone = OP_X._evaluate(problem, u, false)
    ours = OP_X._amplitude_penalty(only(r.pulses), only(problem.moving)).value; held = jo_hold(derivatives(problem.latest[].sys; wrt=keys(JO_CIRCUIT)))[1]
    @test ours > 0.1 && held > 1 && alone.objective ≈ r.objective ≈ (logarithm ? log10 : identity)(r.value + ours + held)
    @test r.value ≈ OP_X._evaluate(make(nothing), u, false).value             # the loss alone
    for i in 1:4
        @test r.gradient[i] ≈ jo_fd(problem, u, i) atol = 1e-6
    end
    turned = OP_X._evaluate(make(D -> ((v, s) = jo_hold(D); (v, (; s.E_L, s.E_C)))), u, true)     # the names count and not the order
    @test turned.gradient == r.gradient && turned.objective == r.objective
end

# The logarithm takes a loss a little below zero as zero, and nothing of its slope may stay
@testset "the slope of the penalty next to a loss below zero" begin
    below(ψ) = (y = zero(ψ); y[2] = 1; (-5e-7, y)); start = (Qobj(ComplexF64.(1:8 .== 1); dims=8),); u = [0.1, -0.2, 0.3, 0.2]
    problem(penalty, logarithm) = jo_problem(below, JO_SYS, JO_DRIVES, JO_CIRCUIT; start, penalty, logarithm)
    @test all(>(1e-3), abs.(OP_X._evaluate(problem(nothing, false), u, true).gradient))
    p = problem(jo_hold, true); r = OP_X._evaluate(p, u, true); @test iszero(r.gradient[1:2])
    @test all(i -> isapprox(r.gradient[i], jo_fd(p, u, i); atol=1e-6) && abs(r.gradient[i]) > 0.04, 3:4)
end

@testset "a penalty holds the qubit frequency while the pulse and the circuit move" begin
    (_, free), (logs, held) = (Test.collect_test_logs(() -> jo_run(; maxiters=20, kw...)) for kw in ((;), (; penalty=jo_hold))); @test jo_quiet(logs)
    @test abs(jo_f01(free.sys) - JO_F01) > 0.01 && abs(jo_f01(held.sys) - JO_F01) < 1e-3
    @test held.value < held.start_value / 100 && abs(held.circuit.E_C - JO_θ.E_C) > 0.01
    # what the docstring says about its value at the result
    @test log10(held.value + jo_hold(derivatives(held.sys; wrt=keys(held.circuit)))[1] + 1e-12) ≈ held.solution.objective atol = 1e-6
end

@testset "a result with a penalty holds the loss alone" begin
    seen = Float64[]; f(D) = (100 * (D.sys.θ.E_L - 0.7)^2, (E_C=0.0, E_L=200 * (D.sys.θ.E_L - 0.7)))           # it starts at 1 and pulls E_L to 0.7
    r = ps_quietly(() -> jo_run(; penalty=f, maxiters=4, free=(), callback=(state, l) -> (push!(seen, l); false)))
    @test r.start_value == first(r.history) == jo_run(; callback=at_once).start_value && first(seen) ≈ log10(r.start_value + 1)
    @test evolution_gradient(JO_X, r.sys, r.drives, 2.5; reltol=1e-9, alg=QuantumToolbox.Vern7()).value ≈ r.value atol = 1e-7
    @test r.check ≈ r.value rtol = 1e-3
    @test abs(r.sys.θ.E_L - 0.7) < 0.02 && r.value > minimum(r.history)       # the best point has the lowest sum and not the lowest loss
end

# A node that keeps no other states diagonalizes again for its derivatives and says so, once in each call of `derivatives`
@testset "the derivatives and the penalty are formed once for each circuit" begin
    sys = jo_solve(jo_leaf(; retain=:never)); seen = Derivatives[]; watched(D) = (push!(seen, D); jo_hold(D))
    formed(f) = ((logs, _) = Test.collect_test_logs(f; respect_maxlog=false); count(l -> occursin("re-diagonalized", l.message), logs))
    start(; kw...) = OP_X.Run(jo_problem(JO_X, sys, JO_DRIVES, JO_CIRCUIT; reltol=1e-7, kw...)); visit!(run, k, g) = OP_X._visit!(run, [0.1k, 0, 0.2, 0.3], g)
    run = start(; penalty=watched)
    @test formed(() -> foreach(((k, g),) -> visit!(run, k, g), ((1, false), (2, false), (3, true), (1, true)))) == length(seen) == 1
    @test run.visits == 3 && run.problem.latest[].derivatives === only(seen)
    run = start(); @test formed(() -> visit!(run, 1, false)) == 0 && formed(() -> visit!(run, 1, true)) == 1         # without a penalty only the gradient needs them
    run = start(; penalty=D -> error("broken")); ps_quietly(() -> foreach(_ -> (@test_throws "broken" visit!(run, 1, false)), 1:2))      # and it stays broken
    empty!(seen); local r, solved
    @test formed(() -> ((r, solved) = node_timings(() -> jo_run(; sys, penalty=watched, maxiters=10)))) == length(seen) == length(solved) + 1
    @test r.solution.stats.gevals < length(seen) && allunique(D.sys.θ for D in seen)
end

@testset "a solver without gradients runs with a penalty" begin
    free, held = (jo_run(; solver=NelderMead(), maxiters=40, free=(:cosine,), reltol=1e-6, kw...) for kw in ((;), (; penalty=jo_hold)))
    @test held.value < held.start_value && abs(jo_f01(held.sys) - JO_F01) < abs(jo_f01(free.sys) - JO_F01) / 10
end

@testset "a penalty that fails on the way leaves the best result ($reason)" for (bad, reason) in (
        (D -> error("my own error"), "my own error"), (D -> (1.0, (E_C=NaN, E_L=0.0)), "NaN as the slope along E_C at E_C = "), (D -> (-1.0, (E_C=0.0, E_L=0.0)), "Pass logarithm=false"))
    n = Ref(0); logs, r = Test.collect_test_logs(() -> jo_run(; penalty=D -> (n[] += 1) > 3 ? bad(D) : jo_hold(D)))
    l = only(filter(l -> occursin("stopped by an error", l.message), logs)); @test occursin(reason, sprint(showerror, first(l.kwargs[:exception])))
    @test length(r.history) == 3 && r.value < r.start_value && r.sys.θ[keys(r.circuit)] == r.circuit
    @test string(r.retcode) == "Failure" && isnan(r.check) && r.solution === nothing
    @test_throws reason jo_run(; penalty=bad)                              # at the start there is nothing to save
end

@testset "a penalty that is refused" begin
    run(y; kw...) = jo_run(; penalty=D -> y, callback=at_once, kw...); zeros2 = (E_C=0.0, E_L=0.0)
    @test_throws ["ArgumentError", "penalty", "limits in circuit"] run((1.0, zeros2); circuit=nothing)
    form = ["ArgumentError", "penalty must return", "(value, (; E_C=slope, E_L=slope))"]
    for penalty in (0.1, () -> (1.0, zeros2), (D, x) -> (1.0, zeros2), (x::Number) -> (1.0, zeros2))
        @test_throws [form..., "from the Derivatives of a circuit"] jo_run(; penalty, callback=at_once)
    end
    for y in (1.0, nothing, zeros2, [1.0, zeros2], (1.0,), (1.0, 2.0), (1.0, (1.0, 2.0)), (1.0, Dict(:E_C => 0.0, :E_L => 0.0)), (1.0, zeros2, 0.0))
        @test_throws [form..., "got a $(typeof(y))"] run(y)
    end
    @test_throws ["(value, (; E_C=slope))"] run((1.0, 2.0); circuit=(E_C=(0.8, 2.0),))
    for slopes in ((E_C=0.0,), (;), (E_C=0.0, E_J=0.0), (E_C=0.0, E_L=0.0, E_J=0.0))
        @test_throws [form..., "got the names $(keys(slopes))"] run((1.0, slopes))
    end
    for (y, says) in (((NaN, zeros2), "NaN as the value"), ((Inf, zeros2), "Inf as the value"), ((1.0im, zeros2), "0.0 + 1.0im as the value"), (("1", zeros2), "\"1\" as the value"),
                      ((1.0, (E_C=0.0, E_L=NaN)), "NaN as the slope along E_L"), ((1.0, (E_C=[0.0], E_L=0.0)), "[0.0] as the slope along E_C"))
        @test_throws ["ArgumentError", "penalty gave $says at E_C = 1.4, E_L = 0.8", "finite real number"] run(y)
    end
    hinted(message) = occursin("Levels that cross", message)               # which gives a NaN and never a string
    @test_throws !hinted run(("1", zeros2))
    @test_throws hinted run((NaN, zeros2))
    @test_throws ["ArgumentError", "penalty gave -0.1 as the value at E_C = 1.4, E_L = 0.8", "logarithm=false"] run((-0.1, zeros2))
    r = run((-0.1, zeros2); logarithm=false); @test r.solution.objective ≈ r.value - 0.1
end

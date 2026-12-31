# optimize_pulse on an X gate of the first of two transmons, and the value of evolution_gradient without its gradient. The
# circuit, its drives and `eg_loss` are those of test_evolution_gradient.jl, here with enough kept states for strong pulses.
using OptimizationOptimJL: BFGS, LBFGS, NelderMead, Newton, ParticleSwarm, SimulatedAnnealing

const OP_X = Base.get_extension(KronFreeCircuits, :KronFreeCircuitsOptimizationExt)
op_leaf(i) = Node([Symbol("phi_$i") => ChargeBasis(8)]; keep=lowest(7), ports=[EG_KEYS[i]])
const OP_ROOT = Node([op_leaf(1), op_leaf(2)]; solver=Dense(), keep=lowest(30))
const OP_SYS = eg_solve(OP_ROOT)

@testset "optimize_pulse" begin
    X = [0 1; 1 0]; phases = U -> Diagonal(cis.(-angle.(diag(U * X')))); ls = [(1, 1), (2, 1)]
    sys = OP_SYS; E = energies(sys); f = E[dressed_index(sys, ls[2])] - E[dressed_index(sys, ls[1])]
    loss = gate_loss(X, ls; correction=phases); start = TonePulse(12.0; frequencies=[f + 0.02], cosine=[0.06]); key = EG_KEYS[1]
    r = optimize_pulse(loss, sys, [key => start]; max_amplitude=0.4)
    @test r.value < 1e-3 < r.start_value
    @test r.value ≈ r.check rtol = 0.1
    @test r.value ≈ minimum(r.history) rtol = 0.1
    @test maximum(t -> abs(r.pulses[1](t)), 0:0.01:12) <= 0.4 * 1.01
    @test r.value ≈ evolution_gradient(loss, sys, r.drives, 12.0; reltol=1e-9).value atol = 1e-7       # ready to use again
    # the weak transitions need few more points than the strong ones alone, which take 5022 and 8224
    points(; kw...) = length(evolution_gradient(loss, sys, [key => start], 12.0; kw...).times)
    @test points() < 7000 && points(; reltol=1e-8, alg=QuantumToolbox.Vern7()) < 9500
    w = optimize_pulse(loss, sys, [key => WaveformPulse(r.pulses[1], 12.0; band=(0, 20))]; max_amplitude=0.4, maxiters=20)
    @test w.value <= r.value * 1.05

    # a start above the limit, so strong that it reaches the highest kept states on the way
    high = @test_logs (:warn, r"highest quarter") match_mode = :any optimize_pulse(loss, sys, [key => TonePulse(12.0; frequencies=[f], cosine=[0.5])]; max_amplitude=0.3)
    @test maximum(t -> abs(high.pulses[1](t)), 0:0.01:12) <= 0.3 * 1.01 && high.value < 1e-4

    # what moves
    only_amp = optimize_pulse(loss, sys, [key => start]; max_amplitude=0.4, free=(:cosine,), maxiters=3).pulses[1]
    @test only_amp.frequencies == start.frequencies && only_amp.sine == start.sine && only_amp.cosine != start.cosine
    s = optimize_pulse(loss, sys, [key => start]; max_amplitude=0.4, free=(:cosine, :sigma), bounds=(sigma=(2.0, 4.0),), maxiters=5).pulses[1]
    @test 2 <= s.shape.sigma <= 4 && s.shape.sigma != 3
    @test_throws "sigma" optimize_pulse(loss, sys, [key => start]; max_amplitude=0.4, free=(:sigma,))

    # one pulse under two ports is one pulse, two equal pulses are two
    twin = TonePulse(12.0; frequencies=[f + 0.02], cosine=[0.06])
    @test length(optimize_pulse(loss, sys, [key => start, EG_KEYS[2] => start]; max_amplitude=0.4, maxiters=2).pulses) == 1
    @test length(optimize_pulse(loss, sys, [key => start, EG_KEYS[2] => twin]; max_amplitude=0.4, maxiters=2).pulses) == 2

    # a drive that is a function of the pulse and of the circuit
    m = optimize_pulse(loss, sys, [key => (start, (x, θ) -> x + θ.g * x^3)]; max_amplitude=0.4)
    @test m.value < 1e-3 && @inferred(last(m.drives[1])(nothing, 5.0)) ≈ (x = m.pulses[1](5.0); x + 0.3x^3)

    # a solver without gradients goes through the same call, and every free parameter then needs limits. Its points are random
    logs, ps = Test.collect_test_logs(; min_level=Base.CoreLogging.Warn) do
        optimize_pulse(loss, sys, [key => start]; max_amplitude=0.4, bounds=(frequencies=(-0.05, 0.05),), solver=ParticleSwarm(), maxiters=5, reltol=1e-6)
    end
    peak = maximum(t -> abs(ps.pulses[1](t)), OP_X._grid(ps.pulses[1], 10))
    warned(text) = count(l -> occursin(text, l.message), logs)
    @test ps.value <= ps.start_value && warned("max_amplitude = 0.4") == (peak > 0.4 * 1.01)
    @test warned("max_amplitude = 0.4") + warned("nothing better than the start") == length(logs)
    @test_throws "frequencies" optimize_pulse(loss, sys, [key => start]; max_amplitude=0.4, solver=ParticleSwarm())

    # the best pulse survives an error in the middle, here in the first value of the fourth pulse, and an own callback can stop
    n = Ref(0); fails = ψ -> ((n[] += 1) > 5 && error("broken"); eg_loss(ψ))
    logs, e = Test.collect_test_logs(() -> optimize_pulse(fails, sys, [key => start], qt_ket(sys, ls); max_amplitude=0.4))
    (thrown, trace) = only(logs).kwargs[:exception]                       # the logger prints both, so the message leaves them out
    @test only(logs).message == "optimize_pulse: stopped by an error. The result is the best pulse up to there, without the check at a tighter tolerance"
    @test thrown == ErrorException("broken") && !isempty(trace)
    @test e.value == minimum(e.history) && length(e.history) == 3
    @test length(optimize_pulse(loss, sys, [key => start]; max_amplitude=0.4, callback=(s, l) -> s.iter >= 2).history) < length(r.history)

    @test_throws "logarithm=false" optimize_pulse(ψ -> (eg_loss(ψ)[1] - 5, eg_loss(ψ)[2]), sys, [key => start], qt_ket(sys, ls); max_amplitude=0.4)
    @test_throws "pulse" optimize_pulse(loss, sys, [key => (p, t) -> 0.1]; max_amplitude=0.4)
    @test_throws "length" optimize_pulse(loss, sys, [key => start, EG_KEYS[2] => TonePulse(11.0; frequencies=[f], cosine=[0.1])]; max_amplitude=0.4)
    @test_throws UndefKeywordError optimize_pulse(loss, sys, [key => start])
end

@testset "the value without the gradient" begin
    sys = OP_SYS; R = [i < j ? 1e-4 : 0.0 for i in 1:30, j in 1:30]; g = fill(1e-4, 30)
    value(a...; kw...) = KronFreeCircuits.TimeEvolution._loss_value(a...; kw...)
    for kw in ((;), (; jumps=R))
        a = (gate_loss([0 1; 1 0], [(1, 1), (2, 1)]), sys, eg_drives(), EG_T)
        @test value(a...; EG_TIGHT..., kw...) ≈ evolution_gradient(a...; EG_TIGHT..., kw...).value atol = 1e-9
    end
    # a ket, a stack, one that takes the noise through the density, and a solve with fewer points than a block of the quadrature
    for (labels, T) in (((2, 1), EG_T), (EG_LABELS, EG_T), (collect(1:7), EG_T), (EG_LABELS, 0.01))
        a = (eg_loss, sys, eg_drives(), qt_ket(sys, labels), T)
        for kw in ((; jumps=R), (; dephasing=g))
            exact = evolution_gradient(a...; EG_TIGHT..., kw...)
            @test exact.noise > 1e-7
            for on in (CUDA.functional() ? (Array, CuArray) : (Array,))
                @test value(a...; EG_TIGHT..., kw..., on) ≈ exact.value atol = 1e-9
            end
        end
        @test value(a...; jumps=zeros(30, 30)) == value(a...)
    end
    points(a; kw...) = 3 * (length(EG_X._solve_forward(EG_X._forward_problem(a..., sys.root.node; on=Array, kw...).problem, QuantumToolbox.DP5(); dense=true).t) - 1)
    @test points((sys, eg_drives(), qt_ket(sys, EG_LABELS), 0.01); EG_TIGHT...) < 16
    a = (sys, eg_drives(), qt_ket(sys, (2, 1)), EG_T); extra() = (@allocated value(eg_loss, a...; jumps=R)) - @allocated value(eg_loss, a...)
    extra()                                                                # the first call compiles
    # less than one matrix on the kept states for each point. @allocated counts what every task of the process allocates, so the smallest of three
    @test minimum(_ -> extra(), 1:3) < 8 * 30^2 * points(a)
end

at_once(state, l) = true                                                 # stops a solver at the start
const OP_START = TonePulse(4.0; frequencies=[15.7], cosine=[0.06], shape=(sigma=1.2,))
op_run(drives=[EG_KEYS[1] => OP_START]; max_amplitude=0.4, reltol=1e-7, kw...) =
    optimize_pulse(eg_loss, OP_SYS, drives, qt_ket(OP_SYS, [(1, 1), (2, 1)]); max_amplitude, reltol, kw...)

# Everything between the solver and the simulation, at a point with the penalty at work
@testset "the gradient that the solver sees (logarithm=$logarithm)" for logarithm in (true, false)
    wave = WaveformPulse(t -> 0.05sinpi(3t), 4.0; band=(1, 1.75))
    drives = [EG_KEYS[1] => (OP_START, (x, θ) -> x + θ.g * x^2), EG_KEYS[2] => wave, [EG_KEYS[1], EG_KEYS[2]] => (OP_START, (x, θ) -> sin(x) / 9),
              EG_KEYS[2] => (p, t) -> 0.01sinpi(t / 4)]
    moving, parts = OP_X._moving(drives, [0.05, 0.04], [(:sigma, :cosine, :frequencies, :sine), ()], [(sigma=(1.0, 2.0), frequencies=(-0.1, 0.3)), (;)], false)
    @test isempty(moving[2].parameters) && moving[1].drives == [1, 3]
    moving, parts = OP_X._moving(drives, [0.05, 0.04], (:sigma, :cosine, :frequencies, :sine), (sigma=(1.0, 2.0), frequencies=(-0.1, 0.3)), false)
    problem = OP_X.PulseProblem(eg_loss, OP_SYS, (qt_ket(OP_SYS, EG_LABELS),), 4.0, OP_SYS.root.node, first.(drives), parts, moving, true,
                                logarithm, (; EG_TIGHT..., alg=QuantumToolbox.Vern7()), :run, (;), nothing)
    n = sum(m -> length(m.parameters), moving); u = [0.2sin(3i) for i in 1:n]
    r = OP_X._evaluate(problem, u, true)
    @test length(moving) == 2 && n == 4 + length(wave.coefficients)
    @test all(OP_X._amplitude_penalty(p, m).value > 1e-3 for (m, p) in zip(moving, r.pulses))
    for i in (logarithm ? (1:n) : (1, 3, n))
        fd = eg_fd(h -> OP_X._evaluate(problem, u .+ h .* ((1:n) .== i), false).objective, 1e-4)       # small, since the penalty has kinks in its slope
        @test r.gradient[i] ≈ fd atol = 1e-7 * maximum(abs, r.gradient)
    end
end

# The gate of the two transmons of test_master_gradient.jl under rates that cost it 1e-3
const OP_NOISE = (noise=:master, jumps=fn_jumps(9, 1e-5), dephasing=fn_dephasing(9, 1e-5))
const OP_X_START = TonePulse(6.0; frequencies=[15.7], cosine=[0.1])
@testset "optimize_pulse with noise=:master ($name)" for (name, pulse) in (("tones", OP_X_START), ("a waveform", WaveformPulse(OP_X_START, 6.0; band=(13, 19))))
    sys = eg_solve(eg_root()); loss = gate_loss(GL_X, MG_LABELS; correction=gl_x_phases)
    r = optimize_pulse(loss, sys, [EG_KEYS[1] => pulse]; max_amplitude=0.4, maxiters=10, reltol=1e-7, OP_NOISE...)
    @test r.value < r.start_value / 2
    @test r.check ≈ r.value rtol = 1e-3
    @test r.value ≈ mg_value(loss, sys, r.drives, 6.0; OP_NOISE..., MG_TIGHT...) rtol = 1e-3
end

# A loss of two densities, which wants them to swap the states 1 and 3. These are the two lowest of the first transmon
function op_moves(ρ)
    dJ = zero(ρ); dJ[3, 3, 1] = dJ[1, 1, 2] = -0.5
    return 1 + real(dot(dJ, ρ)), dJ
end
@testset "optimize_pulse with a vector of densities" begin
    sys = eg_solve(eg_root()); ρ0 = [mg_dm(mg_unit(9, 1) .+ 0im), mg_dm(mg_unit(9, 3) .+ 0im)]; drives = [EG_KEYS[1] => OP_X_START]
    @test dressed_index(sys, (2, 1)) == 3
    run(start...; kw...) = optimize_pulse(op_moves, sys, drives, start...; max_amplitude=0.4, maxiters=5, reltol=1e-6, kw...)
    r = run(ρ0; OP_NOISE...)
    @test r.value < r.start_value / 2
    @test r.check ≈ r.value rtol = 1e-3
    @test r.value ≈ mg_value(op_moves, sys, r.drives, ρ0, 6.0; OP_NOISE..., MG_TIGHT...) rtol = 1e-3
    @test run(ρ0, sys.root.node; OP_NOISE...).history == r.history
    # everything between the solver and the simulation, with the penalty at work
    for (loss, start) in ((op_moves, (ρ0,)), (gate_loss(GL_X, MG_LABELS; correction=gl_x_phases), ())), logarithm in (true, false)
        moving, parts = OP_X._moving([EG_KEYS[1] => (OP_X_START, (x, θ) -> x + θ.g * x^2)], 0.05, (:cosine, :sine, :frequencies), (;), false)
        problem = OP_X.PulseProblem(loss, sys, start, 6.0, sys.root.node, [EG_KEYS[1]], parts, moving, true, logarithm, (; OP_NOISE..., MG_TIGHT...), :run, (;), nothing)
        u = [0.2, -0.1, 0.15]; s = OP_X._evaluate(problem, u, true)
        @test only(OP_X._amplitude_penalty.(s.pulses, moving)).value > 1e-3
        @test s.value == OP_X._evaluate(problem, u, false).value
        for i in 1:3
            @test s.gradient[i] ≈ eg_fd(h -> OP_X._evaluate(problem, u .+ h .* ((1:3) .== i), false).objective, 1e-4) atol = 1e-6 * maximum(abs, s.gradient)
        end
    end
    @test_throws ["ArgumentError", "needs noise=:master"] run(ρ0)
    @test_throws ["ArgumentError", "vector of densities"] run(ρ0[1]; OP_NOISE...)
    @test_throws ["ArgumentError", "looks like a density"] run(ρ0[1])
    @test_throws "Leave out the time" run(ρ0, 6.0; OP_NOISE...)
    @test_throws "leave out ψ0" optimize_pulse(gate_loss(GL_X, MG_LABELS), sys, drives, ρ0; max_amplitude=0.4, OP_NOISE...)
end

# 64 times the top frequency of this pulse is a whole number, so a grid that goes with the pulse gains a point on one side of the start
@testset "the penalty keeps its grid while the pulse moves (along $name)" for (name, bounds) in ((:frequencies, (;)), (:ramp, (; ramp=(0.5, 1.5))))
    start = TonePulse(4.0; frequencies=[15.703125], cosine=[0.06], envelope=:flat, shape=(; ramp=1.0))
    moving, parts = OP_X._moving([EG_KEYS[1] => start], 0.05, (name,), bounds, false)
    problem = OP_X.PulseProblem(eg_loss, OP_SYS, (qt_ket(OP_SYS, EG_LABELS),), 4.0, OP_SYS.root.node, [EG_KEYS[1]], parts, moving, true,
                                false, (; EG_TIGHT..., alg=QuantumToolbox.Vern7()), :run, (;), nothing)
    @test only(OP_X._evaluate(problem, [0.0], true).gradient) ≈ eg_fd(h -> OP_X._evaluate(problem, [h], false).objective, 1e-4) rtol = 1e-4
end

# A state that sits still under a drive that is off or very weak. The derivative along the drive is then constant, and only the pulse
# and its map hold fast tones. The circuit is that of test_evolution_gradient.jl.
function op_still_gradient(drive, basis; reltol=1e-8, abstol=reltol / 10, alg=QuantumToolbox.Vern7(), kw...)
    sys = eg_still(); ψ0 = qt_ket(sys, (1, 1); basis); C = cis(0.7) * ψ0.data
    moving, parts = OP_X._moving([EG_COS[1] => drive], 8.0, (:cosine, :sine), (;), false)
    problem = OP_X.PulseProblem(ψ -> (real(dot(C, ψ)), copy(C)), sys, (ψ0,), 3.0, sys.root.node, [EG_COS[1]], parts, moving, true, false,
                                (; basis, reltol, abstol, alg, kw...), :run, (;), nothing)
    return OP_X._evaluate(problem, zeros(length(moving[1].parameters)), true).gradient
end
# The solvers stop at the knots of the waveform, so its fast tones cost nothing here
@testset "the gradient resolves the highest tone of a pulse ($basis, $name)" for basis in (:dressed, :bare), (name, drive) in (
        ("tones", TonePulse(3.0; frequencies=[0.0, 60.0], cosine=[0.0, 0.0])), ("waveform", WaveformPulse(t -> 0.0, 3.0; band=(0, 60))),
        ("map", (TonePulse(3.0; frequencies=[0.0, 60.0], cosine=[0.0, 0.0]), (x, θ) -> θ.E_J1 * x)))
    @test op_still_gradient(drive, basis) ≈ op_still_gradient(drive, basis; shortest_feature=1 / 480) rtol = 1e-4
end
# the map turns one tone into many, and the pulse swings through one and two periods of the sine
@testset "the gradient resolves the harmonics of a map ($basis, amplitude $a)" for basis in (:dressed, :bare), (a, rtol) in ((3.0, 1e-4), (6.0, 2e-4))
    drive = (TonePulse(3.0; frequencies=[20.0], cosine=[a], envelope=:flat), (x, θ) -> 1e-6 * sin(x + 0.5))
    exact = op_still_gradient(drive, basis; shortest_feature=1 / 1920)
    @test op_still_gradient(drive, basis) ≈ exact rtol = rtol
    @test op_still_gradient(drive, basis; reltol=1e-6, alg=QuantumToolbox.DP5()) ≈ exact rtol = rtol
end

# The solvers stop at the knots of a waveform, see test_pulse_stops.jl
@testset "a map keeps the knots of its waveform" begin
    w = ps_wave(EG_T); g = (x, θ) -> x + θ.g * x^2; drives = [EG_KEYS[1] => (w, g)]; TE = KronFreeCircuits.TimeEvolution
    mapped = OP_X.MappedPulse(w, g, SP_SYS.θ)
    @test [TE._knots(mapped); TE._edges(mapped)] == [TE._knots(w); TE._edges(w)] ≈ ps_knots(w)
    flat = TonePulse(4.0; frequencies=[1.0], cosine=[0.1], envelope=:flat)            # and the stop after the jump of a flat pulse
    @test EG_X._solver_stops([EG_KEYS[1] => OP_X.MappedPulse(flat, g, SP_SYS.θ)], Float64[], EG_T) == [4, nextfloat(4.0)]
    moving, parts = OP_X._moving(drives, 1.0, (:cosine,), (;), false); u = zeros(length(w.coefficients)); d = normalize(cos.(eachindex(u) .^ 2))
    at(u, gradient; kw...) = ps_quietly(() -> OP_X._evaluate(OP_X.PulseProblem(PS_LOSS, SP_SYS, (), EG_T, SP_SYS.root.node, first.(drives), parts,
                                                                               moving, true, false, (; alg=PS_V7, kw...), :run, (;), nothing), u, gradient))
    tight = (; reltol=1e-11, tstops=ps_knots(w)); exact = at(u, true; tight...).gradient
    @test dot(exact, d) ≈ eg_fd(h -> at(h .* d, false; tight...).objective, 2e-3) atol = 1e-9 * norm(exact)
    @test norm(at(u, true; reltol=1e-6).gradient - exact) < 2e-7 * norm(exact)
end

@testset "the drives that optimize_pulse returns go to drive_hamiltonian, also at a complex port" begin
    sys = materialize(eg_grid(EG_CHARGE), EG_FLUXONIUM, EG_FLUX_θ); pulse = TonePulse(2.0; frequencies=[1.7], cosine=[0.1])
    r = optimize_pulse(eg_pop, sys, [EG_CHARGE => (pulse, (x, θ) -> θ.E_C * x)], EG_TWO; max_amplitude=0.4, maxiters=1, logarithm=false)
    H, _ = drive_hamiltonian(sys, r.drives)                               # dressed basis, lab frame
    ψ = sesolve(H, EG_TWO, [0.0, 2.0]; reltol=1e-11, abstol=1e-13, progress_bar=Val(false)).states[end].data
    @test eg_pop(ψ)[1] ≈ r.check atol = 1e-8
end

# A loss that keeps the states it was called with and counts the solves backward in time, one in each gradient. All go without the ports
struct OPCounted
    seen::Vector{Any}
    gradients::Base.RefValue{Int}
end
(l::OPCounted)(ψ) = (push!(l.seen, copy(ψ)); eg_loss(ψ))
KronFreeCircuits.TimeEvolution._loss_gradient(run, l::OPCounted, sys, drives, ψ0, T, node; kw...) =
    (l.gradients[] += run !== nothing; KronFreeCircuits.TimeEvolution._loss_gradient(run, ψ -> l(ψ), sys, drives, ψ0, T, node; kw...))
@testset "optimize_pulse simulates no more than its solver needs ($name)" for (name, solver, basis) in (
        ("a line search on values", nothing, :dressed), ("the same in the bare basis", nothing, :bare),
        ("a line search on gradients", LBFGS(), :dressed), ("no gradients", SimulatedAnnealing(), :dressed))   # this one goes back to a point that it left
    l = OPCounted(Any[], Ref(0)); r = optimize_pulse(l, OP_SYS, [EG_KEYS[1] => OP_START], qt_ket(OP_SYS, [(1, 1), (2, 1)]; basis); max_amplitude=0.4,
                                                     maxiters=6, solver, bounds=(frequencies=(-0.05, 0.05),), basis)
    tried = length(r.history)
    @test length(unique(l.seen)) == tried + 1                             # one more for `check`
    if solver === nothing                                                # the start has its gradient at once, and the others get it in a call of their own
        @test 1 < l.gradients[] == r.solution.stats.gevals < tried
        @test length(l.seen) == tried + 1 + l.gradients[] - 1
    else
        @test length(l.seen) == tried + 1
        @test l.gradients[] == (solver isa LBFGS ? tried : 0)
    end
end

# The value alone, taken from evolution_gradient
struct OPSlow end
(::OPSlow)(ψ) = eg_loss(ψ)
KronFreeCircuits.TimeEvolution._loss_value(l::OPSlow, sys::KronFreeCircuits.System, drives::AbstractVector, ψ0::QuantumObject, T::Real, node::Node; run=nothing, kw...) =
    evolution_gradient(l, sys, drives, ψ0, T, node; kw...).value
@testset "values alone lead a run the same way as those of evolution_gradient ($basis)" for basis in (:dressed, :bare)
    a, b = (optimize_pulse(l, OP_SYS, [EG_KEYS[1] => OP_START], qt_ket(OP_SYS, [(1, 1), (2, 1)]; basis); max_amplitude=0.4, maxiters=6, basis) for l in (eg_loss, OPSlow()))
    @test a.history == b.history && a.check == b.check
    @test all(k -> getfield(a.pulses[1], k) == getfield(b.pulses[1], k), (:cosine, :sine, :frequencies))
end

# J grows by the part `drift` with every call
op_drifting(drift) = (n = Ref(0); ψ -> ((J, y) = eg_loss(ψ); (J * (1 + drift * (n[] += 1)), y)))
@testset "a point keeps its first value, and a loss with two values for one pulse is refused" begin
    moving, parts = OP_X._moving([EG_KEYS[1] => OP_START], 0.4, (:cosine,), (;), false)
    run(drift) = OP_X.Run(OP_X.PulseProblem(op_drifting(drift), OP_SYS, (qt_ket(OP_SYS, [(1, 1), (2, 1)]),), 4.0, OP_SYS.root.node, [EG_KEYS[1]], parts, moving,
                                            true, true, (; reltol=1e-7), :run, (;), nothing))
    r = run(5e-4); u = [0.1]; alone, both = OP_X._visit!(r, u, false), OP_X._visit!(r, u, true)
    @test !haskey(alone, :gradient) && isfinite(only(both.gradient))
    @test both.value === alone.value === r.best.value === only(r.history) && both.objective === alone.objective
    @test OP_X._visit!(r, u, false) === OP_X._visit!(r, u, true) === both && r.visits == 1
    r = run(5e-3); OP_X._visit!(r, u, false)
    @test_throws "two different values for the same pulse" OP_X._visit!(r, u, true)
end

@testset "optimize_pulse on a child of the root and with rates" begin
    leaf = Node([:phi_1 => ChargeBasis(8)]; keep=lowest(6), ports=[EG_KEYS[1]])
    sys = eg_solve(Node([leaf, eg_leaf(2)]; solver=Dense(), keep=lowest(9))); R = [i < j ? 1e-3 : 0.0 for i in 1:6, j in 1:6]
    l = gate_loss([0 1; 1 0], [1, 2]; correction=U -> Diagonal(cis.(-angle.([U[1, 2], U[2, 1]]))))
    q = optimize_pulse(l, sys, [EG_KEYS[1] => OP_START], leaf; max_amplitude=0.4, maxiters=4, jumps=R)
    e = evolution_gradient(l, sys, q.drives, 4.0, leaf; jumps=R, reltol=1e-9)
    @test q.value < q.start_value && e.noise > 1e-4
    @test q.value ≈ e.value atol = 1e-7
    @test q.check ≈ e.value atol = 1e-7
    a = (l, sys, q.drives, 4.0, leaf); kw = (; jumps=R, reltol=1e-8, alg=QuantumToolbox.Vern7())      # as optimize_pulse has them
    @test abs(KronFreeCircuits.TimeEvolution._loss_value(a...; kw...) - evolution_gradient(a...; kw...).value) <= 1e-7 * e.value
end

@testset "limits of the parameters" begin
    on_limit = op_run(; free=(:cosine, :sigma), bounds=(sigma=(1.2, 2.2),), maxiters=3)
    @test on_limit.pulses[1].shape.sigma != 1.21 && 1.2 <= on_limit.pulses[1].shape.sigma <= 2.2   # moved in to 1.21 and free there
    @test on_limit.start_value ≈ op_run([EG_KEYS[1] => TonePulse(4.0; frequencies=[15.7], cosine=[0.06], shape=(sigma=1.21,))]; callback=at_once).value
    simplex = op_run(; free=(:cosine, :frequencies), bounds=(frequencies=(0.0, 0.01), cosine=(0.05, 0.07)), solver=NelderMead(), maxiters=15)
    @test simplex.value < simplex.start_value && 0.05 <= simplex.pulses[1].cosine[1] <= 0.07 && 0 <= simplex.pulses[1].frequencies[1] - 15.7 <= 0.01
    other = TonePulse(4.0; frequencies=[13.1], cosine=[0.02])
    held = op_run([EG_KEYS[1] => OP_START, EG_KEYS[2] => other]; free=[(:cosine,), ()], max_amplitude=[0.4, 0.1], maxiters=2)
    @test held.pulses[2] === other && held.pulses[1].cosine != OP_START.cosine
    # a pulse that is held gets no penalty, since the run cannot lower it, and only the warning about its peak
    above = @test_logs (:warn, r"max_amplitude = 0.01") op_run([EG_KEYS[1] => OP_START, EG_KEYS[2] => other]; free=[(:cosine,), ()], max_amplitude=[0.4, 0.01], maxiters=2)
    @test above.pulses[1].cosine == held.pulses[1].cosine && above.solution.objective ≈ log10(above.value + 1e-12)
    # a peak that falls between the points of the penalty still gives a warning at the end
    spike = TonePulse(4.0; frequencies=[0.0], cosine=[0.1], envelope=(t, T, s) -> sinpi(t / T) + 9exp(-((t - 1.5176) / 0.002)^2))
    @test OP_X._amplitude_penalty(spike, only(first(OP_X._moving([EG_KEYS[1] => spike], 0.2, (:cosine,), (;), false)))).value == 0
    @test_logs (:warn, r"max_amplitude = 0.2") OP_X._warn_peak(spike, 0.2)
end

@testset "optimize_pulse says when a result is not what it seems" begin
    still = [EG_KEYS[1] => TonePulse(4.0; frequencies=[15.7], cosine=[0.0])]
    r = @test_logs (:warn, r"nothing better than the start") match_mode = :any op_run(still; free=(:frequencies,))
    @test r.value == r.start_value && length(r.history) == 1
    # the correction of a CZ has a derivative at the identity, so this run tries a few pulses and ends with success where it began
    cz_phases(U) = (φ = angle.(diag(U)); Diagonal(cis.([-φ[1], -φ[2], -φ[3], φ[1] - φ[2] - φ[3]])))
    cz = gate_loss(Diagonal([1, 1, 1, -1]), [(1, 1), (2, 1), (1, 2), (2, 2)]; correction=cz_phases)
    for logarithm in (true, false)
        r = @test_logs (:warn, r"retcode Success and nothing better than the start") match_mode = :any optimize_pulse(cz, OP_SYS, still; max_amplitude=0.4, logarithm)
        @test r.value ≈ r.start_value && length(r.history) > 1
    end
    ψ0 = qt_ket(OP_SYS, [(1, 1), (2, 1)]); run(loss; kw...) = optimize_pulse(loss, OP_SYS, [EG_KEYS[1] => OP_START], ψ0; max_amplitude=0.4, kw...)
    @test_logs op_run(; callback=at_once)                                # the callback stopped it, and the loss is not to blame
    n = Ref(0); drifting = ψ -> (n[] += 1; (J, y) = eg_loss(ψ); (n[] > 1 ? 1.2J : J, y))      # the second value is that of the check
    d = @test_logs (:warn, r"hundred times tighter") match_mode = :any run(drifting; callback=at_once)
    @test d.check ≈ 1.2d.value rtol = 1e-3
    n = Ref(0); stopped = ψ -> ((n[] += 1) > 3 && throw(InterruptException()); eg_loss(ψ))
    logs, s = Test.collect_test_logs(() -> run(stopped))
    @test occursin("stopped by an error", only(logs).message) && first(only(logs).kwargs[:exception]) isa InterruptException
    @test length(s.history) == 2 && isnan(s.check) && s.solution === nothing && string(s.retcode) == "Failure"
    # an error in a gradient that comes after its value. The pulse with that value is in the history and may be the best one
    seen = Any[]; once = ψ -> (ψ in seen && error("broken"); push!(seen, copy(ψ)); eg_loss(ψ))
    logs, s = Test.collect_test_logs(() -> run(once))
    @test occursin("stopped by an error", only(logs).message) && first(only(logs).kwargs[:exception]) == ErrorException("broken")
    @test s.value == minimum(s.history) == last(s.history) < s.start_value && length(s.history) == length(seen) && isnan(s.check)
    logs, s = Test.collect_test_logs(() -> run(op_drifting(0.01)))
    @test occursin("stopped by an error", only(logs).message) && occursin("two different values", first(only(logs).kwargs[:exception]).msg)
    @test s.value == minimum(s.history) && length(s.history) > 1
    @test_throws "broken" run(ψ -> error("broken"))                       # at the start there is nothing to save
    n = Ref(0); fragile = ψ -> ((n[] += 1) > 1 && error("tight"); eg_loss(ψ))
    c = @test_logs (:warn, r"stopped by an error") run(fragile; callback=at_once)
    @test isnan(c.check) && c.value == c.start_value                     # an error in the check does not lose the pulse
    below = run(ψ -> (eg_loss(ψ)[1] - 5, eg_loss(ψ)[2]); logarithm=false, maxiters=3)
    @test below.value < below.start_value < 0
    # two equal transmons share their excitation, and the warning about that label comes once and not at each point
    equal = eg_solve(OP_ROOT, merge(EG_θ, (E_J2=30.0, E_C2=1.2, n_g1=0.0, n_g2=0.0))); logger = Test.TestLogger()
    Base.CoreLogging.with_logger(logger) do
        optimize_pulse(gate_loss([0 1; 1 0], [(1, 1), (2, 1)]), equal, [EG_KEYS[1] => OP_START]; max_amplitude=0.4, maxiters=2)
    end
    @test count(l -> occursin("has overlap only", l.message), logger.logs) == 1
end

# The logger of a session counts the warnings of each id and is silent once their number is used up. A fixed drive reaches the highest
# states here in every simulation.
@testset "a run leaves the warnings of later calls alone ($basis)" for basis in (:dressed, :bare)
    drives = [EG_KEYS[1] => OP_START, EG_KEYS[1] => (p, t) -> 3sinpi(t / 4)^2 * cos(2π * 15.7t)]; ψ0 = qt_ket(OP_SYS, [(1, 1), (2, 1)]; basis)
    kw = basis === :bare ? (; basis) : (; jumps=[i < j ? 0.1 : 0.0 for i in 1:30, j in 1:30])
    texts = basis === :bare ? ("states of the child on modes phi_1",) : ("highest quarter of the 30 kept states", "too much for the first order")
    io = IOBuffer(); logger = Test.Logging.ConsoleLogger(io, Test.Logging.Warn)
    tried = Ref(0)                                                        # of these, the ones that say that a pulse was only tried
    function counts(f)
        Test.Logging.with_logger(f, logger); said = String(take!(io)); tried[] = count("a pulse that was tried reaches population", said)
        return [count(text, said) for text in texts]
    end
    direct(n) = counts(() -> foreach(_ -> evolution_gradient(eg_loss, OP_SYS, drives, ψ0, 4.0; kw...), 1:n))
    run() = counts(() -> optimize_pulse(eg_loss, OP_SYS, drives, ψ0; max_amplitude=0.4, maxiters=4, kw...))
    @test all(==(12), direct(12)) && tried[] == 0
    @test all(==(4), run()) && all(==(4), run()) && tried[] == 3                         # three times for the trial pulses and once for the final one
    @test all(==(2), direct(2))
end

# A drive of an earlier run may be longer than the pulses of this one, and a solver without gradients must say so too
@testset "a run names a drive once that the end of the gate cuts" begin
    held(T) = OP_X.MappedPulse(TonePulse(T; frequencies=[13.1], cosine=[0.01]), (x, θ) -> x, OP_SYS.θ)
    drives(T) = [EG_KEYS[1] => OP_START, EG_KEYS[2] => held(T)]
    cuts(f) = [l.message for l in first(Test.collect_test_logs(f)) if occursin("is cut", l.message)]
    for solver in (nothing, NelderMead())
        said = cuts(() -> op_run(drives(6.0); solver, free=(:cosine, :sine), maxiters=3))
        @test length(said) == 1
        @test all(s -> occursin(s, join(said)), ("optimize_pulse: ", "drive of $(EG_KEYS[2])", "6.0 ns", "ends with the pulses", "4.0 ns")) && !occursin(r"\bT\b", join(said))
        @test isempty(cuts(() -> op_run(drives(4.0); solver, free=(:cosine, :sine), maxiters=3)))
    end
    said = cuts(() -> evolution_gradient(eg_loss, OP_SYS, drives(6.0), qt_ket(OP_SYS, [(1, 1), (2, 1)]), 4.0))
    @test length(said) == 1 && occursin("evolution_gradient: ", said[1])
end

@testset "optimize_pulse refuses requests that would go wrong" begin
    flat(ramp) = [EG_KEYS[1] => TonePulse(4.0; frequencies=[15.7], cosine=[0.06], envelope=:flat, shape=(; ramp))]
    @test_throws "outside its bounds" op_run(; bounds=(frequencies=(0.1, 0.2),))
    @test_throws "outside its bounds" op_run(; free=(:sigma,), bounds=(sigma=(2.0, 3.0),))
    @test_throws "start above zero" op_run(; free=(:sigma,), bounds=(sigma=(0.0, 3.0),))
    @test_throws "start above zero" op_run(flat(1.0); free=(:ramp,), bounds=(ramp=(0.0, 1.5),))
    @test_throws "T/2" op_run(flat(1.0); free=(:ramp,), bounds=(ramp=(0.5, 2.5),))
    @test_throws "ramp of zero" op_run(flat(0.0); free=(:ramp,), bounds=(ramp=(0.0, 1.5),))
    @test_throws "twice" op_run(; free=(:cosine, :cosine))
    @test_throws "with the comma" op_run(; free=:cosine)
    @test_throws "free=(:cosine, :sine)" op_run(; free=[:cosine, :sine])
    @test_throws "free=(:cosine,)" op_run(; free=[:cosine])
    @test_throws "with the comma" op_run(; bounds=(1.0, 2.0))
    @test_throws "parameters of this pulse are" op_run(; free=(:cosin,))
    @test_throws "add it to free" op_run(; bounds=(sigma=(1.0, 3.0),))
    @test_throws "low < high" op_run(; bounds=(frequencies=(0.0, Inf),))
    @test_throws "limit of a waveform" op_run([EG_KEYS[1] => WaveformPulse(OP_START, 4.0; band=(14, 18))]; bounds=(cosine=(0.0, 1.0),))
    @test_throws "free is empty" op_run(; free=())
    @test_throws "one entry for each" op_run(; max_amplitude=[0.1, 0.2])
    @test_throws "max_amplitude must be" op_run(; max_amplitude=0)
    @test_throws "drives must be a Vector" op_run(EG_KEYS[1] => OP_START)
    @test_throws "pulse first" op_run([EG_KEYS[1] => ((x, θ) -> x, OP_START)])
    @test_throws "got a tuple" op_run([EG_KEYS[1] => (OP_START,)])
    @test_throws "wrt" op_run(; wrt=:g)
    for name in (:max_iters, :noises, :ports, :with_ports, :run, :maxlog)  # the last four are names inside the package
        @test_throws ["ArgumentError", "optimize_pulse has no keyword $name", "maxiters", "jumps"] op_run(; (; name => 3)...)
    end
    @test !occursin("wrt", sprint(showerror, try op_run(; noises=1) catch e; e end))
    @test_throws "derivative along cosine" op_run([EG_KEYS[1] => (OP_START, (x, θ) -> x + 0sqrt(zero(x)))])
    @test_throws "leave out ψ0" optimize_pulse(gate_loss([0 1; 1 0], [1, 2]), OP_SYS, [EG_KEYS[1] => OP_START], qt_ket(OP_SYS, [1, 2]); max_amplitude=0.4)
    @test_throws "second derivatives" op_run(; solver=Newton())
    @test_throws "as in BFGS()" op_run(; solver=BFGS)
    @test_throws "as in BFGS()" op_run(; solver=:BFGS)
    @test_throws ["ArgumentError", "solver is the optimizer here. An eigensolver belongs to the Node of the tree, as Node(...; solver=...)"] op_run(; solver=Dense())
    @test_throws ["ArgumentError", "no drive is a pulse", "result.pulses"] op_run([EG_KEYS[1] => OP_X.MappedPulse(OP_START, (x, θ) -> x, OP_SYS.θ)])
    # a drive of an earlier run is held as it is, but under a second map it would keep the numbers of its own circuit
    mapped = OP_X.MappedPulse(OP_START, (x, θ) -> x, OP_SYS.θ); two(second) = op_run([EG_KEYS[1] => OP_START, EG_KEYS[2] => second]; callback=at_once)
    @test two(mapped).value == two((p, t) -> OP_START(t)).value
    @test_throws ["ArgumentError", "$(EG_KEYS[2])", "has a map already", "result.pulses", "port => (pulse, (x, θ) -> value)"] two((mapped, (x, θ) -> x))
    for more in ((), (OP_SYS.root.node,))                                # evolution_gradient takes the time there
        @test_throws "Leave out the time" optimize_pulse(gate_loss([0 1; 1 0], [1, 2]), OP_SYS, [EG_KEYS[1] => OP_START], 4.0, more...; max_amplitude=0.4)
        @test_throws "Leave out the time" optimize_pulse(eg_loss, OP_SYS, [EG_KEYS[1] => OP_START], qt_ket(OP_SYS, [1, 2]), 4.0, more...; max_amplitude=0.4)
    end
    @test_throws "maxiters" op_run(; maxiters=0)                         # an error of the solver before its first step, not a warning
end

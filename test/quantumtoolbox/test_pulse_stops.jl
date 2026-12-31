# The solvers of evolution_gradient stop at the knots and at the end of a pulse. Each gradient along the coefficients of a waveform is
# compared with one at a tight tolerance that gets the stops by hand, and that one with central differences of the value. The circuit
# and the helpers come from the files before this one.

const PS_V7, PS_NOISE = QuantumToolbox.Vern7(), (; jumps=fn_jumps(9, 4e-3), dephasing=fn_dephasing(9, 2e-3))
const PS_PATHS = (("noise=:master", (; noise=:master, PS_NOISE...)), ("kets", (;)), ("first-order noise", PS_NOISE), ("the bare basis", (; basis=:bare)))
const PS_LOSS = gate_loss(GL_X, MG_LABELS; correction=gl_x_phases)
const PS_CARRIER = energies(SP_SYS)[dressed_index(SP_SYS, (2, 1))] - energies(SP_SYS)[dressed_index(SP_SYS, (1, 1))]
ps_tone(T, A=0.08) = t -> A * sinpi(t / T)^2 * cos(2π * PS_CARRIER * t + 0.3)
ps_wave(T, A=0.08) = WaveformPulse(ps_tone(T, A), T; band=(0, 1.25PS_CARRIER))
ps_knots(w) = collect(range(0, w.T; length=length(w.spline) - 2))[2:end]     # and the end
# Functions of time that all have the same type, so that the solvers compile once for them
struct PSFunction <: Function; f; end
(d::PSFunction)(p, t) = d.f(t)::Float64
# These drives reach the highest of the nine states and the rates are large, and both would warn at every call
ps_quietly(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())
ps_gradient(drives, T=EG_T; kw...) = ps_quietly(() -> evolution_gradient(PS_LOSS, SP_SYS, drives, T; alg=PS_V7, kw...))
ps_value(drives, T=EG_T; kw...) = ps_quietly(() -> MG_TE._loss_value(PS_LOSS, SP_SYS, drives, T; alg=PS_V7, kw...))

# The result at `reltol`, and how far its gradient along the coefficients of the waveforms `ws` is from the right one, over the norm.
# `drives(ws)` has the waveforms last. `stops` are those for the solves at the tight tolerance, and `check` is how well differences confirm them.
function ps_error(drives, ws, stops; T=EG_T, check=1e-9, reltol, path...)
    tight = (; path..., reltol=1e-11, tstops=stops); lengths = [length(w.coefficients) for w in ws]; ends = cumsum(lengths)
    along(r) = reduce(vcat, [MG_TE._pull(w, (), r.times, d) for (w, d) in zip(ws, eachcol(r.drives)[end-length(ws)+1:end])])
    moved(x) = drives([MG_TE._with_parameters(w, (), w.coefficients .+ x[b-n+1:b]) for (w, n, b) in zip(ws, lengths, ends)])
    exact = along(ps_gradient(drives(ws), T; tight...)); r = ps_gradient(drives(ws), T; path..., reltol)
    # The second direction is the slope of the waveform at its end
    for d in (cos.((1:last(ends)) .^ 2), reduce(vcat, [(-1.0) .^ w.sines .* w.sines for w in ws]))
        @test dot(exact, normalize(d)) ≈ eg_fd(h -> ps_value(moved(h .* normalize(d)), T; tight...), 2e-3) atol = check * norm(exact)
    end
    return r, norm(along(r) - exact) / norm(exact)
end

@testset "a waveform of $T ns in a gate of $EG_T ns ($name)" for (T, reltol, limit) in ((6.0, 1e-6, 2e-7), (4.0, 1e-8, 3e-8), (8.0, 1e-6, 2e-7)),
        (name, path) in PS_PATHS
    w = ps_wave(T); drives(ws) = [EG_KEYS[1] => ws[1]]
    r, off = ps_error(drives, [w], ps_knots(w); reltol, path...)
    @test off < limit
    # the value alone sums the noise to first order over other points
    @test isapprox(r.value, ps_value(drives([w]); reltol, path...); rtol=0, atol=path === PS_NOISE ? 1e-11 : 0)
end

# The solve forward in time cannot see this waveform, so the stops must reach the solve back
@testset "a waveform of zero next to another drive ($name)" for (name, path) in PS_PATHS
    wave = ps_wave(EG_T); w = MG_TE._with_parameters(wave, (), zeros(length(wave.coefficients))); other = PSFunction(ps_tone(EG_T))
    @test last(ps_error(ws -> [EG_KEYS[1] => other, EG_KEYS[2] => ws[1]], [w], ps_knots(w); reltol=1e-8, path...)) < 1e-8
end

@testset "two waveforms whose knots nearly coincide, T and $name" for (name, T) in (("the next number", nextfloat(EG_T)), ("T + 1e-9", EG_T + 1e-9))
    ws = [ps_wave(EG_T), ps_wave(T, 0.03)]
    r, off = ps_error(ws -> [EG_KEYS[1] => ws[1], EG_KEYS[2] => ws[2]], ws, ps_knots(ws[1]); reltol=1e-6)
    @test off < 2e-7
    @test length(r.times) < 1.5 * length(ps_gradient([EG_KEYS[1] => ws[1]]; reltol=1e-6).times)
end

@testset "the stops of the user and those of the pulses" begin
    stops(tstops, T, pulses...) = EG_X._solver_stops([EG_KEYS[1] => f for f in pulses], tstops, T)
    w = ps_wave(EG_T); knots = ps_knots(w); piece = EG_T / length(knots); near = 1e-3piece; apart(a, b) = abs(a - b) > near
    user = [5.0, 2.0, 2.0, EG_T, 0.0, knots[100] + 1e-12, knots[200] - near / 2, 7.0, knots[300] + 2near]
    both = stops(user, EG_T, w); added = filter(!in(user), both)
    @test issorted(both) && filter(in(user), both) == sort(user)           # each one as the number that it is, and as often as it was given
    @test added ≈ filter(k -> all(u -> apart(k, u), user), knots) rtol = 1e-15
    @test length(added) == length(knots) - 3                               # without those near two of the stops and the end
    for (given, T) in ((0.5:0.5:5.5, EG_T), ((2.0, 4.0), EG_T), (3.1, EG_T), (Float64[], EG_T), (Float64[], 7.3))
        all_of = stops(given, T, w)
        @test issorted(all_of) && issubset(given, all_of) && all(t -> 0 < t < T, all_of) && minimum(diff(all_of)) > near
        @test maximum(diff([0; all_of; min(T, EG_T)])) < 1.01piece         # no knot is missing
    end
    # the smallest number of pieces, and a length that is not round
    for T in (EG_T, 17.3 / 3)
        w8 = WaveformPulse(t -> 0.3sinpi(t / T), T; band=(0, 0.3))
        @test stops(Float64[], T, w8) ≈ (1:7) .* T ./ 8 && stops(Float64[], 9.0, w8) ≈ (1:8) .* T ./ 8
        @test last(stops(Float64[], 9.0, w8)) == T
    end
    # knots of two waveforms that nearly coincide give one stop. Those of the shorter pieces stay, and the longer ones say what is near
    @test length(stops(Float64[], EG_T, w, ps_wave(nextfloat(EG_T)))) == length(knots) - 1
    # These eight pieces of 0.64 ns end 3e-4, 6e-4, 9e-4 ns and so on after a knot of `w`
    coarse = WaveformPulse(t -> 0.0, 8 * (knots[50] + 3e-4); band=(0, 0.3))
    for pulses in ((w, coarse), (coarse, w))
        both = stops(Float64[], EG_T, pulses...)
        @test issubset(knots[1:end-1], both) && setdiff(both, knots) ≈ ps_knots(coarse)[3:8]
    end
    # the edges of a pulse made of tones
    flat(ramp, T=4.0) = TonePulse(T; frequencies=[PS_CARRIER], cosine=[0.1], envelope=:flat, shape=(; ramp))
    tones(envelope, T) = TonePulse(T; frequencies=[1.0], cosine=[0.1], envelope)
    @test stops(Float64[], EG_T, flat(1.0)) == [1, 3, 4] && stops(Float64[], EG_T, flat(2.0)) == [2, 4] && stops(Float64[], 3.5, flat(1.0)) == [1, 3]
    # The value of a flat pulse without a ramp jumps after its end, and that of an envelope of the user may. The next number is a stop too then
    after = nextfloat(4.0); @test stops([5.0], EG_T, tones(:gaussian, 4.0)) == [4, 5]
    @test all(f -> stops([5.0], EG_T, f) == [4, after, 5], (flat(0.0), tones((t, T, s) -> sinpi(t / T), 4.0)))
    @test stops([4.0, after], EG_T, flat(0.0)) == [4, after] && stops([4.0], EG_T, flat(0.0)) == stops(Float64[], EG_T, flat(0.0), flat(0.0)) == [4, after]
    @test stops(Float64[], EG_T, flat(1.0, EG_T)) == [1, 5]
    # An edge gives way to nothing but the same time up to rounding, and the end of a waveform is an edge
    late = 4 + 0.9e-3 * 4 / 8
    for (f, ends) in ((flat(0.0), [4, after]), (WaveformPulse(t -> 0.0, 4.0; band=(0, 0.3)), [4]))
        k = length(ends)
        @test last(stops(Float64[], late, f), k) == ends && last(stops([late], EG_T, f), k + 1) == [ends; late]
        @test last(stops(Float64[], EG_T, f, flat(0.0, late)), k + 2) == [ends; late; nextfloat(late)]
        @test filter(>(3.9), stops(Float64[], EG_T, f, flat(0.0, after))) == [ends; nextfloat(after)] && filter(>(3.9), stops([after], EG_T, f)) == [after]
        @test all(<(3.9), stops(Float64[], nextfloat(4.0), f))
    end
    # A knot of a waveform next to an edge gives way
    for d in (-1e-4piece, 1e-4piece), order in ([1, 2], [2, 1])
        edge = knots[100] + d; both = stops(Float64[], EG_T, (w, flat(0.0, edge))[order]...)
        @test edge in both && nextfloat(edge) in both && !(knots[100] in both) && length(both) == length(knots)
    end
    # What counts as rounding follows the gate and not a pulse that is much longer
    @test stops(Float64[], 1e-3, flat(1e-3 - 1e-9, 4.0)) == [1e-3 - 1e-9] && stops([2.0], EG_T, flat(2 + 1e-7, 1e6)) == [2, 2 + 1e-7]
    # without the knots of a pulse nothing touches the stops of the user
    for given in ([5.0, 2.0, 2.0, 0.0], 0.5:0.5:5.5)
        @test stops(given, EG_T, PSFunction(sin), (p, t) -> w(t), flat(0.0, EG_T), tones(:gaussian, EG_T), tones(:gaussian, 9.0)) === stops(given, EG_T) === given
    end
end

@testset "a pulse longer than the gate gives a warning ($name)" for (name, path) in PS_PATHS[[1, 2, 4]]
    tone(T) = TonePulse(T; frequencies=[PS_CARRIER], cosine=[1e-3]); wave(T) = WaveformPulse(t -> 1e-3 * sinpi(t / T)^2, T; band=(0, 0.5))
    says = ("the pulse of the drive $(EG_KEYS[2])", "9.0 ns", "T = $EG_T", "is cut")
    warnings(drives) = filter(l -> occursin("is cut", l.message), first(Test.collect_test_logs(() -> evolution_gradient(PS_LOSS, SP_SYS, drives, EG_T; path...))))
    for f in (tone(9.0), wave(9.0))
        logs = warnings([EG_KEYS[1] => tone(EG_T), EG_KEYS[2] => f]); @test length(logs) == 1 && all(s -> occursin(s, logs[1].message), says)
    end
    @test all(f -> isempty(warnings([EG_KEYS[1] => f])), (tone(4.0), wave(4.0), tone(EG_T), tone(EG_T * (1 + 1e-12)), wave(nextfloat(EG_T))))
end

# The stops of the user are half the merging distance after a knot and the drive jumps there, so the knots must give way. The bare basis
# tells the two apart best.
@testset "a drive that jumps next to a knot of a waveform" begin
    w = ps_wave(EG_T); edges = ps_knots(w)[[150, 300]] .+ 6e-6; p0 = [0.03, -0.02, 0.04]
    drives(p) = [EG_KEYS[1] => PSFunction(t -> p[searchsortedlast(edges, t)+1]), EG_KEYS[2] => w]
    r = ps_gradient(drives(p0); basis=:bare, reltol=1e-8, tstops=edges); from, to = [0; edges], [edges; EG_T]
    for k in 1:3
        fd = eg_fd(h -> ps_value(drives(p0 .+ h .* ((1:3) .== k)); basis=:bare, reltol=1e-11, tstops=edges), 1e-3)
        @test sum(r.drives[from[k] .< r.times .< to[k], 1]) ≈ fd atol = 1.5e-9
    end
end

@testset "a pulse of a tenth of a piece is still noticed next to a waveform ($name)" for (name, path) in PS_PATHS[1:2]
    w = WaveformPulse(t -> 1e-4 * sinpi(t / 20)^2 * cos(6π * t), 20.0; band=(0, 8)); piece = 20 / length(ps_knots(w))
    pulse = sp_pulse(piece / 10, 20.0; at=9.4 + piece / 3)
    @test_throws "stepped over a pulse" ps_gradient([EG_KEYS[1] => PSFunction(t -> pulse(nothing, t)), EG_KEYS[2] => w], 20.0; path..., reltol=1e-6)
end

# A pulse whose knots the package does not know, with everything else the same
struct PSNoKnots{F} <: Function; pulse::F; end
(d::PSNoKnots)(p, t) = d.pulse(p, t)
MG_TE._top_frequency(d::PSNoKnots) = MG_TE._top_frequency(d.pulse)
@testset "a pulse of tones as long as the gate adds no stop ($envelope, $name)" for (name, path) in PS_PATHS[1:2], envelope in (:gaussian, :flat)
    pulse = TonePulse(EG_T; frequencies=[PS_CARRIER], cosine=[0.08], envelope)
    r, s = (ps_gradient([EG_KEYS[1] => f]; alg=QuantumToolbox.DP5(), path...) for f in (pulse, PSNoKnots(pulse)))
    @test r.value == s.value && r.T == s.T && r.times == s.times && r.drives == s.drives
end

# The derivative along an amplitude jumps where a flat pulse without a ramp ends. With amplitudes of zero the solver cannot see it. This is how
# far the gradient along the amplitudes of such pulses with the lengths `ends` is from central differences, over the norm.
function ps_flat_error(ends; T=EG_T, tstops=Float64[], path...)
    pulse(T, x) = TonePulse(T; frequencies=[PS_CARRIER], cosine=x[1:1], sine=x[2:2], envelope=:flat)
    drives(x) = [EG_KEYS[1] => PSFunction(ps_tone(EG_T)); [EG_KEYS[3-k] => pulse(e, x[2k-1:2k]) for (k, e) in enumerate(ends)]]
    start = drives(zeros(2length(ends))); r = ps_gradient(start, T; path..., reltol=1e-8, tstops)
    G = reduce(vcat, [MG_TE._pull(last(start[k]), (:cosine, :sine), r.times, r.drives[:, k]) for k in 2:length(start)])
    fd = [eg_fd(h -> ps_value(drives(h .* (eachindex(G) .== i)), T; path..., reltol=1e-11, tstops=[ends; tstops]), 1e-3) for i in eachindex(G)]
    return norm(G - fd) / norm(fd)
end
@testset "a flat pulse without a ramp, shorter than the gate and zero at the start ($name)" for (name, path) in PS_PATHS
    @test ps_flat_error([2.9]; path...) < 1e-6
end
# The next stop is a little less than a thousandth of the pulse after its end, and must not take its place
@testset "a flat pulse without a ramp that ends just before $name" for (name, ends, kw) in (
        ("the end of the gate", [2.9], (; T=2.9028, PS_PATHS[1][2]...)), ("a stop of the user", [2.9], (; tstops=[2.9028], basis=:bare)),
        ("the end of another one", [2.9, 2.9028], (;)))
    @test ps_flat_error(ends; kw...) < 1e-6
end

# A step that begins at the end of such a pulse still has its last value there. Without the stop at the next number the values for kets are
# off by 1e-5 at the default tolerance, and dJ/dT and the slopes by 3e-5 and 5e-5 of themselves.
@testset "a pulse whose value jumps at its end inside the gate ($name, $shape)" for (name, noise) in (("kets", (;)),
        ("noise=:master", (; noise=:master, jumps=fn_jumps(6, 5e-3), dephasing=fn_dephasing(6, 1e-2)))),
        (shape, envelope) in (("flat", :flat), ("an envelope of the user", (t, T, s) -> 1 - (t / T)^2 / 2))
    key = (:phi_1, phiport()); T = 6.0; pulse = TonePulse(4.5; frequencies=[2.64], cosine=[0.05], sine=[0.02], envelope)
    node = Node([:phi_1 => PhaseGrid(-6π, 6π, 301)]; solver=Dense(), keep=lowest(6), ports=[key])
    sys = materialize(node, EG_FLUXONIUM, (E_C=1.0, E_J=4.0, E_L=1.0, varphi_ext=0.8π))
    function numbers(f; kw...)
        r = ps_quietly(() -> evolution_gradient(gate_loss(gl_unitary(2, 1.7), [1, 2]), sys, [key => f], T; noise..., kw...))
        return r.value, r.T, MG_TE._pull(pulse, (:cosine, :sine, :frequencies), r.times, r.drives[:, 1])
    end
    exact = numbers(PSNoKnots(pulse); alg=PS_V7, reltol=1e-11, tstops=[4.5, nextfloat(4.5)])
    for (kw, limit) in (((;), 1e-6), ((; alg=PS_V7, reltol=1e-8), 3e-9))
        value, dT, slopes = numbers(pulse; kw...)
        @test value ≈ exact[1] atol = limit / 3
        @test dT ≈ exact[2] rtol = limit
        @test slopes ≈ exact[3] rtol = limit
    end
end

# The ramps are short and the pulse is on at the start, so without the stops the derivative along the ramp is off by 8e-6 to 5e-5 of itself
@testset "a flat pulse with ramps that ends inside the gate ($name)" for (name, path) in PS_PATHS
    pulse = TonePulse(4.3; frequencies=[PS_CARRIER], cosine=[0.06], sine=[0.03], envelope=:flat, shape=(; ramp=0.2))
    free = (:cosine, :sine, :frequencies, :ramp); x = MG_TE._parameters(pulse, free); tight = (; path..., reltol=1e-11, tstops=[0.2, 4.1, 4.3])
    along(f; kw...) = (r = ps_gradient([EG_KEYS[1] => f]; kw...); MG_TE._pull(pulse, free, r.times, r.drives[:, 1]))
    exact = along(PSNoKnots(pulse); tight...)
    fd = [eg_fd(h -> ps_value([EG_KEYS[1] => MG_TE._with_parameters(pulse, free, x .+ h .* ((1:4) .== i))]; tight...), 1e-3) for i in 1:4]
    @test exact ≈ fd rtol = 1e-7
    @test all(isapprox.(along(pulse; path..., reltol=1e-8), exact; rtol=1e-7))
end

# The same for a waveform of long pieces that has a slope at its end, so the derivative along a coefficient has a kink there. This gradient is
# small, 2e-5, so rounding leaves 3e-8 of it in the differences.
@testset "a waveform of 8 pieces that ends just $name" for (name, T, tstops) in (("before the end of the gate", 4.4 + 0.9e-3 * 4.4 / 8, Float64[]),
        ("before a stop of the user", EG_T, [4.4 + 0.9e-3 * 4.4 / 8]), ("after a stop of the user", EG_T, [4.4 - 0.9e-3 * 4.4 / 8]))
    w = WaveformPulse(t -> 0.3sinpi(t / 4.4), 4.4; band=(0, 0.3)); @test length(ps_knots(w)) == 8
    drives(ws) = [EG_KEYS[1] => PSFunction(ps_tone(EG_T)), EG_KEYS[2] => ws[1]]
    @test last(ps_error(drives, [w], [ps_knots(w); tstops]; T, check=2e-7, reltol=1e-8, tstops, PS_PATHS[1][2]...)) < 2e-6
end

# The numbers are those from before the pulses had stops. One more stop changes them in the tenth digit. The last digits depend on the
# processor. When a new version of the solver takes other steps, put its numbers here.
@testset "a call without a pulse keeps its numbers ($name, stops at $tstops)" for (name, path, tstops, value, dT, points) in (
        ("noise=:master", PS_PATHS[1][2], [5.0, 2.0, 3.0], 0.7097989205980557, -0.0024205620402284467, 2937),
        ("noise=:master", PS_PATHS[1][2], Float64[], 0.7097989204344743, -0.0024205563794872376, 2916),
        ("kets", (;), [5.0, 2.0, 3.0], 0.6685940612859285, -0.010014463186049767, 3402),
        ("kets", (;), Float64[], 0.6685940571313311, -0.010014443760823109, 3399),
        ("the bare basis", (; basis=:bare), [5.0, 2.0, 3.0], 0.6685931917750605, -0.010014024154119224, 3000),
        ("the bare basis", (; basis=:bare), Float64[], 0.6685931873519442, -0.010014022925862185, 2994))
    r = ps_quietly(() -> evolution_gradient(gate_loss(GL_X, MG_LABELS), SP_SYS, eg_drives(), EG_T; tstops, path...))
    @test length(r.times) == points
    @test r.value ≈ value rtol = 1e-10
    @test r.T ≈ dT rtol = 1e-9
end

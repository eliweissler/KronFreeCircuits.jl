# evolution_gradient against finite differences of an independent solve, which builds the circuit again and evolves in the
# lab frame with another solver.

const EG_T = 6.0
const EG_LABELS = [(1, 1), (2, 1), (1, 2), (2, 2)]
const EG_θ = (E_J1=30.0, E_C1=1.2, n_g1=0.21, E_J2=25.0, E_C2=1.0, n_g2=0.09, g=0.3)
const EG_KEYS = [(:phi_1, nport()), (:phi_2, nport())]
const EG_P = [0.08, 14.0, 0.3, 0.05, 12.0]                          # two amplitudes, two frequencies and a phase
eg_env(t) = sin(π * t / 8)^2                                        # still on at EG_T, so ∂J/∂T has a drive part
eg_f1(p, t) = p[1] * eg_env(t) * cos(2π * p[2] * t + p[3])
eg_f2(p, t) = p[4] * eg_env(t) * sin(2π * p[5] * t)
eg_drives(p=EG_P) = [EG_KEYS[1] => (_, t) -> eg_f1(p, t), EG_KEYS[2] => (_, t) -> eg_f2(p, t)]

eg_leaf(i) = Node([Symbol("phi_$i") => ChargeBasis(8)]; keep=lowest(3), ports=[EG_KEYS[i]])
eg_root(keep=9) = Node([eg_leaf(1), eg_leaf(2)]; solver=Dense(), keep=lowest(keep), ports=EG_KEYS)
eg_solve(root, θ=EG_θ) = materialize(root, load_spec(fixture("two_transmons.json")), θ)

# 1 − |tr(V† ψ)|²/m² with a fixed V on all states, and its cotangent. It sees every relative phase of the lab frame.
eg_target(n, m) = Matrix(qr([cis(i * j^2) / (i + j) for i in 1:n, j in 1:m]).Q)[:, 1:m]
function eg_loss(ψ)
    V = reshape(eg_target(size(ψ, 1), size(ψ, 2)), size(ψ))
    s = dot(V, ψ)
    return 1 - abs2(s) / size(ψ, 2)^2, -2s / size(ψ, 2)^2 .* V
end
const EG_TIGHT = (reltol=1e-9, abstol=1e-11)

function eg_forward(sys, drives, ψ0, T=EG_T, node=sys.root.node)
    H, _ = drive_hamiltonian(sys, drives, node)
    ψ = sesolve(H, ψ0, [0.0, T]; reltol=1e-11, abstol=1e-13, progress_bar=Val(false)).states[end].data
    return eg_loss(ψ)[1]
end
eg_fd(f, h) = (8 * (f(h) - f(-h)) - (f(2h) - f(-2h))) / 12h
eg_shift(θ, x, h) = merge(θ, NamedTuple{(x,)}((θ[x] + h,)))

@testset "evolution_gradient against finite differences ($keep of 9 states, $name)" for keep in (9, 6),
        (name, labels) in (("a stack", EG_LABELS), ("a ket", (2, 1)))
    root = eg_root(keep); sys = eg_solve(root); ψ0 = qt_ket(sys, labels)
    wrt = (:E_J1, :E_C2, :n_g1, :g)
    r = evolution_gradient(eg_loss, sys, eg_drives(), ψ0, EG_T; wrt, EG_TIGHT...)
    @test r.value ≈ eg_forward(sys, eg_drives(), ψ0) atol = 1e-8
    @test keys(r.parameters) == wrt
    for x in wrt
        fd = eg_fd(h -> eg_forward(eg_solve(root, eg_shift(EG_θ, x, h)), eg_drives(), ψ0), 1e-4)
        @test r.parameters[x] ≈ fd atol = 1e-6 * max(1, abs(fd))
    end
    @test r.T ≈ eg_fd(h -> eg_forward(sys, eg_drives(), ψ0, EG_T + h), 1e-4) rtol = 1e-6
    # the pulse parameters, from the drives' cotangents and derivatives of f_k by finite differences
    @test issorted(r.times) && size(r.drives) == (length(r.times), 2) && sum(r.weights) ≈ EG_T
    pulse(p) = sum(r.drives .* [f(p, t) for t in r.times, f in (eg_f1, eg_f2)])
    for k in eachindex(EG_P)
        e = (1:5) .== k
        @test eg_fd(h -> pulse(EG_P .+ h .* e), 1e-4) ≈ eg_fd(h -> eg_forward(sys, eg_drives(EG_P .+ h .* e), ψ0), 1e-4) atol = 1e-5
    end
end

@testset "evolution_gradient on a child of the root" begin
    n(i) = (Symbol("phi_$i"), nport())
    l(i) = Node([Symbol("phi_$i") => ChargeBasis(8)]; keep=lowest(3), ports=[n(i)])
    mid = Node([l(1), l(2)]; solver=Dense(), keep=lowest(6), ports=[n(1), n(2)])
    root = Node([mid, l(3)]; solver=Dense(), keep=lowest(8))
    θ = three_transmons_params(g=0.3)
    solve(θ) = materialize(root, load_spec(fixture("three_transmons.json")), θ)
    sys = solve(θ); ψ0 = qt_ket(sys, EG_LABELS, mid)
    r = evolution_gradient(eg_loss, sys, eg_drives(), ψ0, EG_T, mid; wrt=:E_J1, EG_TIGHT...)
    fd = eg_fd(h -> eg_forward(solve(eg_shift(θ, :E_J1, h)), eg_drives(), ψ0, EG_T, mid), 1e-4)
    @test r.parameters.E_J1 ≈ fd rtol = 1e-6
    @test_throws "one of the root's direct children" evolution_gradient(eg_loss, sys, eg_drives(), ψ0, EG_T, mid.children[1])
end

# The charge of a grid fluxonium is an imaginary matrix in the dressed basis. The loss reads populations out of basis
# states, so it does not see the phase that a rebuilt circuit gives its states.
const EG_FLUXONIUM = load_spec(fixture("fluxonium.json"))
const EG_FLUX_θ = (E_C=1.0, E_J=4.0, E_L=1.0, varphi_ext=0.8π)
const EG_CHARGE, EG_PHASE = (:phi_1, nport()), (:phi_1, phiport())
const EG_TWO = Qobj(Matrix{ComplexF64}(I, 6, 2); dims=((6,), (2,)))    # its two lowest states
eg_grid(ports...) = Node([:phi_1 => PhaseGrid(-6π, 6π, 301)]; solver=Dense(), keep=lowest(6), ports=collect(ports))
eg_weights(ψ) = reshape([sin(i + 2j) for i in 1:6, j in 1:size(ψ, 2)], size(ψ))
eg_pop(ψ) = (sum(eg_weights(ψ) .* abs2.(ψ)), 2 .* eg_weights(ψ) .* ψ)

@testset "evolution_gradient with a complex port ($name)" for (name, keys, ψ0) in (
        ("charge, a stack", [EG_CHARGE], EG_TWO), ("charge, a ket", [EG_CHARGE], Qobj(ComplexF64[0, 1, 0, 0, 0, 0]; dims=6)),
        ("charge and phase, a stack", [EG_CHARGE, EG_PHASE], EG_TWO))
    root = eg_grid(EG_CHARGE, EG_PHASE); solve(θ) = materialize(root, EG_FLUXONIUM, θ); sys = solve(EG_FLUX_θ)
    @test eltype(port(sys, EG_CHARGE...)) == ComplexF64 && eltype(port(sys, EG_PHASE...)) == Float64
    fs = [(p, t) -> p[1] * eg_env(t) * cos(2π * 1.7 * t), (p, t) -> p[2] * eg_env(t) * sin(2π * 4.1 * t)][eachindex(keys)]
    drives(p) = [k => (_, t) -> f(p, t) for (k, f) in zip(keys, fs)]
    p0 = [0.12, 0.09]; d = drives(p0)
    function forward(sys, d, T=EG_T)
        H, _ = drive_hamiltonian(sys, d)
        return eg_pop(sesolve(H, ψ0, [0.0, T]; reltol=1e-11, abstol=1e-13, progress_bar=Val(false)).states[end].data)[1]
    end
    wrt = (:varphi_ext, :E_J, :E_C)
    r = evolution_gradient(eg_pop, sys, d, ψ0, EG_T; wrt, EG_TIGHT...)
    @test r.value ≈ forward(sys, d) atol = 1e-8
    for x in wrt
        @test r.parameters[x] ≈ eg_fd(h -> forward(solve(eg_shift(EG_FLUX_θ, x, h)), d), 1e-4) atol = 1e-6
    end
    @test r.T ≈ eg_fd(h -> forward(sys, d, EG_T + h), 1e-4) atol = 1e-6
    for k in eachindex(keys)
        e = (1:2) .== k
        @test eltype(r.drives) == Float64
        @test sum(r.drives[:, k] .* [fs[k](e, t) for t in r.times]) ≈ eg_fd(h -> forward(sys, drives(p0 .+ h .* e)), 1e-4) atol = 1e-6
    end
    # the cotangent of the ports, ∂J/∂Re P + i ∂J/∂Im P, along a Hermitian change of each one
    dP = [cis(i - j) / (i + j) for i in 1:6, j in 1:6]
    for k in eachindex(keys)
        change = eltype(port(sys, keys[k]...)) <: Real ? real(dP) : dP
        H0 = Qobj(Diagonal(2π .* (energies(sys) .- energies(sys)[1])) |> Matrix{ComplexF64}; dims=6)
        function moved(h)
            terms = [(Qobj(2π .* ComplexF64.(port(sys, keys[l]...) .+ (l == k) * h .* change); dims=6), (_, t) -> fs[l](p0, t)) for l in eachindex(keys)]
            return eg_pop(sesolve(QobjEvo((H0, terms...)), ψ0, [0.0, EG_T]; reltol=1e-11, abstol=1e-13, progress_bar=Val(false)).states[end].data)[1]
        end
        @test real(dot(r.ports[k], change)) ≈ eg_fd(moved, 1e-4) atol = 1e-6
    end
end

# What optimize_pulse asks for
@testset "the gradient without the derivatives along the ports" begin
    without(loss, sys, d, start...; kw...) = KronFreeCircuits.TimeEvolution._loss_gradient(:run, loss, sys, d, start..., EG_T, sys.root.node; kw...)
    transmons = eg_solve(eg_root()); fluxonium = materialize(eg_grid(EG_CHARGE), EG_FLUXONIUM, EG_FLUX_θ); charge = [EG_CHARGE => (_, t) -> 0.12eg_env(t) * cos(2π * 1.7t)]
    for (sys, d, forms) in ((transmons, eg_drives(), ((eg_loss, qt_ket(transmons, EG_LABELS)), (gate_loss([0 1; 1 0], [(1, 1), (2, 1)]),))), (fluxonium, charge, ((eg_pop, EG_TWO),))),
            (loss, start...) in forms, noisy in (false, true)
        n = length(energies(sys)); rates = noisy ? (; jumps=fill(1e-4, n, n), dephasing=fill(1e-4, n)) : (;)
        a, b = evolution_gradient(loss, sys, d, start..., EG_T; rates...), without(loss, sys, d, start...; rates...)
        @test keys(a) == keys(b) && length(a.ports) == length(d) && b.ports === nothing
        @test all(k -> getfield(a, k) == getfield(b, k), filter(!=(:ports), keys(a)))
    end
    # the derivatives along the circuit need them, and take the derivatives of the energies and ports that are there already
    a = (eg_loss, transmons, eg_drives(), qt_ket(transmons, EG_LABELS)); D = derivatives(transmons; wrt=(:g, :E_J1))
    for noise in (:first_order, :master), rates in ((;), (; jumps=fill(1e-4, 9, 9)))
        b = noise === :master ? (gate_loss([0 1; 1 0], [(1, 1), (2, 1)]), transmons, eg_drives()) : a
        r, s = evolution_gradient(b..., EG_T; wrt=(:g, :E_J1), noise, rates...), without(b...; wrt=D, noise, rates...)
        @test r.parameters == s.parameters && r.ports == s.ports && r.drives == s.drives
    end
    @test_throws ["ArgumentError", "another system"] without(gate_loss([0 1; 1 0], [1, 2]), eg_solve(eg_root()), eg_drives(); wrt=D)
    @test_throws ["ArgumentError", "wrt works with basis=:dressed"] evolution_gradient(a[1:3]..., qt_ket(transmons, EG_LABELS; basis=:bare), EG_T; wrt=D, basis=:bare)
    for basis in (:dressed, :bare)
        @test_throws "with_ports" evolution_gradient(eg_loss, transmons, eg_drives(), qt_ket(transmons, EG_LABELS; basis), EG_T; basis, with_ports=false)
        @test_throws "with_ports" evolution_gradient(gate_loss([0 1; 1 0], [1, 2]), transmons, eg_drives(), EG_T; basis, with_ports=false)
    end
end

@testset "evolution_gradient without a drive is the phase of each level" begin
    sys = eg_solve(eg_root()); E = energies(sys); ψ0 = Qobj(fill(1 / 3, 9); dims=9)
    r = evolution_gradient(eg_loss, sys, [], ψ0, EG_T)
    phases = cis.(-2π * EG_T .* (E .- E[1]))
    V = vec(eg_target(9, 1)); s = dot(V, phases ./ 3)
    byhand = [-2 * real(conj(s) * conj(V[a]) * phases[a] / 3 * (-2im * π * EG_T)) for a in 1:9]
    byhand[1] -= sum(byhand)                                       # the energies count from the lowest one
    @test r.energies ≈ byhand atol = 1e-8
    @test r.parameters == (;) && isempty(r.ports)
    bare = evolution_gradient(eg_loss, sys, [], qt_ket(sys, EG_LABELS; basis=:bare), EG_T; basis=:bare)
    for g in (r, bare)
        @test g.drives isa Matrix{Float64} && size(g.drives) == (length(g.times), 0)
    end
end

# A drive that is off does not shorten the solver's steps, but its cotangent still oscillates at the circuit's frequencies.
@testset "evolution_gradient of a pulse with zero amplitude" begin
    sys = eg_solve(eg_root()); ψ0 = qt_ket(sys, EG_LABELS)
    p0 = [0.0, 14.0, 0.3, 0.0, 12.0]
    r = evolution_gradient(eg_loss, sys, eg_drives(p0), ψ0, EG_T)
    for (drive, k, f) in ((1, 1, eg_f1), (2, 4, eg_f2))
        e = (1:5) .== k                                              # the amplitude of this drive
        fd = eg_fd(h -> eg_forward(sys, eg_drives(p0 .+ h .* e), ψ0), 1e-4)
        @test sum(r.drives[:, drive] .* [f(p0 .+ e, t) for t in r.times]) ≈ fd rtol = 1e-3
    end
end

# States that sit still in a circuit, so that the solver takes long steps and the panels alone follow the derivative along a drive
# that is off. With X at time 0, a loss Re⟨C|ψ(T)⟩ and levels Ω it is 2π Im Σ conj(y_ac) O_ab x_bc, and `eg_exact` integrates it
# with cos and sin at a frequency ν. In each case a small fast term hides behind larger slow ones.
const EG_COS = [(:phi_1, cosphi()), (:phi_2, cosphi())]
eg_cos_leaf(i) = Node([Symbol("phi_$i") => ChargeBasis(8)]; solver=Dense(), keep=lowest(6), ports=[EG_COS[i]])
eg_still(; θ...) = eg_solve(Node([eg_cos_leaf(1), eg_cos_leaf(2)]; solver=Dense(), keep=lowest(36), ports=EG_COS), merge(EG_θ, (; g=0.0, θ...)))
eg_columns(columns...) = (C = zeros(ComplexF64, 36, length(columns)); for (j, c) in enumerate(columns), (l, v) in c; C[LinearIndices((6, 6))[l...], j] = v; end; C)
function eg_exact(Ω, O, X, C, ν, T; n=30_000)
    density(t) = 2π * imag(dot(cis.(-Ω .* (t - T)) .* C, O * (cis.(-Ω .* t) .* X)))
    ts = T / n .* ((1:n) .- 0.5); d = density.(ts)
    return [sum(d .* f.(2π * ν .* ts)) * T / n for f in (cos, sin)]
end
function eg_check_hidden(sys, key, Ω, O, X, C, νs; T=3.0, kw...)
    ψ0 = size(X, 2) == 1 ? Qobj(vec(X); dims=36) : Qobj(X; dims=((36,), (size(X, 2),)))
    r = evolution_gradient(ψ -> (real(dot(vec(C), vec(ψ))), reshape(copy(C), size(ψ))), sys, [key => (p, t) -> 0.0], ψ0, T; kw...)
    for ν in νs
        @test [sum(r.drives[:, 1] .* f.(2π * ν .* r.times)) for f in (cos, sin)] ≈ eg_exact(Ω, O, X, C, ν, T) rtol = 1e-4
    end
    return r
end

@testset "evolution_gradient sees a fast term that is small next to the others" begin
    sys = eg_still(); V = Matrix{ComplexF64}(eigenvectors(sys)); Ω = 2π .* (energies(sys) .- minimum(energies(sys)))
    check(X, C; kw...) = eg_check_hidden(sys, EG_COS[1], Ω, port(sys, EG_COS[1]...), V' * X, V' * C, [Ω[dressed_index(sys, (3, 1))] / 2π]; kw...)
    @testset "next to elements that no column uses" for δ in (0.1, 0.02)
        check(eg_columns([(1, 1) => 1], [(1, 2) => 1]), eg_columns([(1, 2) => 1, (3, 1) => δ], [(1, 1) => 1]))
    end
    V9 = parentmodule(typeof(QuantumToolbox.Vern7())).Vern9
    @testset "next to a diagonal element, which gives nothing" for δ in (0.02, 0.001), alg in (QuantumToolbox.DP5(), QuantumToolbox.Vern7(), V9())
        check(eg_columns([(1, 1) => 1]), eg_columns([(1, 1) => 1, (3, 1) => δ]); alg)
    end
    # states 2 and 3 are 81 MHz apart here, and state 7 is 27 GHz above them
    sys2 = eg_still(; g=0.05, E_J2=30.0, E_C2=1.2); E = energies(sys2); X, C = zeros(ComplexF64, 36, 1), zeros(ComplexF64, 36, 1)
    @testset "next to a slow doublet" for δ in (0.005, 0.001), alg in (QuantumToolbox.DP5(), QuantumToolbox.Vern7(), V9())
        X[2] = 1; C[3] = cis(0.7); C[7] = δ * cis(0.3)
        eg_check_hidden(sys2, EG_COS[1], 2π .* (E .- minimum(E)), port(sys2, EG_COS[1]...), X, C, [E[3] - E[2], E[7] - E[2]]; alg)
    end
end

# Three states, 00, 10 and 01. The first port moves the first two and leaves 01 alone. The loss sees 01 alone, so its cotangent sits still
# and the solve back in time takes long steps, while the state may move fast. The second port joins 00 and 01.
eg_dark(E_J2, E_C2) = eg_solve(Node([Node([Symbol("phi_$i") => ChargeBasis(8)]; keep=lowest(2), ports=[EG_KEYS[i]]) for i in 1:2]; solver=Dense(),
                                    keep=lowest(3), ports=EG_KEYS), (; E_J1=2.0, E_C1=0.2, n_g1=0.0, E_J2, E_C2, n_g2=0.0, g=0.0))
const EG_SLOW, EG_FAST = eg_dark(0.2, 0.05), eg_dark(30.0, 1.0)          # 01 is 0.26 and 14 GHz above 00, and 10 is 1.6 GHz above it
function eg_dark_state(sys, x...)
    ψ = zeros(ComplexF64, 3); ψ[[dressed_index(sys, l) for l in ((1, 1), (2, 1), (1, 2))]] .= x
    return Qobj(normalize(ψ); dims=3)
end
eg_dark_loss(sys) = (d = dressed_index(sys, (1, 2)); ψ -> (y = zero(ψ); y[d] = -2ψ[d]; (1 - abs2(ψ[d]), y)))
eg_dark_drives(f) = [EG_KEYS[1] => f, EG_KEYS[2] => (p, t) -> 0.0]
const EG_BOTH_SOLVERS = (("DP5", QuantumToolbox.DP5()), ("Vern7", QuantumToolbox.Vern7()))
# the derivatives along the two parts of a tone in the second port, from a result and from differences
eg_tone(r, ν) = [sum(r.drives[:, 2] .* f.(2π * ν .* r.times)) for f in (cos, sin)]
function eg_tone_fd(sys, f, ψ0, T, ν; kw...)
    H(h, g) = drive_hamiltonian(sys, [EG_KEYS[1] => f, EG_KEYS[2] => (p, t) -> h * g(2π * ν * t)])[1]; loss = eg_dark_loss(sys)
    value(h, g) = first(loss(sesolve(H(h, g), ψ0, [0.0, T]; reltol=1e-12, abstol=1e-13, progress_bar=Val(false), kw...).states[end].data))
    return [eg_fd(h -> value(h, g), 1e-3) for g in (cos, sin)]
end

@testset "the state moves while the cotangent sits still ($name)" for (name, alg) in EG_BOTH_SOLVERS
    run(sys, f, ψ0, T; kw...) = evolution_gradient(eg_dark_loss(sys), sys, eg_dark_drives(f), ψ0, T; alg, kw...)
    @testset "a drive of $amp GHz" for amp in (1.0, 3.0)
        ψ0 = eg_dark_state(EG_SLOW, 1, 0, 0.6); f = (p, t) -> amp; r = run(EG_SLOW, f, ψ0, 10.0)
        for ν in (0.0, 0.2, 1.0)
            @test eg_tone(r, ν) ≈ eg_tone_fd(EG_SLOW, f, ψ0, 10.0, ν) atol = 1e-4
        end
    end
    ν = energies(EG_FAST)[3] - energies(EG_FAST)[1]; ψ0 = eg_dark_state(EG_FAST, 0, 1, 1)                # 00 is empty at first
    @testset "a fast term that is absent at the start" begin
        f = (p, t) -> 0.1
        @test eg_tone(run(EG_FAST, f, ψ0, 10.0), ν) ≈ eg_tone_fd(EG_FAST, f, ψ0, 10.0, ν) rtol = 1e-3
    end
    # nothing moves until 1 ns, and then one step forward takes the state from nothing to much. The speed at its start is zero
    @testset "a fast term that comes within one step" begin
        f = (p, t) -> t < 1 ? 0.0 : 30 * (t - 1)^2
        @test eg_tone(run(EG_FAST, f, ψ0, 1.3; reltol=1e-4, tstops=[1.0]), ν) ≈ eg_tone_fd(EG_FAST, f, ψ0, 1.3, ν; tstops=[1.0]) rtol = 1e-3
    end
end

@testset "evolution_gradient of a piecewise constant pulse, with tstops at its edges" begin
    sys = eg_solve(eg_root()); ψ0 = qt_ket(sys, EG_LABELS); edges = [2.0, 4.0]
    steps(p) = [EG_KEYS[1] => (_, t) -> p[searchsortedlast(edges, t)+1]]
    p0 = [0.3, -0.2, 0.4]
    r = evolution_gradient(eg_loss, sys, steps(p0), ψ0, EG_T; tstops=edges, reltol=1e-8)
    for k in 1:3
        fd = eg_fd(h -> evolution_gradient(eg_loss, sys, steps(p0 .+ h .* ((1:3) .== k)), ψ0, EG_T; tstops=edges, EG_TIGHT...).value, 1e-3)
        @test sum(r.drives[2(k - 1) .< r.times .< 2k, 1]) ≈ fd atol = 1e-5
    end
end

@testset "evolution_gradient keeps its accuracy for a small cotangent, with another solver and with params" begin
    sys = eg_solve(eg_root()); ψ0 = qt_ket(sys, EG_LABELS)
    r = evolution_gradient(eg_loss, sys, eg_drives(), ψ0, EG_T; wrt=:g)
    small = evolution_gradient(ψ -> 1e-12 .* eg_loss(ψ), sys, eg_drives(), ψ0, EG_T; wrt=:g)
    @test small.parameters.g ≈ 1e-12 * r.parameters.g rtol = 1e-10
    zero_loss = evolution_gradient(ψ -> (1.0, zero(ψ)), sys, eg_drives(), ψ0, EG_T; wrt=:g)
    @test zero_loss.parameters.g == 0 && zero_loss.T == 0
    vern = evolution_gradient(eg_loss, sys, eg_drives(), ψ0, EG_T; wrt=:g, alg=QuantumToolbox.Vern7(), reltol=1e-8)
    @test vern.parameters.g ≈ r.parameters.g rtol = 1e-3
    p = evolution_gradient(eg_loss, sys, [EG_KEYS[1] => eg_f1, EG_KEYS[2] => eg_f2], ψ0, EG_T; wrt=:g, params=EG_P)
    @test p.parameters.g == r.parameters.g && p.drives == r.drives
end

# Solvers whose order is not known. The solvers of variable order say 1.
const EG_X = Base.get_extension(KronFreeCircuits, :KronFreeCircuitsQuantumToolboxExt)
using ForwardDiff: ForwardDiff
# On a device the solver gets a norm of our own, for plain arrays alone. An array of dual numbers counts the partials too.
@testset "the norm of the solver" begin
    default = QuantumToolbox.OrdinaryDiffEqCore.ODE_DEFAULT_NORM; d = [ForwardDiff.Dual(3.0, 4.0), ForwardDiff.Dual(1.0, 2.0)]
    for u in (-2.0, 3.0 + 4.0im, first(d), d)
        @test EG_X._norm(u, 0.0) === default(u, 0.0)
    end
    @test which(EG_X._norm, (Vector{Complex{eltype(d)}}, Float64)) == which(EG_X._norm, (typeof(d), Float64)) != which(EG_X._norm, (Vector{ComplexF64}, Float64))
    @test EG_X._solver_options(ones(ComplexF64, 2)) == (;)
end
struct EGNoOrder <: EG_X.SciMLBase.AbstractODEAlgorithm end
struct EGVariableOrder <: EG_X.SciMLBase.AbstractODEAlgorithm end
EG_X.SciMLBase.alg_order(::EGVariableOrder) = 1

@testset "the points of a panel follow the order of the solver" begin
    V = parentmodule(typeof(QuantumToolbox.Vern7()))
    @test EG_X._points_per_panel.((QuantumToolbox.DP5(), V.Vern6(), V.Vern7(), V.Vern8(), V.Vern9())) == (3, 4, 4, 5, 5)
    @test EG_X._points_per_panel(EGNoOrder()) == EG_X._points_per_panel(EGVariableOrder()) == 5
    @test_throws MethodError EG_X._points_per_panel("not a solver")        # only a missing order is passed over
    for q in 2:5
        points = collect(EG_X._gauss_points(0.5, 2.0, 3, EG_X._gauss_rule(q)))
        @test length(points) == 3q && issorted(first.(points); rev=true)
        @test sum(w * t^(2q - 1) for (t, w) in points) ≈ (2.0^2q - 0.5^2q) / 2q rtol = 1e-13
    end
end

# A block may end with the evolution or be cut short by it. Large stacks take blocks of fewer than 16 points.
eg_block(K, sizes...) = EG_X.PointBlock(map(s -> zeros(ComplexF64, s..., K), sizes), zeros(K), zeros(K), Float64[], Float64[])
@testset "each point of the quadrature is in one block of $K ($n points)" for K in (1, 3, 16), n in (1, 15, 16, 17, 32)
    block = eg_block(K, (3,)); sums = zeros(2); d = Float64[]
    add_block() = (sums .+= (sum(block.weights), sum(real(block.states[1]) * block.weights)); append!(d, block.weights))
    foreach(k -> EG_X._add_point!(add_block, block, ((ψ, t) -> ψ .= t,), 1.0k, 0.1k), 1:n)
    add_block()
    @test sums ≈ [0.1sum(1:n), 0.3sum(abs2, 1:n)]
    times, weights, drives = EG_X._in_order(block, [d])
    @test times == n:-1:1 && weights ≈ 0.1 .* times && vec(drives) == weights
end

# With G = i y x† in the lab frame a point of weight w adds 2πw Re G_aa along the energies, 2πw f_k G along the port P_k and
# 2πw Re ⟨P_k, G⟩ along the drive f_k.
@testset "_add_block! adds what single points give (blocks of $K, $T ports)" for K in (1, 3, 16), T in (Float64, ComplexF64)
    n, m, scale = 5, 2, 0.4; ω = 1.0:n; hermitian(k) = (P = [cis(k * a * b^2) for a in 1:n, b in 1:n]; P + P')
    ports = [T <: Real ? real(hermitian(k)) : hermitian(k) for k in (0.3, 0.7)]; fs = [(p, t) -> cos(3t), (p, t) -> 0.3 + t^2]
    x(t) = [cis(a * j * t) for a in 1:n, j in 1:m]; y(t) = [(a + im * j) * cis(-2a * t) for a in 1:n, j in 1:m]
    block = eg_block(K, (n, m), (n, m)); integral = EG_X.GradientIntegral(Array, ports, collect(ω), block, true)
    add_block() = EG_X._add_block!(integral, Array, block, fs, nothing, scale)
    points = [(1.0 - 0.13j, 0.05j) for j in 1:7]
    foreach(((t, w),) -> EG_X._add_point!(add_block, block, ((ψ, t) -> ψ .= x(t), (ψ, t) -> ψ .= y(t)), t, w), points)
    add_block()
    G = [2π * w * scale .* (cis.(-ω .* t) .* im .* y(t) * x(t)' .* cis.(ω' .* t)) for (t, w) in points]
    @test integral.energies ≈ sum(real.(diag(g)) for g in G)
    for (k, P) in enumerate(ports)
        dP = sum(fs[k](nothing, t) .* g for ((t, _), g) in zip(points, G))
        @test integral.port_sums[k] ≈ (T <: Real ? real(dP) : dP)
        @test last(EG_X._in_order(block, integral.drives))[:, k] ≈ reverse([real(dot(P, g)) for g in G])
    end
end

# Euler() has no step control, so nothing but a look at the state can find a NaN in it. The drive is then NaN at one time alone, the
# start of a step, where the check for skipped pulses has no point. With `back` it is NaN only after the solve forward in time.
function eg_nan(run, alg, bad, back=false; kw...)
    over = Ref(!back); drive = [EG_KEYS[1] => (_, t) -> over[] && bad(t) ? NaN : 0.02]
    return sprint(showerror, try run(drive, () -> over[] = true; alg, kw...) catch e; e end)
end
@testset "a state that is not finite is an error ($basis, $on)" for basis in (:dressed, :bare), on in (CUDA.functional() ? (Array, CuArray) : (Array,))
    sys = eg_solve(eg_root()); ψ0 = qt_ket(sys, EG_LABELS; basis); gate = gate_loss([0 1; 1 0], [(1, 1), (2, 1)])
    gradient(d, over; kw...) = evolution_gradient(ψ -> (over(); eg_loss(ψ)), sys, d, ψ0, 1.0; basis, on, kw...)
    value(d, over; kw...) = KronFreeCircuits.TimeEvolution._loss_value(gate, sys, d, 1.0; basis, on, kw...)
    steps = range(0, 1, 129); fixed = (; tstops=steps); Euler = parentmodule(typeof(QuantumToolbox.DP5())).Euler(); at(k) = t -> t == steps[k]
    forward, backward = "the solve forward in time ended at t = 1.0 with a state that is not finite", "the solve backward in time ended at t = 0.0 with a state that is not finite"
    for run in (gradient, value)
        @test occursin(r"the solve forward in time stopped.*A drive may have returned NaN or Inf", eg_nan(run, QuantumToolbox.DP5(), >(0.4)))
        @test occursin(forward, eg_nan(run, Euler, at(128); fixed...))     # the last step, after which no solver looks at the state
        for k in (1, 60)
            @test occursin(on === Array ? "the solve forward in time stopped" : forward, eg_nan(run, Euler, at(k); fixed...))
        end
    end
    @test occursin("the solve backward in time stopped", eg_nan(gradient, QuantumToolbox.DP5(), <(0.4), true))
    @test occursin(backward, eg_nan(gradient, Euler, at(2), true; fixed...))
    for k in (60, 129)                                                      # the last one is NaN at T alone, which the solve forward in time does not use
        @test occursin(on === Array ? "the solve backward in time stopped" : backward, eg_nan(gradient, Euler, at(k), k == 60; fixed...))
    end
end

@testset "evolution_gradient refuses requests that would go wrong" begin
    sys = eg_solve(eg_root()); ψ0 = qt_ket(sys, EG_LABELS); d = eg_drives()
    grad(loss=eg_loss, sys=sys, d=d, ψ0=ψ0, T=EG_T; kw...) = evolution_gradient(loss, sys, d, ψ0, T; kw...)
    @test_throws "drives must be a Vector" grad(eg_loss, sys, d[1])
    for name in (:noises, :shortest_features, :ports, :with_ports, :run, :maxlog, :maxiters), f in (grad, (; kw...) -> evolution_gradient(gate_loss([0 1; 1 0], [1, 2]), sys, d, EG_T; kw...))
        @test_throws ArgumentError("evolution_gradient has no keyword $name. Its keywords are basis, on, shortest_feature, wrt, params, reltol, abstol, " *
                                   "alg, tstops, jumps, dephasing, noise") f(; (; name => :first_order)...)
    end
    for basis in (:dressed, :bare)                                          # the form of a drive that optimize_pulse takes
        @test_throws ["ArgumentError", "optimize_pulse", "result.drives", "(p, t) ->"] grad(eg_loss, sys, [EG_KEYS[1] => (eg_f1, (x, θ) -> x)]; basis)
    end
    @test_throws "return real numbers" grad(eg_loss, sys, [EG_KEYS[1] => (p, t) -> 0.1im])
    @test_throws "8 rows" grad(eg_loss, sys, d, qt_ket(sys, EG_LABELS; n=8))
    @test_throws "a ket or a stack of kets" grad(eg_loss, sys, d, qt_ket(sys, (1, 1))')
    @test_throws "T must be" grad(eg_loss, sys, d, ψ0, 0.0)
    gate = gate_loss([0 1; 1 0], [(1, 1), (2, 1)])
    for start in ((eg_loss, sys, d, ψ0), (gate, sys, d)), more in ((), (sys.root.node,))
        @test_throws ["ArgumentError", "gate time T in ns"] evolution_gradient(start..., more...)
    end
    for reltol in (0, -1e-6, 1, 8.0, NaN), more in ((;), (; basis=:bare), (; noise=:master))
        @test_throws ["ArgumentError", "reltol must be between 0 and 1, got $reltol"] evolution_gradient(gate, sys, d, EG_T; reltol, more...)
    end
    @test_throws "basis must be" grad(; basis=:product)
    @test_throws "not a parameter of the system" grad(; wrt=:nonsense)
    @test_throws "value and its cotangent" grad(ψ -> 1.0)
    @test_throws "real number" grad(ψ -> (1.0im, ψ))
    @test_throws "size (4, 9)" grad(ψ -> (1.0, permutedims(ψ)))
    @test_throws "not finite" grad(ψ -> (1.0, NaN .* ψ))
    @test_logs (:warn,) match_mode=:any (@test_throws "solve forward in time stopped" grad(eg_loss, sys, [EG_KEYS[1] => (p, t) -> t < 1 ? 0.1 : NaN]))
    # a drive may use a port the root did not form, but its derivative needs the root to form it
    bare = Node(eg_root().children; solver=Dense(), keep=lowest(9))
    other = eg_solve(bare)
    @test grad(eg_loss, other).value ≈ grad().value atol = 1e-8
    @test_throws "was not formed for this node" grad(eg_loss, other; wrt=:g)
    notherm = materialize(eg_grid((:phi_1, expiphi(1.0))), EG_FLUXONIUM, EG_FLUX_θ)
    @test_throws r"not Hermitian.*cosphi\(k\) and sinphi\(k\)" grad(eg_pop, notherm, [(:phi_1, expiphi(1.0)) => (p, t) -> 0.1], EG_TWO)
end

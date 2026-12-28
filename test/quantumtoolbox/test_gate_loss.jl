# gate_loss against a loss written by hand, against average_gate_fidelity of logical_channel, and against central
# differences. The circuit and its drives are those of test_evolution_gradient.jl.
using ForwardDiff: ForwardDiff

@testset "gate_loss" begin
    TE = KronFreeCircuits.TimeEvolution; X = [0 1; 1 0]; phases = U -> Diagonal(cis.(-angle.(diag(U * X'))))
    sys = eg_solve(eg_root(9)); ls = [(1, 1), (2, 1)]; ix = [dressed_index(sys, l) for l in ls]
    drives = eg_drives([0.3, 16.0, 0.3, 0.05, 12.0])
    for correction in (I, Diagonal([1, im]), phases)
        loss = gate_loss(X, ls; correction)
        hand = ψ -> (M = ψ[ix, :]; (J, B) = TE._gate_cotangent(loss, M); y = zero(ψ); y[ix, :] .= B; (J, y))
        a = evolution_gradient(loss, sys, drives, EG_T; EG_TIGHT...)
        b = evolution_gradient(hand, sys, drives, qt_ket(sys, ls), EG_T; EG_TIGHT...)
        @test a.value ≈ b.value && a.drives ≈ b.drives
        H, frame = drive_hamiltonian(sys, drives; frame=:interaction)
        U = logical_channel(sys, H, frame, ls, EG_T; reltol=1e-11, abstol=1e-13)
        C = correction isa Function ? correction(U) : correction
        @test a.value ≈ 1 - average_gate_fidelity(U, X; correction=C) atol = 1e-8
        # the derivative of the block, through the correction too
        V = [0.1 + 0.2im 0.9; 0.8im 0.1]; D = [0.3im 1; -1 0.2]
        @test real(dot(TE._gate_cotangent(loss, V)[2], D)) ≈ (TE._value(loss, V + 1e-6D) - TE._value(loss, V - 1e-6D)) / 2e-6 rtol = 1e-7
    end
    @test_throws ArgumentError gate_loss([1 0; 0 2], ls)                 # not unitary
    @test_throws ArgumentError gate_loss(X, [(1, 1)])                    # one label for two states
    # a phase of zero, where the correction is finite without a derivative, and where it is not finite itself
    for correction in (phases, U -> Diagonal(conj.(diag(U * X')) ./ abs.(diag(U * X'))))
        @test_throws "phase" evolution_gradient(gate_loss(X, ls; correction), sys, [EG_KEYS[1] => (p, t) -> 0.0], EG_T)
    end
end

@testset "gate_loss with three labels out of order and a target that is not symmetric" begin
    sys = eg_solve(eg_root(9)); ls = [(2, 1), (1, 3), (1, 1)]; ix = [dressed_index(sys, l) for l in ls]
    @test !issorted(ix) && !issorted(ix; rev=true) && !all(==(1), abs.(diff(ix)))
    V = [0 0 cis(0.3); cis(1.1) 0 0; 0 cis(-0.7) 0]                      # a cycle of the three with phases
    p0 = [0.05, 14.0, 0.3, 0.03, 12.0]                                   # weak enough for the 9 kept states
    function value(p)
        H, frame = drive_hamiltonian(sys, eg_drives(p); frame=:interaction)
        return 1 - average_gate_fidelity(logical_channel(sys, H, frame, ls, EG_T; reltol=1e-11, abstol=1e-13), V)
    end
    r = evolution_gradient(gate_loss(V, ls), sys, eg_drives(p0), EG_T; EG_TIGHT...)
    @test r.value ≈ value(p0) atol = 1e-8
    d = ForwardDiff.gradient(p -> sum(r.drives .* [f(p, t) for t in r.times, f in (eg_f1, eg_f2)]), p0)
    for k in (1, 3)                                                      # the amplitude and the phase of the first drive
        @test d[k] ≈ eg_fd(h -> value(p0 .+ h .* ((1:5) .== k)), 1e-3) atol = 1e-6
    end
end

@testset "gate_loss on a child of the root, with rates, circuit parameters and states by number" begin
    leaf = Node([:phi_1 => ChargeBasis(8)]; keep=lowest(7), ports=[EG_KEYS[1]])
    root = Node([leaf, eg_leaf(2)]; solver=Dense(), keep=lowest(9)); X = [0 1; 1 0]; phases = U -> Diagonal(cis.(-angle.(diag(U * X'))))
    drives(p=EG_P) = [EG_KEYS[1] => (_, t) -> eg_f1(p, t)]
    loss = gate_loss(X, [2, 1]; correction=phases)                       # the order of the labels is that of the target
    kw = (jumps=[i == j ? 0.0 : 1e-4 * (1 + (i + 2j) % 3) for i in 1:7, j in 1:7], dephasing=(0:6) .* 1e-4, wrt=:E_J1, EG_TIGHT...)
    run(θ=EG_θ, p=EG_P) = evolution_gradient(loss, eg_solve(root, θ), drives(p), EG_T, leaf; kw...)
    r = run()
    sys = eg_solve(root); H, frame = drive_hamiltonian(sys, drives(), leaf; frame=:interaction)
    U = logical_channel(sys, H, frame, [2, 1], EG_T, leaf; reltol=1e-11, abstol=1e-13)
    @test r.noise > 0 && size(r.jumps) == (7, 7)
    @test r.value - r.noise ≈ 1 - average_gate_fidelity(U, X; correction=phases(U)) atol = 1e-8
    @test r.parameters.E_J1 ≈ eg_fd(h -> run(eg_shift(EG_θ, :E_J1, h)).value, 1e-4) atol = 1e-6
    amplitude = sum(r.drives[:, 1] .* [eg_f1([1.0; EG_P[2:5]], t) for t in r.times])
    @test amplitude ≈ eg_fd(h -> run(EG_θ, EG_P .+ [h, 0, 0, 0, 0]).value, 1e-4) atol = 1e-6
end

@testset "gate_loss refuses requests that would go wrong" begin
    X = [0 1; 1 0]; sys = eg_solve(eg_root()); grad(loss) = evolution_gradient(loss, sys, eg_drives(), EG_T)
    @test_throws "1 label(s) and the target acts on 2 states" gate_loss(X, [(1, 1)])
    @test_throws "correction must be" gate_loss(X, [1, 2]; correction=2I)
    @test_throws "correction must be" gate_loss(X, [1, 2]; correction=[1, 1])
    @test_throws "correction must be" grad(gate_loss(X, [1, 2]; correction=U -> 2U))
    @test_throws "same dressed state" grad(gate_loss(X, [(1, 1), 1]))
    @test_throws "not one of the 9 kept states" grad(gate_loss(X, [1, 10]))
    loss = gate_loss(X, [1, 2])
    @test_throws "leave out ψ0" evolution_gradient(loss, sys, eg_drives(), qt_ket(sys, [1, 2]), EG_T)
end

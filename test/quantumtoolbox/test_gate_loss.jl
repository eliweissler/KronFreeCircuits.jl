# gate_loss against a loss written by hand, against average_gate_fidelity of logical_channel, and against central
# differences. The circuit and its drives are those of test_evolution_gradient.jl. The loss of a noisy gate is at the end, on
# matrices alone.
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
    TE = KronFreeCircuits.TimeEvolution; X = [0 1; 1 0]; sys = eg_solve(eg_root()); grad(loss) = evolution_gradient(loss, sys, eg_drives(), EG_T)
    @test_throws "1 label(s) and the target acts on 2 states" gate_loss(X, [(1, 1)])
    @test_throws "correction must be" gate_loss(X, [1, 2]; correction=2I)
    @test_throws "correction must be" gate_loss(X, [1, 2]; correction=[1, 1])
    @test_throws "correction must be" grad(gate_loss(X, [1, 2]; correction=U -> 2U))
    @test_throws "same dressed state" grad(gate_loss(X, [(1, 1), 1]))
    @test_throws "not one of the 9 kept states" grad(gate_loss(X, [1, 10]))
    loss = gate_loss(X, [1, 2])
    @test_throws "leave out ψ0" evolution_gradient(loss, sys, eg_drives(), qt_ket(sys, [1, 2]), EG_T)
end

# The blocks that a master equation gives for the start matrices B_k, here from Kraus operators. `gl_matrix` has no symmetry.
gl_matrix(d, s) = [cis(s * i * j^2) / (i + 2j) for i in 1:d, j in 1:d]
gl_blocks(Ks) = stack(sum(K * B * K' for K in Ks) for B in KronFreeCircuits.TimeEvolution._hermitian_basis(size(Ks[1], 2)))
gl_unitary(d, s) = Matrix(qr(gl_matrix(d, s)).Q)
const GL_X, GL_CZ = ComplexF64[0 1; 1 0], ComplexF64.(Diagonal([1, 1, 1, -1]))
gl_x_phases(U) = Diagonal(cis.(-angle.(diag(U * GL_X'))))                # those of the manual
function gl_cz_phases(U)
    φ = angle.(diag(U))
    return Diagonal(cis.([-φ[1], -φ[2], -φ[3], φ[1] - φ[2] - φ[3]]))
end
gl_row_phases(U) = Diagonal(cis.(-angle.(U[1, :]))) * gl_unitary(size(U, 1), 0.9)
gl_size(U) = Diagonal(cis.(abs2.(U[:, 1]) .* axes(U, 1)))                # sees the size of the matrix that it gets, and no phase
# two gates of the manual, and targets and corrections without any symmetry
const GL_GATES = (("X", GL_X, gl_x_phases), ("CZ", GL_CZ, gl_cz_phases), (("$d states", gl_unitary(d, 1.7), gl_row_phases) for d in (2, 4, 8))...)

@testset "a correction of the wrong size, and one that does not take dual numbers" begin
    TE = KronFreeCircuits.TimeEvolution; X = [0 1; 1 0]; sys = eg_solve(eg_root()); grad(loss) = evolution_gradient(loss, sys, eg_drives(), EG_T)
    size_of = ["ArgumentError", "the correction must be a 2×2 unitary matrix, got one of size 3×3"]
    @test_throws size_of gate_loss(X, [1, 2]; correction=I(3))
    @test_throws size_of average_gate_fidelity(X, X; correction=Matrix(I, 3, 3))
    @test_throws [size_of..., "from the function"] grad(gate_loss(X, [1, 2]; correction=U -> I(3)))
    R = gl_blocks([GL_X + 0.1gl_matrix(2, 0.3), 0.1gl_matrix(2, 1.9)])
    @test_throws [size_of..., "from the function"] TE._value(gate_loss(X, [1, 2]; correction=U -> I(3)), R)
    # corrections that work on the numbers of the evolution and not on those of ForwardDiff
    typed(U::Matrix{ComplexF64}) = gl_x_phases(U); polar(U) = (F = svd(U); X * (F.U * F.Vt)')
    for correction in (typed, polar), M in (GL_X + 0.1gl_matrix(2, 0.3), R)
        loss = gate_loss(X, [1, 2]; correction); @test TE._value(loss, M) isa Real
        e = try TE._gate_cotangent(loss, M) catch; current_exceptions() end
        @test e[end].exception isa ArgumentError && occursin("the correction of the gate loss does not take the dual numbers of ForwardDiff", e[end].exception.msg)
        @test e[end-1].exception isa MethodError && occursin("$(e[end-1].exception.f)", e[end].exception.msg)
    end
end

@testset "the gate loss of a noisy gate ($name)" for (name, V, phases) in GL_GATES
    TE = KronFreeCircuits.TimeEvolution; d = size(V, 1)
    K1 = gl_unitary(d + 2, 0.7)[1:d, 1:d]                                # a gate with leakage
    K2 = gl_matrix(d, 1.9); K2 -= dot(K1, K2) / dot(K1, K1) * K1; K2 *= sqrt(0.2) * norm(K1) / norm(K2)
    R = gl_blocks([K1, K2]); ρ = gl_matrix(d, 0.4)                       # not Hermitian
    @test TE._channel(R)(ρ) ≈ K1 * ρ * K1' + K2 * ρ * K2' rtol = 1e-13
    K = TE._main_kraus(R)                                                # K1, since the two are orthogonal and K1 has the larger weight
    @test K ≈ K1 * dot(K1, K) / norm(K1)^2 && norm(K) ≈ norm(K1)
    D = stack(gl_matrix(d, 0.3k) for k in 1:d^2)                         # blocks that are not Hermitian
    for correction in (I, gl_unitary(d, 1.3), phases, gl_size)
        loss = gate_loss(V, 1:d; correction); C = correction isa Function ? correction(K1) : correction
        J, B = TE._gate_cotangent(loss, R)
        @test J ≈ 1 - average_gate_fidelity([K1, K2], V; correction=C) rtol = 1e-12
        @test J == TE._value(loss, R) && size(B) == size(R)
        @test real(dot(B, D)) ≈ (TE._value(loss, R + 1e-6D) - TE._value(loss, R - 1e-6D)) / 2e-6 rtol = 1e-7
    end
end

@testset "without noise the loss of a noisy gate is that of the block ($name)" for (name, V, phases) in (GL_GATES..., ("1 state", [cis(0.4);;], gl_size))
    TE = KronFreeCircuits.TimeEvolution; d = size(V, 1)
    U = V + 0.2gl_matrix(d, 0.7); D = gl_matrix(d, 1.1); basis = TE._hermitian_basis(d)
    for correction in (I, gl_unitary(d, 1.1), phases, gl_size, U -> I)
        loss = gate_loss(V, 1:d; correction)
        J, B = TE._gate_cotangent(loss, gl_blocks([U])); j, b = TE._gate_cotangent(loss, U)
        @test J ≈ j atol = 1e-13
        @test real(dot(B, stack(D * S * U' + U * S * D' for S in basis))) ≈ real(dot(b, D)) rtol = 1e-10      # along dU = D
    end
end

@testset "a correction is a unitary matrix that does not depend on the phase of the whole gate" begin
    TE = KronFreeCircuits.TimeEvolution; gate(V) = V + 0.2gl_matrix(size(V, 1), 0.7)
    value(V, correction, K=gate(V)) = TE._value(gate_loss(V, axes(V, 1); correction), gl_blocks([K, 0.1gl_matrix(size(V, 1), 1.9)]))
    @test_throws "unitary" value(GL_X, U -> 2I(2))
    @test_throws "phase of the whole gate" value(GL_X, U -> Diagonal([1, cis(-angle(U[2, 1]))]))
    @test_throws "phase of the whole gate" value(GL_CZ, U -> Diagonal([1, 1, 1, conj(det(U)) / abs(det(U))]))       # four times that phase
    @test value(GL_X, U -> Diagonal([1, cis(angle(U[1, 2] / U[2, 1]))])) ≈ value(GL_X, gl_x_phases)      # one relative phase is enough
    @test value(GL_X, U -> I) == value(GL_X, I)
    # Each angle jumps by 2π at a phase of its own, so an average of them jumps by π. For this perfect gate it is equally wrong at K and at
    # cis(1) K, and two phases of the gate would not show it.
    function average(U)
        φ = angle.(diag(U * GL_CZ')); a, b = (φ[3] - φ[1] + φ[4] - φ[2]) / 2, (φ[2] - φ[1] + φ[4] - φ[3]) / 2
        return Diagonal(cis.([0, -b, -a, -a - b]))
    end
    K = GL_CZ * Diagonal(cis.([0, 2.5, 2.5, 5])); R = gl_blocks([K])
    @test TE._main_kraus(R) ≈ K                                          # its first large entry is positive, so equal gates give equal matrices
    @test average(cis(1) * K) ≈ average(K) && average_gate_fidelity(K, GL_CZ; correction=average(K)) < 0.3
    @test_throws "phase of the whole gate" TE._value(gate_loss(GL_CZ, 1:4; correction=average), R)
    @test TE._value(gate_loss(GL_CZ, 1:4; correction=gl_cz_phases), R) ≈ 0 atol = 1e-13
end

# The states of a complex node have arbitrary phases D, and another choice of them makes D'UD of the gate U
@testset "whether a loss sees the relative phases of its states" begin
    sees(V, correction=I) = KronFreeCircuits.TimeEvolution._sees_phases(gate_loss(V, axes(V, 1); correction))
    hadamard, root_x = [1 1; 1 -1] / √2, [1 -im; -im 1] / √2; iswap = [1 0 0 0; 0 0 im 0; 0 im 0 0; 0 0 0 1]
    @test all(V -> sees(V) && sees(V, gl_unitary(size(V, 1), 0.7)), (GL_X, hadamard, root_x, iswap, gl_unitary(3, 1.7), gl_unitary(8, 1.7)))
    @test all(V -> !sees(V), (GL_CZ, Diagonal([1, im]), Matrix(1.0I, 8, 8), [cis(0.4);;]))
    @test !sees(GL_X, gl_x_phases) && !sees(GL_CZ, gl_cz_phases)
    @test sees(hadamard, U -> Diagonal(cis.(-angle.(diag(U)))))            # the phases that the start states bring stay
    # corrections that fail at the gate of this test, or only take the gates that they were made for
    @test all(f -> !sees(GL_X, f), (U -> error("not this one"), U -> 2I(2), U -> fill(NaN, 2, 2), U -> I(3)))
end

@testset "a noisy gate with two main parts has nothing for a correction function to read" begin
    TE = KronFreeCircuits.TimeEvolution; Ks = [GL_X, Diagonal([1, -1]) * GL_X] / √2; R = gl_blocks(Ks)
    for f in (TE._value, TE._gate_cotangent)
        @test_throws ["no single main part", "constant matrix"] f(gate_loss(GL_X, 1:2; correction=gl_x_phases), R)
    end
    @test first(TE._gate_cotangent(gate_loss(GL_X, 1:2), R)) ≈ 1 - average_gate_fidelity(Ks, GL_X)
end

# ---- cosphi and sinphi as drives, as for the flux pulse of a SQUID. Two coupled transmons, the first in a leaf of 5
#      kept states, whose ports are matrices, and the second on its basis, whose ports are banded or diagonal.
#      Uses the helpers of test_quantumtoolbox.jl, test_bare_frame.jl and test_bare_fast.jl.
_cd_env(t) = sin(π * t / 6)^2
_cd_c(p, t) = 0.4 * _cd_env(t) * cos(2π * 6.0 * t)
_cd_s(p, t) = 0.3 * _cd_env(t) * sin(2π * 9.0 * t)
_cd_trig(m) = [(m, cosphi()) => _cd_c, (m, sinphi()) => _cd_s]
# c cos φ + s sin φ = (c - is)/2 e^{iφ} + (c + is)/2 e^{-iφ}
_cd_pair(m) = [(m, expiphi(1)) => (p, t) -> (_cd_c(p, t) - im * _cd_s(p, t)) / 2,
               (m, expiphi(-1)) => (p, t) -> (_cd_c(p, t) + im * _cd_s(p, t)) / 2]
function _cd_system(b1, b2)
    θ = two_transmons_params(g=0.3); ps = [cosphi(), sinphi(), expiphi(1), expiphi(-1)]
    l1 = Node([:phi_1 => b1]; solver=Dense(), keep=lowest(5), ports=[(:phi_1, p) for p in ps])
    N = 5 * KronFreeCircuits.dimension(b2)
    root = Node([l1, :phi_2 => b2]; solver=Dense(), keep=lowest(N), ports=[(m, p) for m in (:phi_1, :phi_2) for p in ps])
    raw = _raw_ω(load_spec(fixture("two_transmons.json")), θ, [:phi_1 => b1, :phi_2 => b2])
    return materialize(root, load_spec(fixture("two_transmons.json")), θ), raw
end
_cd_evolve(H, ψ0) = sesolve(H, ψ0, [0.0, 6.0]; reltol=1e-10, abstol=1e-12, progress_bar=Val(false)).states[end]

@testset "cosphi and sinphi drives ($kind)" for (kind, b1, b2) in (("charge", ChargeBasis(10), ChargeBasis(4)),
                                                                    ("periodic grid", PeriodicGrid(24), PeriodicGrid(10)))
    sys, raw = _cd_system(b1, b2); N = prod(sys.root.dims); V = eigenvectors(sys)
    both = [_cd_trig(:phi_1); _cd_trig(:phi_2)]
    ψb = Qobj(normalize([cis(0.7i) / (1 + i % 5) for i in 1:N]); type=Ket(), dims=N); ψd = to_dressed(sys, ψb)
    for m in (:phi_1, :phi_2)
        # the same evolution as the pair of exponentials, in every basis and frame, which agree with each other
        # (the lab frame refuses a complex coefficient on the real e^{±iφ} of the charge basis)
        H, fr = drive_hamiltonian(sys, _cd_pair(m); n=N, frame=:interaction); want = to_lab(fr, _cd_evolve(H, ψd), 6.0).data
        @test norm(want - _cd_evolve(first(drive_hamiltonian(sys, []; n=N)), ψd).data) > 1e-2      # the drive acts
        for frame in (:lab, :interaction)
            H, fr = drive_hamiltonian(sys, _cd_trig(m); n=N, frame)
            @test to_lab(fr, _cd_evolve(H, ψd), 6.0).data ≈ want atol = 1e-7
            H, fr = drive_hamiltonian(sys, _cd_trig(m); basis=:bare, frame)
            @test to_dressed(sys, to_lab(fr, _cd_evolve(H, ψb), 6.0)).data ≈ want atol = 1e-7
        end
    end
    check_bare_frame(sys, sys.root.node, both; raw)                                               # one application, on both devices
    # the bare master equation against the dense one, reference and fast kernels, on both devices
    C = 0.2 * diagm(1 => sqrt.(1.0:4))
    _check_fast(sys, both, sys.root.node, (; c_ops=Any[1 => C]); ts=(0.7, 2.1))
    # the dressed one against its dense equation, on both devices
    ρ = _herm(N; seed=7); t = 0.7; Cd = V' * kron(I(sys.root.dims[2]), C) * V
    H = 2π * (Diagonal(energies(sys) .- energies(sys)[1]) + sum(f(P0, t) * port(sys, k...) for (k, f) in both))
    for on in _DEVICES
        L, _ = drive_liouvillian(sys, both; n=N, frame=:lab, c_ops=[Cd], on)
        @test reshape(Array(_rhs(L, on(vec(ρ)), t)), N, N) ≈ _lindblad(H, [Cd], ρ) rtol = 1e-11
    end
    @test_throws "Hermitian" drive_liouvillian(sys, _cd_pair(:phi_1); n=N)                       # e^{±iφ} is still refused
end

# The flux pulse of a SQUID transmon, E1 cos φ + E2 cos(φ - x(t)), about its value at x = x0. The gradient in the
# circuit and in the pulse, against finite differences that build the circuit again.
@testset "evolution_gradient with cosphi and sinphi drives" begin
    squid = [Term(Coefficient("-E_S*cos(x0)", [:E_S, :x0]), [Factor(:phi_1, cosphi())]),
             Term(Coefficient("-E_S*sin(x0)", [:E_S, :x0]), [Factor(:phi_1, sinphi())])]
    root = Node([:phi_1 => ChargeBasis(10)]; solver=Dense(), keep=lowest(6), ports=[(:phi_1, cosphi()), (:phi_1, sinphi())])
    θ0 = (E_J=9.0, E_C=0.3, n_g=0.1, E_S=6.0, x0=0.8); p0 = [0.5, 5.4]; T = 3.0                # near the lowest transition
    solve(θ) = materialize(root, load_spec(fixture("transmon.json")), θ; extra_terms=squid)
    x(p, t) = θ0.x0 + p[1] * sin(π * t / T)^2 * cos(2π * p[2] * t)
    fs = ((p, t) -> -θ0.E_S * (cos(x(p, t)) - cos(θ0.x0)), (p, t) -> -θ0.E_S * (sin(x(p, t)) - sin(θ0.x0)))
    drives(p) = [(:phi_1, q) => (_, t) -> f(p, t) for (q, f) in zip((cosphi(), sinphi()), fs)]
    sys = solve(θ0); ψ0 = Qobj(Matrix{ComplexF64}(I, 6, 2); dims=((6,), (2,)))
    forward(sys, p) = eg_pop(sesolve(first(drive_hamiltonian(sys, drives(p))), ψ0, [0.0, T]; reltol=1e-11, abstol=1e-13, progress_bar=Val(false)).states[end].data)[1]
    r = evolution_gradient(eg_pop, sys, drives(p0), ψ0, T; wrt=(:E_J, :E_C, :x0), EG_TIGHT...)
    @test r.value ≈ forward(sys, p0) atol = 1e-8
    # the pulse is held fixed, so x0 moves the circuit only
    for y in (:E_J, :E_C, :x0)
        fd = eg_fd(h -> forward(solve(eg_shift(θ0, y, h)), p0), 1e-4)
        @test abs(fd) > 1e-3
        @test r.parameters[y] ≈ fd rtol = 1e-6
    end
    pulse(p) = sum(r.drives .* [f(p, t) for t in r.times, f in fs])
    for k in 1:2
        e = (1:2) .== k; fd = eg_fd(h -> forward(sys, p0 .+ h .* e), 1e-4)
        @test abs(fd) > 1e-3
        @test eg_fd(h -> pulse(p0 .+ h .* e), 1e-4) ≈ fd rtol = 1e-5
    end
end

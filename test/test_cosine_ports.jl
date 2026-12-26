# The ports cosphi(k) and sinphi(k) against (e^{ikφ} ± e^{-ikφ})/2 (over i for the sine), formed from the expiphi ports.
using KronFreeCircuits: port_of_kind, character, materialized, derivatives

_half(p, M, M′) = p.kind === :cosphi ? (M + M′) / 2 : (M - M′) / 2im     # from the matrices of expiphi(k) and expiphi(-k)
_cos_bases = (ChargeBasis(5), PhaseGrid(-4π, 4π, 41; order=6), PeriodicGrid(12; order=4), FockBasis(9; phi_zpf=0.7))

@testset "cosphi and sinphi as names" begin
    @test cosphi() == cosphi(1) == Port(:cosphi, 1) && sinphi() == sinphi(1) == Port(:sinphi, 1)
    @test cosphi(2) != cosphi(1) && cosphi(1) != sinphi(1)
    @test port_of_kind(:cosphi) == cosphi() && port_of_kind(:sinphi, 2) == sinphi(2) && port_of_kind(:expiphi) == expiphi(0)
    @test connected(; core=[1], port=(:cosphi, :m), thresh=0.1).port == (:m, cosphi())
    @test KronFreeCircuits._portname(sinphi(2)) == "sinphi(2.0)"
end

@testset "cosphi and sinphi on $(nameof(typeof(b)))" for b in _cos_bases
    X = [cis(i * j) for i in 1:KronFreeCircuits.dimension(b), j in 1:3]
    ks = b isa Union{ChargeBasis,PeriodicGrid} ? (0, 1, 2, -1, 20) : (0, 1, 2, -1, 0.7)    # 20 leaves the charge basis
    for k in ks, p in (cosphi(k), sinphi(k))
        op = localop(b, p); M = dense(op)
        @test M ≈ _half(p, dense(localop(b, expiphi(k))), dense(localop(b, expiphi(-k)))) atol = 1e-13
        @test M == M'
        @test b isa FockBasis ? op isa DenseOp : !(op isa DenseOp)
        @test apply_axis!(similar(X), op, X, 1) ≈ M * X
        @test sparse(op) == M && diagonal(op) == diag(M) && infnorm(op) ≈ opnorm(M, Inf)
        c = character(b, p)
        @test c.partner == p && c.kind === (b isa ChargeBasis && p.kind === :sinphi ? :imaginary : :real)
        @test eltype(op) === (c.kind === :real ? Float64 : ComplexF64) && (c.kind === :real || iszero(real(M)))
    end
    if b isa Union{ChargeBasis,PeriodicGrid}
        for p in (cosphi(0.5), sinphi(0.5)), f in (localop, character)
            @test_throws "$(p.kind)(0.5) needs an integer k" f(b, p)
        end
    end
end

# A flux-tunable junction written with the two ports, E_J1 cos φ + E_J2 cos(φ - φₓ), against the same cosines in the spec
# (whose terms are expiphi pairs).
@testset "cosine and sine terms solve as the spec's cosines ($name)" for (name, b, file, θ, kind) in (
        ("ChargeBasis", ChargeBasis(12), "transmon.json", (E_J=5.0, E_C=1.0, n_g=0.2), :complex),
        ("PeriodicGrid", PeriodicGrid(48), "transmon.json", (E_J=5.0, E_C=1.0, n_g=0.2), :complex),
        ("PhaseGrid", PhaseGrid(-5π, 5π, 201), "fluxonium.json", (E_J=5.0, E_C=1.0, E_L=0.8, varphi_ext=0.3), :real),
        ("FockBasis", FockBasis(40; phi_zpf=0.9), "fluxonium.json", (E_J=5.0, E_C=1.0, E_L=0.8, varphi_ext=0.3), :real))
    θ = merge(θ, (E_S=3.0, x=0.7))
    spec = load_spec(fixture(file)); keys = [(:phi_1, p) for p in (cosphi(), sinphi(), expiphi(1), expiphi(-1))]
    root = Node([:phi_1 => b]; solver=Dense(), keep=lowest(6), ports=keys)
    squid = [Term(Coefficient("-E_S*cos(x)", [:E_S, :x]), [Factor(:phi_1, cosphi())]),
             Term(Coefficient("-E_S*sin(x)", [:E_S, :x]), [Factor(:phi_1, sinphi())])]
    pair = [Term(Coefficient("-0.5*E_S*exp(-im*$s*x)", [:E_S, :x]), [Factor(:phi_1, expiphi(s))]) for s in (1, -1)]
    sys, ref = materialize(root, spec, θ; extra_terms=squid), materialize(root, spec, θ; extra_terms=pair)
    @test energies(sys) ≈ energies(ref) atol = 1e-10
    @test arithmetic(sys) === kind
    # a cosine alone leaves the node as real as the circuit is
    @test arithmetic(materialize(root, spec, θ; extra_terms=squid[1:1])) === arithmetic(materialize(root, spec, θ))
    # the ports in the kept basis and their derivatives, against those of the expiphi pair
    d = derivatives(sys; wrt=(:E_J, :E_S, :x))
    for p in (cosphi(), sinphi())
        P = port(sys, :phi_1, p)
        @test P ≈ _half(p, port(sys, :phi_1, expiphi(1)), port(sys, :phi_1, expiphi(-1))) atol = 1e-12
        @test P ≈ P' && port(sys, p.kind, :phi_1) == P
        for x in (:E_J, :E_S, :x)
            dP = port(d, x, :phi_1, p)
            @test dP ≈ _half(p, port(d, x, :phi_1, expiphi(1)), port(d, x, :phi_1, expiphi(-1))) atol = 1e-11
            @test port(d, x, p.kind, :phi_1) == dP
        end
        @test ishermitian(port_operator(sys, (:phi_1, p)))
    end
    # dE/dE_S = -cos(x) <cos φ> - sin(x) <sin φ>
    C, S = port(sys, :phi_1, cosphi()), port(sys, :phi_1, sinphi())
    @test energies(d, :E_S) ≈ real.(-cos(0.7) .* diag(C) .- sin(0.7) .* diag(S)) atol = 1e-11
    path = tempname() * ".jld2"
    save_system(path, sys); back = load_system(path)
    @test port(back, :phi_1, sinphi()) == S && port(back, :phi_1, cosphi()) == C && KronFreeCircuits._terms_identical(back.terms, sys.terms)
end

@testset "cosphi and sinphi in products of two modes" begin
    # cos(φ₁ - φ₂) = cos φ₁ cos φ₂ + sin φ₁ sin φ₂, in one leaf and between two, against the expiphi pair
    spec = load_spec(fixture("two_transmons.json")); θ = two_transmons_params(g=0.3); E = -0.8
    T(ps...) = Term(Coefficient(E), [Factor(Symbol("phi_$i"), p) for (i, p) in enumerate(ps)])
    trig = [T(cosphi(), cosphi()), T(sinphi(), sinphi())]
    pair = [Term(Coefficient(E / 2), [Factor(:phi_1, expiphi(s)), Factor(:phi_2, expiphi(-s))]) for s in (1, -1)]
    b = ChargeBasis(5)
    leaf(i) = Node([Symbol("phi_$i") => b]; solver=Dense(), keep=lowest(11))
    flat = Node([:phi_1 => b, :phi_2 => b]; solver=Dense(), keep=lowest(8))
    tree = Node([leaf(1), leaf(2)]; solver=Dense(), keep=lowest(8))
    E0 = energies(materialize(flat, spec, θ; extra_terms=pair))
    for root in (flat, tree)
        sys = materialize(root, spec, θ; extra_terms=trig)
        @test energies(sys) ≈ E0 atol = 1e-10
        @test arithmetic(sys) === :real                      # the product of two imaginary sines is real
    end
end

@testset "a PeriodicGrid checks the harmonic of a cosphi or sinphi term" begin
    spec = load_spec(fixture("transmon.json")); θ = (E_J=1.0, E_C=1.0, n_g=0.2)
    solve(N, p) = materialize(Node([:phi_1 => PeriodicGrid(N)]; solver=Dense(), keep=lowest(4)), spec, θ; extra_terms=[Term(Coefficient(-2.0), [Factor(:phi_1, p)])])
    for p in (cosphi(2), sinphi(2))
        @test_throws "ω = 2" solve(63, p)
        @test energies(solve(64, p)) isa Vector{Float64}
    end
    @test_throws "cosphi(0.5)" solve(64, cosphi(0.5))
    @test_throws "sinphi(0.5)" solve(64, sinphi(0.5))
end

@testset "pinned expectations of cosphi and sinphi" begin
    ks = [[(:a, cosphi(2))], [(:a, sinphi(2))], [(:a, cosphi()), (:b, sinphi())]]
    t = KronFreeCircuits.Experimental.pinned_expectations(ks, Dict(:a => 0.4, :b => -0.3))
    @test t[ks[1]] ≈ cos(0.8) && t[ks[2]] ≈ sin(0.8) && t[ks[3]] ≈ cos(0.4) * sin(-0.3)
end

@testset "port characters match the operator data exactly" begin
    bases = [ChargeBasis(4), PhaseGrid(-4π, 4π, 41; order=6), PeriodicGrid(12; order=4), FockBasis(9; phi_zpf=0.7)]
    ports = [nport(), n2port(), phiport(), phi2port(), expiphi(1), expiphi(-2), cosphi(), sinphi(2), exp2pin(1), exp2pin(-1)]
    nchecked = 0
    for b in bases, p in ports
        op = try localop(b, p) catch e; e isa ArgumentError || rethrow(); continue end
        c = character(b, p)
        M = dense(op)
        if c.kind === :real
            @test all(iszero, imag(M))
        elseif c.kind === :imaginary
            @test all(iszero, real(M)) && !all(iszero, M)
        else
            @test c.kind === :paired && c.partner != p && conj(M) == dense(localop(b, c.partner))
        end
        nchecked += 1
    end
    @test nchecked == 34          # served pairs: ChargeBasis 8, PhaseGrid 10 (2π/Δ = 10, so exp2pin(±1) is served), PeriodicGrid 6 (no φ, φ², exp2pin), FockBasis 10
    @test character(PhaseGrid(-4π, 4π, 41; order=6), expiphi(2)).partner == expiphi(-2)
    @test character(ChargeBasis(3), expiphi(1)).kind === :real && character(ChargeBasis(3), exp2pin(1)).partner == exp2pin(-1)
    @test character(FockBasis(9; phi_zpf=0.7), exp2pin(1)).kind === :real
    @test character(PeriodicGrid(12; order=4), nport()).kind === :imaginary
    @test character(PeriodicGrid(12; order=4), n2port()).kind === :real
    @test_throws ArgumentError character(PeriodicGrid(12; order=4), Port(:d2, 0))
    g = GivenSystem(:r; energies=[0.0, 1.0, 2.0], operators=Dict(:a => [0 1 0; 0 0 1.4; 0 0 0], :y => im * [0 1 0; -1 0 0; 0 0 0], :z => [1 1im 0; -1im 1 0; 0 0 1]))
    @test character(g, Port(:a, 0)).kind === :real && character(g, Port(:y, 0)).kind === :imaginary && character(g, Port(:z, 0)).kind === :general
end

classified(root, spec, θ) = (r = KronFreeCircuits.route(root, circuit_terms(spec)); KronFreeCircuits.classify(root, r, constant_term(spec), θ))

@testset "structural classification of the fixtures" begin
    zp = load_spec(fixture("zero_pi.json")); θzp = zero_pi_params()
    leaf = Node([:theta => ChargeBasis(4), :phi => PhaseGrid(-6π, 6π, 41; order=6)]; solver=Dense(), keep=lowest(4))
    @test classified(leaf, zp, θzp)[leaf]                                                   # real at flux 0.23, n_g 0.1
    @test classified(leaf, zp, (θzp..., varphi_ext=0.0, n_g=0.0))[leaf]                      # same answer at every θ
    tz = load_spec(fixture("two_zero_pi.json")); θtz = two_zero_pi_params(g=0.05)
    q1 = Node([:theta1 => ChargeBasis(3), :phi1 => PhaseGrid(-6π, 6π, 31; order=6)]; keep=lowest(4))
    q2 = Node([:theta2 => ChargeBasis(3), :phi2 => PhaseGrid(-6π, 6π, 31; order=6)]; keep=lowest(4))
    top = Node([q1, q2]; keep=lowest(4))
    c = classified(top, tz, θtz); @test c[top] && c[q1] && c[q2]
    fz = load_spec(fixture("full_zero_pi.json"))     # dE_J, dC_J, dC are parameters: complex by structure at every θ
    zpn = Node([:theta => ChargeBasis(3), :phi => PhaseGrid(-6π, 6π, 31; order=6)]; keep=lowest(4))
    ftop = Node([zpn, :zeta => FockBasis(4; phi_zpf=0.5)]; keep=lowest(4))
    fθ = merge(full_zero_pi_params(), (dE_J=0.0, dC_J=0.0, dC=0.0, dE_L=0.0))                # symmetric values, same answer
    cf = classified(ftop, fz, fθ); @test !cf[zpn] && !cf[ftop]
    tr = load_spec(fixture("transmon.json")); θtr = (E_J=20.0, E_C=1.0, n_g=0.3)
    @test classified(Node([:phi_1 => ChargeBasis(10)]), tr, θtr) |> d -> all(values(d))
    pg = Node([:phi_1 => PeriodicGrid(16; order=4)])
    @test !classified(pg, tr, θtr)[pg]
    @test !classified(pg, tr, (θtr..., n_g=0.5))[pg]                                         # Review Focus 1: exact value, still complex
    lit = parse_spec(replace(read(fixture("transmon.json"), String), "\"n_g\": [\"n_g\"]" => "\"n_g\": [\"0.5\"]"))
    @test !classified(pg, lit, (E_J=20.0, E_C=1.0))[pg]   # the literal ½ is complex in the periodic gauge (its linear n term is imaginary)
    lit0 = parse_spec(replace(read(fixture("transmon.json"), String), "\"n_g\": [\"n_g\"]" => "\"n_g\": [\"0\"]"))
    @test classified(pg, lit0, (E_J=20.0, E_C=1.0))[pg]                                      # a spec literal is structure: the linear term is dropped
    @test classified(Node([:phi_1 => FockBasis(12; phi_zpf=0.6)]), load_spec(fixture("fluxonium.json")), (E_J=8.9, E_C=2.5, E_L=0.5, varphi_ext=π)) |> d -> all(values(d))
end

@testset "classification: forced complex, descendants, complex θ, :real assertion" begin
    tz = load_spec(fixture("two_zero_pi.json")); θtz = two_zero_pi_params(g=0.05)
    q1 = Node([:theta1 => ChargeBasis(3), :phi1 => PhaseGrid(-6π, 6π, 31; order=6)]; keep=lowest(4), arithmetic=:complex)
    q2 = Node([:theta2 => ChargeBasis(3), :phi2 => PhaseGrid(-6π, 6π, 31; order=6)]; keep=lowest(4))
    top = Node([q1, q2]; keep=lowest(4))
    c = classified(top, tz, θtz); @test !c[q1] && c[q2] && !c[top]                         # Review Focus 2
    @test_throws ArgumentError classified(top, tz, (θtz..., g=0.05 + 0im))                  # all parameters are real (spec 20f, Real inputs)
    @test_throws ArgumentError Node([:x => ChargeBasis(2)]; arithmetic=:fast)
    pg = Node([:phi_1 => PeriodicGrid(16; order=4)]; arithmetic=:real)
    err = try classified(pg, load_spec(fixture("transmon.json")), (E_J=20.0, E_C=1.0, n_g=0.3)); nothing catch e; e end
    @test err isa ArgumentError && occursin(":phi_1", err.msg) && occursin("purely imaginary", err.msg)
    # a SQUID-like cosine with a flux offset on a charge mode: complex even at zero flux (Review Focus 1)
    sq = parse_spec("""{"format":"kronfree-spec","version":1,"units":"GHz","parameters":["E_J","E_C","x"],
        "modes":[{"name":"q","type":"c"}],"E_C":[["E_C"]],"E_L":[["0"]],"flux_linear":["0"],"n_g":["0"],
        "cosines":[{"energy":"E_J","omega":[1],"offset":"x"}],"constant":"0"}""")
    nq = Node([:q => ChargeBasis(5)])
    @test !classified(nq, sq, (E_J=1.0, E_C=0.2, x=0.0))[nq]
    # a drive W·a + conj(W)·adag on a given system whose operators `a`, `adag` are real (each its own conjugate
    # partner): the test needs each coefficient real by itself, which holds because every parameter is real.
    # A complex-typed W is rejected, naming the parameter.
    g = GivenSystem(:r; energies=[0.0, 1.0, 2.0], operators=Dict(:a => diagm(1 => [1.0, sqrt(2)]), :adag => diagm(-1 => [1.0, sqrt(2)])))
    drive = [Term(Coefficient("W", [:W]), [Factor(:r, Port(:a, 0))]), Term(Coefficient("conj(W)", [:W]), [Factor(:r, Port(:adag, 0))])]
    root = Node([Node([:q => ChargeBasis(3)]; keep=lowest(2)), g]; keep=lowest(3))
    terms = vcat(circuit_terms(sq), drive)
    r = KronFreeCircuits.route(root, terms)
    errw = try KronFreeCircuits.classify(root, r, Coefficient(0), (E_J=1.0, E_C=0.2, x=0.0, W=0.3 + 0.2im)); nothing catch e; e end
    @test errw isa ArgumentError && occursin(":W", errw.msg)
    @test_throws ArgumentError materialize(root, terms, (E_J=1.0, E_C=0.2, x=0.0, W=0.3 + 0.2im))
    # the same drive under an offset-free charge child (the `sq` child is complex by structure, through its offset x)
    s0 = parse_spec("""{"format":"kronfree-spec","version":1,"units":"GHz","parameters":["E_J","E_C"],
        "modes":[{"name":"q","type":"c"}],"E_C":[["E_C"]],"E_L":[["0"]],"flux_linear":["0"],"n_g":["0"],
        "cosines":[{"energy":"E_J","omega":[1],"offset":"0"}],"constant":"0"}""")
    root0 = Node([Node([:q => ChargeBasis(3)]; keep=lowest(2)), g]; keep=lowest(3))
    r0 = KronFreeCircuits.route(root0, vcat(circuit_terms(s0), drive))
    @test KronFreeCircuits.classify(root0, r0, Coefficient(0), (E_J=1.0, E_C=0.2, W=0.3)) |> d -> all(values(d))
    @test_throws ArgumentError KronFreeCircuits.classify(root0, r0, Coefficient(0), (E_J=1.0, E_C=0.2, W=0.3 + 0.2im))
    # a lone real-valued W on an imaginary given operator: its conjugate image would need the coefficient -W, so complex
    gp = GivenSystem(:r; energies=[0.0, 1.0], operators=Dict(:y => [0 1im; -1im 0]))
    rootp = Node([Node([:q => ChargeBasis(3)]; keep=lowest(2)), gp]; keep=lowest(2), arithmetic=:real)
    rp = KronFreeCircuits.route(rootp, vcat(circuit_terms(s0), [Term(Coefficient("W", [:W]), [Factor(:r, Port(:y, 0))])]))
    errp = try KronFreeCircuits.classify(rootp, rp, Coefficient(0), (E_J=1.0, E_C=0.2, W=0.3)); nothing catch e; e end
    @test errp isa ArgumentError && occursin("y", errp.msg) && occursin("W", errp.msg) && occursin(":r", errp.msg)
end

@testset "materialize classifies; arithmetic accessor" begin
    tr = load_spec(fixture("transmon.json")); θtr = (E_J=20.0, E_C=1.0, n_g=0.3)
    @test_throws ArgumentError materialize(Node([:phi_1 => PeriodicGrid(16; order=4)]; solver=Dense(), arithmetic=:real), tr, θtr)
    n = Node([:phi_1 => ChargeBasis(6)]; solver=Dense(), keep=lowest(3), arithmetic=:complex)
    sys = materialize(n, tr, θtr)
    @test arithmetic(sys) === :complex && arithmetic(sys, n) === :complex
    # :auto follows the classification: the charge-basis transmon is real, the periodic-grid one (parameter n_g) complex
    sa = materialize(Node([:phi_1 => ChargeBasis(6)]; solver=Dense(), keep=lowest(3)), tr, θtr)
    @test arithmetic(sa) === :real && sa.root isa KronFreeCircuits.MaterializedNode{Float64}
    @test arithmetic(materialize(Node([:phi_1 => PeriodicGrid(16; order=4)]; solver=Dense(), keep=lowest(3)), tr, θtr)) === :complex
    @test n.arithmetic === :complex && Node([:x => ChargeBasis(2)]).arithmetic === :auto
    # a composite term on a :real node raises the duplicate-mode error ("several factors on mode"), not a conjugate-image one (checks run first)
    comp = [Term(Coefficient("E*im", [:E]), [Factor(:a, nport()), Factor(:a, n2port())])]
    errc = try materialize(Node([:a => ChargeBasis(3)]; solver=Dense(), arithmetic=:real), comp, (E=1.0,)); nothing catch e; e end
    @test errc isa ArgumentError && occursin("several factors", errc.msg)
end

@testset "classification: analyticity gate, throwing coefficients, tolerance" begin
    C(s, ps...) = Coefficient(s, collect(Symbol, ps))
    T(c, p) = Term(c, [Factor(:a, p)])
    function leafreal(ts; b=ChargeBasis(4), arithmetic=:auto)
        L = Node([:a => b]; solver=Dense(), arithmetic=arithmetic)
        return KronFreeCircuits.classify(L, KronFreeCircuits.route(L, ts), Coefficient(0), (E=1.0, x=-0.7))[L]
    end
    pg = PhaseGrid(-4π, 4π, 41; order=6)
    n2 = T(C("E", :E), n2port())
    # Hermitian, and real on the test points' range [0.5, 2], but complex at x < 0: non-analytic calls are gated
    @test !leafreal([n2, T(C("E*cis(x - abs(x))", :E, :x), expiphi(1)), T(C("E*cis(abs(x) - x)", :E, :x), expiphi(-1))])
    @test !leafreal([n2, T(C("E*sqrt(x - 0.4 + 0*im)", :E, :x), expiphi(1)), T(C("E*conj(sqrt(x - 0.4 + 0*im))", :E, :x), expiphi(-1))])
    @test !leafreal([T(C("abs(E)", :E), n2port())]) && !leafreal([T(C("E*sign(x)", :E, :x), n2port())])
    # gated conservatively, although conj(z^0.5) = conj(z)^0.5 holds off the negative real axis
    @test !leafreal([T(C("(E + im*x)^0.5", :E, :x), expiphi(1)), T(C("conj((E + im*x)^0.5)", :E, :x), expiphi(-1))]; b=pg)
    err = try leafreal([T(C("abs(E)", :E), n2port())]; arithmetic=:real); nothing catch e; e end
    @test err isa ArgumentError && occursin("abs", err.msg)
    # kept: real-valued sqrt, log and powers, integer-literal powers of complex values, exp, cis, conj
    @test leafreal([T(C("sqrt(E*x) + log(E) + (E*x)^1.5", :E, :x), n2port())])
    @test leafreal([n2, T(C("E*cis(x)", :E, :x), expiphi(1)), T(C("E*cis(-x)", :E, :x), expiphi(-1))]; b=pg)
    @test leafreal([n2, T(C("(E + im*x)^2*exp(im*x)", :E, :x), expiphi(1)), T(C("conj((E + im*x)^2)*exp(-im*x)", :E, :x), expiphi(-1))]; b=pg)
    # a coefficient that throws at a test point (x - 3 < 0 on [0.5, 2]) fails the test
    @test !leafreal([T(C("sqrt(x - 3)", :x), n2port())])
    # agreement to 1e-12 relative to the larger modulus
    pair(δ) = [n2, T(C("E", :E), expiphi(1)), T(C("E*(1 + $δ)", :E), expiphi(-1))]
    @test !leafreal(pair(1e-10); b=pg) && leafreal(pair(1e-14); b=pg)
end

@testset "real node operator equals the complex one" begin
    zp = load_spec(fixture("zero_pi.json")); θ = zero_pi_params()
    children = Any[:theta => ChargeBasis(4), :phi => PhaseGrid(-6π, 6π, 41; order=6)]
    for (spec, ch, θ_) in ((zp, children, θ),
                           (load_spec(fixture("fluxonium.json")), Any[:phi_1 => FockBasis(14; phi_zpf=0.6)], (E_J=8.9, E_C=2.5, E_L=0.5, varphi_ext=π)),
                           (load_spec(fixture("transmon.json")), Any[:phi_1 => ChargeBasis(8)], (E_J=20.0, E_C=1.0, n_g=0.3)))
        node = Node(ch; solver=Dense(), keep=lowest(4))
        terms = circuit_terms(spec); r = KronFreeCircuits.route(node, terms)
        Hr = KronFreeCircuits._node_operator(node, Dense(), Any[c.second for c in ch], r[node], θ_, constant_term(spec)(θ_); real=true)
        Hc = KronFreeCircuits._node_operator(node, Dense(), Any[c.second for c in ch], r[node], θ_, constant_term(spec)(θ_); real=false)
        @test eltype(Hr) === Float64 && eltype(Hc) === ComplexF64
        A, B = Matrix(Hr), Matrix(Hc)
        @test maximum(abs, A - B) <= 1e-13 * max(1, maximum(abs, B))
        @test length(Hr.terms) <= length(Hc.terms)    # holds on these fixtures (not in general: a term can expand to 2^p real terms)
    end
end

@testset "real node operator: three paired dense factors, every subset" begin
    C(s, ps...) = Coefficient(s, collect(Symbol, ps))
    ms = (:a, :b, :c)
    ch = Any[m => FockBasis(6; phi_zpf=0.5) for m in ms]
    node = Node(ch; solver=Dense(), keep=lowest(4))
    # cos(φa + φb − φc + δ) as two conjugate expiphi products, the first written on the non-canonical ports of :c
    terms = vcat([Term(C("$(0.3 + 0.1i)*E", :E), [Factor(m, n2port())]) for (i, m) in enumerate(ms)],
                 [Term(C("-0.5*E*cis(delta)", :E, :delta), [Factor(:a, expiphi(1)), Factor(:b, expiphi(1)), Factor(:c, expiphi(-1))]),
                  Term(C("-0.5*E*cis(-delta)", :E, :delta), [Factor(:a, expiphi(-1)), Factor(:b, expiphi(-1)), Factor(:c, expiphi(1))])])
    θ = (E=1.3, delta=0.37)
    @test KronFreeCircuits.classify(node, KronFreeCircuits.route(node, terms), Coefficient(0), θ)[node]
    Hr = KronFreeCircuits._node_operator(node, Dense(), Any[c.second for c in ch], terms, θ, 0.2 + 0.0im; real=true)
    Hc = KronFreeCircuits._node_operator(node, Dense(), Any[c.second for c in ch], terms, θ, 0.2 + 0.0im; real=false)
    @test eltype(Hr) === Float64 && all(t -> t.coeff isa Float64, Hr.terms)
    @test count(t -> length(t.factors) == 3, Hr.terms) == 8                               # 2 × 8 subsets merged pairwise
    A, B = Matrix(Hr), Matrix(Hc)
    @test maximum(abs, A - B) <= 1e-13 * max(1, maximum(abs, B))
end

@testset "_real_expansion: Re(c ⊗ O) over the imaginary and paired factors" begin
    using KronFreeCircuits: _real_expansion, _canonical_port
    fb = FockBasis(5; phi_zpf=0.5)
    P = KronFreeCircuits.PortCharacter
    real_axisterms(c, factors) = KronFreeCircuits.AxisTerm{Float64}[KronFreeCircuits.AxisTerm(r.coeff, r.factors) for r in
        _real_expansion(c, Tuple{Int,KronFreeCircuits.LocalOp,Symbol,Int}[(a, op, ch.kind, last(_canonical_port(ch))) for (a, op, ch) in factors])]
    fs(ports) = Tuple{Int,KronFreeCircuits.LocalOp,P}[(a, localop(fb, p), character(fb, p)) for (a, p) in enumerate(ports)]
    c = 0.7 - 1.9im
    full(ts) = Matrix(KronFreeOperator([5, 5, 5], ts))
    for ports in ((phiport(), nport(), expiphi(-1)), (expiphi(1), expiphi(-2), expiphi(1)))
        ts = real_axisterms(c, fs(ports))
        @test ts isa Vector{KronFreeCircuits.AxisTerm{Float64}}
        Oc = full([KronFreeCircuits.AxisTerm(c, Tuple{Int,KronFreeCircuits.LocalOp}[(a, localop(fb, p)) for (a, p) in enumerate(ports)])])
        @test maximum(abs, full(ts) - real(Oc)) <= 1e-14 * maximum(abs, Oc)
    end
    @test length(real_axisterms(c, fs((phiport(), nport(), expiphi(-1))))) == 2     # n always in S, phi never
    @test length(real_axisterms(2.0, fs((nport(),)))) == 0                          # Re(2i) = 0 is dropped
    g = Tuple{Int,KronFreeCircuits.LocalOp,P}[(1, localop(fb, phiport()), P(:general, phiport()))]
    @test_throws ErrorException real_axisterms(c, g)
end

@testset "real node operator: a node child carrying several modes on one axis" begin
    C(s, ps...) = Coefficient(s, collect(Symbol, ps))
    T(c, fs...) = Term(c, Factor[Factor(m, p) for (m, p) in fs])
    # n_x ⊗ n_z and n_y ⊗ n_z share the child's axis: their real terms must not merge
    child = Node(Any[:x => ChargeBasis(3), :y => ChargeBasis(3)]; solver=Dense(), keep=lowest(6))
    root = Node(Any[child, :z => ChargeBasis(3)]; solver=Dense(), keep=lowest(2))
    terms = [T(C("E", :E), (:x, n2port())), T(C("F", :F), (:y, n2port())), T(C("0.4"), (:x, nport()), (:y, nport())),
             T(C("E", :E), (:z, n2port())), T(C("0.3*E", :E), (:x, nport()), (:z, nport())), T(C("0.9*F", :F), (:y, nport()), (:z, nport()))]
    θ = (E=1.3, F=0.7)
    # children through the materialize path; the child is diagonal in charge, so its real eigenvectors include charge
    # states on negative charges, which have no weight on the phase mask (a warning, silenced here)
    sys = @test_logs min_level=Base.CoreLogging.Error materialize(root, terms, θ)
    routed = KronFreeCircuits.route(root, terms)
    @test KronFreeCircuits.classify(root, routed, Coefficient(0), θ)[root]
    Hr = KronFreeCircuits._node_operator(root, Dense(), sys.root.children, routed[root], θ, 0.0; real=true)
    Hc = KronFreeCircuits._node_operator(root, Dense(), sys.root.children, routed[root], θ, 0.0; real=false)
    A, B = Matrix(Hr), Matrix(Hc)
    @test maximum(abs, A - B) <= 1e-13 * max(1, maximum(abs, B))
    # the spec path: a transmon chain coupled 1–3 and 2–3, tree ((1, 2), 3)
    chain = parse_spec(replace(read(fixture("three_transmons.json"), String),
                               "[[\"E_C1\", \"g/8\", \"0\"], [\"g/8\", \"E_C2\", \"0\"], [\"0\", \"0\", \"E_C3\"]]" =>
                               "[[\"E_C1\", \"g/8\", \"g/8\"], [\"g/8\", \"E_C2\", \"g/4\"], [\"g/8\", \"g/4\", \"E_C3\"]]"))
    θc = three_transmons_params(g=0.4)
    pair = Node(Any[:phi_1 => ChargeBasis(6), :phi_2 => ChargeBasis(6)]; solver=Dense(), keep=lowest(8))
    top = Node(Any[pair, :phi_3 => ChargeBasis(6)]; solver=Dense(), keep=lowest(4))
    sysc = materialize(top, chain, θc)
    rc = KronFreeCircuits.route(top, circuit_terms(chain))
    @test any(t -> any(f -> f.mode === :phi_1, t.factors), rc[top]) && any(t -> any(f -> f.mode === :phi_2, t.factors), rc[top])
    c = constant_term(chain)(θc)
    Ar = Matrix(KronFreeCircuits._node_operator(top, Dense(), sysc.root.children, rc[top], θc, c; real=true))
    Ac = Matrix(KronFreeCircuits._node_operator(top, Dense(), sysc.root.children, rc[top], θc, c; real=false))
    @test maximum(abs, Ar - Ac) <= 1e-13 * max(1, maximum(abs, Ac))
end

@testset "the classification gate covers every allowed coefficient call" begin
    using KronFreeCircuits: _ALLOWED_CALLS, _REAL_VALUED_CALLS, _COMPLEX_CALLS, _ANALYTIC_CALLS
    classified = Set(Iterators.flatten((_REAL_VALUED_CALLS, _COMPLEX_CALLS, _ANALYTIC_CALLS)))
    @test all(f -> f in classified, _ALLOWED_CALLS)
end

@testset "_key_kind" begin
    using KronFreeCircuits: _key_kind, _factor_character, _mode_leaves, expiphi, nport, phiport
    leaves = _mode_leaves(Node([Node([:c => ChargeBasis(3), :e => PhaseGrid(-2.0, 2.0, 8; order=2)]), :h => FockBasis(4; phi_zpf=0.6)]))
    @test _key_kind(leaves, [(:c, expiphi(1)), (:c, expiphi(1))]) === :real                    # charge-basis expiphi is real
    K = [(:c, expiphi(1)), (:e, expiphi(-1))]
    partners = [(m, _factor_character(leaves, KronFreeCircuits.Factor(m, p)).partner) for (m, p) in K]
    @test _key_kind(leaves, K) === :paired && partners == [(:c, expiphi(1)), (:e, expiphi(1))]
    @test _key_kind(leaves, [(:e, nport()), (:h, phiport())]) === :imaginary
    @test _key_kind(leaves, [(:e, nport()), (:h, nport())]) === :real
    @test _key_kind(leaves, [(:e, nport()), (:h, expiphi(1))]) === :paired
end

@testset "_real_expansion: the (axis, op, kind, s) core carries the signs it is given" begin
    using KronFreeCircuits: _real_expansion, _canonical_port, LocalOp, PortCharacter, dense, realpart, imagpart
    b = PhaseGrid(-2.0, 2.0, 8; order=2)
    fs = Tuple{Int,LocalOp,PortCharacter}[(a, localop(b, p), character(b, p)) for (a, p) in enumerate((phiport(), nport(), expiphi(-1)))]
    core(s) = Tuple{Int,LocalOp,Symbol,Int}[(a, op, ch.kind, s(ch)) for (a, op, ch) in fs]
    c = 0.7 - 0.3im
    new = _real_expansion(c, core(ch -> last(_canonical_port(ch))))
    # by hand: φ is real, n = i I₂ always gives its imaginary component, and expiphi(-1) = R₃ + i I₃ gives either, so
    # Re(c φ n e) = Re(ic) φ I₂ R₃ + Re(i²c) φ I₂ I₃
    φ, I2, R3, I3 = realpart(fs[1][2]), imagpart(fs[2][2]), realpart(fs[3][2]), imagpart(fs[3][2])
    expected = [(coeff=0.3, sign=1, S=[false, true, false], factors=[(1, φ), (2, I2), (3, R3)]),
                (coeff=-0.7, sign=-1, S=[false, true, true], factors=[(1, φ), (2, I2), (3, I3)])]
    summary(rs) = [(r.coeff, r.sign, r.S, [(a, dense(op)) for (a, op) in r.factors]) for r in rs]
    @test summary(new) == summary(expected)
    @test [r.sign for r in new] == [r.S[3] ? -1 : 1 for r in new]                   # expiphi(-1) has s = -1, n has s = 1
    ones_ = _real_expansion(c, core(_ -> 1))
    @test all(r -> r.sign == 1, ones_) && [r.coeff for r in ones_] == [r.coeff for r in new]
end

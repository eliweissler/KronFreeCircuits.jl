using KronFreeCircuits: Node, Dense, Lanczos, lowest, modes, isleaf, axis_of, route, required_ports,
                        PhaseGrid, ChargeBasis, FockBasis, circuit_terms, load_spec, nport, phiport

@testset "route and required_ports" begin
    g = PhaseGrid(-6π, 6π, 50); c = ChargeBasis(4)
    q1 = Node([:theta1 => c, :phi1 => g]); q2 = Node([:theta2 => c, :phi2 => g])
    top = Node([q1, q2])
    @test modes(top) == [:theta1, :phi1, :theta2, :phi2] && axis_of(top, :phi2) == 2
    ts = circuit_terms(load_spec(fixture("two_zero_pi.json")))
    r = route(top, ts)
    @test length(r[top]) == 1 && Set(modes(r[top][1])) == Set([:theta1, :theta2])
    @test all(t -> issubset(modes(t), [:theta1, :phi1]), r[q1])
    rp = required_ports(top, r)
    @test rp[q1] == [(:theta1, nport())] && rp[q2] == [(:theta2, nport())] && isempty(rp[top])
    @test_throws ArgumentError route(Node([:theta1 => c]), ts)
end

@testset "joint port requests" begin
    using KronFreeCircuits: required_joint_ports, _axis_groups, Term, Factor, Coefficient, expiphi
    ab = Node([:a => ChargeBasis(3), :b => ChargeBasis(3)]); abc = Node([ab, :c => ChargeBasis(3)])
    root = Node([abc, Node([:d => ChargeBasis(3)])])
    cosine(s) = Term(Coefficient("E", [:E]), [Factor(:a, expiphi(s)), Factor(:b, expiphi(-s)), Factor(:c, expiphi(s)), Factor(:d, expiphi(-s))])
    single = Term(Coefficient("g", [:g]), [Factor(:b, nport()), Factor(:d, nport())])
    r = route(root, [cosine(1), cosine(-1), single])
    @test _axis_groups(root, cosine(1)) == [(1, [(:a, expiphi(1)), (:b, expiphi(-1)), (:c, expiphi(1))]), (2, [(:d, expiphi(-1))])]
    jp = required_joint_ports(root, r)
    @test jp[abc] == [[(:a, expiphi(1)), (:b, expiphi(-1)), (:c, expiphi(1))], [(:a, expiphi(-1)), (:b, expiphi(1)), (:c, expiphi(-1))]]
    @test jp[ab] == [[(:a, expiphi(1)), (:b, expiphi(-1))], [(:a, expiphi(-1)), (:b, expiphi(1))]]
    @test isempty(jp[root]) && isempty(jp[root.children[2]])
    rp = required_ports(root, r)
    @test rp[root.children[2]] == [(:d, expiphi(-1)), (:d, expiphi(1)), (:d, nport())]   # singles are still requested
    @test rp[ab] == [(:b, nport())]                                                     # grouped factors are not
    @test rp[abc] == [(:b, nport())]
end

@testset "Node validation" begin
    c = ChargeBasis(4)
    @test isleaf(Node([:a => c])) && !isleaf(Node([Node([:a => c])]))
    @test_throws ArgumentError Node([:a => c, :a => c])
    @test_throws ArgumentError Node([Node([:a => c]), Node([:a => c])])
    @test_throws ArgumentError Node([:a => c]; phase=:bogus)
    @test_throws ArgumentError Node([:a => c]; solver=Lanczos())
    @test_throws ArgumentError Node([:a => c, 3])
    @test_throws ArgumentError axis_of(Node([:a => c]), :zz)
    @test Node([:a => c]; solver=Lanczos(), compute=3).compute == 3
    @test Lanczos().on === Array && Lanczos(1e-9, 0, 10, 0).on === Array && Lanczos(on=Matrix).on === Matrix
    using KronFreeCircuits: follow
    @test Node([:a => c]).phase === :positive_sector
    @test Node([:a => c]; keep=follow()).phase === :follow                    # follow rule: :follow phase
    @test Node([:a => c]; keep=follow(), phase=:positive_sector).phase === :positive_sector
end

@testset "multi-level routing and ports" begin
    using KronFreeCircuits: Coefficient, Term, Factor, Port, phi2port, n2port
    c = ChargeBasis(2)
    la = Node([:a => c]; ports=[(:a, phiport())]); lb = Node([:b => c])
    inner = Node([la, lb]); root = Node([inner, :c => c])
    @test modes(root) == [:a, :b, :c] && axis_of(root, :c) == 2 && axis_of(root, :a) == 1
    mk(fs...) = Term(Coefficient(1.0), Factor[Factor(m, p) for (m, p) in fs])
    T1 = mk((:a, nport()), (:b, nport()))
    T2 = mk((:a, phiport()), (:c, nport()))
    T3 = mk((:a, n2port()))
    T4 = mk()
    T5 = mk((:a, phiport()), (:c, n2port()))      # same (a, phi) as T2
    r = route(root, [T1, T2, T3, T4, T5])
    @test r[inner] == [T1] && r[root] == [T2, T4, T5] && r[la] == [T3] && isempty(r[lb])
    rp = required_ports(root, r)
    @test rp[la] == [(:a, phiport()), (:a, nport())]   # T2/T5 (deduped), T1, then own port already present
    @test rp[lb] == [(:b, nport())]
    @test rp[inner] == [(:a, phiport())]
    @test isempty(rp[root])
    # own ports appended after inferred ones
    la2 = Node([:a => c]; ports=[(:a, n2port())])
    root2 = Node([Node([la2, lb]), :c => c])
    r2 = route(root2, [T1, T2])
    @test required_ports(root2, r2)[la2] == [(:a, phiport()), (:a, nport()), (:a, n2port())]
    # mode in tree but in no term
    bad = Node([inner, :c => c, :d => c])
    err = try route(bad, [T1, T2]); nothing catch e e end
    @test err isa ArgumentError && occursin(":d", err.msg)
end

@testset "ancestor port requests propagate to descendants" begin
    using KronFreeCircuits: Coefficient, Term, Factor, connected, n2port, phi2port
    c = ChargeBasis(2)
    mk(fs...) = Term(Coefficient(1.0), Factor[Factor(m, p) for (m, p) in fs])
    la = Node([:a => c]); lb = Node([:b => c])
    root = Node([la, lb]; ports=[(:a, nport())], keep=connected([1], (:b, nport()), 0.1))
    r = route(root, [mk((:a, n2port())), mk((:b, n2port()))])
    rp = required_ports(root, r)
    @test rp[la] == [(:a, nport())] && rp[lb] == [(:b, nport())]
    @test rp[root] == [(:b, nport()), (:a, nport())]
    # order: inferred from ancestor terms, then ancestor requests (outermost first), then own
    la2 = Node([:a => c]; ports=[(:a, n2port())])
    inner = Node([la2, lb]; ports=[(:a, phi2port())])
    root2 = Node([inner, :c => c]; ports=[(:a, phiport()), (:c, nport())])
    r2 = route(root2, [mk((:a, nport()), (:b, nport())), mk((:c, n2port()))])
    rp2 = required_ports(root2, r2)
    @test rp2[la2] == [(:a, nport()), (:a, phiport()), (:a, phi2port()), (:a, n2port())]
    @test rp2[lb] == [(:b, nport())]
    @test rp2[inner] == [(:a, phiport()), (:a, phi2port())]
end

struct FakeDevice end                                                                     # any non-Array storage marker

@testset "Auto resolves by node shape and keeps small nodes Dense" begin
    using KronFreeCircuits: resolve, Auto, ShiftInvert, ChebyshevFilter, LOBPCG
    @test resolve(Auto(), (isleaf=true, dims=[20, 50], m=10)) isa Dense                # 1000: Dense
    @test resolve(Auto(), (isleaf=true, dims=[7, 11, 13], m=10)) isa ChebyshevFilter    # 1001: leaf, CPU
    @test resolve(Auto(on=FakeDevice), (isleaf=true, dims=[7, 11, 13], m=10)) isa ChebyshevFilter
    @test resolve(Auto(), (isleaf=true, dims=[4001], m=10)) isa ShiftInvert                # single-mode leaf: host
    @test resolve(Auto(on=FakeDevice), (isleaf=true, dims=[4001], m=10)) isa ShiftInvert
    @test resolve(Auto(), (isleaf=true, dims=[4001], m=1500)) isa Dense
    @test resolve(Auto(), (isleaf=false, dims=[60, 60], m=10)) isa LOBPCG
    @test resolve(Auto(), (isleaf=false, dims=[60, 60], m=1200)) isa Dense              # 3600 < 3m + 5: block solver infeasible
    @test resolve(Auto(), (isleaf=true, dims=[40, 40], m=600)) isa Dense
    @test Node([:a => ChargeBasis(3)]).solver isa Auto
end

# The bare interaction frame of drive_hamiltonian is that of the individual subsystems: the frequency of a product
# state is a sum of per-axis frequencies, a node or given child's kept energies, a raw basis axis's own diagonal.
# Uses SYSTEMS, P0, F0, drive_of, dense_operator, TLIST from test_quantumtoolbox.jl.
using KronFreeCircuits: GivenSystem, Term, Factor, Coefficient, diagonal
const QTExt = Base.get_extension(KronFreeCircuits, :KronFreeCircuitsQuantumToolboxExt)

# 2π times the energies of a child node, its lowest at zero
_child_ω(sys, ch) = (E = energies(sys, ch); 2π .* (E .- E[1]))
# 2π times the diagonal of a dense Hermitian operator, its lowest at zero
_diag_ω(M) = (d = real.(diag(M)); 2π .* (d .- minimum(d)))
# The largest spread of a - b, a constant offset not counted
_spread(a, b) = (d = a .- b; maximum(d) - minimum(d))

@testset "bare frame separates ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node
    _, fr = drive_hamiltonian(sys, Pair[]; basis=:bare, frame=:interaction)
    ω1, ω2 = (_child_ω(sys, ch) for ch in node.children)
    @test fr.ω isa Vector{Float64} && length(fr.ω) == 36
    @test isapprox(reshape(fr.ω, 6, 6), ω1 .+ ω2'; atol=1e-10)
    ωs = QTExt._axis_frequencies(sys, node)
    @test length(ωs) == 2 && all(ω -> ω isa Vector{Float64}, ωs)
    @test isapprox(ωs[1], ω1; atol=1e-10) && isapprox(ωs[2], ω2; atol=1e-10)
    @test all(ω -> minimum(ω) == 0, ωs)
    @test maximum(abs.(reshape(fr.ω, 6, 6) .- (ωs[1] .+ ωs[2]'))) <= 1e-12
    @test QTExt._bare_frequencies(ωs) == fr.ω
    @test QTExt._bare_frequencies([[0.0, 1.0], [0.0, 10.0, 20.0]]) == [0, 1, 10, 11, 20, 21]   # axis 1 fastest
    @test minimum(fr.ω) == 0
end

@testset "bare frame leaves the coupling diagonal out ($kind)" for (kind, sys) in SYSTEMS
    H = operator(sys); E = energies(sys)
    _, fr = drive_hamiltonian(sys, Pair[]; basis=:bare, frame=:interaction)
    full = 2π .* (real.(diagonal(H)) .- E[1])
    @test _spread(fr.ω, full) > 1e-6
    # what is left out is the diagonal of the coupling term, g ⟨n₁⟩ ⟨n₂⟩ in the children's eigenbases
    coupling = only(H.terms)
    a1, a2 = (real.(diagonal(f[2])) for f in coupling.factors)
    @test _spread(full .- fr.ω, 2π .* real(coupling.coeff) .* vec(a1 .* a2')) < 1e-9
end

@testset "bare frame keeps the physics ($kind)" for (kind, sys) in SYSTEMS
    drives = [(:phi_1, nport()) => drive_of(sys)]
    Hl, _ = drive_hamiltonian(sys, drives; basis=:bare)
    Hi, fr = drive_hamiltonian(sys, drives; basis=:bare, frame=:interaction)
    ψ0 = qt_ket(sys, (2, 1); basis=:bare)
    @test isapprox(to_lab(fr, evolve(Hi, ψ0), TLIST[end]).data, evolve(Hl, ψ0).data; atol=1e-8)
    # the applied H_I(t) is the rotated H(t) less the frame, the coupling diagonal among the static part
    E = energies(sys); t = 0.7; key = (:phi_1, nport())
    H0 = dense_operator(operator(sys)) - E[1] * I
    Pf = dense_operator(port_operator(sys, key))
    Hf, frf = drive_hamiltonian(sys, [key => F0]; basis=:bare, frame=:interaction)
    x = randn(ComplexF64, 36); w = similar(x)
    Hf.data(w, x, x, P0, t)
    Ω = frf.ω
    @test w ≈ (cis.(Ω .* t) .* (2π * (H0 + F0(P0, t) * Pf) - Diagonal(Ω)) .* transpose(cis.(-Ω .* t))) * x
end

@testset "bare frame on a leaf node ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node.children[1]
    H0 = dense_operator(operator(sys, node))
    _, fr = drive_hamiltonian(sys, Pair[], node; basis=:bare, frame=:interaction)
    @test isapprox(fr.ω, _diag_ω(H0); atol=1e-9)
    @test QTExt._axis_frequencies(sys, node) ≈ [fr.ω]
    key = (:phi_1, nport())
    Hi, fri = drive_hamiltonian(sys, [key => drive_of(sys)], node; basis=:bare, frame=:interaction)
    Hl, _ = drive_hamiltonian(sys, [key => drive_of(sys)], node; basis=:bare)
    ψ0 = qt_ket(sys, (2,), node; basis=:bare)
    short(H) = sesolve(H, ψ0, [0.0, 2.0]; reltol=1e-10, abstol=1e-12, progress_bar=Val(false)).states[end]  # stiff leaf
    @test isapprox(to_lab(fri, short(Hi), 2.0).data, short(Hl).data; atol=1e-8)
end

@testset "bare frame with a node child and a raw basis axis" begin
    # phi_2 enters as a raw axis beside the leaf of phi_1: its frequencies are the diagonal of its own terms, the
    # same as those of its leaf in the all-node tree
    spec = load_spec(fixture("two_transmons.json")); θ = two_transmons_params(g=0.3)
    l1() = Node([:phi_1 => ChargeBasis(8)]; keep=lowest(5), ports=[(:phi_1, nport())])
    mixed = materialize(Node([l1(), :phi_2 => ChargeBasis(8)]; solver=Dense(), keep=lowest(10)), spec, θ)
    l2 = Node([:phi_2 => ChargeBasis(8)]; keep=lowest(5), ports=[(:phi_2, nport())])
    nodes = materialize(Node([l1(), l2]; solver=Dense(), keep=lowest(10)), spec, θ)
    node = mixed.root.node
    ωs = QTExt._axis_frequencies(mixed, node)
    @test length.(ωs) == [5, 17]
    @test isapprox(ωs[1], _child_ω(mixed, node.children[1]); atol=1e-10)
    @test isapprox(ωs[2], _diag_ω(dense_operator(operator(nodes, l2))); atol=1e-9)
    @test minimum(ωs[2]) == 0
    Hi, fr = drive_hamiltonian(mixed, [(:phi_1, nport()) => drive_of(mixed)]; basis=:bare, frame=:interaction)
    Hl, _ = drive_hamiltonian(mixed, [(:phi_1, nport()) => drive_of(mixed)]; basis=:bare)
    @test fr.ω == QTExt._bare_frequencies(ωs)
    ψ0 = qt_ket(mixed, (2, 1); basis=:bare)
    short(H) = sesolve(H, ψ0, [0.0, 2.0]; reltol=1e-10, abstol=1e-12, progress_bar=Val(false)).states[end]
    @test isapprox(to_lab(fr, short(Hi), 2.0).data, short(Hl).data; atol=1e-8)
end

@testset "bare frame with given-system children" begin
    # the coupling has a diagonal in the given eigenbases, and a single-mode term on :b is applied at the parent:
    # neither is in the frame, which is the given energies alone
    E1 = [0.0, 1.0, 2.5]; X1 = ComplexF64[0.2 1 0; 1 -0.1 √2; 0 √2 0.3]
    E2 = [0.0, 0.8];     X2 = ComplexF64[0.4 1; 1 -0.2]
    g1 = GivenSystem(:a; energies=E1, operators=Dict(:x => X1))
    g2 = GivenSystem(:b; energies=E2, operators=Dict(:x => X2))
    top = Node([g1, g2]; solver=Dense(), keep=lowest(6), ports=[(:a, Port(:x, 0))])
    terms = [Term(Coefficient(0.1), [Factor(:a, Port(:x, 0)), Factor(:b, Port(:x, 0))]),
             Term(Coefficient(0.3), [Factor(:b, Port(:x, 0))])]
    sys = materialize(top, terms, (;))
    ωs = QTExt._axis_frequencies(sys, sys.root.node)
    @test isapprox(ωs[1], 2π .* E1; atol=1e-12) && isapprox(ωs[2], 2π .* E2; atol=1e-12)
    Hi, fr = drive_hamiltonian(sys, [(:a, Port(:x, 0)) => (p, t) -> 0.05 * cos(2π * t)]; basis=:bare, frame=:interaction)
    Hl, _ = drive_hamiltonian(sys, [(:a, Port(:x, 0)) => (p, t) -> 0.05 * cos(2π * t)]; basis=:bare)
    @test fr.ω ≈ 2π .* vec(E1 .+ E2')
    @test _spread(fr.ω, 2π .* real.(diagonal(operator(sys)))) > 1e-3
    ψ0 = qt_ket(sys, (2, 1); basis=:bare)
    @test isapprox(to_lab(fr, evolve(Hi, ψ0), TLIST[end]).data, evolve(Hl, ψ0).data; atol=1e-8)
end

@testset "bare frame on the device ($kind)" for (kind, sys) in SYSTEMS
    if !CUDA.functional()
        @test_skip "no functional CUDA device"
    else
        drives = [(:phi_1, nport()) => F0]
        Hc, frc = drive_hamiltonian(sys, drives; basis=:bare, frame=:interaction)
        Hg, frg = drive_hamiltonian(sys, drives; basis=:bare, frame=:interaction, on=CuArray)
        @test frg.ω == frc.ω
        x = randn(ComplexF64, 36); w = similar(x)
        Hc.data(w, x, x, P0, 0.7)
        xg = CuArray(x); wg = similar(xg)
        Hg.data(wg, xg, xg, P0, 0.7)
        @test Array(wg) ≈ w
    end
end

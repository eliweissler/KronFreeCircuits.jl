# The bare interaction frame of drive_hamiltonian is that of the individual subsystems: the frequency of a product
# state is a sum of per-axis frequencies, a node or given child's kept energies, a raw basis axis's own diagonal.
# Uses SYSTEMS, P0, F0, drive_of, dense_operator, apply_at, _extra, TLIST from test_quantumtoolbox.jl.
using KronFreeCircuits: GivenSystem, Term, Factor, Coefficient, diagonal
const QTExt = Base.get_extension(KronFreeCircuits, :KronFreeCircuitsQuantumToolboxExt)

# 2π times the energies of a child node, its lowest at zero (wherever it sits among the kept states)
_child_ω(sys, ch) = (E = energies(sys, ch); 2π .* (E .- minimum(E)))
# 2π times the diagonal of a dense Hermitian operator, its lowest at zero
_diag_ω(M) = (d = real.(diag(M)); 2π .* (d .- minimum(d)))
# The largest spread of a - b, a constant offset not counted
_spread(a, b) = (d = a .- b; maximum(d) - minimum(d))

# ---- helpers

# 2π times energies with their lowest at zero, wherever the lowest sits in the list
_min_ω(e) = 2π .* (e .- minimum(e))
# The frequencies the contract gives each axis of `node`: a node or given child's kept energies, and for a raw axis the
# entry of `raw` for its mode
_contract_ω(sys, node, raw=Dict{Symbol,Vector{Float64}}()) =
    [ch isa Node ? _min_ω(energies(sys, ch)) : ch isa GivenSystem ? _min_ω(ch.energies) : raw[first(ch)] for ch in node.children]
# What a raw axis should carry, from a tree where every mode is its own leaf: that leaf's operator is the part of H0
# that acts on the mode alone
function _raw_ω(spec, θ, pairs; extra_terms=Term[])
    leaves = [Node([m => b]; solver=Dense(), keep=lowest(1)) for (m, b) in pairs]
    s = materialize(Node(leaves; solver=Dense(), keep=lowest(1)), spec, θ; extra_terms)
    return Dict(m => _diag_ω(dense_operator(operator(s, l))) for ((m, _), l) in zip(pairs, leaves))
end
# The Kronecker sum written out with reshapes (not with `_bare_frequencies`), axis 1 fastest
_kron_sum(ωs) = vec(broadcast(+, (reshape(ω, ntuple(i -> i == a ? length(ω) : 1, length(ωs))) for (a, ω) in enumerate(ωs))...))
# The dense H_I(t) in the frame Ω, built by hand: D [2π(H0 − E₀ + Σ f_k O_k) − diag Ω] D†, D = diag e^{iΩt}
function _dense_interaction(sys, node, drives, Ω, t)
    M = 2π * (dense_operator(KronFreeCircuits._on_storage(operator(sys, node), Array)) - minimum(energies(sys, node)) * I)
    for (k, f) in drives
        M += 2π * f(P0, t) * dense_operator(port_operator(sys, k, node))
    end
    D = cis.(Ω .* t)
    return D .* (M - Diagonal(Ω)) .* D'
end
# One structural case: the frame is the contract's Kronecker sum, and the applied H_I(t) is the dense one, for a ket
# and a block, on the host and on the device
function check_bare_frame(sys, node, drives; raw=Dict{Symbol,Vector{Float64}}(), t=0.7)
    ωc = _contract_ω(sys, node, raw)
    ωs = QTExt._axis_frequencies(sys, node)
    @test length.(ωs) == materialized(sys, node).dims
    @test all(isapprox.(ωs, ωc; atol=1e-9))
    @test all(ω -> minimum(ω) == 0, ωs)
    Hi, fr = drive_hamiltonian(sys, drives, node; basis=:bare, frame=:interaction)
    Hb, frb = drive_hamiltonian(sys, drives, node; basis=:bare, frame=:interaction, batch=true)
    @test isapprox(fr.ω, _kron_sum(ωc); atol=1e-9) && frb.ω == fr.ω && minimum(fr.ω) == 0
    N = length(fr.ω)
    R = _dense_interaction(sys, node, drives, fr.ω, t)
    x = [cis(0.7i) / (1 + i % 5) for i in 1:N]; X = [cis(0.3i + j) / (1 + (i + j) % 4) for i in 1:N, j in 1:3]
    @test isapprox(apply_at(Hi, x, t), R * x; rtol=1e-10)
    @test isapprox(apply_at(Hb, X, t), R * X; rtol=1e-10)
    if CUDA.functional()
        Hg, frg = drive_hamiltonian(sys, drives, node; basis=:bare, frame=:interaction, on=CuArray)
        Hgb, _ = drive_hamiltonian(sys, drives, node; basis=:bare, frame=:interaction, on=CuArray, batch=true)
        @test frg.ω == fr.ω
        @test isapprox(Array(apply_at(Hg, CuArray(x), t)), R * x; rtol=1e-10)
        @test isapprox(Array(apply_at(Hgb, CuArray(X), t)), R * X; rtol=1e-10)
    end
    return fr
end
# The largest error of an interaction-frame solve from t0 to t1, taken back to the lab frame, against the exact
# propagator of the same Hamiltonian under constant drives of 0.04 GHz (the lab Hamiltonian is then static). The
# interaction state at t0 is e^{iΩ t0} ψ(t0), which `to_lab` gives at −t0.
function exact_error(sys, node, keys, label; t0=0.0, t1=2.0)
    drives = [k => ((p, t) -> 0.04) for k in keys]
    U = exp(-im * (t1 - t0) * _dense_interaction(sys, node, drives, zeros(prod(materialized(sys, node).dims)), 0.0))
    Hi, fr = drive_hamiltonian(sys, drives, node; basis=:bare, frame=:interaction)
    ψ0 = qt_ket(sys, label, node; basis=:bare)
    ψ = sesolve(Hi, to_lab(fr, ψ0, -t0), [t0, t1]; reltol=1e-10, abstol=1e-12, progress_bar=Val(false)).states[end]
    return norm(to_lab(fr, ψ, t1).data - U * ψ0.data)
end

const _F2 = (p, t) -> 0.03 * sin(2t) + 0.01
const _FC = (p, t) -> 0.02 * cis(0.7t)                       # a complex coefficient
_n(i) = (Symbol("phi_$i"), nport())
_tleaf(i, keep; b=ChargeBasis(8), kw...) = Node([Symbol("phi_$i") => b]; solver=Dense(), keep, ports=[_n(i), (Symbol("phi_$i"), _extra(b))], kw...)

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

# ---- GAP 1: children of unequal sizes, three children, the middle of a tree of depth 3

@testset "bare frame with three children and in the middle of a tree" begin
    spec3 = load_spec(fixture("three_transmons.json")); θ3 = three_transmons_params(g=0.3)
    flat = materialize(Node([_tleaf(1, lowest(3)), _tleaf(2, lowest(4)), _tleaf(3, lowest(5))]; solver=Dense(), keep=lowest(60)), spec3, θ3)
    fr = check_bare_frame(flat, flat.root.node, [_n(1) => F0, _n(3) => _F2, (:phi_2, exp2pin(0.1)) => _FC])
    ω1, ω2, ω3 = (_min_ω(energies(flat, ch)) for ch in flat.root.node.children)
    @test size(reshape(fr.ω, 3, 4, 5)) == (3, 4, 5)
    @test reshape(fr.ω, 3, 4, 5)[2, 3, 4] ≈ ω1[2] + ω2[3] + ω3[4]                      # axis 1 fastest, axis 3 slowest

    l1 = _tleaf(1, lowest(3)); l2 = _tleaf(2, lowest(5)); l3 = _tleaf(3, lowest(4))
    mid = Node([l1, l2]; solver=Dense(), keep=lowest(9), ports=[_n(1), _n(2)])
    deep = materialize(Node([l3, mid]; solver=Dense(), keep=lowest(20)), spec3, θ3)
    frm = check_bare_frame(deep, mid, [_n(1) => F0, _n(2) => _F2])                     # the evolved node in the middle
    @test length(frm.ω) == 15
    _, frr = drive_hamiltonian(deep, Pair[]; basis=:bare, frame=:interaction)          # its parent: a 4 × 9 product
    @test reshape(frr.ω, 4, 9) ≈ _min_ω(energies(deep, l3)) .+ _min_ω(energies(deep, mid))'
    @test exact_error(deep, mid, [_n(1), _n(2)], (2, 4)) < 1e-7
end

# ---- GAP 2: kept states that are not the lowest, not contiguous, not in ascending order; one kept state

@testset "bare frame with children whose kept states are not the lowest" begin
    spec2 = load_spec(fixture("two_transmons.json")); θ2 = two_transmons_params(g=0.3)
    l1 = _tleaf(1, indices([4, 1, 3])); l2 = _tleaf(2, indices([5, 2]))
    sys = materialize(Node([l1, l2]; solver=Dense(), keep=lowest(6)), spec2, θ2)
    e1 = energies(sys, l1); e2 = energies(sys, l2)
    @test !issorted(e1) && !issorted(e2)                                                # kept order, lowest not first
    ωs = QTExt._axis_frequencies(sys, sys.root.node)
    @test ωs[1] ≈ 2π .* (e1 .- e1[2]) && ωs[2] ≈ 2π .* (e2 .- e2[2])                    # zero at the lowest, in kept order
    @test argmin(ωs[1]) == 2 && argmin(ωs[2]) == 2
    check_bare_frame(sys, sys.root.node, [_n(1) => F0, _n(2) => _F2])
    @test exact_error(sys, sys.root.node, [_n(1), _n(2)], (2, 2)) < 1e-7

    # an energy window on one child, a single kept state on the other
    w1 = _tleaf(1, within(40.0); compute=12); w2 = _tleaf(2, lowest(1))
    sysw = materialize(Node([w1, w2]; solver=Dense(), keep=lowest(3)), spec2, θ2)
    frw = check_bare_frame(sysw, sysw.root.node, [_n(1) => F0, _n(2) => _F2])
    @test QTExt._axis_frequencies(sysw, sysw.root.node)[2] == [0.0]
    @test frw.ω ≈ _min_ω(energies(sysw, w1))
end

# ---- GAP 3: given systems whose lowest energy is not zero, with degenerate levels, alone, with complex couplings

@testset "bare frame with given children of shifted and degenerate energies" begin
    a = diagm(1 => sqrt.(1.0:3.0)); b = diagm(1 => sqrt.(1.0:2.0))
    Ea = [-1.0, 0.5, 0.5, 2.0]; Eb = [0.25, 0.8, 0.8]
    ga = GivenSystem(:a; energies=Ea, operators=Dict(:x => a + a' + Diagonal([0.2, -0.1, 0.3, 0.05]), :lo => a, :hi => Matrix(a')))
    gb = GivenSystem(:b; energies=Eb, operators=Dict(:x => b + b' + Diagonal([0.4, -0.2, 0.1]), :lo => b, :hi => Matrix(b')))
    X(m) = (m, Port(:x, 0)); c = 0.07 + 0.11im
    terms = [Term(Coefficient(0.1), [Factor(:a, Port(:x, 0)), Factor(:b, Port(:x, 0))]),
             Term(Coefficient(c), [Factor(:a, Port(:lo, 0)), Factor(:b, Port(:hi, 0))]),          # a conjugate pair with a
             Term(Coefficient(conj(c)), [Factor(:a, Port(:hi, 0)), Factor(:b, Port(:lo, 0))]),    # complex coefficient
             Term(Coefficient(0.2im), [Factor(:b, Port(:lo, 0))]), Term(Coefficient(-0.2im), [Factor(:b, Port(:hi, 0))]),
             Term(Coefficient(0.3), [Factor(:b, Port(:x, 0))])]                                    # single-mode, at the parent
    for (children, dims) in (([ga, gb], (4, 3)), ([gb, ga], (3, 4)))
        sys = materialize(Node(children; solver=Dense(), keep=lowest(12)), terms, (;); constant=Coefficient(1.7))
        fr = check_bare_frame(sys, sys.root.node, [X(:a) => F0, X(:b) => _F2, (:a, Port(:lo, 0)) => _FC])
        ωa = 2π .* (Ea .+ 1.0); ωb = 2π .* (Eb .- 0.25)                                 # each lowest at zero
        @test reshape(fr.ω, dims) ≈ (children[1] === ga ? ωa .+ ωb' : ωb .+ ωa')
        @test _spread(fr.ω, 2π .* real.(diagonal(operator(sys)))) > 1e-3                # the parent's terms are not in it
        children[1] === ga && @test exact_error(sys, sys.root.node, [X(:a), X(:b)], (2, 1); t1=5.0) < 1e-7
    end
    # a given system alone under a node, its single-mode term applied there
    one = materialize(Node([ga]; solver=Dense(), keep=lowest(4)), [Term(Coefficient(0.3), [Factor(:a, Port(:x, 0))])], (;))
    fr1 = check_bare_frame(one, one.root.node, [X(:a) => F0])
    @test fr1.ω ≈ 2π .* (Ea .+ 1.0)
    @test fr1.ω[2] == fr1.ω[3]                                                           # the degenerate pair
end

# ---- GAP 4: raw axes: a coupled leaf, a raw axis first, a single-axis term that is not stored as a diagonal, a
#      conjugate pair with a complex coefficient on a raw axis, a given system beside a raw axis

@testset "bare frame of raw axes" begin
    spec2 = load_spec(fixture("two_transmons.json")); θ2 = two_transmons_params(g=0.3)
    # a coupled leaf: the n₁n₂ coupling is diagonal in the charge basis and stays out of the frame
    prs = [:phi_1 => ChargeBasis(5), :phi_2 => ChargeBasis(4)]
    cl = materialize(Node(prs; solver=Dense(), keep=lowest(10)), spec2, θ2)
    raw = _raw_ω(spec2, θ2, prs)
    fr = check_bare_frame(cl, cl.root.node, [_n(1) => F0, _n(2) => _F2, (:phi_1, exp2pin(0.1)) => _FC]; raw)
    @test reshape(fr.ω, 11, 9) ≈ raw[:phi_1] .+ raw[:phi_2]'
    full = 2π .* (real.(diagonal(operator(cl))) .- energies(cl)[1])
    n1 = -5:5; n2 = -4:4
    @test _spread(full .- fr.ω, 2π .* θ2.g .* vec(n1 .* n2')) < 1e-9                   # g n₁n₂, the two-axis term alone
    @test exact_error(cl, cl.root.node, [_n(1), _n(2)], (6, 5); t1=0.5) < 1e-7

    # a raw axis first, a node second
    l1 = _tleaf(1, lowest(5))
    rawf = _raw_ω(spec2, θ2, [:phi_1 => ChargeBasis(8), :phi_2 => ChargeBasis(6)])
    mixed = materialize(Node([:phi_2 => ChargeBasis(6), l1]; solver=Dense(), keep=lowest(10)), spec2, θ2)
    frm = check_bare_frame(mixed, mixed.root.node, [_n(1) => F0, _n(2) => _F2]; raw=rawf)
    @test reshape(frm.ω, 13, 5) ≈ rawf[:phi_2] .+ _min_ω(energies(mixed, l1))'

    # a conjugate pair with a complex coefficient on a raw axis, 0.2i e^{iφ} − 0.2i e^{−iφ} = −0.4 sin φ, diagonal on a
    # periodic grid (each term's real part enters) and off-diagonal in the charge basis (nothing enters)
    cx = [Term(Coefficient(0.2im), [Factor(:phi_2, expiphi(1))]), Term(Coefficient(-0.2im), [Factor(:phi_2, expiphi(-1))])]
    for b in (PeriodicGrid(16), ChargeBasis(6))
        lb = Node([:phi_1 => b]; solver=Dense(), keep=lowest(4), ports=[_n(1)])
        sys = materialize(Node([lb, :phi_2 => b]; solver=Dense(), keep=lowest(10)), spec2, θ2; extra_terms=cx)
        check_bare_frame(sys, sys.root.node, [_n(1) => F0, _n(2) => _F2]; raw=_raw_ω(spec2, θ2, [:phi_1 => b, :phi_2 => b]; extra_terms=cx))
    end

    # a single-axis term that is not stored as a diagonal (a Fock axis, dense φ² and n²), nonzero flux and offset
    # charge, the constant of the spec, and both axis orders
    specz = load_spec(fixture("zero_pi.json")); θz = zero_pi_params()
    prz = [:theta => ChargeBasis(4), :phi => FockBasis(12; phi_zpf=1.5)]
    rawz = _raw_ω(specz, θz, prz)
    for p in (prz, reverse(prz))
        zp = materialize(Node(p; solver=Dense(), keep=lowest(10)), specz, θz)
        @test any(t -> length(t.factors) == 1 && !(t.factors[1][2] isa KronFreeCircuits.DiagonalOp), operator(zp).terms)
        check_bare_frame(zp, zp.root.node, [(:theta, nport()) => F0, (:phi, phiport()) => _F2]; raw=rawz)
    end

    # a given system beside a raw axis, with a single-mode term on the given mode applied at the parent
    spec1 = load_spec(fixture("transmon.json")); θ1 = (E_J=30.0, E_C=1.2, n_g=0.25)
    a = diagm(1 => sqrt.(1.0:3.0))
    res = GivenSystem(:res; energies=6.0 .* (0:3) .+ 1.5, operators=Dict(:x => a + a', :num => Matrix(a' * a)))
    ext = [Term(Coefficient(0.05), [Factor(:phi_1, nport()), Factor(:res, Port(:x, 0))]),
           Term(Coefficient(0.2), [Factor(:res, Port(:num, 0))]),
           Term(Coefficient(0.02), [Factor(:phi_1, nport()), Factor(:res, Port(:num, 0))])]
    gr = materialize(Node([:phi_1 => ChargeBasis(6), res]; solver=Dense(), keep=lowest(20)), spec1, θ1; extra_terms=ext)
    frg = check_bare_frame(gr, gr.root.node, [_n(1) => F0, (:res, Port(:x, 0)) => _F2]; raw=_raw_ω(spec1, θ1, [:phi_1 => ChargeBasis(6)]))
    @test reshape(frg.ω, 13, 4)[1, :] .- frg.ω[1] ≈ 2π .* 6.0 .* (0:3)                   # the given energies alone, no Stark shift
end

# ---- GAP 5: a node whose operator is stored on the device: the frame is read from host data, on either `on`

@testset "bare frame of a node solved on the device" begin
    if !CUDA.functional()
        @test_skip "no functional CUDA device"
    else
        spec2 = load_spec(fixture("two_transmons.json")); θ2 = two_transmons_params(g=0.3)
        prs = [:phi_1 => ChargeBasis(8), :phi_2 => ChargeBasis(8)]
        cl = materialize(Node(prs; solver=KronFreeCircuits.Lanczos(on=CuArray), compute=6, keep=lowest(6)), spec2, θ2)   # Lanczos compiles faster than LOBPCG
        @test operator(cl).on === CuArray
        check_bare_frame(cl, cl.root.node, [_n(1) => F0, _n(2) => _F2]; raw=_raw_ω(spec2, θ2, prs))
    end
end

# ---- GAP 6: a start time other than zero, against the exact propagator

@testset "bare frame from a start time other than zero ($kind)" for (kind, sys) in SYSTEMS
    key = (:phi_1, nport())
    @test exact_error(sys, sys.root.node, [key], (2, 1); t0=3.0, t1=5.0) < 1e-7
    @test exact_error(sys, sys.root.node, [key], (2, 1); t0=-1.5, t1=0.5) < 1e-7
    # without the rotation of the initial state the answer is wrong by far more than the tolerance
    Hi, fr = drive_hamiltonian(sys, [key => (p, t) -> 0.04]; basis=:bare, frame=:interaction)
    ψ0 = qt_ket(sys, (2, 1); basis=:bare) + qt_ket(sys, (1, 2); basis=:bare)
    @test norm(to_lab(fr, ψ0, -3.0).data - ψ0.data) > 0.1
    @test to_lab(fr, to_lab(fr, ψ0, -3.0), 3.0).data ≈ ψ0.data
end

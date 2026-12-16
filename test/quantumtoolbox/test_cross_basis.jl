# Dressed against bare. Where a node keeps every product state of its children both bases span the same space, so the
# same physics solved in each agrees after the public conversions, `to_lab` and `to_dressed`. The two sides share no
# reference. The bare side is the node's KronFreeOperator with per-child tables or bare c_ops, the dressed side is the
# node's kept energies with the same collapse operators rotated by the kept eigenvectors, V† C V. Every comparison is
# made for each pair of frames, so both in the lab frame, both in the interaction frame, and mixed. Also
# `to_dressed(...; density=true)`. Uses SYSTEMS, F0, _extra, errmsg (test_quantumtoolbox.jl), test_density
# (test_liouvillian.jl), _n, _tleaf, _F2 (test_bare_frame.jl), _BARE_DRIVES, _seeded_cop, _dense_cop, _hand, _lower,
# _table_cops, _ladder (test_bare_liouvillian.jl) and _NL_spec2, _NL_θ2, _nl_three (test_node_levels.jl).

const _XB_KW = (; reltol=1e-12, abstol=1e-14, progress_bar=Val(false))
const _XB_FRAMES = (:lab, :interaction)
const _XB_DIFFS = Tuple{String,Float64,Float64}[]          # (comparison, largest difference, tolerance), for the report

# A seeded normalized ket on N states
_xb_ket(N) = (v = [cis(0.7i) / (1 + i % 5) for i in 1:N]; Qobj(v / norm(v); type=Ket(), dims=N))

# The final states in each frame, in the lab frame and the dressed basis. `bare(frame)` and `dressed(frame)` solve and
# return the lab-frame state of their own basis. The bare one goes through `to_dressed`, the dressed one is compared as
# it is. Every bare frame is compared with every dressed frame, the largest difference recorded under `label`.
function _xb_compare(label, bare, dressed, conv; atol)
    B = Dict(f => conv(bare(f)) for f in _XB_FRAMES)
    D = Dict(f => dressed(f) for f in _XB_FRAMES)
    d = 0.0
    for fb in _XB_FRAMES, fd in _XB_FRAMES
        e = maximum(abs, B[fb] - D[fd])
        @test e <= atol
        d = max(d, e)
    end
    push!(_XB_DIFFS, (label, d, atol))
    return D[:lab]
end

# Kets on `node`: sesolve of the bare Hamiltonian (on `on`) and of the dressed one from the same state, over `tl`.
function _xb_kets(label, sys, node, drives, ψb0, tl; on=Array, atol=1e-8, kw=_XB_KW)
    T = tl[end]; N = size(ψb0, 1)
    ψd0 = to_dressed(sys, ψb0, node)
    function bare(frame)
        H, fr = drive_hamiltonian(sys, drives, node; basis=:bare, frame, on)
        ψ = to_lab(fr, sesolve(H, Qobj(on(ψb0.data); type=Ket(), dims=N), tl; kw...).states[end], T)
        on === Array || @test ψ.data isa CuArray
        return ψ
    end
    function dressed(frame)
        H, fr = drive_hamiltonian(sys, drives, node; frame)
        return to_lab(fr, sesolve(H, ψd0, tl; kw...).states[end], T).data
    end
    ψd = _xb_compare(label, bare, dressed, ψ -> to_dressed(sys, ψ, node).data; atol)
    @test norm(abs2.(ψd) - abs2.(ψd0.data)) > 1e-3                              # the drives moved populations
    return nothing
end

# Densities on `node`: mesolve of the bare Liouvillian with `c_ops`, `jumps` and `dephasing` (on `on`), and of the
# dressed one with the collapse operators `cd` from the same density, over `tl`.
function _xb_densities(label, sys, node, drives, ρb0, tl; c_ops=nothing, jumps=nothing, dephasing=nothing, cd,
                       on=Array, atol=1e-8, kw=_XB_KW)
    T = tl[end]; N = size(ρb0, 1)
    ρd0 = to_dressed(sys, ρb0, node; density=true)
    function bare(frame)
        L, fr = drive_liouvillian(sys, drives, node; basis=:bare, c_ops, jumps, dephasing, frame, on)
        ρ = to_lab(fr, mesolve(L, Qobj(on(ρb0.data); dims=N), tl; kw...).states[end], T)
        on === Array || @test ρ.data isa CuArray
        return ρ
    end
    function dressed(frame)
        L, fr = drive_liouvillian(sys, drives, node; c_ops=cd, frame)
        return to_lab(fr, mesolve(L, ρd0, tl; kw...).states[end], T).data
    end
    ρd = _xb_compare(label, bare, dressed, ρ -> to_dressed(sys, ρ, node; density=true).data; atol)
    purity(ρ) = real(tr(ρ * ρ))
    @test abs(purity(ρd) - purity(ρd0.data)) > 1e-4                             # the noise acted
    @test abs(tr(ρd) - 1) < 1e-10
    return nothing
end

# The local operators of per-child tables, given in the bare basis as `child => M` and rotated to the dressed basis
_xb_rotated(sys, node, cops) = (V = eigenvectors(sys, node); [V' * _dense_cop(sys, node, c) * V for c in cops])

# Per-child tables on both children of `node`, sparse so that the dressed side, one rotated operator per rate, stays
# cheap. Decay down each ladder, one upward jump, dephasing of two levels, with rates of order 1/ns for short solves.
function _xb_tables(sys, node, seed)
    function table(c, s)
        n = length(energies(sys, node.children[c]))
        R = _ladder(n; dn=0.4 + 0.1s, up=0.0); R[3, 1] = 0.15 * s
        g = zeros(n); g[2] = 0.3; g[n] = 0.1 * s
        return R, g
    end
    (R1, g1), (R2, g2) = table(1, seed), table(2, seed + 1)
    jumps = [node.children[1] => R1, 2 => R2]; dephasing = [1 => g1, node.children[2] => g2]
    return jumps, dephasing, _xb_rotated(sys, node, _table_cops(jumps, dephasing))
end

@testset "to_dressed density ($kind)" for (kind, sys) in SYSTEMS
    N = 36; V = eigenvectors(sys)
    ψ = _xb_ket(N); ρ = Qobj(ψ.data * ψ.data'; dims=N)
    φ = to_dressed(sys, ψ).data
    ρd = to_dressed(sys, ρ; density=true)
    @test isoper(ρd) && size(ρd) == (N, N) && ρd.dimensions == Qobj(zeros(N, N); dims=N).dimensions
    @test isapprox(ρd.data, φ * φ'; atol=1e-14)
    φ10 = to_dressed(sys, ψ; n=10).data
    ρ10 = to_dressed(sys, ρ; n=10, density=true)
    @test size(ρ10) == (10, 10) && isapprox(ρ10.data, φ10 * φ10'; atol=1e-14)
    # a mixed density, against the kept eigenvectors in kept order
    ρm = test_density(N; seed=5)
    @test isapprox(to_dressed(sys, ρm; density=true).data, V' * ρm.data * V; atol=1e-14)
    @test isapprox(to_dressed(sys, ρm; n=7, density=true).data, V[:, 1:7]' * ρm.data * V[:, 1:7]; atol=1e-14)
    # a density on the device comes back on the host, as a ket does
    if CUDA.functional()
        g = to_dressed(sys, Qobj(CuArray(ρm.data); dims=N); density=true)
        @test g.data isa Matrix && isapprox(g.data, V' * ρm.data * V; atol=1e-14)
    end
    # a block of kets still takes density=false, an N×N operator is refused without density=true, a ket with it
    B = qt_ket(sys, [(1, 1), (2, 1)]; basis=:bare)
    @test to_dressed(sys, B).data ≈ V' * B.data
    m = errmsg(() -> to_dressed(sys, ρm))
    @test m isa String && occursin("density=true", m)
    m = errmsg(() -> to_dressed(sys, ψ; density=true))
    @test m isa String && occursin("Ket", m)
    m = errmsg(() -> to_dressed(sys, B; density=true))
    @test m isa String && occursin("36×36", m) && occursin("36×2", m)
    m = errmsg(() -> to_dressed(sys, Qobj(zeros(ComplexF64, 5, 5); dims=5); density=true))
    @test m isa String && occursin("5", m) && occursin("36", m)
    @test errmsg(() -> to_dressed(sys, ρm; n=37, density=true)) isa String
end

@testset "cross basis: kets ($kind)" for (kind, sys) in SYSTEMS
    _xb_kets("kets $kind", sys, sys.root.node, _BARE_DRIVES(sys), _xb_ket(36), [0.0, 0.2])
end

@testset "cross basis: densities with local noise ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node
    jumps, dephasing, cd = _xb_tables(sys, node, 1)
    _xb_densities("local noise $kind", sys, node, _BARE_DRIVES(sys), test_density(36; seed=3), [0.0, 0.2];
                  jumps, dephasing, cd)
end

@testset "cross basis: densities with general c_ops ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node; dims = materialized(sys, node).dims
    herm = port_operator(sys, (:phi_2, nport()))
    lower = _hand(dims, (0.2, (1, _lower(6))))                                       # a lowering operator on axis 1
    ext = port_operator(sys, (:phi_1, _extra(kind === :real ? ChargeBasis(15) : PeriodicGrid(32))))
    @test ishermitian(herm) && !ishermitian(lower) && !ishermitian(ext)
    cops = Any[node.children[1] => _seeded_cop(6, 11; s=0.3), 2 => _seeded_cop(6, 23; s=0.2), (herm, 0.05),
               lower, (ext, 0.05 + 0.02im)]
    _xb_densities("general c_ops $kind", sys, node, _BARE_DRIVES(sys), test_density(36; seed=3), [0.0, 0.2];
                  c_ops=cops, cd=_xb_rotated(sys, node, cops))
end

# The root keeps every product state in an order that is not ascending, and so does each child, so the kept order of
# every node and E₀, the lowest kept energy wherever it sits, are the same convention in both bases.
@testset "cross basis: out-of-order keep" begin
    perm = [5, 12, 1, 9, 3, 7, 11, 2, 8, 4, 10, 6]
    sys = materialize(Node([_tleaf(1, indices([3, 1, 2])), _tleaf(2, indices([2, 4, 1, 3]))]; solver=Dense(),
                           keep=indices(perm), ports=[_n(1)]), _NL_spec2, _NL_θ2)
    node = sys.root.node; E = energies(sys)
    @test length(E) == 12 && !issorted(E) && argmin(E) != 1
    @test all(c -> !issorted(energies(sys, c)), node.children)
    drives = [_n(1) => F0, _n(2) => _F2]
    _xb_kets("out-of-order keep, kets", sys, node, drives, _xb_ket(12), [0.0, 1.0])
    jumps, dephasing, cd = _xb_tables(sys, node, 2)
    _xb_densities("out-of-order keep, densities", sys, node, drives, test_density(12; seed=4), [0.0, 0.5];
                  jumps, dephasing, cd)
end

# `node` the middle level of a three-level tree, keeping every product state of its own children
@testset "cross basis: node a child of the root" begin
    sys, mid = _nl_three(lowest(12))
    @test length(energies(sys, mid)) == 12 == prod(materialized(sys, mid).dims)
    drives = [_n(1) => F0, _n(2) => _F2]
    _xb_kets("child node, kets", sys, mid, drives, _xb_ket(12), [0.0, 1.0])
    jumps, dephasing, cd = _xb_tables(sys, mid, 3)
    _xb_densities("child node, densities", sys, mid, drives, test_density(12; seed=6), [0.0, 0.5]; jumps, dephasing, cd)
end

# At mesolve's default tolerances (reltol 1e-6, abstol 1e-8) the two solves take different steps, so they agree to the
# accuracy of the solver
@testset "cross basis: default solver tolerances" begin
    sys = SYSTEMS[1][2]; node = sys.root.node
    jumps, dephasing, cd = _xb_tables(sys, node, 1)
    _xb_densities("default tolerances", sys, node, _BARE_DRIVES(sys), test_density(36; seed=3), [0.0, 0.2];
                  jumps, dephasing, cd, kw=(; progress_bar=Val(false)), atol=3e-5)
end

@testset "cross basis: on the GPU" begin
    if !CUDA.functional()
        @test_skip "no functional CUDA device"
    else
        sys = SYSTEMS[1][2]; node = sys.root.node
        _xb_kets("GPU kets", sys, node, _BARE_DRIVES(sys), _xb_ket(36), [0.0, 0.05]; on=CuArray)
        jumps, dephasing, cd = _xb_tables(sys, node, 1)
        _xb_densities("GPU densities", sys, node, _BARE_DRIVES(sys), test_density(36; seed=3), [0.0, 0.05];
                      jumps, dephasing, cd, on=CuArray)
    end
end

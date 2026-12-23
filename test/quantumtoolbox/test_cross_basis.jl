# Dressed against bare. Where a node keeps every product state of its children both bases span the same space, so the
# same physics solved in each agrees after the public conversions, `to_lab` and `to_dressed`. The bare side is the
# node's KronFreeOperator with per-child tables or bare c_ops. The dressed side is the node's kept energies with the
# same collapse operators rotated by the kept eigenvectors, V† C V, and its start state is `to_dressed` of the bare one.
# So the two sides share `V` and `to_dressed`, which the testset "to_dressed density" pins by hand against V† ρ V.
# Every comparison is made for each pair of frames, both in the lab frame, both in the interaction frame, and mixed.
# Then the edges of the conversions, the `density` keyword of `to_dressed` and `to_lab`, the bare `qt_operator` as an
# observable, a complex coefficient on a real port, and checks against a dense reference written in the test.
# Uses SYSTEMS, F0, _extra, errmsg (test_quantumtoolbox.jl), test_density (test_liouvillian.jl), _n, _tleaf, _F2
# (test_bare_frame.jl), _BARE_DRIVES, _seeded_cop, _dense_cop, _hand, _lower, _table_cops, _ladder, _apply_once
# (test_bare_liouvillian.jl) and _NL_spec2, _NL_θ2, _NL_spec3, _NL_θ3, _NL_pairs3, _nl_three (test_node_levels.jl).

const _XB_KW = (; reltol=1e-12, abstol=1e-14, progress_bar=Val(false))
const _XB_FRAMES = (:lab, :interaction)
const _XB_VERBOSE = get(ENV, "KRONFREE_XB_VERBOSE", "") == "1"     # print the measured differences

# A seeded normalized ket on N states
_xb_ket(N) = (v = [cis(0.7i) / (1 + i % 5) for i in 1:N]; Qobj(v / norm(v); type=Ket(), dims=N))

# The final states in each frame, in the lab frame and the dressed basis. `bare(frame)` and `dressed(frame)` solve and
# return the lab-frame state of their own basis. The bare one goes through `to_dressed`, the dressed one is compared as
# it is. Every bare frame is compared with every dressed frame, the largest difference printed under `label` when verbose.
function _xb_compare(label, bare, dressed, conv; atol)
    B = Dict(f => conv(bare(f)) for f in _XB_FRAMES)
    D = Dict(f => dressed(f) for f in _XB_FRAMES)
    d = 0.0
    for fb in _XB_FRAMES, fd in _XB_FRAMES
        e = maximum(abs, B[fb] - D[fd])
        @test e <= atol
        d = max(d, e)
    end
    _XB_VERBOSE && println("cross basis ", label, ": ", d, " (atol ", atol, ")")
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
    # a block of kets needs no keyword. A square N×N operator needs one, density=false takes it as N kets
    B = qt_ket(sys, [(1, 1), (2, 1)]; basis=:bare)
    @test to_dressed(sys, B).data ≈ V' * B.data && to_dressed(sys, B; density=false).data ≈ V' * B.data
    m = errmsg(() -> to_dressed(sys, ρm))
    @test m isa String && occursin("density=true", m) && occursin("density=false", m)
    U = to_dressed(sys, ρm; density=false)
    @test isapprox(U.data, V' * ρm.data; atol=1e-14) && size(U) == (N, N)
    @test to_dressed(sys, ψ; density=false).data == φ
    m = errmsg(() -> to_dressed(sys, ψ; density=true))
    @test m isa String && occursin("Ket", m)
    m = errmsg(() -> to_dressed(sys, B; density=true))
    @test m isa String && occursin("36×36", m) && occursin("36×2", m)
    m = errmsg(() -> to_dressed(sys, Qobj(zeros(ComplexF64, 5, 5); dims=5); density=true))
    @test m isa String && occursin("5", m) && occursin("36", m)
    @test errmsg(() -> to_dressed(sys, ρm; n=37, density=true)) isa String
    for d in (1, :yes, "true")
        m = errmsg(() -> to_dressed(sys, ρm; density=d))
        @test m isa String && occursin("density must be nothing, true or false", m)
    end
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

# The dense forms of the KronFreeOperators are written here with kron (axis 1 fastest, so its factor is on the right),
# so the axis convention does not rest on the package's dense_operator. Each operator moves the state on its own.
@testset "cross basis: densities with general c_ops ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node; dims = materialized(sys, node).dims; V = eigenvectors(sys)
    herm = port_operator(sys, (:phi_2, nport()))
    lower = _hand(dims, (0.2, (1, _lower(6))))                                       # a lowering operator on axis 1
    ext = port_operator(sys, (:phi_1, _extra(kind === :real ? ChargeBasis(15) : PeriodicGrid(32))))
    @test ishermitian(herm) && !ishermitian(lower) && !ishermitian(ext)
    M1 = _seeded_cop(6, 11; s=0.3); M2 = _seeded_cop(6, 23; s=0.2)
    I6 = Matrix{ComplexF64}(I, 6, 6)
    Ph = port(sys, :phi_2, nport(), node.children[2])                                # child 2's kept port
    cops = Any[node.children[1] => M1, 2 => M2, (herm, 0.05), lower, (ext, 0.05 + 0.02im)]
    dense = [kron(I6, M1), kron(M2, I6), 0.05 * kron(Ph, I6), 0.2 * kron(I6, _lower(6)),
             (0.05 + 0.02im) * _dense_cop(sys, node, (ext, 1.0))]
    @test norm(dense[3] - 0.05 * _dense_cop(sys, node, (herm, 1.0))) < 1e-10      # the kept port is the bare port
    ρ = vec(test_density(36; seed=3).data)
    w0 = _apply_once(first(drive_liouvillian(sys, Pair[]; basis=:bare)), ρ)
    for c in cops
        @test norm(_apply_once(first(drive_liouvillian(sys, Pair[]; basis=:bare, c_ops=[c])), ρ) - w0) > 1e-6
    end
    _xb_densities("general c_ops $kind", sys, node, _BARE_DRIVES(sys), test_density(36; seed=3), [0.0, 0.2];
                  c_ops=cops, cd=[V' * C * V for C in dense])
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

# ---- The edges of the conversions, and checks against a dense reference written here. A root over transmon leaves
#      keeping 3 and 4 states, every one of its 12 product states kept.
_xb_two(keep; k1=lowest(3), k2=lowest(4)) =
    materialize(Node([_tleaf(1, k1), _tleaf(2, k2)]; solver=Dense(), keep, ports=[_n(1), _n(2)]), _NL_spec2, _NL_θ2)
_xb_host(O) = dense_operator(KronFreeCircuits._on_storage(O, Array))
_xb_herm(N; seed=1) = (A = randn(MersenneTwister(seed), ComplexF64, N, N); ρ = A * A' + 0.05I; ρ = ρ / tr(ρ); (ρ + ρ') / 2)
_xb_vec(N; seed=1) = (v = randn(MersenneTwister(seed), ComplexF64, N); v / norm(v))
_xb_C(n, seed; s=0.2) = s .* randn(MersenneTwister(seed + 200), ComplexF64, n, n)
_xb_q(M) = Qobj(Matrix{ComplexF64}(M); dims=size(M, 1))
_xb_k(v) = Qobj(Vector{ComplexF64}(v); type=Ket(), dims=length(v))
_xb_d(a, b) = maximum(abs, Array(a) - Array(b))
# the lab-frame Hamiltonian 2π (H0 − E₀ + Σ f_k P_k) of `node`'s product basis, dense, for QuantumToolbox's own solvers
function _xb_dense_H(sys, node, drives)
    h = _xb_q(2π * (_xb_host(operator(sys, node)) - minimum(energies(sys, node)) * I))
    return QobjEvo((h, ((_xb_q(2π * _xb_host(port_operator(sys, k, node))), f) for (k, f) in drives)...))
end
_xb_unit(n, l, s) = (M = zeros(ComplexF64, n, n); M[l, s] = 1; M)
const _XB_S12 = _xb_two(lowest(12))
const _XB_FS = (p, t) -> 0.4 * cos(30.0t) + 0.05                               # a strong drive, 0.4 GHz
const _XB_FR = (p, t) -> 0.2 * sin(25.0t + 0.3)

# The bare qt_operator as an observable. An e_op of mesolve in both frames, on the host and the device, and expect of
# a ket and a density, against the trace with the dense port. A port that is not Hermitian takes the adjoint path.
@testset "bare qt_operator as an observable" begin
    sys = _XB_S12; node = sys.root.node; dr = [_n(1) => _XB_FS, _n(2) => _XB_FR]; tl = [0.0, 0.05, 0.1]
    ρ0 = _xb_herm(12; seed=5); ψ0 = _xb_vec(12; seed=2)
    keys = ((:phi_1, nport()), (:phi_1, _extra(ChargeBasis(8))))
    Os = [qt_operator(sys, k; basis=:bare) for k in keys]; Ps = [_xb_host(port_operator(sys, k)) for k in keys]
    @test ishermitian(Os[1].data) && !ishermitian(Os[2].data)
    for (O, P) in zip(Os, Ps)
        @test abs(expect(O, _xb_q(ρ0)) - tr(P * ρ0)) <= 1e-12
        @test abs(expect(O, _xb_k(ψ0)) - ψ0' * P * ψ0) <= 1e-12
        @test_throws DimensionMismatch expect(O, _xb_q(_xb_herm(5)))
    end
    for frame in (:lab, :interaction), on in (CUDA.functional() ? (Array, CuArray) : (Array,))
        tl = on === Array ? [0.0, 0.05, 0.1] : [0.0, 0.01, 0.02]
        L, _ = drive_liouvillian(sys, dr; basis=:bare, frame, c_ops=[1 => _xb_C(3, 1; s=0.5)], on)
        sol = mesolve(L, Qobj(on(ρ0); dims=12), tl; e_ops=[qt_operator(sys, k; basis=:bare, on) for k in keys],
                      saveat=tl, _XB_KW...)
        for (i, P) in enumerate(Ps), (j, ρ) in enumerate(sol.states)
            @test abs(sol.expect[i, j] - tr(P * Array(ρ.data))) <= 1e-12
        end
        on === CuArray && @test abs(expect(qt_operator(sys, keys[2]; basis=:bare, on), sol.states[end]) -
                                    tr(Ps[2] * Array(sol.states[end].data))) <= 1e-12
    end
    # a density stored as a structured matrix, against the dense trace
    O, P = Os[2], Ps[2]; d = Diagonal(ComplexF64.(real.(diag(ρ0))))
    for x in (d, Hermitian(ρ0), Symmetric(real.(ρ0)), sparse(ρ0), copy(ρ0)')
        @test abs(expect(O, Qobj(x; dims=12)) - tr(P * Matrix(x))) <= 1e-13
    end
    # a time-dependent operator is no observable. Unrefused, QuantumToolbox's generic expect of a ket reads a driven
    # sum at the coefficients it last held, the drives off. Static objects with no drives stay observables.
    Hs = (first(drive_hamiltonian(sys, dr; basis=:bare, frame=:interaction)), first(drive_hamiltonian(sys, dr; basis=:bare)),
          first(drive_hamiltonian(sys, dr; frame=:interaction)))
    for H in Hs, x in (_xb_q(ρ0), _xb_k(ψ0), _xb_k(ψ0)')
        m = errmsg(() -> expect(H, x))
        @test m isa String && occursin("depends on time", m) && occursin("H(ψ, p, t)", m)
    end
    H0 = _xb_host(operator(sys)); E0 = minimum(energies(sys))
    for H in (first(drive_hamiltonian(sys, Pair[]; basis=:bare)), qt_hamiltonian(sys; basis=:bare))
        @test abs(expect(H, _xb_q(ρ0)) - 2π * tr((H0 - E0 * I) * ρ0)) <= 1e-9
    end
    L = first(drive_liouvillian(sys, Pair[]; basis=:bare))
    m = errmsg(() -> QuantumToolbox.mat2vec(L.data))
    @test m isa String && occursin("a Liouvillian or a collapse operator", m)
end

# The density keyword of to_lab. A ket frame refuses a square N×N state unless told what it is, density=true rotates
# both sides of a density whatever the frame (a density solved with the Hamiltonian of drive_hamiltonian), and
# density=false rotates the rows of a block of N kets. A vector of states is refused in every frame, with the broadcast
# in the message, and the broadcast is right.
@testset "to_lab: the density keyword and a vector of states" begin
    sys = _XB_S12; dr = [_n(1) => _XB_FS]; ρ = _xb_herm(12; seed=5); t = 0.7
    _, fk = drive_hamiltonian(sys, dr; frame=:interaction); _, fb = drive_hamiltonian(sys, dr; basis=:bare, frame=:interaction)
    _, fd = drive_liouvillian(sys, dr); _, fl = drive_liouvillian(sys, dr; frame=:lab)
    for f in (fk, fb)
        m = errmsg(() -> to_lab(f, _xb_q(ρ), t))
        @test m isa String && occursin("density=true", m) && occursin("density=false", m)
        @test errmsg(() -> to_lab(f, ρ, t)) == m                                  # a plain matrix, by shape
        D = cis.(-f.ω .* t)
        @test _xb_d(to_lab(f, _xb_q(ρ), t; density=true).data, D .* ρ .* D') <= 1e-15
        @test _xb_d(to_lab(f, ρ, t; density=false), D .* ρ) <= 1e-15
        B = Qobj(ρ[:, 1:3]; type=Operator(), dims=((12,), (3,)))
        @test _xb_d(to_lab(f, B, t).data, D .* ρ[:, 1:3]) <= 1e-15                       # a block of 3 kets by shape
    end
    @test to_lab(fd, _xb_q(ρ), t).data == to_lab(fd, _xb_q(ρ), t; density=true).data
    @test _xb_d(to_lab(fd, ρ, t; density=false), cis.(-fd.ω .* t) .* ρ) <= 1e-15
    @test_throws DimensionMismatch to_lab(fd, _xb_k(ρ[:, 1]), t)                  # a density frame on a ket
    @test errmsg(() -> to_lab(fd, _xb_q(ρ), t; density=1)) isa String
    # the saved states of a solve
    H2, f2 = drive_hamiltonian(sys, dr; frame=:interaction, n=2)
    sol = sesolve(H2, _xb_k([1.0, 0.0]), [0.0, 0.25]; _XB_KW...)
    for f in (f2, fd, fl, fb), x in (sol.states, [s.data for s in sol.states])
        m = errmsg(() -> to_lab(f, x, 0.25))
        @test m isa String && occursin("to_lab.(Ref(frame), sol.states, sol.times_states)", m)
    end
    @test sol.times_states == sol.times
    @test all(a.data == to_lab(f2, s, t).data for (a, s, t) in zip(to_lab.(Ref(f2), sol.states, sol.times_states), sol.states, sol.times_states))
    # with e_ops and no saveat QuantumToolbox keeps the final state only, and sol.times is still the whole tlist
    tl = [0.0, 0.1, 0.25]
    full = sesolve(H2, _xb_k([1.0, 0.0]), tl; _XB_KW...)
    sole = sesolve(H2, _xb_k([1.0, 0.0]), tl; e_ops=[qt_operator(sys, _n(1); n=2)], _XB_KW...)
    @test length(sole.states) == 1 && sole.times == tl && sole.times_states == [0.25]
    r = to_lab.(Ref(f2), sole.states, sole.times_states)
    @test length(r) == 1 && _xb_d(r[1].data, to_lab(f2, full.states[end], 0.25).data) <= 1e-12
    # the other cells of the keyword table. density=false on a density frame takes a block's rows, the lab frame
    # returns any state as it is whatever the keyword and still checks it, a SuperOperator is no state
    B = Qobj(ρ[:, 1:3]; type=Operator(), dims=((12,), (3,)))
    @test _xb_d(to_lab(fd, B, t; density=false).data, cis.(-fd.ω .* t) .* ρ[:, 1:3]) <= 1e-15
    @test_throws DimensionMismatch to_lab(fd, B, t)
    for x in (_xb_q(ρ), B, _xb_k(ρ[:, 1]), ρ), d in (nothing, true, false)
        @test to_lab(fl, x, t; density=d) === x
    end
    @test_throws ArgumentError to_lab(fl, _xb_q(ρ), t; density=1)
    S = spre(_xb_q(ρ))
    for f in (fk, fb, fd, fl)
        m = errmsg(() -> to_lab(f, S, t))
        @test m isa String && occursin("takes a Ket or an Operator", m)
    end
    m = errmsg(() -> to_lab(fk, _xb_k(ρ[:, 1]), t; density=true))
    @test m isa DimensionMismatch && occursin("density=true", m.msg) && occursin("density=false", m.msg)
end

# Both conversions take a Ket or an Operator only.
@testset "to_dressed and to_lab refuse other state types" begin
    sys = SYSTEMS[1][2]; _, fd = drive_liouvillian(sys, Pair[]); _, fl = drive_liouvillian(sys, Pair[]; frame=:lab)
    ρ = _xb_q(_xb_herm(36; seed=1)); s9 = _xb_two(lowest(9); k1=lowest(3), k2=lowest(3))
    s1 = _xb_two(lowest(1); k1=lowest(1), k2=lowest(1))
    for (sy, x) in ((sys, mat2vec(ρ)), (sys, _xb_k(ρ.data[:, 1])'), (s9, spre(_xb_q(_xb_herm(3)))), (s1, _xb_k([1.0])'))
        for d in (nothing, true, false)
            m = errmsg(() -> to_dressed(sy, x; density=d))
            @test m isa String && occursin("takes a Ket or an Operator", m)
        end
    end
    for f in (fd, fl), x in (mat2vec(ρ), _xb_k(ρ.data[:, 1])')
        m = errmsg(() -> to_lab(f, x, 0.3))
        @test m isa String && occursin("takes a Ket or an Operator", m)
    end
end

# A complex coefficient on a real port. The dressed lab frame keeps the term real, so it refuses the coefficient with
# a message that names the drive, as it refuses a value that is no number, and takes a complex value with zero imaginary
# part. The other three combinations take it and agree with a dense solve.
@testset "complex coefficient on a real port" begin
    sys = _XB_S12; node = sys.root.node; V = eigenvectors(sys); T = 0.15; tl = [0.0, T]
    fc = (p, t) -> 0.1 * cis(28.0t); f0 = (p, t) -> complex(0.1 * cos(28.0t))
    dr = [_n(1) => _XB_FS, _n(2) => fc]; ψ0 = _xb_vec(12; seed=2)
    H, _ = drive_hamiltonian(sys, dr)
    m = errmsg(() -> sesolve(H, to_dressed(sys, _xb_k(ψ0)), tl; _XB_KW...))
    @test m isa String && occursin("drive 2", m) && occursin("phi_2", m) && occursin("frame=:interaction", m)
    m = errmsg(() -> first(drive_hamiltonian(sys, [_n(2) => (p, t) -> missing]))(nothing, 0.0))     # not a number
    @test m isa String && occursin("drive 1", m) && occursin("returned missing", m)
    s0 = sesolve(first(drive_hamiltonian(sys, [_n(2) => f0])), to_dressed(sys, _xb_k(ψ0)), tl; _XB_KW...).states[end]
    sr = sesolve(first(drive_hamiltonian(sys, [_n(2) => (p, t) -> 0.1 * cos(28.0t)])), to_dressed(sys, _xb_k(ψ0)), tl;
                 _XB_KW...).states[end]
    @test s0.data == sr.data
    ref = sesolve(_xb_dense_H(sys, node, dr), _xb_k(ψ0), tl; _XB_KW...).states[end].data
    for (basis, frame) in ((:bare, :lab), (:bare, :interaction), (:dressed, :interaction))
        H, fr = drive_hamiltonian(sys, dr; basis, frame)
        x0 = basis === :bare ? _xb_k(ψ0) : to_dressed(sys, _xb_k(ψ0))
        x = to_lab(fr, sesolve(H, x0, tl; _XB_KW...).states[end], T).data
        @test _xb_d(basis === :bare ? x : V * x, ref) <= 1e-8
    end
end

# to_dressed of a density against V[:, 1:n]† ρ V[:, 1:n] by hand for every n, on a node that keeps every product state
# out of order and on a child of the root that keeps 5 of its 12 (a projection, the trace drops). Input forms.
@testset "to_dressed density: nodes, every n, input forms" begin
    so = _xb_two(indices([5, 12, 1, 9, 3, 7, 11, 2, 8, 4, 10, 6]); k1=indices([3, 1, 2]), k2=indices([2, 4, 1, 3]))
    s15, mid = _nl_three(indices([4, 2, 6, 3, 9]))
    for (sys, node, full) in ((so, so.root.node, true), (s15, mid, false))
        V = Matrix{ComplexF64}(eigenvectors(sys, node)); N, nk = size(V)
        ρ = _xb_herm(N; seed=1); A = randn(MersenneTwister(2), ComplexF64, N, N)
        for n in 1:nk
            r = to_dressed(sys, _xb_q(ρ), node; n, density=true)
            @test size(r) == (n, n) && r.data isa Matrix && _xb_d(r.data, V[:, 1:n]' * ρ * V[:, 1:n]) <= 1e-14
            @test _xb_d(to_dressed(sys, _xb_q(A), node; n, density=true).data, V[:, 1:n]' * A * V[:, 1:n]) <= 1e-13
        end
        r = to_dressed(sys, _xb_q(ρ), node; density=true).data
        full ? @test(abs(tr(r) - 1) <= 1e-13 && _xb_d(V * r * V', ρ) <= 1e-12) : @test(0.05 < real(tr(r)) < 0.95)
        @test _xb_d(to_dressed(sys, Qobj(sparse(ρ); dims=N), node; density=true).data, r) <= 1e-14
        @test _xb_d(to_dressed(sys, Qobj(Hermitian(ρ); dims=N), node; density=true).data, r) <= 1e-14
        @test size(to_dressed(sys, Qobj(ρ[:, 1:1]; type=Operator(), dims=((N,), (1,))), node)) == (nk, 1)
        @test errmsg(() -> to_dressed(sys, _xb_q(_xb_herm(N + 1)), node; density=true)) isa String
        @test_throws MethodError to_dressed(sys, ρ, node; density=true)              # a plain matrix
    end
    sys = SYSTEMS[1][2]; ρ = _xb_herm(36; seed=3)                                  # dims of the input are not read
    r = to_dressed(sys, Qobj(ρ; dims=(6, 6)); density=true)
    @test r.dimensions == Qobj(zeros(36, 36); dims=36).dimensions && _xb_d(r.data, eigenvectors(sys)' * ρ * eigenvectors(sys)) <= 1e-14
    s1 = _xb_two(lowest(1); k1=lowest(1), k2=lowest(1))
    @test to_dressed(s1, _xb_q(fill(0.7, 1, 1)); density=true).data ≈ fill(0.7, 1, 1)
end

# to_lab against phases computed in BigFloat, kets and densities, both bases, every real type of t, large times
@testset "to_lab against BigFloat phases" begin
    sys = _XB_S12; dr = [_n(1) => _XB_FS]; ρ = _xb_herm(12; seed=5); ψ = _xb_vec(12; seed=2)
    _, fkb = drive_hamiltonian(sys, dr; basis=:bare, frame=:interaction); _, fkd = drive_hamiltonian(sys, dr; frame=:interaction)
    _, frb = drive_liouvillian(sys, dr; basis=:bare); _, frd = drive_liouvillian(sys, dr)
    @test maximum(abs, frb.ω - frd.ω) > 1 && fkb.ω == frb.ω && fkd.ω == frd.ω
    for (fk, fr) in ((fkb, frb), (fkd, frd)), t in (0.7, -0.7, Int8(-3), 0.7f0, 1 // 3, π, 1e5)
        Ω = big.(fr.ω); tb = big(t)
        exρ = ComplexF64.(cis.(-Ω .* tb) .* ρ .* transpose(cis.(Ω .* tb))); exψ = ComplexF64.(cis.(-Ω .* tb) .* ψ)
        tol = 1e-13 + 4 * eps() * maximum(abs, fr.ω) * abs(t)                     # the rounding of Ω t
        r = to_lab(fr, _xb_q(ρ), t)
        @test _xb_d(r.data, exρ) <= tol && maximum(abs, r.data - r.data') <= 1e-15 && abs(tr(r.data) - 1) <= 1e-14
        @test _xb_d(to_lab(fk, _xb_k(ψ), t).data, exψ) <= tol && _xb_d(to_lab(fr, ρ, t), exρ) <= tol
    end
end

# One problem in the four combinations against mesolve with the dense Hamiltonian and collapse operators written here
# with kron. Strong drives on both children, a Hermitian port as (O, c), hand-built operators on one axis and on two, a
# local operator, and tables on both children, also at the default tolerances.
@testset "four combinations against a dense reference" begin
    sys = _XB_S12; node = sys.root.node; V = Matrix{ComplexF64}(eigenvectors(sys)); dims = [3, 4]
    dr = [_n(1) => _XB_FS, _n(2) => _XB_FR]; tl = [0.0, 0.2]; T = tl[end]; ρ0 = _xb_herm(12; seed=5)
    herm = port_operator(sys, _n(2)); Pd = _xb_host(herm)
    I3 = Matrix{ComplexF64}(I, 3, 3); I4 = Matrix{ComplexF64}(I, 4, 4)
    A1 = _xb_C(3, 7; s=1.0); B2 = _xb_C(4, 8; s=1.0); M1 = _xb_C(3, 1; s=0.5)
    low2 = _hand(dims, (0.3, (2, _lower(4)))); two_ax = _hand(dims, (0.25 + 0.1im, (1, A1), (2, B2)))
    R1 = _ladder(3; dn=0.4, up=0.1); g1 = [0.0, 0.3, 0.1]; R2 = _ladder(4; dn=0.2, up=0.0); g2 = [0.2, 0.0, 0.0, 0.5]
    Cs = [0.3 * Pd, 0.3 * kron(_lower(4), I3), (0.25 + 0.1im) * kron(B2, A1), kron(I4, M1)]
    for (l, s) in Tuple.(findall(>(0), R1)); push!(Cs, kron(I4, sqrt(R1[l, s]) * _xb_unit(3, l, s))); end
    for (l, s) in Tuple.(findall(>(0), R2)); push!(Cs, kron(sqrt(R2[l, s]) * _xb_unit(4, l, s), I3)); end
    for l in findall(>(0), g1); push!(Cs, kron(I4, sqrt(2g1[l]) * _xb_unit(3, l, l))); end
    for l in findall(>(0), g2); push!(Cs, kron(sqrt(2g2[l]) * _xb_unit(4, l, l), I3)); end
    bare = (c_ops=Any[(herm, 0.3), low2, two_ax, 1 => M1], jumps=[1 => R1, node.children[2] => R2],
            dephasing=Dict(node.children[1] => g1, 2 => g2))
    ref = mesolve(_xb_dense_H(sys, node, dr), _xb_q(ρ0), tl, [_xb_q(C) for C in Cs]; _XB_KW...).states[end].data
    @test _xb_d(ref, ρ0) > 1e-2 && abs(real(tr(ref * ref)) - real(tr(ρ0 * ρ0))) > 1e-3
    for (kw, tol) in ((_XB_KW, 1e-8), ((; progress_bar=Val(false)), 5e-5)), frame in _XB_FRAMES
        L, fr = drive_liouvillian(sys, dr; basis=:bare, frame, bare...)
        b = to_lab(fr, mesolve(L, _xb_q(ρ0), tl; kw...).states[end], T)
        @test _xb_d(b.data, ref) <= tol && _xb_d(to_dressed(sys, b; density=true).data, V' * ref * V) <= tol
        L, fr = drive_liouvillian(sys, dr; frame, c_ops=[V' * C * V for C in Cs])
        @test _xb_d(to_lab(fr, mesolve(L, _xb_q(V' * ρ0 * V), tl; kw...).states[end], T).data, V' * ref * V) <= tol
    end
end

# The start state of mesolve as a Ket, an Operator and an operator-ket, in the bare interaction frame
@testset "start state forms" begin
    sys = _XB_S12; dr = [_n(1) => _XB_FS]; tl = [0.0, 0.2]; T = 0.2; ψ = _xb_vec(12; seed=2)
    L, fr = drive_liouvillian(sys, dr; basis=:bare, c_ops=[1 => _xb_C(3, 1; s=0.5)])
    a = to_lab(fr, mesolve(L, _xb_k(ψ), tl; _XB_KW...).states[end], T).data
    b = to_lab(fr, mesolve(L, _xb_q(ψ * ψ'), tl; _XB_KW...).states[end], T).data
    v = mesolve(L, mat2vec(_xb_q(ψ * ψ')), tl; _XB_KW...).states[end]
    @test _xb_d(a, b) <= 1e-10 && _xb_d(to_lab(fr, reshape(v.data, 12, 12), T), b) <= 1e-10
end

# Truncation. The root keeps 6 of its 12 product states, so the dressed solve is the truncated model and to_dressed of
# the bare result its projection. They agree while a weak drive stays inside the kept states and part ways when a
# strong one leaks.
@testset "a node that does not keep every product state" begin
    st = _xb_two(lowest(6)); Vt = eigenvectors(st); Et = energies(st); ω = 2π * (Et[2] - Et[1])
    kw = (; reltol=1e-10, abstol=1e-12, progress_bar=Val(false)); T = 5.0; tl = [0.0, T]
    ρd0 = zeros(ComplexF64, 6, 6); ρd0[1, 1] = 1; ρb0 = Vt * ρd0 * Vt'
    function gap(amp)
        dr = [_n(1) => (p, t) -> amp * cos(ω * t)]
        Ld, fd = drive_liouvillian(st, dr); Lb, fb = drive_liouvillian(st, dr; basis=:bare)
        d = to_lab(fd, mesolve(Ld, _xb_q(ρd0), tl; kw...).states[end], T).data
        b = to_dressed(st, to_lab(fb, mesolve(Lb, _xb_q(ρb0), tl; kw...).states[end], T); density=true).data
        return _xb_d(b, d), 1 - real(tr(b))
    end
    e, leak = gap(0.01)
    @test e < 1e-6 && abs(leak) < 1e-9
    e, leak = gap(1.0)
    @test e > 1e-2 && leak > 1e-3
end

# The product basis against QuantumToolbox's tensor. Axis 1 is fastest, so (i, j) is tensor(child 2 |j⟩, child 1 |i⟩).
@testset "the bare basis against tensor" begin
    e(n, i) = Qobj(ComplexF64.(1:n .== i); type=Ket(), dims=n)
    for i in 1:3, j in 1:4
        k = qt_ket(_XB_S12, (i, j); basis=:bare).data
        @test k == tensor(e(4, j), e(3, i)).data
        3i - 1 == 2j || @test k != tensor(e(3, i), e(4, j)).data
    end
end

# The frame of every entry point knows its basis, in both frames, at the root and at a child. Equality, copy and show
# carry it, and a bare frame's show reminds of the conversion order. A frame built by hand has no basis.
@testset "frames know their basis" begin
    sys = _XB_S12; dr = [_n(1) => _XB_FS]; ch = sys.root.node.children[1]
    for basis in (:bare, :dressed), frame in (:lab, :interaction)
        @test drive_hamiltonian(sys, dr; basis, frame)[2].basis === basis
        @test drive_hamiltonian(sys, Pair[]; basis, frame)[2].basis === basis
        @test drive_liouvillian(sys, dr; basis, frame)[2].basis === basis
        @test drive_liouvillian(sys, dr, ch; basis, frame)[2].basis === basis
    end
    f = last(drive_liouvillian(sys, dr; basis=:bare))
    @test copy(f) == f && copy(f).basis === :bare && copy(f).ω !== f.ω
    @test Frame(f.ω, true) != f && Frame(f.ω, true, :bare) == f && hash(Frame(f.ω, true, :bare)) == hash(f)
    @test Frame(f.ω).basis === nothing && Frame(f.ω, true).basis === nothing
    @test_throws ArgumentError Frame(f.ω, true, :free)
    s = sprint(show, MIME("text/plain"), f)
    @test occursin("basis bare", s) && occursin("density", s) && occursin("to_lab with this frame first", s)
    s = sprint(show, MIME("text/plain"), last(drive_hamiltonian(sys, dr; frame=:interaction)))
    @test occursin("basis dressed", s) && occursin("ket", s) && !occursin("to_lab", s)
    @test occursin("basis unknown", sprint(show, Frame(nothing))) && occursin("lab", sprint(show, Frame(nothing)))
end

# A density solved by mesolve with the dressed interaction Hamiltonian of drive_hamiltonian, a ket frame, comes back
# with density=true and equals the dressed lab solve. QuantumToolbox warns on the lazy Liouvillian it builds from that
# Hamiltonian, so its solve runs under a logger that drops the warning.
@testset "to_lab density=true after mesolve with the dressed interaction Hamiltonian" begin
    sys = _XB_S12; V = eigenvectors(sys); dr = [_n(1) => _XB_FS, _n(2) => _XB_FR]; T = 0.5; tl = [0.0, T]
    ρ0 = _xb_q(V' * _xb_herm(12; seed=5) * V)
    ρlab = mesolve(first(drive_hamiltonian(sys, dr)), ρ0, tl; _XB_KW...).states[end].data
    H, fk = drive_hamiltonian(sys, dr; frame=:interaction)
    ρI = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        mesolve(H, ρ0, tl; _XB_KW...).states[end]
    end
    @test !fk.density && fk.basis === :dressed
    @test_throws ArgumentError to_lab(fk, ρI, T)
    d = _xb_d(to_lab(fk, ρI, T; density=true).data, ρlab)
    _XB_VERBOSE && println("  dressed interaction mesolve, density=true against the lab solve: ", d)
    @test d <= 1e-8
    @test _xb_d(to_lab(fk, ρI, T; density=false).data, ρlab) > 1e-2               # rows only is not the density
end

# ---- From the second adversary of the conversions. Operators written by hand with kron. The charge basis of 2·8+1
#      states holds n = −8, …, 8, and a product basis has axis 1 fastest, so an operator on child 1 of two is
#      kron(I, P) and one on child 2 is kron(P, I).
const _XC_ND = Diagonal(ComplexF64.(-8:8)); const _XC_XD = Diagonal(cis.(2π * 0.1 .* (-8:8)))   # n and exp(2πi 0.1 n)
_xc_x(i) = (Symbol("phi_$i"), exp2pin(0.1))
_xc_eye(n) = Matrix{ComplexF64}(I, n, n)
_xc_lp(sys, leaf, D) = (V = Matrix{ComplexF64}(eigenvectors(sys, leaf)); V' * D * V)       # on a leaf's kept states
_xc_mat(N, m=N; seed=1) = randn(MersenneTwister(seed), ComplexF64, N, m)
_xc_blk(M) = Qobj(Matrix{ComplexF64}(M); type=Operator(), dims=((size(M, 1),), (size(M, 2),)))
# (name, key, matrix) of a node over two charge-basis leaves, :H for qt_hamiltonian
function _xc_hand2(sys, node)
    c = node.children; n1 = _xc_lp(sys, c[1], _XC_ND); n2 = _xc_lp(sys, c[2], _XC_ND)
    x1 = _xc_lp(sys, c[1], _XC_XD); x2 = _xc_lp(sys, c[2], _XC_XD); d1 = size(n1, 1); d2 = size(n2, 1)
    return Any[("n1", _n(1), kron(_xc_eye(d2), n1)), ("n2", _n(2), kron(n2, _xc_eye(d1))), ("x1", _xc_x(1), kron(_xc_eye(d2), x1)),
               ("x2", _xc_x(2), kron(x2, _xc_eye(d1))), ("[n1,n2]", [_n(1), _n(2)], kron(n2, n1)),
               ("[x1,n2]", [_xc_x(1), _n(2)], kron(n2, x1)), ("[n2,x1]", [_n(2), _xc_x(1)], kron(n2, x1)),
               ("[x1,x2]", [_xc_x(1), _xc_x(2)], kron(x2, x1))]
end
# 2π (H0 − E₀) of a node that keeps every product state, from its spectrum
_xc_handH(sys, node=sys.root.node) =
    (V = Matrix{ComplexF64}(eigenvectors(sys, node)); E = energies(sys, node); 2π * (V * Diagonal(E .- minimum(E)) * V'))
_xc_obs(sys, key, node; kw...) =
    key === :H ? qt_hamiltonian(sys, node; basis=:bare, kw...) : qt_operator(sys, key, node; basis=:bare, kw...)

# Every bare observable against its matrix by hand. What mesolve takes (mat2vec of the adjoint of the data) and expect
# of a ket, a Hermitian density and a matrix that is not Hermitian.
function _xc_check_obs(sys, node, hand; on=Array, tol=1e-12)
    for (name, key, P) in hand
        N = size(P, 1); O = _xc_obs(sys, key, node; on); s = tol * max(1, norm(P))
        @test ishermitian(O.data) == (norm(P - P') <= 1e-12 * norm(P))
        ev = Array(QuantumToolbox.mat2vec(adjoint(QuantumToolbox.get_data(O))))
        @test maximum(abs, ev - vec(Matrix(P'))) <= s
        ψ = _xb_vec(N; seed=3); ρ = _xb_herm(N; seed=4); A = _xc_mat(N; seed=9)
        @test abs(dot(ev, vec(ρ)) - tr(P * ρ)) <= s
        @test maximum(abs, Array(O.data' * on(ψ)) - P' * ψ) <= s                     # the adjoint applies, Hermitian or not
        @test abs(expect(O, Qobj(on(ψ); type=Ket(), dims=N)) - ψ' * P * ψ) <= s
        @test abs(expect(O, Qobj(on(ρ); dims=N)) - tr(P * ρ)) <= s
        @test abs(expect(O, Qobj(on(A); dims=N)) - tr(P * A)) <= s * norm(A)
    end
end
@testset "bare observables against kron by hand" begin
    r12 = _XB_S12.root.node; h12 = [_xc_hand2(_XB_S12, r12)..., ("H", :H, _xc_handH(_XB_S12))]
    _xc_check_obs(_XB_S12, r12, h12)
    so = _xb_two(indices([5, 12, 1, 9, 3, 7, 11, 2, 8, 4, 10, 6]); k1=indices([3, 1, 2]), k2=indices([2, 4, 1, 3]))
    _xc_check_obs(so, so.root.node, [_xc_hand2(so, so.root.node)..., ("H", :H, _xc_handH(so))])
    s15, mid, l3 = _nl_three(indices([4, 2, 6, 3, 9]))
    _xc_check_obs(s15, mid, _xc_hand2(s15, mid))                                   # a child of the root, 3 × 4
    _xc_check_obs(s15, l3, Any[("n3", _n(3), Matrix(_XC_ND)), ("x3", _xc_x(3), Matrix(_XC_XD))])   # a leaf, its raw basis
    CUDA.functional() && _xc_check_obs(_XB_S12, r12, h12; on=CuArray)
end

# The density keyword of to_lab, the whole table. Frame (ket, density, lab) × input (a ket, a block narrower and one
# wider than N, a square N×N) × density (unset, true, false, anything else), as a Qobj and as a plain array, against
# phases in BigFloat. :rows is e^{−iΩt} X, :both is e^{−iΩt} X e^{iΩt}, :same the input itself, a type a refusal.
const _XC_LAB_TABLE = Dict(
    (:ket, :ket) => (:rows, DimensionMismatch, :rows), (:ket, :block) => (:rows, DimensionMismatch, :rows),
    (:ket, :square) => (ArgumentError, :both, :rows), (:density, :ket) => (DimensionMismatch, DimensionMismatch, :rows),
    (:density, :block) => (DimensionMismatch, DimensionMismatch, :rows), (:density, :square) => (:both, :both, :rows),
    (:lab, :ket) => (:same, :same, :same), (:lab, :block) => (:same, :same, :same), (:lab, :square) => (:same, :same, :same))
_xc_rows(ω, x, t) = [cis(-big(w) * big(t)) for w in ω] .* Complex{BigFloat}.(Array(x))
_xc_both(ω, x, t) = (ph = [cis(-big(w) * big(t)) for w in ω]; ph .* Complex{BigFloat}.(Array(x)) .* transpose(conj.(ph)))
_xc_bd(r, want) = Float64(maximum(abs, Complex{BigFloat}.(Array(r)) - want))
function _xc_lab_table(ω; on=Array, qobj=true, t=0.7)
    N = length(ω)
    inputs = (:ket => _xb_vec(N; seed=1), :block => _xc_mat(N, N == 1 ? 2 : N - 1; seed=2),
              :block => _xc_mat(N, N + 2; seed=3), :square => _xc_mat(N; seed=4))
    for (fname, fr) in (:ket => Frame(ω, false), :density => Frame(ω, true), :lab => Frame(nothing, false)), (iname, x0) in inputs
        x = qobj ? (ndims(x0) == 1 ? Qobj(on(x0); type=Ket(), dims=N) : Qobj(on(x0); type=Operator(), dims=((N,), (size(x0, 2),)))) : on(x0)
        for (want, kw) in zip(_XC_LAB_TABLE[(fname, iname)], ((;), (; density=true), (; density=false)))
            if want isa Type
                @test_throws want to_lab(fr, x, t; kw...)
            elseif want === :same
                @test to_lab(fr, x, t; kw...) === x
            else
                r = to_lab(fr, x, t; kw...); d = qobj ? r.data : r
                @test d isa (on === Array ? Array : CuArray)
                qobj && @test r.type == x.type && r.dimensions == x.dimensions
                @test _xc_bd(d, want === :rows ? _xc_rows(ω, x0, t) : _xc_both(ω, x0, t)) <= 1e-13
            end
        end
        for bad in (1, :yes, missing, "true")
            m = errmsg(() -> to_lab(fr, x, t; density=bad))
            @test m isa String && occursin("density must be nothing, true or false", m)
        end
    end
end
# The density keyword of to_dressed, the whole table, at n = all kept, fewer and 1. A square N×N input gives n×n with
# density=true and n×N with density=false.
function _xc_dressed_table(sys, node; on=Array)
    V = Matrix{ComplexF64}(eigenvectors(sys, node)); N, nk = size(V)
    inputs = (:ket => _xb_vec(N; seed=1), :block => _xc_mat(N, N == 1 ? 2 : N - 1; seed=2),
              :block => _xc_mat(N, N + 2; seed=3), :square => _xc_mat(N; seed=4))
    for (iname, x0) in inputs, n in unique((nk, max(1, nk - 2), 1))
        W = V[:, 1:n]
        x = ndims(x0) == 1 ? Qobj(on(x0); type=Ket(), dims=N) : Qobj(on(x0); type=Operator(), dims=((N,), (size(x0, 2),)))
        function rows(r)
            @test r.data isa Array && _xb_d(r.data, W' * x0) <= 1e-13
            @test iname === :ket ? (isket(r) && size(r) == (n,)) : (isoper(r) && r.dimensions == _xc_blk(zeros(n, size(x0, 2))).dimensions)
        end
        if iname === :square
            @test_throws ArgumentError to_dressed(sys, x, node; n)
            r = to_dressed(sys, x, node; n, density=true)
            @test r.data isa Array && isoper(r) && size(r) == (n, n) && _xb_d(r.data, W' * x0 * W) <= 1e-13
            rows(to_dressed(sys, x, node; n, density=false))
        else
            rows(to_dressed(sys, x, node; n)); rows(to_dressed(sys, x, node; n, density=false))
            @test_throws ArgumentError to_dressed(sys, x, node; n, density=true)
        end
        for bad in (1, :yes, missing)
            m = errmsg(() -> to_dressed(sys, x, node; n, density=bad))
            @test m isa String && occursin("density must be nothing, true or false", m)
        end
    end
end
@testset "the density keyword tables" begin
    ω = last(drive_hamiltonian(_XB_S12, [_n(1) => _XB_FS]; basis=:bare, frame=:interaction)).ω
    @test length(ω) == 12 && maximum(ω) > 10
    _xc_lab_table(ω); _xc_lab_table(ω; qobj=false)
    CUDA.functional() && (_xc_lab_table(ω; on=CuArray); _xc_lab_table(ω; on=CuArray, qobj=false))
    _xc_lab_table([3.3]); _xc_lab_table([3.3]; qobj=false)                         # one state, a ket and a 1×1 operator meet
    _xc_dressed_table(_XB_S12, _XB_S12.root.node)
    s15, mid, l3 = _nl_three(indices([4, 2, 6, 3, 9]))
    _xc_dressed_table(s15, mid); _xc_dressed_table(s15, l3)
    s1 = _xb_two(lowest(1); k1=lowest(1), k2=lowest(1)); _xc_dressed_table(s1, s1.root.node)                 # one state
    CUDA.functional() && _xc_dressed_table(_XB_S12, _XB_S12.root.node; on=CuArray)
end

# Frame with its basis. Equality, hashing, copies, what the constructors convert and refuse, every show form.
@testset "Frame equality, hash, copy and show" begin
    fa = Frame([1.0, 2.0], false, :bare); fd = Frame([1.0, 2.0], false, :dressed); fn = Frame([1.0, 2.0])
    @test fa != fd && fa != fn && fd != fn && !isequal(fa, fd) && hash(fa) != hash(fd) && hash(fa) != hash(fn)
    @test fn == Frame([1.0, 2.0], false) == Frame([1.0, 2.0], false, nothing) && hash(fn) == hash(Frame([1.0, 2.0], false, nothing))
    same = Frame([1.0, 2.0], false, :bare)
    @test same == fa && hash(same) == hash(fa) && same in Set([fa]) && haskey(Dict(fa => 1), same) && length(unique([fa, same, fd, fn])) == 3
    @test Frame([1.0], true, :bare) != Frame([1.0], false, :bare) && Frame(nothing, false, :bare) != fa && Frame(nothing) == Frame(nothing, false, nothing)
    for f in (fa, Frame(nothing, true, :dressed)), c in (copy(f), deepcopy(f))
        @test c == f && c.basis === f.basis && c.density == f.density && (f.ω === nothing ? c.ω === nothing : c.ω !== f.ω)
    end
    @test Frame(0:2, true, :bare).ω == [0.0, 1.0, 2.0] && Frame([1, 2]).ω isa Vector{Float64}
    @test_throws ArgumentError Frame([1.0], false, :foo)
    @test_throws MethodError Frame([1.0], false, "bare")
    @test_throws MethodError Frame([1.0], 1)
    @test_throws InexactError Frame([1.0 + 1im])
    @test length(to_lab.(Ref(fn), [rand(2), rand(2), rand(2)], [0.1, 0.2, 0.3])) == 3
    line = "A state bound for the dressed basis goes through to_lab with this frame first and to_dressed after."
    for (f, s) in ((fa, "Frame(interaction, 2 states, ket, basis bare)"), (fd, "Frame(interaction, 2 states, ket, basis dressed)"),
                   (fn, "Frame(interaction, 2 states, ket, basis unknown)"), (Frame(nothing, true, :dressed), "Frame(lab, density, basis dressed)"),
                   (Frame(nothing), "Frame(lab, ket, basis unknown)"), (Frame([1.0, 2.0], true, :bare), "Frame(interaction, 2 states, density, basis bare)"),
                   (Frame(nothing, false, :bare), "Frame(lab, ket, basis bare)"))
        @test repr(f) == s && sprint(print, f) == s && string(f) == s && repr((1, f)) == "(1, $s)"
        @test repr(MIME"text/plain"(), (1, f)) == "(1, $s)" && !occursin(line, repr(MIME"text/plain"(), [f]))
        @test repr(MIME"text/plain"(), f) == (f.basis === :bare ? s * "\n  " * line : s)
    end
end

# Bare observables as e_ops of sesolve, both frames, against the trace with the hand-built operator on the saved state
# and in the lab frame against a dense sesolve. In mcsolve a bare e_op equals the dense one, trajectory by trajectory.
@testset "bare observables as e_ops in sesolve and mcsolve" begin
    sys = _XB_S12; node = sys.root.node; h = _xc_hand2(sys, node); PH = _xc_handH(sys)
    Pn1 = h[1][3]; Pn2 = h[2][3]; Px1 = h[3][3]; Pj = h[6][3]
    dr = [_n(1) => _XB_FS, _n(2) => _XB_FR]; tl = collect(range(0, 0.2; length=5)); ψ0 = _xb_vec(12; seed=2)
    Hd = QobjEvo((_xb_q(PH), (_xb_q(2π * Pn1), _XB_FS), (_xb_q(2π * Pn2), _XB_FR)))
    hands = [Pn1, Px1, Pn2, PH, Pj]
    eops = Any[qt_operator(sys, _n(1); basis=:bare), qt_operator(sys, _xc_x(1); basis=:bare), _xb_q(Pn2),
               qt_hamiltonian(sys; basis=:bare), qt_operator(sys, [_xc_x(1), _n(2)]; basis=:bare)]
    ref = sesolve(Hd, _xb_k(ψ0), tl; e_ops=[_xb_q(P) for P in hands], saveat=tl, _XB_KW...)
    @test maximum(abs, imag.(ref.expect[2, :])) > 1e-2                              # a conjugation would show
    for frame in (:lab, :interaction)
        H, _ = drive_hamiltonian(sys, dr; basis=:bare, frame)
        sol = sesolve(H, _xb_k(ψ0), tl; e_ops=eops, saveat=tl, _XB_KW...)
        for i in eachindex(hands), j in eachindex(tl)
            ψ = sol.states[j].data
            @test abs(sol.expect[i, j] - ψ' * hands[i] * ψ) <= 1e-11
            frame === :lab && @test abs(sol.expect[i, j] - ref.expect[i, j]) <= 1e-8
        end
    end
    C = _xb_q(0.3 * Px1); t3 = [0.0, 0.05, 0.1]; mkw = (; ntraj=20, progress_bar=Val(false), ensemblealg=QuantumToolbox.EnsembleSerial())
    m1 = mcsolve(_xb_q(PH), _xb_k(ψ0), t3, [C]; e_ops=[qt_operator(sys, _xc_x(1); basis=:bare)], rng=MersenneTwister(1), mkw...)
    m2 = mcsolve(_xb_q(PH), _xb_k(ψ0), t3, [C]; e_ops=[_xb_q(Px1)], rng=MersenneTwister(1), mkw...)   # serial, so the draws match
    @test maximum(abs, m1.expect - m2.expect) <= 1e-12
end

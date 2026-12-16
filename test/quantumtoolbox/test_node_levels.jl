# Node levels and keep methods (Task 5b). Every entry point takes `node` as the root or one of the root's direct
# children, in both bases, and refuses a deeper node. Whatever rule a node keeps its states by, the kept order is the
# index convention, `n` takes the first n kept states, and E₀ is the lowest kept energy of `node`. Uses the helpers of
# test_quantumtoolbox.jl, test_liouvillian.jl, test_collapse_dressed.jl, test_bare_frame.jl and test_bare_liouvillian.jl.

const _NL_spec2 = load_spec(fixture("two_transmons.json")); const _NL_θ2 = two_transmons_params(g=0.3)
const _NL_spec3 = load_spec(fixture("three_transmons.json")); const _NL_θ3 = three_transmons_params(g=0.3)
_nl_N3(i) = Factor(Symbol("phi_$i"), nport())
const _NL_pairs3 = [Term(Coefficient(0.05), [_nl_N3(2), _nl_N3(3)]), Term(Coefficient(0.03), [_nl_N3(1), _nl_N3(3)])]
_nl_host(O) = dense_operator(KronFreeCircuits._on_storage(O, Array))
_nl_vec(N) = [cis(0.7i) / (1 + i % 5) for i in 1:N]
_nl_close(a, b, s) = norm(Array(a) - Array(b)) <= 1e-11 * s
const _NL_DEEP = "must be the root of the system or one of the root's direct children"

# Two transmon leaves under a root keeping by `keep`, 16 product states
_nl_two(keep) = materialize(Node([_tleaf(1, lowest(4)), _tleaf(2, lowest(4))]; solver=Dense(), keep, ports=[_n(1)]),
                            _NL_spec2, _NL_θ2)
# root(mid(l1, l2), l3), mid keeping by `keep` among its 12 product states, l3 coupled to both through `_NL_pairs3`
function _nl_three(keep; l3keep=lowest(3), rootkeep=lowest(10))
    l1 = _tleaf(1, lowest(3)); l2 = _tleaf(2, lowest(4)); l3 = _tleaf(3, l3keep)
    mid = Node([l1, l2]; solver=Dense(), keep, ports=[_n(1), _n(2)])
    sys = materialize(Node([mid, l3]; solver=Dense(), keep=rootkeep), _NL_spec3, _NL_θ3; extra_terms=_NL_pairs3)
    return sys, mid, l3, l1, l2
end

# The dense references of `node`: H0 and the port on its product basis, the kept vectors and energies, E₀
function _nl_refs(sys, node, key)
    H0 = _nl_host(operator(sys, node)); P = _nl_host(port_operator(sys, key, node))
    V = Matrix{ComplexF64}(eigenvectors(sys, node)); E = energies(sys, node)
    @test norm(V' * H0 * V - Diagonal(E)) <= 1e-10 * norm(H0)                        # V and E are in kept order
    return H0, P, V, E, minimum(E)
end

# Every entry point on `node` in both bases against the dense reference of that node, single applies. `dressed` is
# false for a leaf, whose charge states are no labels of its dressed states.
function _nl_entry_points(sys, node, key, labels; t=0.7, dressed=true)
    H0, P, V, E, E₀ = _nl_refs(sys, node, key)
    N = size(H0, 1); n = length(E); x = _nl_vec(N); xd = _nl_vec(n)
    Hd = V' * (H0 - E₀ * I) * V; Pd = V' * P * V
    s = 2π * (norm(H0) + abs(E₀) * N + norm(P))
    # static objects
    @test _nl_close(qt_hamiltonian(sys, node).data, 2π * Hd, s)
    @test _nl_close(apply_at(qt_hamiltonian(sys, node; basis=:bare), x, t), 2π * (H0 - E₀ * I) * x, s)
    @test _nl_close(qt_operator(sys, key, node).data, Pd, s)
    @test _nl_close(apply_at(qt_operator(sys, key, node; basis=:bare), x, t), P * x, s)
    dims = Tuple(materialized(sys, node).dims)
    for l in labels
        p = LinearIndices(dims)[l...]
        kb = qt_ket(sys, l, node; basis=:bare)
        @test kb.data == Float64.(1:N .== p)
        @test to_dressed(sys, kb, node).data ≈ V' * kb.data
        dressed || continue
        w = abs2.(V[p, :])                                         # the kept state of largest weight, in kept order
        @test maximum(w) > 0.5 && qt_ket(sys, l, node).data == Float64.(1:n .== argmax(w))
    end
    B = qt_ket(sys, labels, node; basis=:bare)
    @test size(B) == (N, length(labels)) && to_dressed(sys, B, node).data ≈ V' * B.data
    dressed && @test size(qt_ket(sys, labels, node)) == (n, length(labels))
    # driven Hamiltonians, both bases and both frames
    dr = [key => F0]; f = F0(P0, t)
    Hl, _ = drive_hamiltonian(sys, dr, node)
    @test _nl_close(Hl(P0, t).data, 2π * (Hd + f * Pd), s)
    Hi, fri = drive_hamiltonian(sys, dr, node; frame=:interaction)
    @test fri.ω ≈ 2π .* (E .- E₀) && minimum(fri.ω) == 0
    D = cis.(fri.ω .* t)
    @test _nl_close(apply_at(Hi, xd, t), D .* (2π * f * Pd) .* D' * xd, s)
    Hb, _ = drive_hamiltonian(sys, dr, node; basis=:bare)
    @test _nl_close(apply_at(Hb, x, t), 2π * (H0 - E₀ * I + f * P) * x, s)
    Hbi, frb = drive_hamiltonian(sys, dr, node; basis=:bare, frame=:interaction)
    @test _nl_close(apply_at(Hbi, x, t), _dense_interaction(sys, node, dr, frb.ω, t) * x, s)
    # Liouvillians without noise, both bases and both frames
    for (basis, H, M) in ((:dressed, 2π * (Hd + f * Pd), n), (:bare, 2π * (H0 - E₀ * I + f * P), N)), frame in (:lab, :interaction)
        L, fr = drive_liouvillian(sys, dr, node; basis, frame)
        ρ = _herm(M; seed=7)
        r = frame === :lab ? _lindblad(H, Matrix{ComplexF64}[], ρ) : _lindblad(H, Matrix{ComplexF64}[], ρ, fr.ω, t)
        @test _nl_close(_rhs(L, vec(ρ), t), vec(r), (s + maximum(abs, something(fr.ω, [0.0]))) * norm(ρ))
    end
    return nothing
end

# Every entry point refuses `node`, in both bases and both frames
function _nl_refused(sys, node, key, label; on=Array)
    N = prod(materialized(sys, node).dims); dr = [key => F0]
    calls = Any[() -> to_dressed(sys, Qobj(zeros(ComplexF64, N); type=Ket(), dims=N), node)]
    for basis in (:dressed, :bare)
        o = basis === :bare ? on : Array
        append!(calls, [() -> qt_hamiltonian(sys, node; basis, on=o), () -> qt_operator(sys, key, node; basis, on=o),
                        () -> qt_ket(sys, label, node; basis, on=o), () -> qt_ket(sys, [label], node; basis, on=o)])
        for frame in (:lab, :interaction)
            append!(calls, [() -> drive_hamiltonian(sys, dr, node; basis, frame, on=o),
                            () -> drive_liouvillian(sys, dr, node; basis, frame, on=o)])
        end
    end
    for c in calls
        m = errmsg(c)
        @test m isa String && occursin(_NL_DEEP, m)
    end
end

@testset "node levels" begin
    sys, mid, l3, l1, l2 = _nl_three(lowest(6))
    rn = sys.root.node
    _nl_entry_points(sys, rn, _n(1), [(1, 1), (2, 1), (1, 2)])                        # the root
    _nl_entry_points(sys, mid, _n(1), [(1, 1), (2, 1), (1, 2)])                       # a node child of the root
    _nl_entry_points(sys, l3, _n(3), [(9,), (10,)]; dressed=false)                    # a leaf child of the root
    _nl_refused(sys, l1, _n(1), (1,))                                                 # two levels down
    _nl_refused(sys, l2, _n(2), (2,))
    # the error is the same whatever the rest of the request, and a node outside the tree keeps its own
    @test occursin(_NL_DEEP, errmsg(() -> qt_hamiltonian(sys, l1; n=2)))
    @test occursin("not part of this system's tree", errmsg(() -> qt_hamiltonian(sys, _tleaf(1, lowest(2)))))
    if CUDA.functional()
        _nl_refused(sys, l1, _n(1), (1,); on=CuArray)
        dr = [_n(1) => F0, _n(2) => _F2]; v = vec(_herm(12; seed=7))
        for frame in (:lab, :interaction)
            Lh = first(drive_liouvillian(sys, dr, mid; basis=:bare, frame))
            Lg = first(drive_liouvillian(sys, dr, mid; basis=:bare, frame, on=CuArray))
            @test _nl_close(_rhs(Lg, CuArray(v), 0.7), _rhs(Lh, v, 0.7), norm(v) * 1e3)
        end
    else
        @test_skip "no functional CUDA device"
    end
end

# The rules a node can keep by, each built from the fixtures in a few lines. Follow takes an explicit reference (the
# previous kept vectors of a solve with every state kept, out of order), so it needs no previous solve.
function _nl_rules(full)
    Vf = Matrix(eigenvectors(full[1], full[2]))
    return [("lowest", lowest(6)), ("indices", indices([4, 1, 3, 6, 2])), ("connected", connected([2], _n(1), full[3])),
            ("within", within(30.0)), ("follow", follow(Vf[:, [3, 1, 5, 2]]))]
end

@testset "keep methods on the node" begin
    full = _nl_two(lowest(16))
    for (name, rule) in _nl_rules((full, full.root.node, 0.5))
        sys = _nl_two(rule); rn = sys.root.node
        H0, P, V, E, E₀ = _nl_refs(sys, rn, _n(1))
        n = length(E); t = 0.7; f = F0(P0, t)
        name in ("indices", "follow") && @test !issorted(E)
        name == "connected" && @test materialized(sys, rn).kept == [1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 15]
        Hd = V' * (H0 - E₀ * I) * V; Pd = V' * P * V; s = 2π * (norm(H0) + norm(P))
        @test _nl_close(qt_hamiltonian(sys).data, 2π * Hd, s)
        dr = [_n(1) => F0]
        @test _nl_close(first(drive_hamiltonian(sys, dr))(P0, t).data, 2π * (Hd + f * Pd), s)
        Hi, fri = drive_hamiltonian(sys, dr; frame=:interaction)
        D = cis.(fri.ω .* t); xd = _nl_vec(n)
        @test minimum(fri.ω) == 0 && _nl_close(apply_at(Hi, xd, t), D .* (2π * f * Pd) .* D' * xd, s)
        # a table in kept order and a general collapse operator, both frames
        R, g = test_rates(n; seed=2); R .*= 20; g .*= 20
        C = _seeded_cop(n, 4)
        Cs = [[Matrix(c.data) for c in collapse_ops(R, g)]..., C]
        H = 2π * (Hd + f * Pd)
        for frame in (:lab, :interaction)
            L, fr = drive_liouvillian(sys, dr; jumps=R, dephasing=g, c_ops=[C], frame)
            ρ = _herm(n; seed=7)
            r = frame === :lab ? _lindblad(H, Cs, ρ) : _lindblad(H, Cs, ρ, fr.ω, t)
            @test _nl_close(_rhs(L, vec(ρ), t), vec(r), (s + sum(c -> norm(c)^2, Cs) + maximum(abs, something(fr.ω, [0.0]))) * norm(ρ))
        end
        # row and column i of jumps is the i-th kept state: one jump from kept state 1 to kept state 2 moves the energy
        # of the product basis by E[2] − E[1] of the kept order
        L1 = first(drive_liouvillian(sys, Pair[]; jumps=_single(n, 2, 1, 1.0), frame=:lab))
        ρ1 = zeros(ComplexF64, n, n); ρ1[1, 1] = 1
        W = reshape(_rhs(L1, vec(ρ1), 0.0), n, n)
        @test isapprox(real(tr(H0 * V * W * V')), E[2] - E[1]; rtol=1e-10)
        if name == "follow" && CUDA.functional()
            Lh = first(drive_liouvillian(sys, dr; jumps=R, dephasing=g, c_ops=[C]))
            Lg = first(drive_liouvillian(sys, dr; jumps=R, dephasing=g, c_ops=[C], on=CuArray))
            v = vec(_herm(n; seed=7))
            @test _nl_close(_rhs(Lg, CuArray(v), t), _rhs(Lh, v, t), 1e3 * norm(v))
        end
    end
end

@testset "keep methods on internal children" begin
    full = _nl_three(lowest(12))
    for (name, rule) in _nl_rules((full[1], full[2], 0.3))
        sys, mid, l3 = _nl_three(rule); rn = sys.root.node
        Vm = Matrix{ComplexF64}(eigenvectors(sys, mid)); nm = size(Vm, 2); dims = materialized(sys, rn).dims
        name in ("indices", "follow") && @test !issorted(energies(sys, mid))
        name == "connected" && @test materialized(sys, mid).kept == [1, 2, 3, 5, 6, 9]
        @test dims[1] == nm
        # the root's product basis has mid's kept states in kept order on axis 1: the ports and H0 against those built
        # from mid's kept vectors and l3's
        V3 = Matrix{ComplexF64}(eigenvectors(sys, l3))
        on1(k) = Vm' * _nl_host(port_operator(sys, _n(k), mid)) * Vm
        N3 = V3' * _nl_host(port_operator(sys, _n(3), l3)) * V3
        @test norm(_nl_host(port_operator(sys, _n(1), rn)) - _on_axis(dims, 1, on1(1))) <= 1e-10
        Href = _on_axis(dims, 1, Diagonal(energies(sys, mid))) + _on_axis(dims, 2, Diagonal(energies(sys, l3))) +
               0.05 * _on_axis(dims, 1, on1(2)) * _on_axis(dims, 2, N3) + 0.03 * _on_axis(dims, 1, on1(1)) * _on_axis(dims, 2, N3)
        X = _nl_host(operator(sys)) - Href                                             # the root holds the constant
        @test norm(X - X[1, 1] * I) <= 1e-9 * norm(Href)
        # commutator, a child => M operator and the tables on mid, against the dense Lindblad equation
        ons = name == "indices" && CUDA.functional() ? (Array, CuArray) : (Array,)
        _check_tables(sys, [_n(1) => F0, _n(3) => _F2], rn, [mid => _randR(nm, 1)], [mid => _randg(nm, 2)];
                      cops=Any[mid => _seeded_cop(nm, 3)], ons)
    end
end

@testset "E₀ is the lowest kept energy" begin
    # the root keeps every product state, out of order
    perm = [5, 2, 1, 3, 4, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    sys = _nl_two(indices(perm)); E = energies(sys); E₀ = minimum(E)
    @test E₀ == E[3] && E₀ < E[1]
    Hd = qt_hamiltonian(sys).data
    @test minimum(diag(Hd)) == 0 && all(>=(0), diag(Hd)) && diag(Hd) ≈ 2π .* (E .- E₀)
    @test qt_hamiltonian(sys; n=2).data ≈ 2π * Diagonal(E[1:2] .- E₀)                  # n: the first n in kept order
    @test minimum(diag(qt_hamiltonian(sys; n=2).data)) > 0
    V = eigenvectors(sys); ψ = qt_ket(sys, (2, 1); basis=:bare)
    @test to_dressed(sys, ψ; n=2).data ≈ V[:, 1:2]' * ψ.data
    @test qt_operator(sys, _n(1); n=2).data ≈ (V' * _nl_host(port_operator(sys, _n(1))) * V)[1:2, 1:2]
    Hb = apply_at(qt_hamiltonian(sys; basis=:bare, batch=true), Matrix{ComplexF64}(I, 16, 16), 0.0)
    @test Hb ≈ 2π * (_nl_host(operator(sys)) - E₀ * I)                                 # the same E₀ in both bases
    @test isapprox(eigvals(Hermitian(Hb)), sort(diag(Hd)); atol=1e-9)
    # a bare solve and a dressed solve of the same ket agree after to_lab and to_dressed, the phase included
    ωd = 2π * (E[1] - E[3]); dr = [_n(1) => (p, t) -> 0.05 * cos(ωd * t)]; tl = [0.0, 2.0]
    solve(H, ψ0) = sesolve(H, ψ0, tl; reltol=1e-10, abstol=1e-12, progress_bar=Val(false)).states[end]
    ψd0 = to_dressed(sys, ψ)
    lab = to_dressed(sys, solve(first(drive_hamiltonian(sys, dr; basis=:bare)), ψ)).data
    @test norm(solve(first(drive_hamiltonian(sys, dr)), ψd0).data - lab) < 1e-7
    for basis in (:dressed, :bare)
        Hi, fr = drive_hamiltonian(sys, dr; basis, frame=:interaction)
        ψl = to_lab(fr, solve(Hi, basis === :bare ? ψ : ψd0), tl[end])
        @test norm((basis === :bare ? to_dressed(sys, ψl) : ψl).data - lab) < 1e-7
    end
    _, frl = drive_liouvillian(sys, Pair[])
    @test minimum(frl.ω) == 0 && frl.ω ≈ 2π .* (E .- E₀)

    # a child of the root kept out of order, in both bases
    s3, mid = _nl_three(indices([4, 1, 3, 6]))
    Em = energies(s3, mid); E₀m = minimum(Em)
    @test E₀m == Em[2]
    @test minimum(diag(qt_hamiltonian(s3, mid).data)) == 0
    _, frm = drive_hamiltonian(s3, [_n(1) => F0], mid; frame=:interaction)
    @test minimum(frm.ω) == 0 && all(>=(0), frm.ω)
    H0m = _nl_host(operator(s3, mid)); x = _nl_vec(12)
    @test apply_at(qt_hamiltonian(s3, mid; basis=:bare), x, 0.0) ≈ 2π * (H0m - E₀m * I) * x
    # n = 1 leaves out the lowest kept state of the child, and the zero stays where it is
    @test qt_hamiltonian(s3, mid; n=1).data ≈ 2π * Diagonal([Em[1] - E₀m]) && Em[1] > E₀m
    @test last(drive_hamiltonian(s3, [_n(1) => F0], mid; n=1, frame=:interaction)).ω ≈ [2π * (Em[1] - E₀m)]
    @test last(drive_liouvillian(s3, [_n(1) => F0], mid; n=1)).ω ≈ [2π * (Em[1] - E₀m)]
    @test last(drive_liouvillian(s3, [_n(1) => F0], mid; n=3)).ω ≈ 2π .* (Em[1:3] .- E₀m)
    _nl_entry_points(s3, mid, _n(1), [(1, 1), (2, 1)])
    if CUDA.functional()
        @test Array(apply_at(qt_hamiltonian(s3, mid; basis=:bare, on=CuArray), CuArray(x), 0.0)) ≈ 2π * (H0m - E₀m * I) * x
    else
        @test_skip "no functional CUDA device"
    end
end

@testset "kept order is only a relabelling" begin
    # mid kept as [4, 1, 3] and as [1, 3, 4]: kept state j of the first is kept state σ[j] of the second
    sa, ma = _nl_three(indices([4, 1, 3]); rootkeep=lowest(6))
    sb, mb = _nl_three(indices([1, 3, 4]); rootkeep=lowest(6))
    σ = [3, 1, 2]
    @test energies(sa, ma) == energies(sb, mb)[σ]
    idx = LinearIndices((3, 3))
    p = vec([idx[σ[a], b] for a in 1:3, b in 1:3])                                   # product state p[k] of sb is k of sa
    @test _nl_host(port_operator(sa, _n(1))) ≈ _nl_host(port_operator(sb, _n(1)))[p, p]
    dr = [_n(1) => F0, _n(3) => _F2]
    Rb = _randR(3, 1); gb = _randg(3, 2); Mb = _seeded_cop(3, 3)
    kw(m, perm) = (jumps=[m => Rb[perm, perm]], dephasing=[m => gb[perm]], c_ops=[m => Mb[perm, perm]])
    ρb = _herm(9; seed=7); ρa = ρb[p, p]
    for frame in (:lab, :interaction)
        La, fra = drive_liouvillian(sa, dr; basis=:bare, frame, kw(ma, σ)...)
        Lb, frb = drive_liouvillian(sb, dr; basis=:bare, frame, kw(mb, 1:3)...)
        frame === :interaction && @test fra.ω ≈ frb.ω[p]
        Wa = reshape(_rhs(La, vec(ρa), 0.7), 9, 9); Wb = reshape(_rhs(Lb, vec(ρb), 0.7), 9, 9)
        @test norm(Wa - Wb[p, p]) <= 1e-11 * norm(Wb)
        if frame === :interaction
            tl = [0.0, 0.15]
            ra = to_lab(fra, _me_tight(La, Qobj(ρa; dims=9), tl), tl[end]).data
            rb = to_lab(frb, _me_tight(Lb, Qobj(ρb; dims=9), tl), tl[end]).data
            @test norm(diag(ra) - diag(rb)[p]) < 1e-9 && norm(ra - rb[p, p]) < 1e-9
            if CUDA.functional()
                Lg = first(drive_liouvillian(sa, dr; basis=:bare, frame, on=CuArray, kw(ma, σ)...))
                @test norm(Array(_rhs(Lg, CuArray(vec(ρa)), 0.7)) - vec(Wb[p, p])) <= 1e-11 * norm(Wb)
            end
        end
    end
end

# `n` belongs to the dressed basis. Every entry point refuses it in the bare basis with one message, and refuses an `n`
# that is not an integer in the dressed basis with an ArgumentError naming `n`. An integer of another type is taken.
@testset "n in the bare basis and n that is not an integer" begin
    sys, mid = _nl_three(indices([4, 1, 3, 6]))
    dr = [_n(1) => F0]; ψ = qt_ket(sys, (1, 1); basis=:bare)
    for node in (sys.root.node, mid), n in (2, 1, 100)
        for c in (() -> qt_hamiltonian(sys, node; basis=:bare, n), () -> qt_operator(sys, _n(1), node; basis=:bare, n),
                  () -> qt_ket(sys, (1, 1), node; basis=:bare, n), () -> qt_ket(sys, [(1, 1)], node; basis=:bare, n),
                  () -> drive_hamiltonian(sys, dr, node; basis=:bare, n), () -> drive_hamiltonian(sys, dr, node; basis=:bare, frame=:interaction, n),
                  () -> drive_hamiltonian(sys, dr, node; basis=:bare, batch=true, n), () -> drive_liouvillian(sys, dr, node; basis=:bare, n))
            @test errmsg(c) == "n = $n applies to the dressed basis, the bare basis keeps every product state of the node"
        end
    end
    for n in (2.0, 2.5, true, 1:2, "2")
        for c in (() -> qt_hamiltonian(sys; n), () -> qt_operator(sys, _n(1); n), () -> qt_ket(sys, (1, 1); n),
                  () -> qt_ket(sys, [(1, 1)]; n), () -> to_dressed(sys, ψ; n), () -> drive_hamiltonian(sys, dr; n),
                  () -> drive_hamiltonian(sys, dr; n, frame=:interaction), () -> drive_liouvillian(sys, dr; n),
                  () -> drive_liouvillian(sys, dr, mid; n, frame=:lab))
            m = errmsg(c)
            @test m isa String && startswith(m, "n must be an integer")
        end
    end
    E = energies(sys); E₀ = minimum(E)
    for n in (Int8(3), UInt(3), big(3), Int32(3))
        @test qt_hamiltonian(sys; n).data == qt_hamiltonian(sys; n=3).data == 2π * Diagonal(E[1:3] .- E₀)
        @test qt_operator(sys, _n(1); n).data == qt_operator(sys, _n(1); n=3).data
        @test to_dressed(sys, ψ; n).data == to_dressed(sys, ψ; n=3).data
        @test last(drive_hamiltonian(sys, dr; n, frame=:interaction)).ω == last(drive_liouvillian(sys, dr; n)).ω == 2π .* (E[1:3] .- E₀)
    end
end

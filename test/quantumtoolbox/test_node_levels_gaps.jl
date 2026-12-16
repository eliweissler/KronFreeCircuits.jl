# Node levels and keep methods, the breadth cases (from the adversary review of Task 5b). Every method and argument form
# at every level, nodes of other systems, a root that is a leaf, every rule on the root, on a leaf child and on an
# internal child at every n, three levels with given systems, solves in the four (basis, frame) combinations, relabelling
# the root's keep, follow from a previous system, n outside the kept states, the device under each rule and an augmented
# child. Uses the helpers of the files before it, test_node_levels.jl included.

const _G_GPU = CUDA.functional()
const _G_MN = KronFreeCircuits.MaterializedNode

# ---- independent dense reference
hostdense(O) = dense_operator(KronFreeCircuits._on_storage(O, Array))
kron_axis(dims, a, M) = foldl(kron, reverse([b == a ? Matrix{ComplexF64}(M) : Matrix{ComplexF64}(I, dims[b], dims[b]) for b in eachindex(dims)]))
lind_lab(H, Cs, ρ) = -im * (H * ρ - ρ * H) + sum(C -> C * ρ * C' - (C' * C * ρ + ρ * C' * C) / 2, Cs; init=zero(ρ))
function lind_int(H, Cs, ρI, Ω, t)
    D = cis.(Ω .* t)
    return D .* lind_lab(H, Cs, conj.(D) .* ρI .* transpose(D)) .* D' + im * (Ω .* ρI - ρI .* transpose(Ω))
end
randherm(N; seed=1) = (r = MersenneTwister(seed); A = randn(r, ComplexF64, N, N); ρ = A * A' + 0.05I; ρ = ρ / tr(ρ); (ρ + ρ') / 2)
randvec(N; seed=1) = (v = randn(MersenneTwister(seed), ComplexF64, N); v / norm(v))
randR(n, seed; s=0.05) = (r = MersenneTwister(seed); R = s .* rand(r, n, n); R[diagind(R)] .= 0; R)
randg(n, seed; s=0.03) = s .* rand(MersenneTwister(seed + 100), n)
randC(n, seed; s=0.2) = s .* randn(MersenneTwister(seed + 200), ComplexF64, n, n)
table_dense(R, g) = (n = length(g); Cs = Matrix{ComplexF64}[];
    for s in 1:n, l in 1:n; l == s && continue; X = zeros(ComplexF64, n, n); X[l, s] = sqrt(R[l, s]); push!(Cs, X); end;
    for l in 1:n; X = zeros(ComplexF64, n, n); X[l, l] = sqrt(2g[l]); push!(Cs, X); end; Cs)
rhs1(L, v, t) = (w = similar(v); L.data(w, v, v, P0, t); w)
_g_ap(H, x, t) = (w = similar(x); H.data(w, x, x, P0, t); w)
_g_emsg(f) = try f(); "NO ERROR" catch e; e isa ArgumentError ? "ArgumentError: " * e.msg : string(typeof(e), ": ", sprint(showerror, e)[1:min(end, 200)]) end
# the dense references of a node: H0 and the port on the product basis, kept vectors and energies as the package reports
function _g_refs(sys, node, key)
    H0 = hostdense(operator(sys, node)); P = hostdense(port_operator(sys, key, node))
    V = Matrix{ComplexF64}(eigenvectors(sys, node)); E = copy(energies(sys, node))
    return H0, P, V, E, minimum(E)
end
# the subsystem frame from the children's kept energies (node children only; `nothing` when an axis is a raw basis)
function ref_bare_frame(sys, node)
    mn = materialized(sys, node)
    all(c -> c isa _G_MN, mn.children) || return nothing
    ωs = [2π .* (c.energies .- minimum(c.energies)) for c in mn.children]
    return vec(broadcast(+, (reshape(ω, ntuple(i -> i == a ? length(ω) : 1, length(ωs))) for (a, ω) in enumerate(ωs))...))
end

const _G_WORST = Dict{String,Float64}()
note!(k, e) = (_G_WORST[k] = max(get(_G_WORST, k, 0.0), e); e)

# Every dressed object of `node` at each n against V† X V in kept order, and every bare object against the dense
# operators of the product basis, single applies. Returns the worst scaled error. `noise` adds tables and c_ops.
function _g_check(sys, node, key; ns=nothing, t=0.7, group="misc", bare=true, on=Array)
    H0, P, V, E, E₀ = _g_refs(sys, node, key)
    N = size(H0, 1); nk = length(E); f = F0(P0, t); dr = [key => F0]
    s = 2π * (norm(H0) + abs(E₀) * sqrt(N) + norm(P))
    w = 0.0
    e!(x) = (w = max(w, x); x)
    e!(norm(V' * H0 * V - Diagonal(E)) / norm(H0))
    for n in (ns === nothing ? (1:nk) : ns)
        Vn = V[:, 1:n]; Hd = Vn' * (H0 - E₀ * I) * Vn; Pd = Vn' * P * Vn
        Hq = qt_hamiltonian(sys, node; n).data; Pq = qt_operator(sys, key, node; n).data
        e!(norm(Hq - 2π * Hd) / s); e!(norm(Pq - Pd) / s)
        Hl, frl = drive_hamiltonian(sys, dr, node; n)
        frl.ω === nothing || e!(Inf)
        e!(norm(Hl(P0, t).data - 2π * (Hd + f * Pd)) / s)
        e!(norm(Hl(P0, t).data - (Hq + 2π * f * Pq)) / s)                       # drive_hamiltonian = qt_hamiltonian + drives
        Hi, fri = drive_hamiltonian(sys, dr, node; n, frame=:interaction)
        e!(norm(fri.ω - 2π .* (E[1:n] .- E₀)) / s)
        D = cis.(fri.ω .* t); x = randvec(n; seed=3)
        HI = D .* (2π * f * Pd) .* D'
        e!(norm(_g_ap(Hi, x, t) - HI * x) / s); e!(norm(Hi(P0, t).data - HI) / s)
        R = randR(n, 1); g = randg(n, 2); C = randC(n, 3); Cs = [table_dense(R, g)..., C]
        H = 2π * (Hd + f * Pd); ρ = randherm(n; seed=7)
        for frame in (:lab, :interaction)
            L, fr = drive_liouvillian(sys, dr, node; n, jumps=R, dephasing=g, c_ops=[C], frame, on)
            L0, fr0 = drive_liouvillian(sys, dr, node; n, frame, on)
            Ω = 2π .* (E[1:n] .- E₀)
            frame === :interaction ? e!(norm(fr.ω - Ω) / s) : (fr.ω === nothing || e!(Inf))
            r = frame === :lab ? lind_lab(H, Cs, ρ) : lind_int(H, Cs, ρ, Ω, t)
            sc = (s + sum(c -> norm(c)^2, Cs) + maximum(abs, Ω)) * norm(ρ)
            e!(norm(Array(rhs1(L, on(vec(ρ)), t)) - vec(r)) / sc)
            Hop = Hl(P0, t).data                                               # the commutator of drive_hamiltonian's operator
            r0 = frame === :lab ? lind_lab(Hop, Matrix{ComplexF64}[], ρ) : lind_int(Hop, Matrix{ComplexF64}[], ρ, Ω, t)
            e!(norm(Array(rhs1(L0, on(vec(ρ)), t)) - vec(r0)) / sc)
        end
    end
    # labels: the dressed state of a product label is the kept state of largest weight, in kept order
    dims = Tuple(materialized(sys, node).dims)
    for p in 1:min(N, 40)
        l = Tuple(CartesianIndices(dims)[p]); wts = abs2.(V[p, :])
        kb = qt_ket(sys, l, node; basis=:bare)
        kb.data == Float64.(1:N .== p) || e!(Inf)
        e!(norm(to_dressed(sys, kb, node).data - V' * kb.data))
        maximum(wts) > 0.6 || continue
        i = argmax(wts)
        qt_ket(sys, l, node).data == Float64.(1:nk .== i) || e!(Inf)
        i > 1 && !occursin("outside the n = $(i - 1) retained", _g_emsg(() -> qt_ket(sys, l, node; n=i - 1))) && e!(Inf)
    end
    if bare
        x = on(randvec(N; seed=4)); xh = Array(x)
        e!(norm(Array(_g_ap(qt_hamiltonian(sys, node; basis=:bare, on), x, t)) - 2π * (H0 - E₀ * I) * xh) / s)
        e!(norm(Array(_g_ap(qt_operator(sys, key, node; basis=:bare, on), x, t)) - P * xh) / s)
        Hb, frb = drive_hamiltonian(sys, dr, node; basis=:bare, on)
        frb.ω === nothing || e!(Inf)
        e!(norm(Array(_g_ap(Hb, x, t)) - 2π * (H0 - E₀ * I + f * P) * xh) / s)
        Hbi, fri = drive_hamiltonian(sys, dr, node; basis=:bare, frame=:interaction, on)
        Ω = fri.ω; Ωr = ref_bare_frame(sys, node)
        Ωr === nothing || e!(norm(Ω - Ωr) / s)
        minimum(Ω) == 0 || e!(Inf)
        D = cis.(Ω .* t); M = 2π * (H0 - E₀ * I + f * P)
        e!(norm(Array(_g_ap(Hbi, x, t)) - (D .* (M - Diagonal(Ω)) .* D') * xh) / (s + maximum(abs, Ω)))
        mn = materialized(sys, node); ρ = randherm(N; seed=7)
        a = findfirst(c -> c isa _G_MN, mn.children)
        for frame in (:lab, :interaction)
            kw = (;); Cs = Matrix{ComplexF64}[]
            if a !== nothing && N <= 40
                na = dims[a]; R = randR(na, 1); g = randg(na, 2); C = randC(na, 3)
                kw = (jumps=[a => R], dephasing=[a => g], c_ops=[node.children[a] => C])
                Cs = [kron_axis(dims, a, X) for X in [table_dense(R, g)..., C]]
            end
            L, fr = drive_liouvillian(sys, dr, node; basis=:bare, frame, on, kw...)
            frame === :interaction ? e!(norm(fr.ω - Ω) / s) : (fr.ω === nothing || e!(Inf))
            r = frame === :lab ? lind_lab(M, Cs, ρ) : lind_int(M, Cs, ρ, Ω, t)
            sc = (s + sum(c -> norm(c)^2, Cs; init=0.0) + maximum(abs, Ω)) * norm(ρ)
            e!(norm(Array(rhs1(L, on(vec(ρ)), t)) - vec(r)) / sc)
        end
    end
    note!(group, w)
    w <= 1e-11 || println("BAD  ", group, "  worst = ", w)
    return w
end

# ---- systems from the fixtures
# root over two transmon leaves (4 × 4 product states by default)
_g_two(keep; k1=lowest(4), k2=lowest(4), ports=[_n(1), _n(2)]) =
    materialize(Node([_tleaf(1, k1), _tleaf(2, k2)]; solver=Dense(), keep, ports), _NL_spec2, _NL_θ2)
# root(mid(l1, l2), l3)
function _g_three(midkeep; l1keep=lowest(3), l2keep=lowest(4), l3keep=lowest(3), rootkeep=lowest(10), θ=_NL_θ3, previous=nothing)
    l1 = _tleaf(1, l1keep); l2 = _tleaf(2, l2keep); l3 = _tleaf(3, l3keep)
    mid = Node([l1, l2]; solver=Dense(), keep=midkeep, ports=[_n(1), _n(2)])
    root = Node([mid, l3]; solver=Dense(), keep=rootkeep, ports=[_n(1), _n(3)])
    sys = materialize(root, _NL_spec3, θ; extra_terms=_NL_pairs3, previous)
    return sys, mid, l3, l1, l2
end

# ---- every public method that takes a node, as (name, thunk), with valid and with bad other arguments
function entry_calls(sys, node, key, label; on=Array)
    N = try prod(materialized(sys, node).dims) catch; 4 end
    dr = [key => F0]
    c = Any[("to_dressed ket", () -> to_dressed(sys, Qobj(zeros(ComplexF64, N); type=Ket(), dims=N), node)),
            ("to_dressed block", () -> to_dressed(sys, Qobj(zeros(ComplexF64, N, 2); type=Operator(), dims=((N,), (2,))), node)),
            ("to_dressed n", () -> to_dressed(sys, Qobj(zeros(ComplexF64, N); type=Ket(), dims=N), node; n=1))]
    for basis in (:dressed, :bare)
        o = basis === :bare ? on : Array
        append!(c, [("qt_hamiltonian $basis", () -> qt_hamiltonian(sys, node; basis, on=o)),
                    ("qt_hamiltonian batch $basis", () -> qt_hamiltonian(sys, node; basis, on=o, batch=true)),
                    ("qt_operator $basis", () -> qt_operator(sys, key, node; basis, on=o)),
                    ("qt_operator joint $basis", () -> qt_operator(sys, [key], node; basis, on=o)),
                    ("qt_ket $basis", () -> qt_ket(sys, label, node; basis, on=o)),
                    ("qt_ket vector $basis", () -> qt_ket(sys, [label], node; basis, on=o)),
                    ("qt_ket no labels $basis", () -> qt_ket(sys, Tuple[], node; basis, on=o))])
        for frame in (:lab, :interaction)
            append!(c, [("drive_hamiltonian $basis $frame", () -> drive_hamiltonian(sys, dr, node; basis, frame, on=o)),
                        ("drive_hamiltonian no drives $basis $frame", () -> drive_hamiltonian(sys, Pair[], node; basis, frame, on=o)),
                        ("drive_liouvillian $basis $frame", () -> drive_liouvillian(sys, dr, node; basis, frame, on=o)),
                        ("drive_liouvillian no drives $basis $frame", () -> drive_liouvillian(sys, Pair[], node; basis, frame, on=o))])
        end
    end
    # another bad argument does not win over the node
    append!(c, [("bad basis", () -> qt_hamiltonian(sys, node; basis=:foo)), ("bad n", () -> qt_hamiltonian(sys, node; n=0)),
                ("bad frame", () -> drive_hamiltonian(sys, dr, node; frame=:foo)), ("bad frame, Liouvillian", () -> drive_liouvillian(sys, dr, node; frame=:foo)),
                ("bad drives", () -> drive_liouvillian(sys, [1, 2], node)), ("bad key", () -> qt_operator(sys, (:nope, nport()), node)),
                ("bad label", () -> qt_ket(sys, (99, 99, 99), node)), ("n in the bare Liouvillian", () -> drive_liouvillian(sys, dr, node; basis=:bare, n=1)),
                ("dressed on the device", () -> qt_hamiltonian(sys, node; on=CuArray))])
    return c
end
const _G_DEEP = _NL_DEEP
const _G_NOT_IN_TREE = "not part of this system's tree"
# every method refuses `node` with an ArgumentError holding `want`
function test_refused(sys, node, key, label; on=Array, want=_G_DEEP)
    for (name, c) in entry_calls(sys, node, key, label; on)
        m = _g_emsg(c)
        occursin(want, m) || println("NOT REFUSED: ", name, " -> ", first(m, 160))
        @test startswith(m, "ArgumentError") && occursin(want, m)
    end
end

_g_se(H, ψ0, tl) = sesolve(H, ψ0, tl; reltol=1e-12, abstol=1e-14, progress_bar=Val(false)).states[end]
_g_me(L, ρ0, tl, c=nothing) = mesolve(L, ρ0, tl, c; reltol=1e-12, abstol=1e-14, progress_bar=Val(false)).states[end]
# Ket solves in the four (basis, frame) combinations against a dense sesolve, each brought to the lab frame with to_lab
# and to the kept basis with to_dressed. The node keeps every product state. The worst difference, phase included.
function ket_solves(sys, node, key; T=1.5, on=Array)
    H0, P, V, E, E₀ = _g_refs(sys, node, key); N = size(H0, 1)
    @assert length(E) == N
    ωd = 2π * (sort(E)[2] - sort(E)[1]); f = (p, t) -> 0.08 * cos(ωd * t) + 0.01
    dr = [key => f]; tl = [0.0, T]
    ψ0 = Qobj(randvec(N; seed=11); type=Ket(), dims=N)
    ref = _g_se(QobjEvo((Qobj(2π * (H0 - E₀ * I); dims=N), (Qobj(2π * P; dims=N), f))), ψ0, tl).data
    ψ0d = on === Array ? ψ0 : Qobj(on(ψ0.data); type=Ket(), dims=N)
    w = norm(Array(_g_se(first(drive_hamiltonian(sys, dr, node; basis=:bare, on)), ψ0d, tl).data) - ref)
    Hi, fr = drive_hamiltonian(sys, dr, node; basis=:bare, frame=:interaction, on)
    bi = to_lab(fr, _g_se(Hi, ψ0d, tl), T)
    w = max(w, norm(Array(bi.data) - ref), norm(to_dressed(sys, bi, node).data - V' * ref))
    d0 = to_dressed(sys, ψ0, node)
    w = max(w, norm(_g_se(first(drive_hamiltonian(sys, dr, node)), d0, tl).data - V' * ref))
    Hdi, frd = drive_hamiltonian(sys, dr, node; frame=:interaction)
    return max(w, norm(to_lab(frd, _g_se(Hdi, d0, tl), T).data - V' * ref))
end
# Density solves in the four combinations with noise against mesolve with dense operators. The noise is one local
# operator and both tables on the first node child, given to the dressed basis as V† C V.
function density_solves(sys, node, key; T=0.3, on=Array)
    H0, P, V, E, E₀ = _g_refs(sys, node, key); N = size(H0, 1)
    @assert length(E) == N
    f = (p, t) -> 0.08 * cos(3t) + 0.01; dr = [key => f]; tl = [0.0, T]
    mn = materialized(sys, node); dims = Tuple(mn.dims); a = findfirst(c -> c isa _G_MN, mn.children)
    na = dims[a]; R = randR(na, 1; s=0.3); g = randg(na, 2; s=0.2); C = randC(na, 3; s=0.4)
    Cs = [kron_axis(dims, a, X) for X in [table_dense(R, g)..., C]]
    ρ0 = Qobj(randherm(N; seed=5); dims=N)
    ref = _g_me(QobjEvo((Qobj(2π * (H0 - E₀ * I); dims=N), (Qobj(2π * P; dims=N), f))), ρ0, tl, [Qobj(c; dims=N) for c in Cs]).data
    w = 0.0
    ρ0d = on === Array ? ρ0 : Qobj(on(ρ0.data); dims=N)
    for frame in (:lab, :interaction)
        L, fr = drive_liouvillian(sys, dr, node; basis=:bare, frame, on, jumps=[a => R], dephasing=[a => g], c_ops=[node.children[a] => C])
        w = max(w, norm(Array(to_lab(fr, _g_me(L, ρ0d, tl), T).data) - ref))
        Ld, frd = drive_liouvillian(sys, dr, node; frame, c_ops=[V' * c * V for c in Cs])
        w = max(w, norm(V * to_lab(frd, _g_me(Ld, Qobj(V' * ρ0.data * V; dims=N), tl), T).data * V' - ref))
    end
    return w
end
_g_rulename(nm) = String(first(split(nm, r"[ (]")))
_g_quietly(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())

const _G_TOL = 1e-11          # single applies, relative to 2π (‖H0‖ + |E₀| √N + ‖P‖) and the like (_g_check)
const _G_STOL = 1e-8          # solves at reltol 1e-12, abstol 1e-14 on both sides

# =====================================================================================================================
# GAP 1. The depth check on every method and every form of its arguments, two and three levels down, on the device,
# with another bad argument beside the node. The committed tests go two levels down with one call per entry point.
# =====================================================================================================================
@testset "GAP 1 every method refuses a node two and three levels down" begin
    l1 = _tleaf(1, lowest(3)); l2 = _tleaf(2, lowest(4)); l3 = _tleaf(3, lowest(3))
    B = Node([l1, l2]; solver=Dense(), keep=indices([4, 1, 3, 6, 2, 5]), ports=[_n(1), _n(2)])
    A = Node([B]; solver=Dense(), keep=indices([3, 1, 2, 5]), ports=[_n(1), _n(2)])            # a chain, one child
    root = Node([A, l3]; solver=Dense(), keep=lowest(8), ports=[_n(1), _n(3)])
    sys = materialize(root, _NL_spec3, _NL_θ3; extra_terms=_NL_pairs3)
    test_refused(sys, B, _n(1), (1, 1))                                                       # two levels down
    test_refused(sys, l1, _n(1), (1,)); test_refused(sys, l2, _n(2), (1,))                    # three levels down
    _G_GPU && test_refused(sys, B, _n(1), (1, 1); on=CuArray)
    # the levels that are taken: the root, a child with one child of its own kept out of order, a leaf child
    @test _g_check(sys, root, _n(1)) <= _G_TOL
    @test _g_check(sys, A, _n(1)) <= _G_TOL
    @test _g_check(sys, l3, _n(3); ns=1:3) <= _G_TOL
    @test qt_hamiltonian(sys, root).data == qt_hamiltonian(sys).data                          # the root passed explicitly
    @test qt_operator(sys, _n(1), root).data == qt_operator(sys, _n(1)).data
    # noise names the direct children of the node passed and nothing deeper
    for (node, kw) in ((root, (c_ops=[B => randC(6, 1)],)), (root, (jumps=[B => randR(6, 1)],)), (root, (dephasing=[l1 => randg(3, 1)],)),
                       (A, (c_ops=[l1 => randC(3, 1)],)), (A, (jumps=[l1 => randR(3, 1)],)))
        @test occursin("is not a child of", _g_emsg(() -> drive_liouvillian(sys, Pair[], node; basis=:bare, kw...)))
    end
    @test first(drive_liouvillian(sys, Pair[], A; basis=:bare, c_ops=[B => randC(6, 1)])) isa QobjEvo
end

# =====================================================================================================================
# GAP 2. A node that is not this system's. A node of another system built the same way, a deepcopy of a child and of
# the root, on every method. Wrapper types have no method. One Node object in two systems is a node of both, and a
# loaded system takes its own nodes only and keeps the kept order.
# =====================================================================================================================
@testset "GAP 2 nodes of another system, copies, wrappers, shared and loaded nodes" begin
    sys, mid, l3, l1, l2 = _g_three(indices([4, 2, 6, 3]); rootkeep=indices([5, 2, 7, 1]), l1keep=indices([3, 1, 2]))
    other, omid, _, ol1 = _g_three(indices([4, 2, 6, 3]); rootkeep=indices([5, 2, 7, 1]), l1keep=indices([3, 1, 2]))
    for node in (omid, other.root.node, ol1, deepcopy(mid), deepcopy(sys.root.node))
        test_refused(sys, node, _n(1), (1, 1); want=_G_NOT_IN_TREE)
    end
    for x in (sys.root, materialized(sys, mid), 1)
        @test_throws MethodError qt_hamiltonian(sys, x)
        @test_throws MethodError drive_liouvillian(sys, Pair[], x)
    end
    # the same Node objects materialized at other parameters: a child of both systems, each with its own objects
    sys2 = materialize(sys.root.node, _NL_spec3, three_transmons_params(g=0.25); extra_terms=_NL_pairs3)
    @test _g_check(sys2, mid, _n(1)) <= _G_TOL && _g_check(sys, mid, _n(1)) <= _G_TOL
    @test !(qt_hamiltonian(sys, mid).data ≈ qt_hamiltonian(sys2, mid).data)
    # a leaf that is a child of the root in one system and two levels down in another
    sysL = materialize(Node([l1, l2]; solver=Dense(), keep=lowest(5), ports=[_n(1)]), _NL_spec2, _NL_θ2)
    @test _g_check(sysL, l1, _n(1); ns=1:3) <= _G_TOL
    @test occursin(_G_DEEP, _g_emsg(() -> qt_hamiltonian(sys, l1)))
    # save and load: new node objects, the same kept order, the same objects
    path = joinpath(mktempdir(), "sys.kfc"); save_system(path, sys); s2 = load_system(path)
    rn2 = s2.root.node; mid2 = rn2.children[1]
    @test energies(s2) == energies(sys) && energies(s2, mid2) == energies(sys, mid) && !issorted(energies(s2, mid2))
    @test occursin(_G_NOT_IN_TREE, _g_emsg(() -> qt_hamiltonian(s2, mid))) && occursin(_G_DEEP, _g_emsg(() -> qt_hamiltonian(s2, mid2.children[1])))
    @test _g_check(s2, rn2, _n(1)) <= _G_TOL && _g_check(s2, mid2, _n(1)) <= _G_TOL
    @test qt_hamiltonian(s2, mid2).data == qt_hamiltonian(sys, mid).data && qt_operator(s2, _n(1)).data ≈ qt_operator(sys, _n(1)).data
end

# =====================================================================================================================
# GAP 3. A root that is a leaf (its bare basis is the raw basis) and a root with a single node child, under keeps that
# are out of order, lack the lowest state or hold one state.
# =====================================================================================================================
@testset "GAP 3 a root that is a leaf, a root with one child" begin
    spec1 = load_spec(fixture("transmon.json")); md = spec1.modes[1].name
    vals = Dict(:E_J => 30.0, :E_C => 1.2, :n_g => 0.25)
    θ1 = NamedTuple{Tuple(spec1.parameters)}(Tuple(vals[p] for p in spec1.parameters))
    for keep in (lowest(5), indices([4, 2, 6]), indices([3]), within(40.0))
        leaf = Node([md => ChargeBasis(8)]; solver=Dense(), keep, ports=[(md, nport())])
        sys = materialize(leaf, spec1, θ1)
        @test _g_check(sys, leaf, (md, nport())) <= _G_TOL
        @test minimum(diag(qt_hamiltonian(sys).data)) == 0
    end
    for keep in (lowest(5), indices([5, 2, 7, 1]), indices([6]))
        l1 = _tleaf(1, lowest(4)); l2 = _tleaf(2, lowest(4))
        mid = Node([l1, l2]; solver=Dense(), keep, ports=[_n(1), _n(2)])
        root = Node([mid]; solver=Dense(), keep=lowest(0), ports=[_n(1)])
        sys = materialize(root, _NL_spec2, _NL_θ2)
        @test _g_check(sys, root, _n(1)) <= _G_TOL && _g_check(sys, mid, _n(1)) <= _G_TOL
        @test occursin(_G_DEEP, _g_emsg(() -> drive_liouvillian(sys, Pair[], l1; basis=:bare)))
    end
end

# =====================================================================================================================
# GAP 4. Every rule on the root with keeps that are out of order, lack the lowest computed state or hold one state,
# and every n from 1 to the kept count in every dressed entry point (the committed tests take n = 2 in three of them).
# _g_check compares each object with V† X V of the first n kept vectors, drive_hamiltonian with qt_hamiltonian plus
# the drive, and drive_liouvillian without noise with the commutator of drive_hamiltonian's operator, in both frames.
# =====================================================================================================================
@testset "GAP 4 every rule on the root, every n, E₀" begin
    Vf = Matrix(eigenvectors(_g_two(lowest(16))))
    rules = [("lowest(6)", lowest(6)), ("lowest(1)", lowest(1)), ("indices without the lowest", indices([7, 3, 5, 2])),
             ("indices of one state", indices([4])), ("indices reversed", indices(collect(9:-1:2))),
             ("connected", connected([2], _n(1), 0.5)), ("connected without the lowest", connected([5, 3], _n(2), 0.3)),
             ("within(30)", within(30.0)), ("within capped", within(30.0; max=3)), ("within(0)", within(0.0)),
             ("follow out of order", follow(Vf[:, [3, 1, 5, 2]])), ("follow without the lowest", follow(Vf[:, [6, 4, 2]])), ("follow one state", follow(Vf[:, [3]]))]
    for (nm, r) in rules
        sys = _g_two(r); E = energies(sys); E₀ = minimum(E); nk = length(E)
        @test _g_check(sys, sys.root.node, _n(1); group="root/" * _g_rulename(nm)) <= _G_TOL
        @test minimum(diag(qt_hamiltonian(sys).data)) == 0
        for n in 1:nk                                                              # the zero does not move with n
            @test diag(qt_hamiltonian(sys; n).data) == 2π .* (E[1:n] .- E₀)
            @test last(drive_hamiltonian(sys, [_n(1) => F0]; n, frame=:interaction)).ω == 2π .* (E[1:n] .- E₀)
            @test last(drive_liouvillian(sys, [_n(1) => F0]; n)).ω == 2π .* (E[1:n] .- E₀)
        end
    end
end

# =====================================================================================================================
# GAP 5. Every rule on a LEAF child of the root (the committed tests put rules on the root and on an internal child).
# node = that leaf, and node = the root above it, whose axis holds the leaf's kept states in kept order.
# =====================================================================================================================
@testset "GAP 5 every rule on a leaf child of the root" begin
    fl = _g_two(lowest(0); k1=lowest(0)); Vl = Matrix(eigenvectors(fl, fl.root.node.children[1]))
    rules = [("lowest(3)", lowest(3)), ("indices without the lowest", indices([4, 2, 3])), ("indices of one state", indices([2])),
             ("indices out of order", indices([3, 1, 4, 2])), ("connected", connected([1], _n(1), 0.05)), ("within(60)", within(60.0)),
             ("follow", follow(Vl[:, [3, 1, 2]])), ("follow without the lowest", follow(Vl[:, [4, 2]]))]
    for (nm, r) in rules
        sys = _g_two(lowest(0); k1=r); rn = sys.root.node; l1, l2 = rn.children; dims = sys.root.dims
        @test _g_check(sys, l1, _n(1); group="leaf child/" * _g_rulename(nm)) <= _G_TOL
        @test _g_check(sys, rn, _n(1); group="root over leaf child/" * _g_rulename(nm), ns=[1, 3, length(energies(sys))]) <= _G_TOL
        # the axis convention, from the leaf's own kept vectors: the root's port and H0
        H1, P1, V1, E1, _ = _g_refs(sys, l1, _n(1)); H2, P2, V2, E2, _ = _g_refs(sys, l2, _n(2))
        A = V1' * P1 * V1; B = V2' * P2 * V2
        @test norm(hostdense(port_operator(sys, _n(1), rn)) - kron_axis(dims, 1, A)) <= 1e-12 * norm(A) * sqrt(dims[2])
        X = hostdense(operator(sys, rn)) - kron_axis(dims, 1, Diagonal(E1)) - kron_axis(dims, 2, Diagonal(E2)) -
            _NL_θ2.g * kron_axis(dims, 1, A) * kron_axis(dims, 2, B)
        @test norm(X - X[1, 1] * I) <= 1e-10 * norm(hostdense(operator(sys, rn)))
    end
end

# =====================================================================================================================
# GAP 6. Every rule on an internal child with node = that child in the dressed basis at every n and in the bare basis
# (the committed tests take node = mid for lowest and one indices keep), and node = the root kept out of order above it.
# =====================================================================================================================
@testset "GAP 6 every rule on an internal child, node the child and node the root" begin
    full = _g_three(lowest(12)); Vf = Matrix(eigenvectors(full[1], full[2]))
    rules = [("lowest(6)", lowest(6)), ("indices without the lowest", indices([4, 2, 6, 3])), ("indices of one state", indices([3])),
             ("indices all, out of order", indices([5, 2, 1, 3, 4, 12, 6, 7, 8, 9, 10, 11])), ("connected", connected([2], _n(1), 0.3)),
             ("within(30)", within(30.0)), ("within capped", within(30.0; max=2)), ("follow", follow(Vf[:, [3, 1, 5, 2]])),
             ("follow without the lowest", follow(Vf[:, [6, 4]]))]
    for (nm, r) in rules
        sys, mid, l3 = _g_three(r; rootkeep=indices([3, 1, 2]))
        @test _g_check(sys, mid, _n(1); group="internal child/" * _g_rulename(nm)) <= _G_TOL
        @test _g_check(sys, sys.root.node, _n(1); group="root over internal child/" * _g_rulename(nm)) <= _G_TOL
        @test minimum(diag(qt_hamiltonian(sys, mid).data)) == 0 && minimum(diag(qt_hamiltonian(sys).data)) == 0
    end
end

# =====================================================================================================================
# GAP 7. Three levels with GivenSystems at both levels, a complex root (a y port in a coupling), rules at each level,
# a mid node that keeps one state. Ports of a transmon and of a given system, tables and c_ops on node and given axes.
# =====================================================================================================================
@testset "GAP 7 three levels with given systems mixed in" begin
    function tree(midkeep; rootkeep=lowest(8))
        l1 = _tleaf(1, indices([2, 1, 3])); l2 = _tleaf(2, lowest(3)); l3 = _tleaf(3, indices([3, 1]))
        ga = _given(:ma, 2, 1); gb = _given(:mb, 3, 2)
        mid = Node([l1, ga, l2]; solver=Dense(), keep=midkeep, ports=[_n(1), _n(2), _gx(:ma)])
        root = Node([gb, mid, l3]; solver=Dense(), keep=rootkeep, ports=[_n(1), _n(3), _gx(:mb)])
        extra = [_NL_pairs3..., Term(Coefficient(0.04), [_fx(:ma), _nl_N3(1)]), Term(Coefficient(0.03), [_fx(:mb), _nl_N3(3)]),
                 Term(Coefficient(0.02), [_fx(:ma), _fy(:mb)])]
        return materialize(root, _NL_spec3, _NL_θ3; extra_terms=extra), mid, l3, l1, ga, gb
    end
    Vf = (f = tree(lowest(0)); Matrix(eigenvectors(f[1], f[2])))
    for (nm, mk, rk) in (("lowest", lowest(5), indices([4, 1, 7, 2, 9])), ("indices", indices([6, 2, 9, 4]), lowest(8)), ("indices of one state", indices([3]), lowest(0)),
                         ("connected", connected([1], _n(1), 0.3), lowest(8)), ("within", within(25.0), lowest(8)), ("follow", follow(Vf[:, [4, 1, 7]]), indices([2, 5, 1])))
        sys, mid, l3, l1, ga, gb = tree(mk; rootkeep=rk); rn = sys.root.node; g = "given mixed/" * _g_rulename(nm)
        nr = length(energies(sys)); nm_ = length(energies(sys, mid))
        @test eltype(eigenvectors(sys)) <: Complex
        @test _g_check(sys, rn, _n(1); group=g, ns=unique([1, 2, nr])) <= _G_TOL
        @test _g_check(sys, rn, _gx(:mb); group=g, ns=[nr]) <= _G_TOL && _g_check(sys, rn, _gx(:ma); group=g, ns=[1]) <= _G_TOL
        @test _g_check(sys, mid, _n(2); group=g, ns=unique([1, nm_])) <= _G_TOL && _g_check(sys, mid, _gx(:ma); group=g, ns=[nm_]) <= _G_TOL
        @test occursin(_G_DEEP, _g_emsg(() -> qt_hamiltonian(sys, l1)))
        @test_throws MethodError qt_hamiltonian(sys, gb)                           # a GivenSystem is not a Node
        if nm == "indices"
            ons = _G_GPU ? (Array, CuArray) : (Array,)
            _check_tables(sys, [_n(1) => F0, _gx(:ma) => _F2], rn, [mid => randR(4, 1), gb => randR(3, 2)], [2 => randg(4, 3), l3 => randg(2, 4)];
                          cops=Any[mid => randC(4, 5), gb => randC(3, 6)], ons)
            _check_tables(sys, [_n(1) => F0, _gx(:ma) => _F2], mid, [l1 => randR(3, 1), ga => randR(2, 2)], [1 => randg(3, 3), 3 => randg(3, 4)];
                          cops=Any[l1 => randC(3, 5), 2 => randC(2, 6)], ons)
            _G_GPU && @test _g_check(sys, rn, _n(1); group="_G_GPU", ns=[3], on=CuArray) <= _G_TOL
            _G_GPU && @test _g_check(sys, mid, _n(2); group="_G_GPU", ns=[2], on=CuArray) <= _G_TOL
        end
    end
end

# =====================================================================================================================
# GAP 8. Solves. A ket and a density with noise in the four (basis, frame) combinations against QuantumToolbox's dense
# solve, brought to one representation with to_lab and to_dressed, the global phase included, with out-of-order keeps
# on the node and on its children (the committed test solves a ket with one out-of-order root at 1e-7). One system on
# the host and the ket on the device. The single applies of GAP 4 to 7 cover every rule and every n.
# =====================================================================================================================
@testset "GAP 8 solves in both bases and frames agree, phase included" begin
    # a ket and a density in the four (basis, frame) combinations, keeps out of order at both levels
    sysA = _g_two(indices(collect(12:-1:1)); k1=indices([3, 1, 4, 2]), k2=indices([2, 4, 1]))
    @test ket_solves(sysA, sysA.root.node, _n(1); T=0.5) < _G_STOL
    @test density_solves(sysA, sysA.root.node, _n(1); T=0.1) < _G_STOL
    if _G_GPU                                                                       # many small steps, so a short one
        @test ket_solves(sysA, sysA.root.node, _n(1); on=CuArray, T=0.1) < _G_STOL
    end
end

# =====================================================================================================================
# GAP 9. Relabelling the keep of the ROOT in the dressed basis (the committed test relabels a child in the bare basis).
# Every dressed object of indices([7, 3, 5, 2]) is the permuted object of indices([2, 3, 5, 7]), tables and c_ops
# permute with it, a solve gives the same populations, and each label names the same state.
# =====================================================================================================================
@testset "GAP 9 relabelling the root's keep permutes every dressed object" begin
    ka = [7, 3, 5, 2]; kb = sort(ka); σ = [findfirst(==(k), kb) for k in ka]          # kept j of a is kept σ[j] of b
    sa = _g_two(indices(ka)); sb = _g_two(indices(kb)); t = 0.7; dr = [_n(1) => F0, _n(2) => _F2]
    @test energies(sa) == energies(sb)[σ] && eigenvectors(sa) == eigenvectors(sb)[:, σ]
    @test qt_hamiltonian(sa).data == qt_hamiltonian(sb).data[σ, σ]
    @test qt_operator(sa, _n(1)).data ≈ qt_operator(sb, _n(1)).data[σ, σ]
    @test first(drive_hamiltonian(sa, dr))(P0, t).data ≈ first(drive_hamiltonian(sb, dr))(P0, t).data[σ, σ]
    @test last(drive_hamiltonian(sa, dr; frame=:interaction)).ω == last(drive_hamiltonian(sb, dr; frame=:interaction)).ω[σ]
    Rb = randR(4, 1; s=0.3); gb = randg(4, 2; s=0.2); Cb = randC(4, 3; s=0.4); ρb = randherm(4; seed=7); ρa = ρb[σ, σ]
    for frame in (:lab, :interaction)
        La, fra = drive_liouvillian(sa, dr; frame, jumps=Rb[σ, σ], dephasing=gb[σ], c_ops=[Cb[σ, σ]])
        Lb, frb = drive_liouvillian(sb, dr; frame, jumps=Rb, dephasing=gb, c_ops=[Cb])
        Wa = reshape(rhs1(La, vec(ρa), t), 4, 4); Wb = reshape(rhs1(Lb, vec(ρb), t), 4, 4)
        @test norm(Wa - Wb[σ, σ]) <= 1e-12 * norm(Wb)
        ra = to_lab(fra, _g_me(La, Qobj(ρa; dims=4), [0.0, 0.5]), 0.5).data; rb = to_lab(frb, _g_me(Lb, Qobj(ρb; dims=4), [0.0, 0.5]), 0.5).data
        @test norm(diag(ra) - diag(rb)[σ]) < 1e-10 && norm(ra - rb[σ, σ]) < 1e-10
    end
    _g_quietly() do
        for l in Iterators.product(1:4, 1:4)
            ia = dressed_index(sa, sa.root.node, l); ib = dressed_index(sb, sb.root.node, l)
            @test (ia === nothing) == (ib === nothing)
            ia === nothing && continue
            @test σ[ia] == ib && qt_ket(sa, l).data == qt_ket(sb, l).data[σ]
            @test qt_ket(sa, [l, l]).data == qt_ket(sb, [l, l]).data[σ, :]
        end
    end
end

# =====================================================================================================================
# GAP 10. Follow with a previous system (the committed tests give follow an explicit reference). The same Node objects
# are given follow rules and materialized at shifted parameters from the previous system. The kept order is the
# reference's, out of order at both levels, and the previous system still gives its own objects.
# =====================================================================================================================
@testset "GAP 10 follow from a previous system" begin
    sys0, mid, l3, l1, l2 = _g_three(indices([4, 1, 3, 6]); rootkeep=indices([5, 2, 7, 1]))
    root = sys0.root.node
    mid.keep = follow(); root.keep = follow(); l1.keep = follow()
    sys1 = materialize(root, _NL_spec3, merge(_NL_θ3, (E_J1=30.4, n_g2=0.03)); extra_terms=_NL_pairs3, previous=sys0)
    @test materialized(sys1, mid).kept == [4, 1, 3, 6] && materialized(sys1, root).kept == [5, 2, 7, 1]
    @test !issorted(energies(sys1)) && !issorted(energies(sys1, mid))
    @test _g_check(sys1, root, _n(1); group="follow from previous") <= _G_TOL && _g_check(sys1, mid, _n(1); group="follow from previous") <= _G_TOL
    @test _g_check(sys0, root, _n(1)) <= _G_TOL && _g_check(sys0, mid, _n(1)) <= _G_TOL
    @test occursin(_G_DEEP, _g_emsg(() -> qt_hamiltonian(sys1, l1))) && occursin(_G_DEEP, _g_emsg(() -> qt_hamiltonian(sys0, l1)))
end

# =====================================================================================================================
# GAP 11. n out of range in every dressed entry point (zero, negative, above the kept count), with an out-of-order keep.
# =====================================================================================================================
@testset "GAP 11 n outside the kept states is refused by every dressed entry point" begin
    sys = _g_two(indices([7, 3, 5, 2])); dr = [_n(1) => F0]; ψ = qt_ket(sys, (1, 1); basis=:bare)
    for n in (0, -1, 5, 100)
        for c in (() -> qt_hamiltonian(sys; n), () -> qt_operator(sys, _n(1); n), () -> _g_quietly(() -> qt_ket(sys, (1, 1); n)), () -> to_dressed(sys, ψ; n),
                  () -> drive_hamiltonian(sys, dr; n), () -> drive_hamiltonian(sys, dr; n, frame=:interaction),
                  () -> drive_liouvillian(sys, dr; n), () -> drive_liouvillian(sys, dr; n, frame=:lab))
            @test occursin("n = $n is outside 1:4, the kept states of the node", _g_emsg(c))
        end
        @test occursin("applies to the dressed basis", _g_emsg(() -> drive_liouvillian(sys, dr; n, basis=:bare)))
    end
end

# =====================================================================================================================
# GAP 12. The device under each rule, on the root and on an internal child, every object of _g_check once.
# =====================================================================================================================
@testset "GAP 12 the device under each rule" begin
    if _G_GPU
        Vf = Matrix(eigenvectors(_g_two(lowest(16))))
        for (nm, r) in (("indices", indices([7, 3, 5, 2])), ("connected", connected([5, 3], _n(2), 0.3)), ("within", within(30.0)), ("follow", follow(Vf[:, [6, 4, 2]])), ("lowest", lowest(5)))
            sys = _g_two(r; k1=indices([3, 1, 4, 2]))
            @test _g_check(sys, sys.root.node, _n(1); group="_G_GPU root/" * nm, on=CuArray, ns=[1, length(energies(sys))]) <= _G_TOL
        end
        fm = _g_three(lowest(12)); Vm = Matrix(eigenvectors(fm[1], fm[2]))
        for (nm, r) in (("indices", indices([4, 2, 6, 3])), ("connected", connected([2], _n(1), 0.3)), ("within", within(30.0)), ("follow", follow(Vm[:, [6, 4, 1]])), ("lowest", lowest(5)))
            sys, mid = _g_three(r; rootkeep=indices([3, 1, 2, 5]))
            @test _g_check(sys, mid, _n(1); group="_G_GPU internal child/" * nm, on=CuArray, ns=[length(energies(sys, mid))]) <= _G_TOL
            @test _g_check(sys, sys.root.node, _n(1); group="_G_GPU root over internal child/" * nm, on=CuArray, ns=[2, 4]) <= _G_TOL
        end
    else
        @test_skip "no functional CUDA device"
    end
end

# =====================================================================================================================
# GAP 13. An augmented child of the root is a direct child. Its dressed objects are those of its stored states and its
# bare basis is refused with the error of the augmentation, on every bare entry point.
# =====================================================================================================================
@testset "GAP 13 an augmented child of the root" begin
    l1 = _tleaf(1, lowest(3)); l2 = _tleaf(2, lowest(4)); l3 = _tleaf(3, lowest(3))
    mid = Node([l1, l2]; solver=Dense(), keep=lowest(4), ports=[_n(1), _n(2)])
    root = Node([mid, l3]; solver=Dense(), keep=lowest(8), ports=[_n(1), _n(3)])
    terms = vcat(circuit_terms(_NL_spec3), _NL_pairs3)
    plain = materialize(root, _NL_spec3, _NL_θ3; extra_terms=_NL_pairs3)
    bm = KronFreeCircuits.bare_child(root, terms, _NL_θ3, mid)
    aug = KronFreeCircuits.augment(root, terms, _NL_θ3, mid, bm, Matrix{ComplexF64}(bm.vectors), KronFreeCircuits.UnionReport(["bare"], [4], [0]))
    sys = _g_quietly(() -> materialize(root, _NL_spec3, _NL_θ3; extra_terms=_NL_pairs3, augmented=[aug]))
    E = energies(sys, mid); V = Matrix{ComplexF64}(eigenvectors(sys, mid)); dr = [_n(1) => F0]
    H0 = hostdense(operator(plain, mid)); P = hostdense(port_operator(plain, _n(1), mid))      # the product basis, from the plain system
    @test size(V) == (12, 4) && norm(V' * H0 * V - Diagonal(E)) <= 1e-9 * norm(H0)
    @test qt_hamiltonian(sys, mid).data ≈ 2π * Diagonal(E .- minimum(E))
    @test norm(qt_operator(sys, _n(1), mid).data - V' * P * V) <= 1e-9 * norm(P)
    ψ = Qobj(randvec(12; seed=1); type=Ket(), dims=12)
    @test to_dressed(sys, ψ, mid).data ≈ V' * ψ.data
    @test size(first(drive_liouvillian(sys, dr, mid))) == (16, 16)
    for c in (() -> qt_hamiltonian(sys, mid; basis=:bare), () -> qt_operator(sys, _n(1), mid; basis=:bare), () -> drive_hamiltonian(sys, dr, mid; basis=:bare),
              () -> drive_hamiltonian(sys, dr, mid; basis=:bare, frame=:interaction), () -> drive_liouvillian(sys, dr, mid; basis=:bare))
        @test occursin("is augmented", _g_emsg(c))
    end
    @test _g_check(sys, root, _n(1); group="root over an augmented child") <= _G_TOL
    @test occursin(_G_DEEP, _g_emsg(() -> qt_hamiltonian(sys, l1)))
end


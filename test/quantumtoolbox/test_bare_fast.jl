# ---- kernels=:fast of the bare drive_liouvillian. The fast object takes a local operator `child => M` by the exact
#      zeros of M in double precision. A diagonal one goes into the damping table (complex with phases), one with a single
#      entry off the diagonal into the rate table, one with few bands into the one-pass dissipator, every other one is
#      two products with K_a = Σ M†M summed per axis.
#      Every check compares :fast with the dense Lindblad equation first and with :reference second. Uses the helpers of
#      test_bare_liouvillian.jl. The cases marked slow run with KRONFREE_SLOW_TESTS=1.

const _SLOW_FAST = get(ENV, "KRONFREE_SLOW_TESTS", "0") == "1"
const _FAST_WORST = Ref(0.0)          # the largest ‖fast − dense‖ / (size of the terms) seen, printed at the end

# What the fast object holds, (dense local operators, axes with a K product, the table's damping type or nothing), and
# the number of operators in the one-pass dissipator as a fourth entry when there are any. A diagonal K_a is table data.
# No local operator and no table is left to the reference.
function _fast_parts(L)
    F = L.data.op
    @test F isa QTExt.BareFast && !any(C -> C isa Union{QTExt.LocalCollapse,QTExt.TableCollapse}, F.ref.cops)
    parts = (F.ndense, F.nK, F.tab[8] == 0 ? nothing : eltype(F.tab[6]))
    return F.nbanded == 0 ? parts : (parts..., F.nbanded)
end
_anti(d) = reverse(Matrix(Diagonal(d)); dims=1)                       # dense (n bands), its M†M exactly diagonal
_E(n, l, s, c=1.0) = (M = zeros(ComplexF64, n, n); M[l, s] = c; M)
_fast_msg(f) = try f(); "ACCEPTED" catch e; sprint(showerror, e) end
_dense_H(sys, drives, node, t, p) = Matrix(dense_bare_hamiltonian(sys, drives, node)(p, t).data)
# the dense collapse operators of the keywords, the c_ops (or `ref` in their place) and the tables, one per entry
_fast_cops(sys, node, kw; ref=something(get(kw, :c_ops, nothing), ())) =
    [[_dense_cop(sys, node, c) for c in ref]..., _tables_dense(sys, node, get(kw, :jumps, nothing), get(kw, :dephasing, nothing))...]
_fast_rhs(H, Cs, ρ, Ω, t) = isempty(Ω) ? _lindblad(H, Cs, ρ) : _lindblad(H, Cs, ρ, Ω, t)
# the size of the terms of one application and the tolerance, with the rounding of Ω t at large t
_fast_size(H, Cs, Ω, ρ) = (norm(H) + sum(C -> norm(C)^2, Cs; init=0.0) + maximum(abs, Ω; init=0.0)) * norm(ρ)
# Against the dense equation. A phase of size max|Ω| |t| is known to about eps max|Ω| |t|, and it enters every term of
# size s once in D and once in D†. The dense oracle forms cis(Ω t) on its own, so the bound grows with t as the
# oracle's own error does. :fast and :reference read the same phase vector and ρr, and the frame term of either is the
# other's to a few eps of s at any t, so they are compared at 1e-12 s for every t.
_fast_tol(s, Ω, t) = 1e-13 * s + 4eps() * maximum(abs, Ω; init=0.0) * abs(t) * s

# One application in both frames at each t on each device. `e` is the size of the energies as given when it exceeds
# that of H, whose E₀ is taken off (2π Σ max|E| over the children for an offset of 1e6 GHz). Against the dense equation, then :reference (`ref`), the
# output Hermitian to the bit with zero trace, the 7-argument call, and only the Hermitian part of a general input read.
function _check_fast(sys, drives, node, kw; ts=(0.0, -2.1, 1e5), ons=_DEVICES, want=nothing, ref=true,
                     Cs=_fast_cops(sys, node, kw), frames=(:lab, :interaction), e=0.0)
    N = prod(materialized(sys, node).dims)
    for on in ons, frame in frames
        Lr = ref ? first(drive_liouvillian(sys, drives, node; basis=:bare, frame, on, kw...)) : nothing
        Lf, fr = drive_liouvillian(sys, drives, node; basis=:bare, frame, on, kernels=:fast, kw...)
        parts = _fast_parts(Lf)
        want === nothing || @test parts == want
        Ω = frame === :lab ? Float64[] : fr.ω
        for t in ts
            ρ = _herm(N; seed=7); H = _dense_bare_H(sys, drives, node, t)
            r = _fast_rhs(H, Cs, ρ, Ω, t); s = _fast_size(H, Cs, Ω, ρ) + e * norm(ρ); tol = _fast_tol(s, Ω, t)
            v = on(vec(ρ)); W = reshape(Array(_rhs(Lf, v, t)), N, N)
            _FAST_WORST[] = max(_FAST_WORST[], norm(W - r) / s)
            w0 = _herm(N; seed=8); w7 = on(vec(w0)); Lf.data(w7, v, v, P0, t, 0.3, -0.7); W7 = reshape(Array(w7), N, N)
            Wr = ref ? reshape(Array(_rhs(Lr, v, t)), N, N) : W
            oks = (norm(W - r) <= tol, W == W', abs(tr(W)) <= 1e-13 * s, norm(W - Wr) <= 1e-12 * s, W7 == W7',
                   norm(W7 - (0.3 * r - 0.7 * w0)) <= tol + 1e-13 * norm(w0))
            @test oks[1]                                    # each condition its own test, named on failure below
            @test oks[2]
            @test oks[3]
            ref && @test oks[4]
            @test oks[5]
            @test oks[6]
            all(oks) || @info "_check_fast failed" dims = materialized(sys, node).dims on frame t kernels = :fast kw = keys(kw) oks norm_W_minus_Wt = norm(W - W') dense_over_s = norm(W - r) / s tol_over_s = tol / s ref_over_s = norm(W - Wr) / s norm_W7_minus_W7t = norm(W7 - W7') seven_over_s = norm(W7 - (0.3 * r - 0.7 * w0)) / s
            X = ρ + _antiherm(N, 0.3; seed=32)
            @test Array(_rhs(Lf, on(vec(X)), t)) == Array(_rhs(Lf, on(vec((X + X') / 2)), t))
        end
    end
    return nothing
end

# Every route and every boundary between routes, one operator on the middle child. A zero of either sign is a zero,
# anything else (a subnormal, 1e-300) is an entry. A table that comes out exactly zero (a multiple of the identity, the
# zero matrix, a jump whose rate underflows) is left out.
@testset "bare kernels=:fast: every route of a local operator and its boundaries" begin
    sys, nm, ch = _gnode([3, 4, 2]); node = sys.root.node; dr = [_gx(nm[1]) => F0, _gy(nm[2]) => _F2]
    rng = MersenneTwister(11); E(l, s, c) = _E(4, l, s, c); dg = [0.3, 0.2, 0.5, 0.1]
    tab(T) = (0, 0, T); dense = (1, 1, nothing); dtab = (1, 0, Float64); none = (0, 0, nothing)   # dtab, its M†M diagonal
    band = (0, 0, nothing, 1)
    cases = Any[
        ("diagonal with phases", Matrix(Diagonal(randn(rng, ComplexF64, 4))), tab(ComplexF64)),
        ("diagonal, real, with zeros and a negative entry", Matrix(Diagonal([0.0, 0.4, 0.0, -0.7])), tab(Float64)),
        ("diagonal, imaginary entries", Matrix(Diagonal([0.0, 0.4im, 0.0, -0.7])), tab(ComplexF64)),
        ("pure phases", Matrix(Diagonal(cis.([0.1, 0.7, 2.0, -1.0]))), tab(ComplexF64)),
        ("a real multiple of the identity", Matrix(0.8I, 4, 4), none),
        ("a complex multiple of the identity", Matrix((0.3 - 0.9im) * I, 4, 4), none),
        ("the zero matrix", zeros(4, 4), none),
        ("one entry on the diagonal, complex", E(4, 4, 0.6 - 0.3im), tab(Float64)),
        ("one entry off the diagonal, real", E(1, 3, 0.6), tab(Float64)),
        ("one entry off the diagonal, complex", E(3, 1, 0.4 - 0.2im), tab(Float64)),
        ("one entry off the diagonal, imaginary", E(4, 1, 0.5im), tab(Float64)),
        ("two entries off the diagonal", E(1, 3, 0.6) + E(2, 4, 0.3), band),
        ("an entry and its transpose", E(1, 3, 0.6) + E(3, 1, 0.3im), band),
        ("an entry off the diagonal and one on it", E(1, 3, 0.6) + E(3, 3, 0.3im), band),
        ("full, not Hermitian", 0.3 * randn(rng, ComplexF64, 4, 4), dense),
        ("the lowering operator", 0.3 * _lower(4), band), ("antidiagonal, M†M diagonal", _anti([0.3, 0.2im, 0.5, 0.1]), dtab),
        ("a diagonal with -0.0 off it", (M = Matrix(Diagonal(dg)); M[1, 2] = -0.0; M[3, 1] = -0.0; M), tab(Float64)),
        ("a diagonal with complex(-0.0, -0.0) off it", (M = ComplexF64.(Diagonal(dg)); M[1, 2] = complex(-0.0, -0.0); M), tab(Float64)),
        ("a diagonal with a subnormal off it", (M = Matrix(Diagonal(dg)); M[1, 2] = 5e-324; M), dtab),
        ("a diagonal with 1e-300 off it", (M = Matrix(Diagonal(dg)); M[4, 2] = 1e-300; M), dense),
        ("a single subnormal entry, a rate that underflows", E(1, 2, 5e-324), none),
        ("a single entry of 1e-300i, a rate that underflows", E(3, 2, 1e-300im), none),
        ("a single entry and a subnormal second one", E(1, 3, 0.6) + E(2, 4, 5e-324), dtab),
        ("a single entry with -0.0 elsewhere", (M = E(1, 3, 0.6); M[2, 4] = -0.0; M[2, 2] = -0.0; M), tab(Float64)),
        ("a diagonal after an exact cancellation", (X = randn(rng, 4, 4); Matrix(Diagonal(dg)) + (X - X)), tab(Float64)),
        ("a diagonal after an inexact one", (Q = Matrix(qr(randn(rng, 4, 4)).Q); Q' * (Q * Diagonal(dg) * Q') * Q), dense),
    ]
    boundary = Set(["a diagonal with -0.0 off it", "a diagonal with complex(-0.0, -0.0) off it", "a diagonal with a subnormal off it",
                    "a diagonal with 1e-300 off it", "a single subnormal entry, a rate that underflows",
                    "a single entry of 1e-300i, a rate that underflows", "a single entry and a subnormal second one",
                    "a single entry with -0.0 elsewhere", "a diagonal after an exact cancellation", "a diagonal after an inexact one"])
    for (label, M, want) in cases
        @testset "$label" begin                                           # the boundaries on the host
            _check_fast(sys, dr, node, (; c_ops=[2 => M]); want, ons=label in boundary ? (Array,) : _DEVICES)
        end
    end
    # c·1 and the zero matrix add exactly nothing, also for c = 1e8
    v = vec(_herm(24; seed=7)); w0 = _rhs(first(drive_liouvillian(sys, dr; basis=:bare, kernels=:fast)), v, 0.7)
    for M in (Matrix((0.3 - 0.9im) * I, 4, 4), Matrix(1e8 * I, 4, 4), zeros(4, 4))
        @test _rhs(first(drive_liouvillian(sys, dr; basis=:bare, kernels=:fast, c_ops=[2 => M])), v, 0.7) == w0
    end
    # tables alone, in the out kernel, are the reference's table to rounding
    kw = (; jumps=[2 => _randR(4, 2)], dephasing=[ch[1] => _randg(3, 1)])
    wt = _rhs(first(drive_liouvillian(sys, dr; basis=:bare, kernels=:fast, kw...)), v, 0.7)
    @test norm(wt - _rhs(first(drive_liouvillian(sys, dr; basis=:bare, kw...)), v, 0.7)) <= 1e-14 * norm(wt)
    # what is kept. Only the axes with table data have a table, and without a dense local operator or a complex
    # KronFreeOperator there is no scratch for one
    F = first(drive_liouvillian(sys, dr; basis=:bare, kernels=:fast, c_ops=Any[2 => E(1, 3, 0.6), 2 => Matrix(Diagonal(dg))])).data.op
    @test isempty(F.ref.cops) && Array(F.tab[4])[[1, 3]] == [0, 0] && Array(F.tab[5])[[1, 3]] == [0, 0] && Array(F.tab[4])[2] > 0
    @test size(F.ref.cx) == (0, 0) && F.ndense == 0 && F.nK == 0 && isempty(F.noise)
    F = first(drive_liouvillian(sys, dr; basis=:bare, kernels=:fast, c_ops=Any[2 => E(1, 3, 0.6), 3 => 0.3 * randn(rng, ComplexF64, 2, 2)])).data.op
    @test size(F.S1) == (24, 24) && size(F.ref.cx) == (0, 0) && size(F.ref.yc) == (0, 0)
end

# ---- The products without the core mul!. Off the host every factor is a fiber kernel, whatever its size, on
#      the host every factor is a gemm (axis 1 from the left, the others from the right).

# n = 32 and 33 on the first axis, in the middle and last (the fiber kernel once stopped at 32 levels), each against
# the dense equation on both devices. The adjoint pass of the gemm route is there on the host only.
@testset "bare kernels=:fast: 32 and 33 levels, where the fiber kernel once stopped" begin
    rng = MersenneTwister(41)
    for ns in ([32, 3], [33, 3], [3, 32, 2], [3, 33, 2], [3, 33])
        sys, nm, ch = _gnode(ns); node = sys.root.node; dr = [_gx(nm[1]) => F0, _gy(nm[end]) => _F2]
        big = findfirst(>(30), ns)
        kw = (; c_ops=Any[big => 0.05 * randn(rng, ComplexF64, ns[big], ns[big]), big => _E(ns[big], 2, 5, 0.3 - 0.1im),
                          length(ns) => 0.2 * randn(rng, ComplexF64, ns[end], ns[end])], dephasing=[1 => _randg(ns[1], 3)])
        _check_fast(sys, dr, node, kw; ts=(0.7, 1e5))
        for on in _DEVICES
            F = first(drive_liouvillian(sys, dr; basis=:bare, on, kernels=:fast, kw...)).data.op
            @test any(s -> s.kind == 2, F.noise) == (on === Array)
        end
    end
end

# Every arrangement of a term's axes on the host (axis 1 alone, axis 1 with others, others only) and real and complex
# factors on one term (y on the first child, x on the last)
@testset "bare kernels=:fast: term shapes and mixed factors" begin
    sys, nm, ch = _gnode([3, 4, 2]); node = sys.root.node; dr = [_gx(nm[1]) => F0, _gy(nm[2]) => _F2, _gx(nm[3]) => _F2]
    kw = (; c_ops=Any[2 => 0.3 * randn(MersenneTwister(5), ComplexF64, 4, 4)])
    _check_fast(sys, dr, node, kw; ts=(0.0, 0.7, -2.1))
    for on in _DEVICES
        F = first(drive_liouvillian(sys, dr; basis=:bare, on, kernels=:fast, kw...)).data.op
        @test any(s -> s.kind == 2, F.H0) == (on === Array)          # y ⊗ x on axes 1 and 3 takes an adjoint pass on the host
        mul = [s for s in F.H0 if s.kind == 1]                       # x real, y complex
        @test any(s -> !isempty(s.Gr), mul) && any(s -> isempty(s.Gr), mul)
    end
end

# ---- An operator as given whose imaginary parts are at most eps² max|M| is stored real, on both paths. Just
#      under the threshold it is real and its tiny imaginary part is dropped, just over it stays complex. K = M†M is
#      formed from M as stored and is real exactly when its imaginary parts are all zero, so a real M gives a real K
#      and a purely imaginary M (complex) a real K as well. Against the dense equation (with M as given), both devices.
@testset "bare kernels=:fast: real factors at the eps² threshold, K exactly real" begin
    sys, nm, ch = _gnode([3, 4]); node = sys.root.node; dr = [_gx(nm[1]) => F0, _gy(nm[2]) => _F2]
    A = clamp.(0.3 * randn(MersenneTwister(13), 4, 4), -0.8, 0.8); A[2, 3] = 0.9    # max|M| = 0.9 exactly
    th = eps(Float64)^2 * 0.9
    cases = Any[(complex.(A, 0.0), true, true), (complex.(A, -0.0), true, true), (A, true, true), (im * A, false, true)]
    for (δ, real) in ((5e-324, true), (0.5th, true), (th, true), (2th, false), (prevfloat(th), true), (nextfloat(th) * (1 + 1e-12), false))
        M = complex.(A); M[1, 4] += im * δ; M[4, 1] -= im * δ / 2
        push!(cases, (M, real, real))
    end
    for (M, mreal, kreal) in cases
        kw = (; c_ops=Any[2 => M])
        _check_fast(sys, dr, node, kw; ts=(0.7,))
        for on in _DEVICES
            F = first(drive_liouvillian(sys, dr; basis=:bare, on, kernels=:fast, kw...)).data.op
            st = first(F.noise); sk = last(F.noise)                     # the first product of M, the product of K
            @test F.nK == 1 && sk.kind == 1
            @test isempty(st.Gr) == !mreal && iszero(imag(Array(st.G))) == mreal
            @test isempty(sk.Gr) == !kreal && iszero(imag(Array(sk.G))) == kreal
        end
    end
    # real and complex factors on one node, x real, y complex, and the complex dense operator on the same axis as a real one
    kw = (; c_ops=Any[1 => complex.(0.2 * randn(MersenneTwister(3), 3, 3)), 2 => 0.2 * randn(MersenneTwister(4), ComplexF64, 4, 4)])
    _check_fast(sys, dr, node, kw; ts=(0.7, 1e5))
end

# A diagonal local M under the threshold is stored real, so its damping table is real. Over the threshold the table
# stays complex. (A single entry gives a real rate table whatever its phase, so it cannot show the rule here.)
@testset "bare kernels=:fast: a local operator under the threshold is real on every route" begin
    sys, nm, ch = _gnode([3, 4]); node = sys.root.node; dr = [_gx(nm[1]) => F0, _gy(nm[2]) => _F2]
    for (M, T) in ((Matrix(Diagonal(ComplexF64[0.3, 0.3 + 1e-40im, 0.2, 0.5])), Float64),
                   (Matrix(Diagonal(ComplexF64[0.3, 0.3 + 1e-20im, 0.2, 0.5])), ComplexF64))
        kw = (; c_ops=Any[2 => M])
        _check_fast(sys, dr, node, kw; ts=(0.7,), want=(0, 0, T))
    end
end

# The table and the separable diagonal of H0 are applied in the out kernel. With H0 stored as global bands (raw axes)
# the commutator is the reference's and r is the frame alone, with a fast H0 and a drive on a raw axis it is shared.
# Each with noise and without (a KronFreeOperator on raw axes, which take no local operator), in both frames on both
# devices.
@testset "bare kernels=:fast: the fused out kernel with and without the folded diagonal" begin
    spec2 = load_spec(fixture("two_transmons.json")); θ2 = two_transmons_params(g=0.3)
    cl = materialize(Node([:phi_1 => ChargeBasis(5), :phi_2 => ChargeBasis(4)]; solver=Dense(), keep=lowest(10)), spec2, θ2)
    lb = Node([:phi_1 => PeriodicGrid(16)]; solver=Dense(), keep=lowest(4), ports=[_n(1)])
    mx = materialize(Node([lb, :phi_2 => PeriodicGrid(16)]; solver=Dense(), keep=lowest(10)), spec2, θ2)
    dr = [_n(1) => F0, _n(2) => _F2]
    for (label, sys, noise, h0, d1) in (
            ("H0 and drives as global bands", cl, (; c_ops=Any[port_operator(cl, _n(1)), (port_operator(cl, _n(2)), 0.3im)]), false, false),
            ("a fast H0, a drive on a raw axis", mx,
             (; c_ops=Any[1 => Matrix(Diagonal(cis.(0.2 .* (1:4)))), 1 => _E(4, 1, 3, 0.3 - 0.1im), 1 => 0.1 * randn(MersenneTwister(9), ComplexF64, 4, 4),
                          (port_operator(mx, _n(2)), 0.2)], dephasing=[1 => _randg(4, 4)]), true, true))
        node = sys.root.node
        @testset "$label" begin
            for kw in ((;), noise)
                _check_fast(sys, dr, node, kw; ts=(0.7, 1e5))
                F = first(drive_liouvillian(sys, dr; basis=:bare, kernels=:fast, kw...)).data.op
                @test (F.H0 !== nothing) == h0 && (F.drives[1] !== nothing) == d1 && F.drives[2] === nothing
                @test F.tab[8] == (h0 && !isempty(kw) ? 2 : 0) && length(F.ref.cops) == (h0 && !isempty(kw) ? 1 : 0)
                @test F.nbanded == (h0 || isempty(kw) ? 0 : 2)          # the charges on raw charge axes are diagonal
                Fl = first(drive_liouvillian(sys, dr; basis=:bare, frame=:lab, kernels=:fast, kw...)).data.op
                @test length(F.r) == prod(materialized(sys, node).dims) && length(Fl.r) == (h0 ? length(F.r) : 0)   # the frame, H0
            end
        end
    end
end

# A node of real arithmetic whose local operators all become table data keeps no scratch for complex products (yc and
# cx 0×0), and its equation is right
@testset "bare kernels=:fast: a real node with table data only" begin
    sys = SYSTEMS[1][2]; node = sys.root.node; dr = _BARE_DRIVES(sys)
    kw = (; c_ops=Any[1 => Matrix(Diagonal(cis.(0.3 .* (1:6)))), 2 => _E(6, 1, 4, 0.3 - 0.2im), 2 => Matrix(Diagonal(0.1:0.1:0.6))],
          dephasing=[1 => _randg(6, 2)])
    F = first(drive_liouvillian(sys, dr; basis=:bare, kernels=:fast, kw...)).data.op
    @test eltype(F.ref.H0) <: Real && size(F.ref.yc) == (0, 0) && size(F.ref.cx) == (0, 0)
    _check_fast(sys, dr, node, kw; ts=(0.7, 1e5), want=(0, 0, ComplexF64))
end

# ---- Sizes, shapes, values and inputs at the edges. The first part runs in the default tier, the rest behind
#      KRONFREE_SLOW_TESTS=1 further down.

# A node of given children with terms [(coefficient, [(axis, port), ...]), ...] and extra ports per child. The suite's
# `_gnode` has its terms fixed. `_adv_terms` are its terms, with a term on the single child of a one-child node.
function _gnode_terms(ns, terms; seed=0, energies=nothing, extra=nothing)
    names = [Symbol("m", k) for k in eachindex(ns)]
    ch = map(eachindex(ns)) do k
        g = energies === nothing ? _given(names[k], ns[k], seed + k) : _given(names[k], ns[k], seed + k; energies=energies[k])
        extra === nothing ? g : GivenSystem(names[k]; energies=g.energies, operators=merge(Dict{Symbol,Any}(g.operators), extra[k]))
    end
    T = [Term(Coefficient(c), [Factor(names[a], Port(p, 0)) for (a, p) in fs]) for (c, fs) in terms]
    return materialize(Node(ch; solver=Dense(), keep=lowest(prod(ns))), T, (;)), names, ch
end
function _adv_terms(ns; g=0.07)
    terms = Any[(g * (1 + 0.3k), [(k, :x), (k + 1, :x)]) for k in 1:length(ns)-1]
    length(ns) >= 3 && push!(terms, (0.5g, [(1, :y), (length(ns), :x)]))
    length(ns) == 1 && push!(terms, (0.01, [(1, :num)]))
    return terms
end
_zero_terms(ns) = Any[(0.0, [(k, :num)]) for k in eachindex(ns)]          # a node needs a term on every mode
_drv(nm, hd) = Pair[(nm[a], Port(k, 0)) => f for ((a, k), f) in hd]       # drives as [(axis, port) => f]
_on_axis(dims, a, M) = foldl(kron, reverse([b == a ? Matrix{ComplexF64}(M) : Matrix{ComplexF64}(I, dims[b], dims[b]) for b in eachindex(dims)]))
_steps(F) = [s for prog in (F.H0, F.drives...) if prog !== nothing for s in prog]
# Three rates on a long axis. The oracle takes one dense operator per rate, and a full matrix of 128 levels is 16256 of them.
_few_rates(n) = (R = zeros(n, n); R[1, n] = 0.04; R[n, 1] = 0.01; R[2, 3] = 0.03; R)

# ---- Riding drives. A drive port that is one factor equal (as stored) to a factor of a term of H0 rides on that
#      term, which applies the factor first, where that is free. The drive joins the coefficient of a one-factor term
#      or folds into the second product of a two-factor term, κ' S ×mid A + τ S. Every case against the dense equation and :reference on both devices in both frames, at t = 0
#      where the sine drives are zero, with the output Hermitian to the bit (`_check_fast`).
_ride_steps(F) = [s for s in something(F.H0, []) if !isempty(s.ks)]
_ride_kinds(F) = sort([s.fold ? :fold : :join for s in _ride_steps(F)])
_riders(F) = sort!(reduce(vcat, [s.ks for s in _ride_steps(F)]; init=Int[]))
_own(F) = [k for k in eachindex(F.drives) if F.drives[k] !== nothing && !isempty(F.drives[k])]
const _FS = (p, t) -> 0.02 * sin(t)                                    # zero at t = 0
const _FZ = (p, t) -> complex(0.01 * cos(0.5t), 0.0)                   # a complex value, taken as its real part

@testset "bare kernels=:fast: drives that ride on a coupling term" begin
    sops(on) = first(drive_liouvillian(sys, dr; basis=:bare, on, kernels=:fast, kw...)).data.op
    # several drives on one factor, a drive whose factor is in two terms (the first hosts another factor, so the
    # second takes it), a complex port, a complex coefficient, a coefficient zero at t = 0
    ns = [3, 4]
    terms = Any[(0.07, [(1, :x), (2, :x)]), (0.05, [(1, :y), (2, :x)]), (0.03, [(1, :x), (2, :y)])]
    sys, nm, ch = _gnode_terms(ns, terms)
    dr = _drv(nm, Any[(2, :x) => F0, (2, :x) => _FS, (2, :x) => _FZ, (1, :y) => _F2, (1, :x) => _F2])
    kw = (; c_ops=Any[2 => 0.2 * randn(MersenneTwister(41), ComplexF64, 4, 4)], jumps=[1 => _randR(3, 4)])
    _check_fast(sys, dr, sys.root.node, kw; ts=(0.0, 0.7, -2.1))
    for on in _DEVICES
        F = sops(on)
        @test _riders(F) == 1:5 && isempty(_own(F)) && _ride_kinds(F) == [:fold, :fold, :fold]
        @test sort([length(s.ks) for s in _ride_steps(F)]) == [1, 1, 3]
    end
    # three children, the riding factor on the last axis with its partner in the middle, in the middle with a partner
    # on axis 1, on axis 1 with a partner on axis 3, and a one-factor term of H0 that takes the drive into its own step
    ns = [3, 4, 2]
    terms = Any[(0.02, [(2, :y)]), (0.07, [(1, :x), (2, :x), (3, :y)]), (0.05, [(2, :y), (3, :x)]), (0.04, [(1, :y), (3, :x)])]
    sys, nm, ch = _gnode_terms(ns, terms)
    dr = _drv(nm, Any[(3, :x) => F0, (2, :x) => _F2, (1, :y) => _FS, (2, :y) => _FZ, (3, :x) => _F2])
    kw = (; c_ops=Any[3 => 0.2 * randn(MersenneTwister(42), ComplexF64, 2, 2)])
    _check_fast(sys, dr, sys.root.node, kw; ts=(0.0, 0.7))
    for on in _DEVICES
        F = sops(on)
        @test _riders(F) == [1, 3, 4, 5] && _own(F) == [2]                     # a three-factor term hosts no drive
        @test _ride_kinds(F) == [:fold, :fold, :join]
    end
    # the general path. A drive whose only term hosts another factor, and a factor in no term, keep their products
    ns = [3, 4]
    sys, nm, ch = _gnode_terms(ns, Any[(0.07, [(1, :x), (2, :x)])])
    dr = _drv(nm, Any[(2, :x) => F0, (1, :x) => _FS, (2, :y) => _F2])
    kw = (;)
    _check_fast(sys, dr, sys.root.node, kw; ts=(0.0, 0.7))
    for on in _DEVICES
        F = sops(on)
        @test _riders(F) == [1] && _own(F) == [2, 3]
    end
    # equal as stored. A term on the real S and a drive on S + 1e-40i K (stored real) share a step either way round,
    # S + 1e-20i K (stored complex) has a product of its own, and so has S + 1e-40i K against a complex term S + 1e-20i K
    rng = MersenneTwister(43); S = randn(rng, 4, 4); S = (S + S') / 2; K = randn(rng, 4, 4); K = (K - K') / 2
    ops = Dict{Symbol,Any}(:s => S, :n => S + 1e-40im * K, :c => S + 1e-20im * K)
    for (tp, dp, rides) in ((:s, :n, true), (:n, :s, true), (:n, :n, true), (:s, :c, false), (:c, :n, false), (:c, :c, true))
        sys, nm, ch = _gnode_terms([3, 4], Any[(0.07, [(1, :x), (2, tp)])]; extra=[Dict{Symbol,Any}(), ops])
        dr = _drv(nm, Any[(2, dp) => F0, (1, :y) => _F2])
        kw = (;)
        _check_fast(sys, dr, sys.root.node, kw; ts=(0.7,), frames=(:interaction,))
        for on in _DEVICES
            F = sops(on)
            @test (_riders(F) == [1]) == rides && (1 in _own(F)) == !rides
        end
    end
end

# Riding drives on the object. Drives off before the first update, copies and in-place updates in both orders, a block
# refused, on both devices in both frames.
@testset "bare kernels=:fast: riding drives through updates and copies ($frame on $on)" for frame in (:lab, :interaction), on in _DEVICES
    SMO = QuantumToolbox.SciMLOperators
    sys, nm, ch = _gnode_terms([3, 4], Any[(0.07, [(1, :x), (2, :x)]), (0.05, [(1, :y), (2, :x)])]); node = sys.root.node; N = 12
    dr = _drv(nm, Any[(2, :x) => (p, t) -> p[1] * cos(p[2] * t), (1, :y) => (p, t) -> p[1] * sin(t), (2, :x) => _F2])
    kw = (; c_ops=Any[1 => 0.2 * randn(MersenneTwister(44), ComplexF64, 3, 3)])
    Cs = _fast_cops(sys, node, kw)
    Lf, fr = drive_liouvillian(sys, dr; basis=:bare, frame, on, kernels=:fast, kw...)
    @test _riders(Lf.data.op) == 1:3
    Ω = frame === :lab ? Float64[] : fr.ω
    right(w, ρ, H, t) = norm(Array(w) - vec(_fast_rhs(H, Cs, ρ, Ω, t))) <= _fast_tol(_fast_size(H, Cs, Ω, ρ), Ω, t)
    Hd(t, p) = _dense_H(sys, dr, node, t, p); Hoff = _dense_bare_H(sys, Pair[], node, 0.0)
    ρ = _herm(N; seed=7); v = on(vec(ρ)); w = similar(v); p = [0.05, 1.3]; q = [0.2, 0.4]
    mul!(w, Lf.data, v); W = reshape(Array(w), N, N); @test right(w, ρ, Hoff, 0.0) && W == W'   # drives off
    L1 = copy(Lf.data)                                                              # copy, then update
    SMO.update_coefficients!(Lf.data, v, p, 0.7)
    @test right(mul!(w, Lf.data, v), ρ, Hd(0.7, p), 0.7) && right(mul!(similar(v), L1, v), ρ, Hoff, 0.0)
    SMO.update_coefficients!(L1, v, q, 3.0)
    @test right(mul!(w, L1, v), ρ, Hd(3.0, q), 3.0) && right(mul!(similar(v), Lf.data, v), ρ, Hd(0.7, p), 0.7)
    SMO.update_coefficients!(Lf.data, v, q, -2.1); L2 = copy(Lf.data)               # update, then copy
    @test right(mul!(w, L2, v), ρ, Hd(-2.1, q), -2.1)
    SMO.update_coefficients!(L2, v, p, 0.0)                                         # the sine drive is zero
    @test right(mul!(w, L2, v), ρ, Hd(0.0, p), 0.0) && right(mul!(similar(v), Lf.data, v), ρ, Hd(-2.1, q), -2.1)
    ρ2 = _herm(N; seed=8); S = Array(Lf.data * on(hcat(vec(ρ), vec(ρ2))))           # a stack of two densities
    @test right(S[:, 1], ρ, Hd(-2.1, q), -2.1) && right(S[:, 2], ρ2, Hd(-2.1, q), -2.1)
    @test_throws DimensionMismatch Lf.data(on(zeros(ComplexF64, N^2, 3)), on(zeros(ComplexF64, N^2, 2)), on(zeros(ComplexF64, N^2, 2)), p, 0.7)
end

# The forms of a ride on the host and the device. A three-factor term with the factor on axis 1 (the host's left
# product first, no ride), a term of coefficient zero (folded, the drive's share alone, kept
# at build since the other term is complex, a zero term of real ports alone is dropped), a partner that is a diagonal
# port or the identity (folded), and a term with an imaginary coefficient on a real partner (folded on both devices,
# the device keeps the partner real and adds the complex share). Each against the dense equation and
# :reference, both frames and devices, then with Z full of NaN before the first apply and again
# before one at t = 0, where every drive is zero, and with an out-of-place update.
@testset "bare kernels=:fast: the forms of a ride" begin
    SMO = QuantumToolbox.SciMLOperators
    rng = MersenneTwister(45); Ra = randn(rng, 3, 3); Ra = (Ra - Ra') / 2
    ex1 = Dict{Symbol,Any}(:id => Matrix(1.0I, 3, 3), :ra => Ra)
    cases = (
        ("a three-factor term on axis 1", [3, 4, 2], Any[(0.07, [(1, :x), (2, :x), (3, :y)]), (0.03, [(2, :y), (3, :x)])],
         Any[(1, :x) => _FS], ([], [])),
        ("a term of coefficient zero", [3, 4], Any[(0.0, [(1, :x), (2, :x)]), (0.03, [(1, :y), (2, :y)])], Any[(2, :x) => _FS],
         ([:fold], [:fold])),
        ("a diagonal and an identity partner", [3, 4], Any[(0.05, [(1, :num), (2, :x)]), (0.04, [(1, :id), (2, :y)])],
         Any[(2, :x) => _FS, (2, :y) => (p, t) -> 0.03 * sin(2t)], ([:fold, :fold], [:fold, :fold])),
        ("an imaginary coefficient on a real partner", [3, 4], Any[(0.07im, [(1, :ra), (2, :x)]), (0.03, [(1, :y), (2, :y)])],
         Any[(2, :x) => _FS], ([:fold], [:fold])))
    for (label, ns, terms, hd, kinds) in cases
        @testset "$label" begin
            sys, nm, ch = _gnode_terms(ns, terms; extra=[k == 1 ? ex1 : Dict{Symbol,Any}() for k in eachindex(ns)])
            node = sys.root.node; N = prod(ns); dr = _drv(nm, hd); kw = (; c_ops=Any[2 => 0.2 * randn(MersenneTwister(46), ComplexF64, 4, 4)])
            Cs = _fast_cops(sys, node, kw)
            _check_fast(sys, dr, node, kw; ts=(0.0, 0.7))
            ρ = _herm(N; seed=7); p = [0.1]
            for (on, want) in zip(_DEVICES, kinds), frame in (:lab, :interaction)
                Lf, fr = drive_liouvillian(sys, dr; basis=:bare, frame, on, kernels=:fast, kw...); F = Lf.data.op
                @test _ride_kinds(F) == want && _riders(F) == (isempty(want) ? Int[] : collect(eachindex(hd))) && isempty(_own(F)) != isempty(want)
                Ω = frame === :lab ? Float64[] : fr.ω
                right(w, t) = (H = _dense_bare_H(sys, dr, node, t); norm(Array(w) - vec(_fast_rhs(H, Cs, ρ, Ω, t))) <= _fast_tol(_fast_size(H, Cs, Ω, ρ), Ω, t))
                v = on(vec(ρ))
                fill!(F.ref.Z, complex(NaN, NaN))                              # Z full of NaN before the first apply
                @test right(_rhs(Lf, v, 0.7), 0.7)
                fill!(F.ref.Z, complex(NaN, NaN))                              # and again, then every drive zero
                w0 = _rhs(Lf, v, 0.0)
                @test all(isfinite, Array(w0)) && right(w0, 0.0)
                Lu = SMO.update_coefficients(Lf.data, v, p, 0.7)                 # out of place, with its own coefficients
                @test right(mul!(similar(v), Lu, v), 0.7)
                @test Array(mul!(similar(v), Lf.data, v)) == Array(w0)          # the original keeps t = 0
            end
        end
    end
    # nothing rides when H0 is stored as global bands (raw axes), the drives keep the reference's path
    spec2 = load_spec(fixture("two_transmons.json")); θ2 = two_transmons_params(g=0.3)
    cl = materialize(Node([:phi_1 => ChargeBasis(5), :phi_2 => ChargeBasis(4)]; solver=Dense(), keep=lowest(10)), spec2, θ2)
    for on in _DEVICES
        F = first(drive_liouvillian(cl, [_n(1) => F0, _n(2) => _F2]; basis=:bare, on, kernels=:fast)).data.op
        @test F.H0 === nothing && isempty(_ride_steps(F)) && all(d -> d === nothing || !isempty(d), F.drives)
    end
end

# A riding drive with a complex coefficient. drive_liouvillian takes f_k real (a complex value only with an imaginary
# part of exactly zero, as its real part), the share τ = Σ α_k f_k is formed from it, and nothing is divided. Three
# forms, each asserted from the program. The ridden factor on axis 2 (on the device a fold read directly, on the host
# the column product of the factor, an adjoint pass and the left product of the partner), on axis 1 (on the host the
# left product, an adjoint pass and the column product of the partner), and a join into a one-factor term. A complex
# value with zero imaginary part against :reference and the dense equation in both frames on both devices, one with a
# nonzero imaginary part refused by :fast with the message of :reference.
@testset "bare kernels=:fast: a riding drive with a complex coefficient" begin
    fz = (p, t) -> complex(0.03 * cos(1.3t) + 0.01, 0.0)
    cases = (("a fold, the factor on axis 2", Any[(0.07, [(1, :x), (2, :x)])], (2, :x), :fold),
             ("a fold, the factor on axis 1", Any[(0.07, [(1, :x), (2, :x)])], (1, :x), :fold),
             ("a join", Any[(0.05, [(2, :x)]), (0.03, [(1, :y), (2, :y)])], (2, :x), :join))
    msg(g) = try g(); "ACCEPTED" catch e; String(first(split(sprint(showerror, e), '\n'))) end
    for (label, terms, port, form) in cases
        @testset "$label" begin
            sys, nm, ch = _gnode_terms([3, 4], terms); node = sys.root.node
            kw = (; c_ops=Any[2 => 0.2 * randn(MersenneTwister(47), ComplexF64, 4, 4)])
            _check_fast(sys, _drv(nm, Any[port => fz]), node, kw; ts=(0.0, 0.7, -2.1))
            box = Ref{Any}(0.0); fb = (p, t) -> box[]
            for on in _DEVICES, frame in (:lab, :interaction)
                build(kern) = first(drive_liouvillian(sys, _drv(nm, Any[port => fb]); basis=:bare, frame, on, kernels=kern, kw...))
                Lf = build(:fast); Lr = build(:reference); F = Lf.data.op
                st = only(_ride_steps(F))
                @test _ride_kinds(F) == [form] && _riders(F) == [1] && isempty(_own(F))
                form === :fold && @test !isempty(st.Gr)          # a real partner, which the device applies as real
                form === :fold && @test any(s -> s.kind == 2, F.H0) == (on === Array)   # the host's adjoint pass
                v = on(vec(_herm(12; seed=8)))
                box[] = complex(0.02, 0.01)
                mf = msg(() -> _rhs(Lf, v, 0.7)); mr = msg(() -> _rhs(Lr, v, 0.7))
                @test mf == mr && startswith(mf, "ArgumentError: the coefficient of drive 1")
            end
        end
    end
end

# the sizes the suite does not otherwise reach. One child of 1, 2 and 64 levels (the whole node one product),
# a 34-level axis in the middle of five, two children above 32. The other arrangements are in the slow tier.
function _gap1(ns)
    sys, nm, ch = _gnode_terms(ns, _adv_terms(ns)); n = length(ns); big = argmax(ns); rng = MersenneTwister(sum(ns))
    dr = _drv(nm, Any[(1, :x) => F0, (n, :y) => _F2])
    cl = Any[big => 0.05 * randn(rng, ComplexF64, ns[big], ns[big]), big => 0.05 * randn(rng, ns[big], ns[big]),
             big => Matrix(Diagonal(0.2 .* randn(rng, ComplexF64, ns[big])))]
    J = ns[1] <= 8 ? _randR(ns[1], 11) : _few_rates(ns[1])
    kw = (; c_ops=prod(ns) > 600 ? cl[1:1] : cl, jumps=[1 => J], dephasing=[n => _randg(ns[n], 21)])
    prod(ns) <= 100 && _check_fast(sys, dr, sys.root.node, (;); ts=(0.7,))
    _check_fast(sys, dr, sys.root.node, kw; ts=(0.7,))
end
@testset "bare kernels=:fast: child sizes and arrangements" begin
    for ns in ([1], [2], [64], [2, 2, 34, 2, 2], [33, 34])
        _gap1(ns)
    end
end

# terms of one to five factors, a drive on every child, two drives on one port and a diagonal port as a drive
@testset "bare kernels=:fast: terms of one to five factors and many drives" begin
    ns = [4, 3, 2, 3, 2]; n = length(ns); rng = MersenneTwister(sum(ns))
    terms = _adv_terms(ns)
    push!(terms, (0.021, [(n, :y)]), (0.013, [(1, :num)]), (0.017, [(1, :y), (2, :x), (n, :y)]), (0.019, [(2, :y), (3, :y)]),
          (0.011, [(1, :x), (2, :y), (3, :x), (4, :y)]), (0.009, [(2, :x), (3, :y), (5, :y)]), (0.007, [(1, :y), (2, :y), (3, :y), (4, :y), (5, :y)]))
    sys, nm, ch = _gnode_terms(ns, terms)
    hd = Any[(a, isodd(a) ? :x : :y) => (a == 1 ? F0 : a == 2 ? _F2 : (p, t) -> 0.02 * cos(0.3t + 1)) for a in 1:n]
    push!(hd, (1, :x) => (p, t) -> 0.02 * cos(0.3t + 1), (n, :num) => _F2)
    kw = (; c_ops=Any[a => 0.2 * randn(rng, ComplexF64, ns[a], ns[a]) for a in 1:n], jumps=[2 => _randR(ns[2], 12)], dephasing=[n => _randg(ns[n], 22)])
    _check_fast(sys, _drv(nm, hd), sys.root.node, (;); ts=(0.7, 1e5))
    _check_fast(sys, _drv(nm, hd), sys.root.node, kw; ts=(0.7,))
end

# A port of a child (in a coupling term with a real and a complex partner, alone, and as a drive) at 4 and at
# 34 levels is stored real when its imaginary parts are at most eps² times its largest entry. Imaginary parts of 1e-33
# beside entries of order one (the charge operators of the CZ packet) are dropped, 1e-20 are kept.
@testset "bare kernels=:fast: real ports at the threshold, 4 and 34 levels" begin
    th = eps(Float64)^2
    for n in (4, 34)
        rng = MersenneTwister(900 + n); S = randn(rng, n, n); S = (S + S') / 2; S ./= maximum(abs, S)
        K = randn(rng, n, n); K = (K - K') / 2; K ./= maximum(abs, K)
        pair(δ) = (X = zeros(ComplexF64, n, n); X[1, n] = im * δ; X[n, 1] = -im * δ; X)
        for (G, wantreal) in ((complex.(S), true), (complex.(S, -0.0), true), (S + pair(5e-324), true), (S + pair(th), true),
                              (S + pair(4th), false), (S + 1e-33im * K, true), (S + 1e-20im * K, false), (im * K, false))
            terms = Any[(0.07, [(1, :x), (2, :v)]), (0.05, [(1, :y), (2, :v)]), (0.03, [(2, :v)])]
            sys, nm, ch = _gnode_terms([3, n], terms; extra=[Dict{Symbol,Any}(), Dict{Symbol,Any}(:v => G)])
            dr = _drv(nm, Any[(2, :v) => F0, (1, :y) => _F2])
            _check_fast(sys, dr, sys.root.node, (;); ts=(0.7,))
            for on in _DEVICES
                st = [s for s in _steps(first(drive_liouvillian(sys, dr; basis=:bare, on, kernels=:fast)).data.op) if s.kind == 1 && s.n == n]
                @test !isempty(st) && all(s -> !isempty(s.Gr) == wantreal, st)
                @test all(s -> isempty(s.Gr) || iszero(imag(Array(s.G))), st)
            end
        end
    end
end

# A threshold of eps² on K = M†M dropped the imaginary parts of K for a collapse operator
# M = c|1⟩⟨1| + B with c ≥ 3e15. K is now real only when exactly real. With H = 0 and a state with no weight on level 1
# the exact answer is that of B alone, of size one, and so for a port c|1⟩⟨1| + iK'. 3 and 34 levels, c = 1e16 and
# 1e25, both devices. From c ≈ 1e31 the imaginary parts fall under the threshold on M itself, as documented.
@testset "bare kernels=:fast: imaginary parts beside a much larger entry are kept" begin
    for n in (3, 34), c in (1e16, 1e25), on in _DEVICES
        sys, nm, ch = _gnode_terms([2, n], _zero_terms([2, n]); energies=[zeros(2), zeros(n)])
        dims = [2, n]; N = 2n; P = _on_axis(dims, 2, Diagonal([0.0; ones(n - 1)]))
        ρ = P * _herm(N; seed=7) * P; ρ = (ρ + ρ') / 2
        B = zeros(ComplexF64, n, n); B[2:end, 2:end] .= 0.3 .* randn(MersenneTwister(77), ComplexF64, n - 1, n - 1)
        M = copy(B); M[1, 1] = c; LB = _on_axis(dims, 2, B)
        exact = LB * ρ * LB' - (LB' * LB * ρ + ρ * LB' * LB) / 2
        for kern in (:fast, :reference)
            L = first(drive_liouvillian(sys, Pair[]; basis=:bare, frame=:lab, on, kernels=kern, c_ops=Any[2 => M]))
            @test norm(reshape(Array(_rhs(L, on(vec(ρ)), 0.3)), N, N) - exact) <= 1e-13 * norm(exact)
        end
        Kp = zeros(n, n); Kp[2:end, 2:end] .= randn(MersenneTwister(5), n - 1, n - 1); Kp = (Kp - Kp') / 2
        F = Matrix{ComplexF64}(im * Kp); F[1, 1] = c
        sysp, nmp, _ = _gnode_terms([2, n], _zero_terms([2, n]); energies=[zeros(2), zeros(n)], extra=[Dict{Symbol,Any}(), Dict{Symbol,Any}(:big => F)])
        Hd = 2π * 0.05 * _on_axis(dims, 2, im * Kp); exactp = -im * (Hd * ρ - ρ * Hd)
        for kern in (:fast, :reference)
            L = first(drive_liouvillian(sysp, Pair[(nmp[2], Port(:big, 0)) => (p, t) -> 0.05]; basis=:bare, frame=:lab, on, kernels=kern))
            @test norm(reshape(Array(_rhs(L, on(vec(ρ)), 0.3)), N, N) - exactp) <= 1e-13 * norm(exactp)
        end
    end
end

# energies at the extremes in the fused out pass. No dispersion, gaps of 200 GHz, an offset of 1e6 GHz, gaps of
# 1e-9 GHz, a negative large time, and H = 0, which must give exactly zero in both kernels. With the offset both kernels
# form H0 − E₀ from energies of 1e6 and differ from the dense oracle by a few eps of those (2e-11 of the size of H,
# the same at every t), so the size of the terms counts the energies as given, as an oracle built by hand does.
@testset "bare kernels=:fast: energies at the extremes" begin
    rng = MersenneTwister(404)
    noise = (; c_ops=Any[1 => 0.3 * randn(rng, ComplexF64, 3, 3), 2 => _E(4, 1, 3, 0.4 - 0.2im), 2 => Matrix(Diagonal(randn(rng, ComplexF64, 4))),
                         3 => _E(2, 1, 2, 0.35im)], jumps=[2 => _randR(4, 2)], dephasing=[1 => [0.01, 0.0, 0.02]])
    for en in ([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0], [-3.0, -3.0]], [[-400.0, -200.0, 5.0], [-100.0, 100.5, 300.0, 499.0], [-50.0, 150.0]],
               [[1e6, 1e6 + 1.0, 1e6 + 2.5], [1e6, 1e6 + 0.7, 1e6 + 1.9, 1e6 + 3.0], [1e6, 1e6 + 4.0]],
               [[0.0, 1e-9, 2e-9], [5.0, 5.0 + 1e-9, 5.0 + 3e-9, 5.0 + 4e-9], [0.0, 1e-9]])
        sys, nm, ch = _gnode_terms([3, 4, 2], _adv_terms([3, 4, 2]); energies=en)
        e = 2π * sum(x -> maximum(abs, x), en)
        _check_fast(sys, _drv(nm, Any[(1, :x) => F0, (2, :y) => _F2]), sys.root.node, noise; ts=(0.0, 0.7, 3.3e6, -4.4e5), e)
        _check_fast(sys, Pair[], sys.root.node, (;); ts=(0.7, 3.3e6), e)
    end
    sys, nm, ch = _gnode_terms([3, 4], _zero_terms([3, 4]); energies=[zeros(3), zeros(4)])
    for on in _DEVICES, frame in (:lab, :interaction), hd in (Any[], Any[(1, :x) => (p, t) -> 0.0]), kern in (:fast, :reference)
        L = first(drive_liouvillian(sys, _drv(nm, hd); basis=:bare, frame, on, kernels=kern))
        @test all(iszero, Array(_rhs(L, on(vec(_herm(12; seed=7))), 1e5)))
    end
end

# one object across calls. Each drive on, off and on again, so the scratch of the terms is written or left from
# call to call, with H0 coupled or not, beside nothing, a table, or a KronFreeOperator and a local operator. Then the
# copies, the out-of-place update and two objects in turn on a node with a 34-level child. The node [3, 4] is slow.
@testset "bare kernels=:fast: one object across calls" begin
    f1 = (p, t) -> t < 1 ? 0.05 : 0.0; f2 = (p, t) -> t > 2 ? 0.04 : 0.0
    for ns in (_SLOW_FAST ? ([3, 4], [3, 34]) : ([3, 34],)), terms in (_adv_terms(ns), Any[(0.01, [(1, :num)]), (0.0, [(2, :num)])])
        sys, nm, ch = _gnode_terms(ns, terms); node = sys.root.node; N = prod(ns); dr = _drv(nm, Any[(1, :x) => f1, (2, :y) => f2])
        for kw in ((;), (; jumps=[2 => _randR(ns[2], 1)]), (; c_ops=Any[port_operator(sys, (nm[2], Port(:y, 0))), 1 => _seeded_cop(ns[1], 1; s=0.3)]))
            Cs = _fast_cops(sys, node, kw)
            for on in _DEVICES, frame in (:lab, :interaction)
                Lf, fr = drive_liouvillian(sys, dr; basis=:bare, frame, on, kernels=:fast, kw...)
                Ω = frame === :lab ? Float64[] : fr.ω
                for (k, t) in enumerate((0.5, 1.5, 2.5, 1.5, 0.5, 2.5, 1.5))
                    ρ = _herm(N; seed=10 + k); H = _dense_bare_H(sys, dr, node, t)
                    r = _fast_rhs(H, Cs, ρ, Ω, t); s = _fast_size(H, Cs, Ω, ρ)
                    W = reshape(Array(_rhs(Lf, on(vec(ρ)), t)), N, N)
                    @test norm(W - r) <= _fast_tol(s, Ω, t) && W == W'
                end
            end
        end
    end
    SMO = QuantumToolbox.SciMLOperators
    ns = [3, 34]; sys, nm, ch = _gnode_terms(ns, _adv_terms(ns)); node = sys.root.node; N = prod(ns)
    dr = _drv(nm, Any[(1, :x) => (p, t) -> p[1] * cos(p[2] * t), (2, :y) => (p, t) -> p[1] * 0.4 * sin(t) + 0.01])
    kw = (; c_ops=Any[2 => _seeded_cop(34, 3; s=0.3), 1 => Matrix(Diagonal([0.1, 0.2im, 0.3 - 0.1im])), port_operator(sys, (nm[2], Port(:x, 0)))],
          jumps=[1 => _randR(3, 1)], dephasing=[2 => _randg(34, 2)])
    Cs = _fast_cops(sys, node, kw)
    for on in _DEVICES, frame in (:lab, :interaction)
        mk() = drive_liouvillian(sys, dr; basis=:bare, frame, on, kernels=:fast, kw...)
        Lf, fr = mk(); Lg = first(mk()); Ω = frame === :lab ? Float64[] : fr.ω
        function right(w, ρ, t, p)
            H = _dense_H(sys, dr, node, t, p); s = _fast_size(H, Cs, Ω, ρ)
            return norm(Array(w) - vec(_fast_rhs(H, Cs, ρ, Ω, t))) <= _fast_tol(s, Ω, t)
        end
        p = [0.05, 1.3]; q = [0.2, 0.4]; ρ = _herm(N; seed=7); ρ2 = _herm(N; seed=8); v = on(vec(ρ)); v2 = on(vec(ρ2)); w = similar(v)
        wf = Array(_apply_once(Lf, v, 0.7; p)); @test right(wf, ρ, 0.7, p)
        L2 = deepcopy(Lf); @test Array(_apply_once(L2, v, 0.7; p)) == wf
        w2 = Array(_apply_once(L2, v2, 5.0; p=q)); @test right(w2, ρ2, 5.0, q)
        @test Array(mul!(w, Lf.data, v)) == wf                               # the original kept its (p, t)
        Lu = SMO.update_coefficients(Lf.data, v, q, 4.0); wu = Array(mul!(similar(v), Lu, v2)); @test right(wu, ρ2, 4.0, q)
        @test Array(mul!(w, Lf.data, v)) == wf && Array(mul!(similar(v), Lu, v2)) == wu
        aG = Array(_apply_once(Lg, v2, -2.1; p=q)); @test right(aG, ρ2, -2.1, q)
        @test all(k -> (isodd(k) ? Array(_apply_once(Lf, v, 0.7; p)) == wf : Array(_apply_once(Lg, v2, -2.1; p=q)) == aG), 1:5)
        X = randn(MersenneTwister(1), ComplexF64, N, N)
        @test all(iszero, Array(_apply_once(Lf, on(vec((X - X') / 2)), 0.7; p)))   # an anti-Hermitian input gives zero
    end
end

# what a drive coefficient may return. Real numbers of any type and complex ones with a zero imaginary part are
# taken, anything else is refused with the message of :reference, a NaN poisons that call and not the next, and the
# type may change from call to call.
@testset "bare kernels=:fast: the values of a drive coefficient" begin
    ns = [3, 34]; sys, nm, ch = _gnode_terms(ns, _adv_terms(ns)); node = sys.root.node; N = prod(ns); ρ = _herm(N; seed=7)
    kw = (; c_ops=Any[2 => _seeded_cop(34, 3; s=0.3)], jumps=[1 => _randR(3, 1)]); Cs = _fast_cops(sys, node, kw)
    oracle(x, t) = (H = _dense_bare_H(sys, _drv(nm, Any[(1, :x) => (p, t) -> x, (2, :y) => _F2]), node, t);
                    (vec(_fast_rhs(H, Cs, ρ, Float64[], t)), 1e-13 * _fast_size(H, Cs, Float64[], ρ)))
    box = Ref{Any}(0.0); f = (p, t) -> box[]
    build(on, kern) = first(drive_liouvillian(sys, _drv(nm, Any[(1, :x) => f, (2, :y) => _F2]); basis=:bare, frame=:lab, on, kernels=kern, kw...))
    msg(g) = try g(); "ACCEPTED" catch e; String(first(split(sprint(showerror, e), '\n'))) end
    for on in _DEVICES
        v = on(vec(ρ)); Lf = build(on, :fast); Lr = build(on, :reference)
        for x in (2, true, false, 0.25f0, big(0.3), 1 // 8, 0.3 + 0.0im, complex(0.3, -0.0), -0.0, 5e-324, 1e6, π)
            box[] = x; r, tol = oracle(Float64(real(x)), 0.7)
            @test norm(Array(_rhs(Lf, v, 0.7)) - r) <= tol
        end
        for x in (0.3 + 0.1im, "x", nothing, [0.1], missing)
            box[] = x; mf = msg(() -> _rhs(Lf, v, 0.7)); mr = msg(() -> _rhs(Lr, v, 0.7))
            @test mf == mr && startswith(mf, "ArgumentError: the coefficient of drive 1")
        end
        r, tol = oracle(0.05, 1.5)
        for x in (NaN, Inf)
            box[] = x
            @test any(!isfinite, Array(_rhs(Lf, v, 0.7))) && any(!isfinite, Array(_rhs(Lr, v, 0.7)))
            box[] = 0.05
            @test norm(Array(_rhs(Lf, v, 1.5)) - r) <= tol                    # the next call is clean
        end
        for x in (1, 0.25f0, complex(0.125, 0.0), big(0.5), 1)
            box[] = x; r2, tol2 = oracle(Float64(real(x)), 0.7)
            @test norm(Array(_rhs(Lf, v, 0.7)) - r2) <= tol2
        end
    end
end

# views, other element types and wrong shapes. A view, a reshaped or a strided vector, a real or a
# single-precision input give the bits of the plain call on the same values. An N×N matrix, blocks of unequal width
# and a wrong length are refused with the message of :reference, and the object still gives the bits it gave before.
@testset "bare kernels=:fast: views, element types and wrong shapes" begin
    ns = [3, 34]; sys, nm, ch = _gnode_terms(ns, _adv_terms(ns)); N = prod(ns); ρ = _herm(N; seed=7); dr = _drv(nm, Any[(1, :x) => F0, (2, :y) => _F2])
    kw = (; c_ops=Any[2 => _seeded_cop(34, 3; s=0.3)], jumps=[1 => _randR(3, 1)])
    msg(g) = try g(); "ACCEPTED" catch e; String(first(split(sprint(showerror, e), '\n'))) end
    for on in _DEVICES
        Lf = first(drive_liouvillian(sys, dr; basis=:bare, on, kernels=:fast, kw...)); Lr = first(drive_liouvillian(sys, dr; basis=:bare, on, kw...))
        v = on(vec(ρ)); wf = Array(_rhs(Lf, v, 0.7)); plain(x) = Array(_rhs(Lf, on(ComplexF64.(x)), 0.7))
        call(L, x, w) = (L.data(w, x, x, P0, 0.7); Array(w))
        big2 = on(vcat(zeros(ComplexF64, 5), vec(ρ), zeros(ComplexF64, 7)))
        @test call(Lf, view(big2, 6:5+N^2), similar(v)) == wf
        @test call(Lf, v, view(on(zeros(ComplexF64, N^2 + 9)), 3:2+N^2)) == wf
        @test call(Lf, reshape(view(on(hcat(ρ, ρ)), :, 1:N), N^2), similar(v)) == wf
        @test call(Lf, view(on(vec(permutedims(hcat(vec(ρ), vec(ρ))))), 1:2:2N^2), similar(v)) == wf
        @test call(Lf, on(real(vec(ρ))), similar(v)) == plain(real(vec(ρ)))
        @test call(Lf, on(ComplexF32.(vec(ρ))), similar(v)) == plain(ComplexF32.(vec(ρ)))
        @test norm(call(Lf, v, on(zeros(ComplexF32, N^2))) - wf) <= 1e-6 * norm(wf)
        bad = Any[(() -> on(Matrix(ρ)), () -> on(zeros(ComplexF64, N, N))), (() -> on(hcat(vec(ρ), vec(ρ))), () -> on(zeros(ComplexF64, N^2, 3))),
                  (() -> on(vec(ρ)[1:end-1]), () -> similar(v)), (() -> v, () -> on(zeros(ComplexF64, N^2 - 1)))]
        for (mkv, mkw) in bad
            mf = msg(() -> call(Lf, mkv(), mkw())); mr = msg(() -> call(Lr, mkv(), mkw()))
            @test startswith(mf, "DimensionMismatch") && mf == mr
        end
        @test Array(_rhs(Lf, v, 0.7)) == wf
    end
end

# the `on` keyword. :fast refuses and accepts what :reference does, with the same message.
@testset "bare kernels=:fast: the on keyword" begin
    sys, nm, ch = _gnode_terms([3, 34], _adv_terms([3, 34])); dr = _drv(nm, Any[(1, :x) => F0]); kw = (; c_ops=Any[2 => _seeded_cop(34, 3; s=0.3)])
    ons = Any[Matrix, Vector, Array{ComplexF64}, Array{Float32}, :gpu, "CuArray", nothing, AbstractArray, SparseMatrixCSC]
    CuArray in _DEVICES && push!(ons, CuMatrix)
    for on in ons
        mf = _fast_msg(() -> drive_liouvillian(sys, dr; basis=:bare, on, kernels=:fast, kw...))
        mr = _fast_msg(() -> drive_liouvillian(sys, dr; basis=:bare, on, kw...))
        @test mf == mr && occursin("on must be", mf)
    end
    if CuArray in _DEVICES
        v = CuArray(vec(_herm(102; seed=7)))
        w = Array(_rhs(first(drive_liouvillian(sys, dr; basis=:bare, on=CuArray, kernels=:fast, kw...)), v, 0.7))
        @test Array(_rhs(first(drive_liouvillian(sys, dr; basis=:bare, on=CUDA.CuArray{T,N,CUDA.DeviceMemory} where {T,N}, kernels=:fast, kw...)), v, 0.7)) == w
    end
end

# a child of 128 levels on the device (once cuBLAS's Gauss form, now the fiber kernel in every product). One
# case here, the rest in the slow tier.
function _gap12(ns; noise=true)
    sys, nm, ch = _gnode_terms(ns, _adv_terms(ns)); n = length(ns); a = argmax(ns); rng = MersenneTwister(128 + n)
    dr = _drv(nm, Any[(a, :y) => F0, (n, :x) => _F2])
    kw = (; c_ops=Any[a => 0.05 * randn(rng, ComplexF64, 128, 128), a => 0.05 * _lower(128)], jumps=[a => _few_rates(128)],
          dephasing=[1 => _randg(ns[1], 2)])
    _check_fast(sys, dr, sys.root.node, (;); ts=(0.7,), ons=(CuArray,))
    noise && _check_fast(sys, dr, sys.root.node, kw; ts=(0.7,), ons=(CuArray,), frames=(:interaction,))
end
@testset "bare kernels=:fast: a child of 128 levels on the device" begin
    CuArray in _DEVICES && _gap12([2, 128, 2])
end

# The diagonal route has no cancellation. For M = 1e4·1 + a small diagonal the dissipator is of size 1e-2 among terms
# of size 1e8, and the table gives it to rounding of its own size, where m_i m̄_j − ½(|m_i|² + |m_j|²) lost seven
# digits. Against the dissipator in 256 bits.
@testset "bare kernels=:fast: a diagonal near a multiple of the identity" begin
    sys, nm, ch = _gnode([3, 4]); node = sys.root.node; N = 12
    for m in ([1e4 + 0.3, 1e4 - 0.2, 1e4 + 0.5, 1e4 + 0.1], [1e6 + 0.3, 1e6 - 0.2, 1e6 + 0.5, 1e6 + 0.1],
              1e6 * cis(0.7) .* (1 .+ 1e-6 .* [0.3 + 0.1im, -0.2, 0.5 - 0.4im, 0.1im]),
              1e4 * cis(-2.1) .+ [0.3, -0.2im, 0.5 + 0.2im, 0.1])
        L0 = first(drive_liouvillian(sys, Pair[]; basis=:bare, frame=:lab, kernels=:fast))
        L = first(drive_liouvillian(sys, Pair[]; basis=:bare, frame=:lab, kernels=:fast, c_ops=[2 => Matrix(Diagonal(m))]))
        ρ = _herm(N; seed=7); v = vec(ρ)
        mb = big.(m); d = [mb[i] * conj(mb[j]) - (abs2(mb[i]) + abs2(mb[j])) / 2 for i in 1:4, j in 1:4]
        exact = (idx = CartesianIndices((3, 4)); [d[idx[i][2], idx[j][2]] * big(ρ[i, j]) for i in 1:N, j in 1:N])
        D = reshape(_rhs(L, v, 0.7) - _rhs(L0, v, 0.7), N, N)
        @test norm(D - ComplexF64.(exact)) <= 1e-12 * norm(ComplexF64.(exact))
    end
end

# :fast refuses what :reference refuses, message for message
@testset "bare kernels=:fast: the refusals of :reference" begin
    sys, nm, ch = _gnode([3, 4]); dr = [_gx(nm[1]) => F0]; Op = port_operator(sys, _gx(nm[2])); Md = _seeded_cop(4, 1; s=0.3)
    bads = Any[
        (; c_ops=[2 => _E(4, 1, 3, NaN)]), (; c_ops=[2 => _E(4, 2, 2, Inf)]), (; c_ops=[2 => _E(4, 1, 3, complex(0.1, NaN))]),
        (; c_ops=[2 => (X = copy(Md); X[3, 2] = -Inf; X)]), (; c_ops=[2 => Matrix(Diagonal([0.1, NaN, 0.2, 0.3]))]),
        (; c_ops=[2 => zeros(3, 3)]), (; c_ops=[2 => zeros(4, 3)]), (; c_ops=[3 => zeros(4, 4)]), (; c_ops=[0 => zeros(4, 4)]),
        (; c_ops=[_given(:zz, 4, 1) => zeros(4, 4)]), (; c_ops=2 => zeros(4, 4)), (; c_ops=[2 => zeros(4)]), (; c_ops=[2 => "x"]),
        (; c_ops=[2 => fill("a", 4, 4)]), (; c_ops=[2 => basis(4, 0)]), (; c_ops=[zeros(12, 12)]), (; c_ops=[:m2 => zeros(4, 4)]),
        (; jumps=[2 => zeros(4, 4), 2 => zeros(4, 4)]), (; jumps=[2 => -ones(4, 4)]), (; dephasing=[1 => [NaN, 0, 0]]),
        (; c_ops=Any[(Op, Inf)]), (; c_ops=[2 => Md], n=5),
    ]
    for kw in bads
        mr = _fast_msg(() -> drive_liouvillian(sys, dr; basis=:bare, kw...))
        @test startswith(mr, "ArgumentError") && _fast_msg(() -> drive_liouvillian(sys, dr; basis=:bare, kernels=:fast, kw...)) == mr
    end
end

# Mixtures, duplicates and the order of the list, with tables on the same child and on others and KronFreeOperators
# alongside
@testset "bare kernels=:fast: mixtures and duplicates" begin
    sys, nm, ch = _gnode([3, 4, 2]); node = sys.root.node; dims = [3, 4, 2]; dr = [_gx(nm[1]) => F0, _gy(nm[2]) => _F2]
    rng = MersenneTwister(21)
    Dph4 = Matrix(Diagonal(randn(rng, ComplexF64, 4))); Dr4 = Matrix(Diagonal([0.0, 0.3, 0.5, -0.2]))
    J13 = _E(4, 1, 3, 0.4 - 0.2im); J31 = _E(4, 3, 1, -0.3); J24 = _E(4, 2, 4, 0.25im)
    Md4 = 0.3 * randn(rng, ComplexF64, 4, 4); Md4b = 0.2 * randn(rng, ComplexF64, 4, 4); low4 = 0.3 * _lower(4)
    Md3 = 0.3 * randn(rng, ComplexF64, 3, 3); D3 = Matrix(Diagonal([0.1, 0.2im, -0.3])); J3 = _E(3, 2, 3, 0.5); dg4 = [0.3, 0.2im, 0.5, 0.1]
    low3 = 0.2 * _lower(3); anti3 = _anti([0.2, -0.3im, 0.1])
    Md2 = 0.3 * randn(rng, ComplexF64, 2, 2); D2 = Matrix(Diagonal([0.4, -0.1im])); J2 = _E(2, 1, 2, 0.35im); sm2 = [0 0.3; 0 0]
    Op = port_operator(sys, _gx(nm[2])); Oy = port_operator(sys, _gy(nm[3]))
    Og = _hand(dims, (0.2 + 0.1im, (1, randn(rng, ComplexF64, 3, 3)))); Og2 = _hand(dims, (0.3, (1, low3), (3, Matrix(sm2'))), (0.1im, (2, Md4)))
    R1 = _randR(3, 5); R2 = _randR(4, 2); R3 = _randR(2, 7); g1 = _randg(3, 1); g2 = _randg(4, 2); g3 = _randg(2, 3)
    every4 = Any[2 => Dph4, 2 => Dr4, 2 => J13, 2 => J31, 2 => J24, 2 => Md4, 2 => Md4b, 2 => _anti(dg4), 2 => low4, 2 => zeros(4, 4), 2 => Matrix(0.7I, 4, 4),
                 2 => _E(4, 3, 3, 0.2)]
    everything = Any[Op, 1 => Md3, (Og, 0.5), 2 => J13, 3 => D2, (Oy, -0.3im), 2 => Md4, Og2, 1 => D3]
    mixes = Any[
        ("every kind on the middle child", (; c_ops=every4), (3, 1, ComplexF64, 1)),
        ("the same, reversed", (; c_ops=reverse(every4)), (3, 1, ComplexF64, 1)),
        ("the same dense operator twice", (; c_ops=Any[2 => Md4, 2 => Md4]), (2, 1, nothing)),
        ("the same jump three times, by axis and by child", (; c_ops=Any[2 => J13, 2 => J13, ch[2] => J13]), (0, 0, Float64)),
        ("a diagonal twice and its negative", (; c_ops=Any[2 => Dph4, 2 => Dph4, 2 => -Dph4]), (0, 0, ComplexF64)),
        ("a jump, its adjoint and its conjugate", (; c_ops=Any[2 => J13, 2 => Matrix(J13'), 2 => conj(J13)]), (0, 0, Float64)),
        ("every kind on every child, permuted",
         (; c_ops=Any[3 => J2, 2 => Dph4, 1 => Md3, 3 => Md2, 1 => J3, 2 => J13, 1 => D3, 3 => D2, 2 => Md4]), (3, 3, ComplexF64)),
        ("M†M diagonal on one axis and dense on another", (; c_ops=Any[1 => anti3, 2 => Md4]), (2, 1, Float64)),
        ("M†M diagonal on every axis", (; c_ops=Any[1 => anti3, 2 => _anti(dg4)]), (2, 0, Float64)),
        ("few bands on every axis", (; c_ops=Any[1 => low3, 2 => low4, 3 => [0 0.3; 0.2 0]]), (0, 0, nothing, 3)),
        ("KronFreeOperators alone", (; c_ops=Any[Op, (Og, 0.5), (Oy, -0.3im)]), (0, 0, nothing, 1)),
        ("a table as local operators on three axes", (; c_ops=_table_cops([2 => R2, 3 => R3], [1 => g1])), (0, 0, Float64)),
        ("tables on the child of the local operators", (; c_ops=Any[2 => Dph4, 2 => J13, 2 => Md4], jumps=[2 => R2], dephasing=[2 => g2]),
         (1, 1, ComplexF64)),
        ("tables on other children", (; c_ops=Any[2 => Dph4, 2 => J13, 2 => Md4], jumps=[1 => R1], dephasing=[3 => g3]), (1, 1, ComplexF64)),
        ("a jumps table of zeros and a jump on the same child", (; c_ops=Any[2 => J13], jumps=[2 => zeros(4, 4)]), (0, 0, Float64)),
        ("a jumps table and a real diagonal on the same child", (; c_ops=Any[2 => Dr4], jumps=[2 => R2]), (0, 0, Float64)),
        ("everything, the tables in Dicts",
         (; c_ops=reverse(everything), jumps=Dict(3 => R3, 2 => R2, 1 => R1), dephasing=Dict(ch[2] => g2, ch[3] => g3, ch[1] => g1)),
         (2, 2, ComplexF64, 1)),
        ("a tuple of c_ops", (; c_ops=(2 => Md4, 1 => D3, 3 => J2)), (1, 1, ComplexF64)),
        ("an empty vector of c_ops", (; c_ops=Any[]), (0, 0, nothing)),
        ("sixteen operators, one per entry of a matrix", (; c_ops=Any[2 => _E(4, l, s, Md4[l, s]) for l in 1:4, s in 1:4][:]), (0, 0, Float64)),
    ]
    for (label, kw, want) in mixes
        @testset "$label" begin
            _check_fast(sys, dr, node, kw; want, ts=(0.7, 1e5), ons=startswith(label, "everything") ? _DEVICES : (Array,))
        end
    end
    _check_fast(sys, Pair[], node, (; c_ops=Any[1 => Md3, 2 => J13, 3 => D2], jumps=[2 => R2]); ts=(0.7,))      # no drives
    # K with a diagonal term (fused into its diagonal pass) and a dense one
    F = first(drive_liouvillian(sys, dr; basis=:bare, kernels=:fast, c_ops=Any[1 => anti3, 2 => Md4])).data.op
    @test F.ndense == 2 && F.nK == 1 && F.tab[8] == 3 && Array(F.tab[4])[1] > 0
end

# Degenerate levels (a jump between them, every level degenerate so the frame is zero), ground states at zero and
# below, large gaps, times up to 3.3e6 ns
@testset "bare kernels=:fast: degenerate levels, the ground state and large times" begin
    rng = MersenneTwister(22); kwf(ch) = (; c_ops=Any[1 => 0.3 * randn(rng, ComplexF64, 3, 3), 1 => _E(3, 2, 3, 0.5), 2 => _E(4, 1, 3, 0.4 - 0.2im),
        2 => _E(4, 3, 2, 0.2), 2 => Matrix(Diagonal(randn(rng, ComplexF64, 4))), 2 => 0.3 * randn(rng, ComplexF64, 4, 4),
        3 => _E(2, 1, 2, 0.35im), 3 => Matrix(Diagonal([0.4, -0.1im]))], jumps=[2 => _randR(4, 2)], dephasing=[1 => [0.01, 0.0, 0.02]])
    for en in ([[0.0, 1.0, 2.5], [0.0, 0.7, 0.7, 0.7], [0.3, 0.3]], [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0], [0.0, 0.0]],
               [[-9.0, -4.1, 8.0], [-5.0, -5.0, 10.1, 14.7], [-6.3, -6.3]], [[100.0, 120.0, 141.0], [50.0, 70.5, 90.0, 111.0], [0.0, 25.0]])
        sys, nm, ch = _gnode([3, 4, 2]; energies=en)
        _check_fast(sys, [_gx(nm[1]) => F0, _gy(nm[2]) => _F2], sys.root.node, kwf(ch); ts=(0.0, -2.1, 3.3e6), want=(2, 2, ComplexF64),
                    ons=(Array,))
    end
end

# One child, and a child with one level (a 1×1 operator, a one-entry table)
@testset "bare kernels=:fast: one child and a one-level child" begin
    rng = MersenneTwister(23)
    s1, n1, c1 = _gnode([5]; g=0)
    _check_fast(s1, [_gy(n1[1]) => F0], s1.root.node,
                (; c_ops=Any[1 => _seeded_cop(5, 2; s=0.4), 1 => _E(5, 1, 5, 0.3), 1 => Matrix(Diagonal(randn(rng, ComplexF64, 5)))]); want=(1, 1, ComplexF64))
    s3, n3, c3 = _gnode([3, 1, 4])
    _check_fast(s3, [_gx(n3[1]) => F0, _gy(n3[3]) => _F2], s3.root.node,
                (; c_ops=Any[2 => fill(0.7 - 0.2im, 1, 1), 2 => zeros(1, 1), 1 => _seeded_cop(3, 1; s=0.3), 3 => _E(4, 1, 3, 0.4),
                             3 => Matrix(Diagonal(randn(rng, ComplexF64, 4)))], jumps=[2 => zeros(1, 1)], dephasing=[2 => [0.3]]); want=(1, 1, ComplexF64))
end

# The call forms with the table routes against the dense equation. Drives off before the first update, params,
# complex α and β, β = 0 on a w of NaN, α = 0, w === v in the 7-argument form, copies applied in turn
@testset "bare kernels=:fast: call forms and copies ($frame on $on)" for frame in (:lab, :interaction), on in _DEVICES
    rng = MersenneTwister(31); sys, nm, ch = _gnode([3, 4]); node = sys.root.node; N = 12
    dr = [_gx(nm[1]) => (p, t) -> p[1] * cos(p[2] * t), _gy(nm[2]) => (p, t) -> p[1] * 0.4 * sin(t) + 0.01]
    kw = (; c_ops=Any[2 => 0.3 * randn(rng, ComplexF64, 4, 4), 1 => Matrix(Diagonal([0.1, 0.2im, 0.3 - 0.1im])), 2 => _E(4, 1, 3, 0.4 - 0.2im),
                      port_operator(sys, _gx(nm[2]))], jumps=[1 => _randR(3, 1)], dephasing=[2 => [0.01, 0.02, 0.0, 0.03]])
    Cs = _fast_cops(sys, node, kw); p = [0.05, 1.3]; α = 0.3 - 1.1im; β = -0.7 + 0.4im; t = 0.7
    Lf, fr = drive_liouvillian(sys, dr; basis=:bare, frame, on, kernels=:fast, kw...)
    Ω = frame === :lab ? Float64[] : fr.ω
    oracle(ρ, t, p) = vec(_fast_rhs(_dense_H(sys, dr, node, t, p), Cs, ρ, Ω, t))
    tolof(ρ, t, p) = _fast_tol(_fast_size(_dense_H(sys, dr, node, t, p), Cs, Ω, ρ), Ω, t)
    ρ = _herm(N; seed=7); ρ2 = _herm(N; seed=8); v = on(vec(ρ)); v2 = on(vec(ρ2)); r = oracle(ρ, t, p); tol = tolof(ρ, t, p)
    w = similar(v); mul!(w, Lf.data, v)                                                 # drives off, t = 0
    H00 = _dense_bare_H(sys, Pair[], node, 0.0)
    @test norm(Array(w) - vec(_fast_rhs(H00, Cs, ρ, Ω, 0.0))) <= _fast_tol(_fast_size(H00, Cs, Ω, ρ), Ω, 0.0)
    wf = Array(_apply_once(Lf, v, t; p))
    @test norm(wf - r) <= tol && Array(Lf.data(v, v, p, t)) == wf
    w0 = vec(_herm(N; seed=9)) .* cis(0.3); w7 = on(copy(w0)); Lf.data(w7, v, v, p, t, α, β)
    @test norm(Array(w7) - (α * r + β * w0)) <= tol + 1e-13 * norm(w0)
    for β0 in (false, 0, 0.0, -0.0, complex(-0.0, -0.0))
        wn = on(fill(complex(NaN, NaN), N^2)); Lf.data(wn, v, v, p, t, α, β0)
        @test all(isfinite, Array(wn)) && norm(Array(wn) - α * r) <= 2tol
    end
    wz = on(copy(w0)); Lf.data(wz, v, v, p, t, 0, β)
    @test norm(Array(wz) - β * w0) <= 1e-14 * norm(w0)
    vb = on(vec(ρ)); Lf.data(vb, vb, vb, p, t, α, β)
    @test norm(Array(vb) - (α * r + β * vec(ρ))) <= 2tol + 1e-13 * norm(ρ)
    L2 = deepcopy(Lf); L3 = copy(Lf.data); w3 = similar(v); L3(w3, v, v, p, t)
    @test Array(_apply_once(L2, v, t; p)) == wf && Array(w3) == wf
    L2.data(similar(v), v2, v2, [0.2, 0.4], 5.0); L3(similar(v), v2, v2, [0.1, 0.9], -1.0)
    mul!(w, Lf.data, v)
    @test Array(w) == wf                                                                # the original keeps its (p, t)
    mul!(w, L2.data, v2)
    @test norm(Array(w) - oracle(ρ2, 5.0, [0.2, 0.4])) <= tolof(ρ2, 5.0, [0.2, 0.4])
    va = on(vec(ρ)); Lf.data(va, va, va, p, t)                                          # w === v, five arguments
    @test Array(va) == wf
    # the out-of-place update has coefficients of its own and shares the scratch, both stay right applied in turn
    Lu = QuantumToolbox.SciMLOperators.update_coefficients(Lf.data, v, [0.3, 0.2], 4.0)
    @test Lu.op isa QTExt.BareFast && Lu.op.ref.c !== Lf.data.op.ref.c && Lu.op.ref.c != Lf.data.op.ref.c
    wu = similar(v); mul!(wu, Lu, v2)
    @test norm(Array(wu) - oracle(ρ2, 4.0, [0.3, 0.2])) <= tolof(ρ2, 4.0, [0.3, 0.2])
    mul!(w, Lf.data, v); wu2 = similar(v); mul!(wu2, Lu, v2)
    @test Array(w) == wf && Array(wu2) == Array(wu)
    if on === Array                                                                     # one solve against :reference
        Lr = first(drive_liouvillian(sys, dr; basis=:bare, frame, kw...)); ρ0 = Qobj(ρ; dims=N)
        sr = mesolve(Lr, ρ0, [0.0, 0.2]; params=p, reltol=1e-11, abstol=1e-13, progress_bar=Val(false)).states[end].data
        sf = mesolve(Lf, ρ0, [0.0, 0.2]; params=p, reltol=1e-11, abstol=1e-13, progress_bar=Val(false)).states[end].data
        @test norm(sr - ρ) > 1e-3 && norm(sf - sr) <= 1e-10
    end
    if _SLOW_FAST
        # general inputs, shapes refused, two fast objects and a reference applied in turn, the user's arrays copied at
        # the build
        for X in (randn(rng, ComplexF64, N, N), triu(ρ))
            Xh = (X + X') / 2; a = Array(_apply_once(Lf, on(vec(X)), t; p))
            @test a == Array(_apply_once(Lf, on(vec(Xh)), t; p)) && norm(a - oracle(Xh, t, p)) <= tolof(Xh, t, p)
            xa = on(vec(X)); Lf.data(xa, xa, xa, p, t)
            @test Array(xa) == a
        end
        for (vv, ww) in ((on(zeros(ComplexF64, N^2, 2)), on(zeros(ComplexF64, N^2, 3))), (on(ComplexF64.(ρ)), on(zeros(ComplexF64, N, N))))
            @test_throws DimensionMismatch Lf.data(ww, vv, vv, p, t)
        end
        Lr = first(drive_liouvillian(sys, dr; basis=:bare, frame, on, kw...))
        LB = first(drive_liouvillian(sys, dr; basis=:bare, frame, on, kernels=:fast, c_ops=Any[2 => Matrix(Diagonal([0.2, 0.1im, 0.0, 0.3])), 2 => _E(4, 4, 2, 0.3)]))
        aB = Array(_apply_once(LB, v2, -2.1; p)); aR = Array(_apply_once(Lr, v, t; p))
        for which in (:F, :B, :R, :B, :F, :R)
            @test which === :F ? Array(_apply_once(Lf, v, t; p)) == wf : which === :B ? Array(_apply_once(LB, v2, -2.1; p)) == aB :
                  Array(_apply_once(Lr, v, t; p)) == aR
        end
        Md = 0.3 * randn(rng, ComplexF64, 4, 4); Dg = Matrix(Diagonal(randn(rng, ComplexF64, 3))); J = _E(4, 1, 3, 0.4); R = _randR(3, 1)
        L = first(drive_liouvillian(sys, dr; basis=:bare, frame, on, kernels=:fast, c_ops=Any[2 => Md, 1 => Dg, 2 => J], jumps=[1 => R]))
        a = Array(_apply_once(L, v, t; p)); Md .= 7; Dg .= 3; J .= 1; R .= 9
        @test Array(_apply_once(L, v, t; p)) == a
    end
end

# The keyword. Every value but the two symbols is an ArgumentError that shows it, in either basis. The basis is checked
# first. drive_hamiltonian has no such keyword and stays a MethodError, never a silent reference.
@testset "bare kernels: the keyword" begin
    sys, nm, ch = _gnode([3, 4]); dr = [_gx(nm[1]) => F0]; kw = (; c_ops=Any[2 => _seeded_cop(4, 1; s=0.3)])
    for bad in (:Fast, :FAST, :bogus, "fast", "reference", nothing, 1, true, Symbol("fast "), Val(:fast), missing, (:fast,), [:fast])
        for basis in (:bare, :dressed)
            m = _fast_msg(() -> drive_liouvillian(sys, dr; basis, kernels=bad, (basis === :bare ? kw : (;))...))
            @test startswith(m, "ArgumentError") && occursin("kernels must be :reference or :fast", m) && occursin(repr(bad), m)
        end
    end
    m = _fast_msg(() -> drive_liouvillian(sys, dr; kernels=:fast))
    @test startswith(m, "ArgumentError") && occursin("basis=:bare", m)
    @test occursin("basis must be", _fast_msg(() -> drive_liouvillian(sys, dr; basis=:nope, kernels=:fast)))
    @test first(drive_liouvillian(sys, dr; basis=:bare, kernels=:fast, kw...)).data.op isa QTExt.BareFast
    @test first(drive_liouvillian(sys, dr; basis=:bare, kw...)).data.op isa QTExt.BareLiouvillian
    @test first(drive_liouvillian(sys, dr; basis=:bare, kernels=:reference, kw...)).data.op isa QTExt.BareLiouvillian
    @test first(drive_liouvillian(sys, dr; kernels=:reference)).data.op isa QTExt.DressedLiouvillian
    @test_throws MethodError drive_hamiltonian(sys, dr; basis=:bare, kernels=:fast)
    @test_throws MethodError drive_hamiltonian(sys, dr; kernels=:fast)
end

# ---- slow. Matrix types, sizes, solves against a dense Liouvillian built by hand, nodes of transmon trees.
if _SLOW_FAST

# The matrix types the reference takes, each with its route. The route is decided after the conversion to double
# precision, so a BigFloat 1e-400 off a diagonal is a zero there.
@testset "bare kernels=:fast: the matrix types of a local operator" begin
    sys, nm, ch = _gnode([3, 4, 2]); node = sys.root.node; dr = [_gx(nm[1]) => F0]; rng = MersenneTwister(12)
    Md = 0.3 * randn(rng, ComplexF64, 4, 4); dg = [0.3, 0.2im, 0.5, 0.1]; tab(T) = (0, 0, T); dense = (1, 1, nothing); band = (0, 0, nothing, 1)
    types = Any[
        (sparse(Md), dense), (sparse(Diagonal(dg)), tab(ComplexF64)), (sparse([1], [3], [0.6 - 0.1im], 4, 4), tab(Float64)),
        (sparse([1, 2], [3, 4], [0.6 - 0.1im, 0.0im], 4, 4), tab(Float64)), (Diagonal(real(dg)), tab(Float64)), (Diagonal(dg), tab(ComplexF64)),
        (Hermitian(Md + Md'), dense), (Symmetric(real(Md)), dense), (Md', dense), (transpose(Md), dense), (_E(4, 1, 3, 0.6 - 0.2im)', tab(Float64)),
        ([0 1 0 0; 0 0 2 0; 0 0 0 3; 0 0 0 0], band), ([1 0 0 0; 0 2 0 0; 0 0 0 0; 0 0 0 -1], tab(Float64)),
        (Bool[0 1 0 0; 0 0 0 0; 0 0 0 0; 0 0 0 0], tab(Float64)), ([0 1//3 0 0; 0 0 0 0; 0 0 0 0; 0 0 0 0], tab(Float64)),
        (Float32.(real(Md)), dense), (ComplexF32.(Md), dense), (ComplexF32.(Diagonal(dg)), tab(ComplexF64)),
        (BigFloat.(real(Md)), dense), (Matrix(Diagonal(BigFloat.(real(dg)))), tab(Float64)), (Complex{BigFloat}.(_E(4, 2, 4, 0.7 - 0.1im)), tab(Float64)),
        ((B = Matrix(Diagonal(BigFloat.([0.3, 0.2, 0.5, 0.1]))); B[1, 2] = BigFloat("1e-400"); B), tab(Float64)),
        (UpperTriangular(Md), dense), (Bidiagonal([0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7], :U), band),
        (SymTridiagonal([0.1, 0.2, 0.3, 0.4], zeros(3)), tab(Float64)), (view(randn(rng, ComplexF64, 6, 6), 2:5, 1:4), dense),
        (Qobj(Md; dims=4), dense), (destroy(4), band), (num(4), tab(Float64)), (projection(4, 0, 2), tab(Float64)),
    ]
    CUDA.functional() && push!(types, (CuArray(Md), dense))
    for (M, want) in types
        H = M isa QuantumObject ? M.data : M
        Mh = Array(ComplexF64.(Matrix(H isa CuArray ? Array(H) : H)))
        _check_fast(sys, dr, node, (; c_ops=[2 => M]); ts=(0.7,), ons=(Array,), want, Cs=_fast_cops(sys, node, (;); ref=[2 => Mh]))
    end
end

# Eight two-level children, a 30-level child, and a rate table of 870 single-entry operators, which is one table. The
# last against the dense equation only, since the first call of :reference compiles for minutes with that many
# operators.
@testset "bare kernels=:fast: eight children, a large child, 870 single entries" begin
    rng = MersenneTwister(24)
    s8, n8, c8 = _gnode(fill(2, 8))
    Md2 = 0.3 * randn(rng, ComplexF64, 2, 2); D2 = Matrix(Diagonal([0.4, -0.1im])); J2 = _E(2, 1, 2, 0.35im)
    _check_fast(s8, [_gx(n8[3]) => F0, _gy(n8[8]) => _F2], s8.root.node,
                (; c_ops=Any[a => (isodd(a) ? Md2 : a % 4 == 0 ? D2 : J2) for a in 1:8], jumps=[5 => _randR(2, 7)],
                   dephasing=[a => [0.01, 0.02] for a in (1, 4, 8)]); ts=(0.7, 1e5), want=(4, 4, ComplexF64))
    sb, nb, cb = _gnode([30, 3])
    _check_fast(sb, [_gx(nb[1]) => F0], sb.root.node,
                (; c_ops=Any[1 => _seeded_cop(30, 4; s=0.4), 1 => _E(30, 3, 29, 0.3im), 1 => 0.1 * _lower(30),
                             1 => Matrix(Diagonal(randn(rng, ComplexF64, 30))), 2 => _seeded_cop(3, 5; s=0.3)]); ts=(0.7, 1e5), want=(2, 2, ComplexF64, 1))
    _check_fast(sb, [_gx(nb[1]) => F0], sb.root.node, (; c_ops=Any[1 => _E(30, l, k, 0.01 * (1 + l / 30) * cis(l * k)) for l in 1:30, k in 1:30 if l != k]);
                ts=(0.7,), want=(0, 0, Float64), ref=false)
end

# mesolve with :fast against mesolve with a dense Liouvillian built here (not QuantumToolbox's `liouvillian`), at tight
# tolerances, from start times other than zero, on the device, with a bare qt_operator as an e_op, and mesolve_map
# over a sweep of params
_spre(A) = kron(Matrix{ComplexF64}(I, size(A)...), A)
_spost(B) = kron(transpose(B), Matrix{ComplexF64}(I, size(B)...))
_superH(H) = -im * (_spre(H) - _spost(H))
_superD(L) = kron(conj(L), L) - (_spre(L' * L) + _spost(L' * L)) / 2
_sop(S, N) = Qobj(sparse(S); type=SuperOperator(), dims=QTExt._liouville_dims(N))
function _hand_liouvillian(sys, drives, node, Cs)
    N = prod(materialized(sys, node).dims)
    H0 = 2π * dense_operator(_KF._on_storage(operator(sys, node), Array))
    S0 = _superH(H0) + sum(_superD, Cs; init=zeros(ComplexF64, N^2, N^2))
    return QobjEvo((_sop(S0, N), ((_sop(_superH(2π * dense_operator(port_operator(sys, k, node))), N), f) for (k, f) in drives)...))
end
_tight(L, ρ0, tl; kw...) = mesolve(L, ρ0, tl; reltol=1e-12, abstol=1e-14, progress_bar=Val(false), kw...)

@testset "bare kernels=:fast: mesolve against a dense Liouvillian built by hand" begin
    rng = MersenneTwister(41); sys, nm, ch = _gnode([3, 4]); node = sys.root.node; N = 12
    dr = [_gx(nm[1]) => (p, t) -> p[1] * cos(p[2] * t), _gy(nm[2]) => (p, t) -> p[1] * 0.4 * sin(t) + 0.01]; p = [0.05, 1.3]
    for kw in ((; c_ops=Any[2 => 0.3 * randn(rng, ComplexF64, 4, 4), 1 => Matrix(Diagonal([0.1, 0.2im, 0.3 - 0.1im])), 2 => _E(4, 1, 3, 0.4 - 0.2im),
                            port_operator(sys, _gx(nm[2]))], jumps=[1 => _randR(3, 1)], dephasing=[2 => [0.01, 0.02, 0.0, 0.03]]),
               (; c_ops=Any[1 => Matrix(Diagonal([0.1, 0.2im, 0.3 - 0.1im])), 2 => _E(4, 1, 3, 0.4 - 0.2im)]))
        Ld = _hand_liouvillian(sys, dr, node, _fast_cops(sys, node, kw)); ρ0 = Qobj(_herm(N; seed=5); dims=N)
        for (t0, T) in ((0.0, 0.4), (3.0, 0.4), (-1.5, 0.3))
            tl = [t0, t0 + T / 2, t0 + T]; ref = _tight(Ld, ρ0, tl; params=p).states
            @test norm(ref[end].data - ρ0.data) > 0.1
            for on in _DEVICES, frame in (:lab, :interaction)
                L, fr = drive_liouvillian(sys, dr; basis=:bare, frame, on, kernels=:fast, kw...)
                sol = _tight(L, to_lab(fr, Qobj(on(ρ0.data); dims=N), -t0), tl; params=p)
                @test maximum(k -> norm(Array(to_lab(fr, sol.states[k], tl[k]).data) - ref[k].data), eachindex(tl)) <= 1e-10
                @test abs(tr(Array(sol.states[end].data)) - 1) <= 1e-12
            end
        end
        X = qt_operator(sys, _gx(nm[1]); basis=:bare); Xd = dense_operator(port_operator(sys, _gx(nm[1])))
        tl = collect(range(0.0, 0.4; length=5)); ref = _tight(Ld, ρ0, tl; params=p).states
        L = first(drive_liouvillian(sys, dr; basis=:bare, frame=:lab, kernels=:fast, kw...))
        @test maximum(abs, real(_tight(L, ρ0, tl; params=p, e_ops=[X]).expect[1, :]) - [real(tr(Xd * s.data)) for s in ref]) <= 1e-10
        L, fr = drive_liouvillian(sys, dr; basis=:bare, kernels=:fast, kw...)
        ρs = [Qobj(_herm(N; seed=k); dims=N) for k in 1:2]; tl = [0.0, 0.3]; as = [0.05, 0.2]; ws = [1.3, 0.4]
        m = mesolve_map(L, ρs, tl; params=(as, ws), progress_bar=Val(false))
        for k in 1:2, ia in 1:2, iw in 1:2
            single = mesolve(L, ρs[k], tl; params=(as[ia], ws[iw]), progress_bar=Val(false)).states[end].data
            @test m[k, ia, iw].states[end].data == single
            @test norm(to_lab(fr, Qobj(single; dims=N), tl[end]).data - _tight(Ld, ρs[k], tl; params=(as[ia], ws[iw])).states[end].data) <= 1e-5
        end
    end
end

# Nodes of transmon trees. A root with three children, a node that is a child of the root, the root over that
# truncated node, kept states out of order, a child with one kept state, a raw axis beside a node child, real and
# complex arithmetic of the node's operator
@testset "bare kernels=:fast: nodes of transmon trees" begin
    spec3 = load_spec(fixture("three_transmons.json")); θ3 = three_transmons_params(g=0.3)
    spec2 = load_spec(fixture("two_transmons.json")); θ2 = two_transmons_params(g=0.3)
    N3(i) = Factor(Symbol("phi_$i"), nport())
    pairs3 = [Term(Coefficient(0.05), [N3(2), N3(3)]), Term(Coefficient(0.03), [N3(1), N3(3)])]
    kinds(n, seed) = Any[_seeded_cop(n, seed; s=0.3), Matrix(Diagonal(0.2 .* randn(MersenneTwister(seed), ComplexF64, n))), _E(n, 1, n, 0.3 - 0.1im),
                         0.2 * _lower(n)]
    flat = materialize(Node([_tleaf(1, lowest(3)), _tleaf(2, lowest(4)), _tleaf(3, lowest(5))]; solver=Dense(), keep=lowest(60)), spec3, θ3;
                       extra_terms=[pairs3..., Term(Coefficient(0.01), [N3(1), N3(2), N3(3)])])
    fn = flat.root.node
    _check_fast(flat, [_n(1) => F0, _n(3) => _F2], fn,
                (; c_ops=Any[(a => M for (a, n) in ((1, 3), (2, 4), (3, 5)) for M in kinds(n, a))..., port_operator(flat, _n(2))],
                   jumps=[2 => _randR(4, 2), fn.children[3] => _randR(5, 3)], dephasing=[1 => [0.01, 0.0, 0.02]]); ts=(0.7, 1e5))
    l1 = _tleaf(1, lowest(3)); l2 = _tleaf(2, lowest(5)); l3 = _tleaf(3, lowest(4))
    mid = Node([l1, l2]; solver=Dense(), keep=lowest(9), ports=[_n(1), _n(2)])
    deep = materialize(Node([l3, mid]; solver=Dense(), keep=lowest(20)), spec3, θ3; extra_terms=pairs3)
    _check_fast(deep, [_n(1) => F0, _n(2) => _F2], mid,
                (; c_ops=Any[(1 => M for M in kinds(3, 1))..., (l2 => M for M in kinds(5, 2))...], jumps=[l1 => _randR(3, 4)], dephasing=[2 => 0.01 .* (1:5)]);
                ts=(0.7, 1e5))
    _check_fast(deep, [_n(3) => F0, _n(1) => _F2], deep.root.node,
                (; c_ops=Any[(mid => M for M in kinds(9, 3))..., (1 => M for M in kinds(4, 4))...], jumps=[mid => _randR(9, 5)]); ts=(0.7, 1e5))
    ks = materialize(Node([_tleaf(1, indices([4, 1, 3])), _tleaf(2, indices([5, 2]))]; solver=Dense(), keep=lowest(4)), spec2, θ2)
    _check_fast(ks, [_n(1) => F0, _n(2) => _F2], ks.root.node,
                (; c_ops=Any[(1 => M for M in kinds(3, 5))..., (2 => M for M in kinds(2, 6))...], jumps=[1 => _randR(3, 6)], dephasing=[2 => [0.02, 0.01]]);
                ts=(0.7, 1e5))
    one = materialize(Node([_tleaf(1, lowest(5)), _tleaf(2, lowest(1))]; solver=Dense(), keep=lowest(3)), spec2, θ2)
    _check_fast(one, [_n(1) => F0], one.root.node, (; c_ops=Any[(1 => M for M in kinds(5, 7))..., 2 => fill(0.4im, 1, 1)], dephasing=[2 => [0.1]]);
                ts=(0.7,))
    raw = materialize(Node([:phi_1 => ChargeBasis(4), _tleaf(2, lowest(3))]; solver=Dense(), keep=lowest(12), ports=[_n(1), _n(2)]), spec2, θ2)
    _check_fast(raw, [_n(1) => F0, _n(2) => _F2], raw.root.node, (; c_ops=Any[(2 => M for M in kinds(3, 8))..., port_operator(raw, _n(1))],
                                                                    jumps=[2 => _randR(3, 7)]); ts=(0.7,))
    for b in (ChargeBasis(15), PeriodicGrid(32))
        top = Node([Node([Symbol("phi_$i") => b]; keep=lowest(6), ports=[_n(i), (Symbol("phi_$i"), _extra(b))]) for i in 1:2];
                   solver=Dense(), keep=lowest(36), ports=[_n(1), (:phi_1, _extra(b))])
        s = materialize(top, spec2, θ2)
        _check_fast(s, [_n(1) => F0, _n(2) => _F2], s.root.node,
                    (; c_ops=Any[(1 => M for M in kinds(6, 1))..., (2 => M for M in kinds(6, 2))..., port_operator(s, _n(2)), (port_operator(s, (:phi_1, _extra(b))), 0.1)],
                       jumps=[1 => _randR(6, 1)], dephasing=[2 => 0.01 .* (1:6)]); ts=(0.7,))
    end
end

end # _SLOW_FAST

# ---- the edge cases that cost more, behind KRONFREE_SLOW_TESTS=1
if _SLOW_FAST

@testset "bare kernels=:fast: more child sizes and arrangements" begin
    for ns in ([3, 64], [64, 3], [2, 64, 2], [50, 2, 1, 3])
        _gap1(ns)
    end
end

@testset "bare kernels=:fast: more children of 128 levels on the device" begin
    if CuArray in _DEVICES
        _gap12([128]; noise=true); _gap12([128, 2]; noise=false); _gap12([2, 128]; noise=false)
    end
end

# the jump kernel and the damping tables axis by axis. Rates on the first, a middle and the last axis alone
# among four, a single rate, dephasing alone, tables of zeros, complex damping with user tables on one child, rates on
# axes 1, 3 and 5 of five, a full rate matrix on a 40-level axis first and in the middle, and one kind of noise alone
# on an uncoupled node (nothing writes the scratch of the terms).
@testset "bare kernels=:fast: the jump kernel and the damping tables axis by axis" begin
    ns = [3, 4, 2, 3]; sys, nm, ch = _gnode_terms(ns, _adv_terms(ns)); dr = _drv(nm, Any[(1, :x) => F0, (3, :y) => _F2])
    Dph(n, s) = Matrix(Diagonal(randn(MersenneTwister(s), ComplexF64, n))); full(n, s) = _randR(n, s; s=0.2)
    single(n, l, s, r) = (R = zeros(n, n); R[l, s] = r; R)
    for kw in ((; jumps=[1 => full(3, 1)]), (; jumps=[2 => full(4, 2)]), (; jumps=[4 => full(3, 3)]), (; jumps=[1 => single(3, 3, 1, 0.7)]),
               (; jumps=[3 => single(2, 1, 2, 0.7)]), (; jumps=[4 => single(3, 1, 3, 0.7)]), (; dephasing=[2 => _randg(4, 2)]),
               (; jumps=[1 => zeros(3, 3), 3 => zeros(2, 2)], dephasing=[2 => zeros(4), 4 => zeros(3)]),
               (; c_ops=Any[2 => Dph(4, 1)], jumps=[2 => full(4, 5)], dephasing=[2 => _randg(4, 6)]),
               (; c_ops=Any[a => Dph(ns[a], a) for a in 1:4], jumps=[a => full(ns[a], a) for a in 1:4]))
        _check_fast(sys, dr, sys.root.node, kw; ts=(0.7,))
    end
    sys, nm, ch = _gnode_terms([2, 3, 2, 3, 2], _adv_terms([2, 3, 2, 3, 2]))
    _check_fast(sys, _drv(nm, Any[(2, :x) => F0, (5, :y) => _F2]), sys.root.node,
                (; jumps=[1 => _randR(2, 1), 3 => _randR(2, 3), 5 => _randR(2, 5)], dephasing=[2 => _randg(3, 2), 4 => _randg(3, 4)]))
    for ns in ([40, 3], [2, 40, 2])
        sys, nm, ch = _gnode_terms(ns, _adv_terms(ns)); a = findfirst(==(40), ns)
        _check_fast(sys, _drv(nm, Any[(1, :x) => F0]), sys.root.node,
                    (; jumps=[a => _randR(40, 4)], dephasing=[a => _randg(40, 4)], c_ops=Any[a => Matrix(Diagonal(cis.(0.1 .* (1:40))))]); ts=(0.7,))
    end
    sys, nm, ch = _gnode_terms([3, 4], _zero_terms([3, 4]))
    for (kw, hd) in (((;), Any[]), ((;), Any[(1, :x) => (p, t) -> 0.0]), ((; jumps=[2 => _randR(4, 3)]), Any[]), ((; dephasing=[1 => _randg(3, 1)]), Any[]),
                     ((; c_ops=Any[2 => Matrix(Diagonal(cis.([0.1, 0.7, 2.0, -1.0])))]), Any[]), ((; c_ops=Any[1 => _E(3, 1, 3, 0.4im)]), Any[]),
                     ((; c_ops=Any[port_operator(sys, (nm[2], Port(:y, 0)))]), Any[]), ((; c_ops=Any[1 => 0.3 * randn(MersenneTwister(1), ComplexF64, 3, 3)]), Any[]))
        _check_fast(sys, _drv(nm, hd), sys.root.node, kw; ts=(0.0, 0.7, 1e5))
    end
end

# raw axes. Two raw periodic grids alone (H0 has too many offsets for bands, so it gets a fast program on raw
# axes while its ports stay global bands), a raw axis of 34 and of 64 points beside node children, a raw axis in the
# middle of two node children, and a 34-level node child beside a raw axis.
@testset "bare kernels=:fast: raw axes of 34 to 64 points" begin
    spec2 = load_spec(fixture("two_transmons.json")); θ2 = two_transmons_params(g=0.3)
    spec3 = load_spec(fixture("three_transmons.json")); θ3 = three_transmons_params(g=0.3)
    sys = materialize(Node([:phi_1 => PeriodicGrid(34), :phi_2 => PeriodicGrid(9)]; solver=Dense(), keep=lowest(10)), spec2, θ2)
    dr = Pair[_n(1) => F0, _n(2) => _F2]
    F = first(drive_liouvillian(sys, dr; basis=:bare, kernels=:fast)).data.op
    @test operator(sys, sys.root.node).bands === nothing && F.H0 !== nothing && all(isnothing, F.drives) && length(F.r) == 34 * 9
    _check_fast(sys, dr, sys.root.node, (;); ts=(0.7, 1e5))
    _check_fast(sys, dr, sys.root.node, (; c_ops=Any[port_operator(sys, _n(1)), (port_operator(sys, _n(2)), 0.3im)]); ts=(0.7,))
    leaf(i, keep; b=ChargeBasis(8)) = Node([Symbol("phi_$i") => b]; solver=Dense(), keep, ports=[_n(i)])
    lb = Node([:phi_1 => PeriodicGrid(16)]; solver=Dense(), keep=lowest(3), ports=[_n(1)])
    for (root, spec, θ, nodeaxes) in (
            (Node([lb, :phi_2 => PeriodicGrid(64)]; solver=Dense(), keep=lowest(10)), spec2, θ2, [1]),
            (Node([leaf(1, lowest(3)), :phi_2 => PeriodicGrid(34), leaf(3, lowest(2))]; solver=Dense(), keep=lowest(20)), spec3, θ3, [1, 3]),
            (Node([leaf(1, lowest(34); b=ChargeBasis(20)), :phi_2 => ChargeBasis(3)]; solver=Dense(), keep=lowest(12)), spec2, θ2, [1]))
        sys = materialize(root, spec, θ); dims = collect(Int, materialized(sys, sys.root.node).dims); rng = MersenneTwister(2)
        raw = first(setdiff(eachindex(dims), nodeaxes)); a = first(nodeaxes)
        dr = Pair[_n(i) => (i == 1 ? F0 : i == 2 ? _F2 : (p, t) -> 0.02 * cos(0.3t + 1)) for i in eachindex(dims)]
        F = first(drive_liouvillian(sys, dr; basis=:bare, kernels=:fast)).data.op
        @test F.H0 !== nothing && F.drives[raw] === nothing && all(b -> F.drives[b] !== nothing, nodeaxes)
        kw = (; c_ops=Any[a => 0.3 * randn(rng, ComplexF64, dims[a], dims[a]), a => 0.3 * randn(rng, dims[a], dims[a]), port_operator(sys, _n(raw)),
                          (port_operator(sys, _n(a)), 0.2 - 0.1im)], jumps=[b => _randR(dims[b], b) for b in nodeaxes], dephasing=[a => _randg(dims[a], 3)])
        _check_fast(sys, dr, sys.root.node, (;); ts=(0.7, 1e5))
        _check_fast(sys, dr, sys.root.node, kw; ts=(0.7,))
    end
end

# a constant drive over a gate length of 20 ns against the exact propagator exp(L T) of a Liouvillian built
# here, in both frames, the solve restarted from its middle state, and the same over 0.2 ns with one child of 34 levels
# on the host and on the device.
@testset "bare kernels=:fast: a gate-length solve against the exact propagator" begin
    solve(L, ρ0, tl) = mesolve(L, ρ0, tl; reltol=1e-12, abstol=1e-14, progress_bar=Val(false))
    few(n) = (R = zeros(n, n); R[1, 2] = 0.05; R[2, 3] = 0.03; R[n, 1] = 0.01; R[n, n-1] = 0.02; R)
    for (ns, T, ons, tol) in (([3, 4], 20.0, (Array,), 1e-9), ([34], 0.2, _DEVICES, 1e-8))
        sys, nm, ch = _gnode_terms(ns, _adv_terms(ns)); node = sys.root.node; N = prod(ns); rng = MersenneTwister(71); a = argmax(ns); n = length(ns)
        dr = _drv(nm, Any[(1, :x) => (p, t) -> 0.05, (n, :y) => (p, t) -> -0.02])
        g = zeros(ns[1]); g[1] = 0.01; g[2] = 0.02; g[end] = 0.03
        kw = (; c_ops=Any[a => 0.1 * randn(rng, ComplexF64, ns[a], ns[a]), a => 0.05 * _lower(ns[a])], jumps=[n => few(ns[n])], dephasing=[1 => g])
        Ld = _superH(_dense_bare_H(sys, dr, node, 0.0)) + sum(_superD, _fast_cops(sys, node, kw))
        ρ0 = _herm(N; seed=5); U = exp(Matrix(Ld) * (T / 2))
        half = reshape(U * vec(ρ0), N, N); exact = reshape(U * vec(half), N, N)
        @test norm(exact - ρ0) > 0.05
        for on in ons, frame in (on === Array ? (:lab, :interaction) : (:interaction,))
            L, fr = drive_liouvillian(sys, dr; basis=:bare, frame, on, kernels=:fast, kw...)
            sol = solve(L, Qobj(on(ρ0); dims=N), [0.0, T / 2, T])
            @test norm(Array(to_lab(fr, sol.states[end], T).data) - exact) <= tol && norm(Array(to_lab(fr, sol.states[2], T / 2).data) - half) <= tol
            S = Array(sol.states[end].data); @test S == S' && abs(tr(S) - 1) <= 1e-12
            on === Array || continue
            sol2 = solve(L, sol.states[2], [T / 2, T])
            @test norm(Array(sol2.states[end].data) - Array(sol.states[end].data)) <= 1e-10
        end
    end
end

end

println("kernels=:fast against the dense equation, the largest ‖fast − dense‖ / (size of the terms) seen: ", _FAST_WORST[])

# ---- The mode products of src/bare_fast_kernels.jl by themselves (kernel optimisation). Off the host one fiber
#      kernel serves every size of a factor, real or complex, on a 3-d grid. On the host BLAS.

# Y = α X ×mid G + β Y on the (P, n, Q) view of N×N arrays, slab by slab with dense products
function _mode_dense(Y0, X, G, P, n, Q, α, β)
    X3 = reshape(X, P, n, Q); R = reshape(copy(Y0), P, n, Q)
    for q in 1:Q
        R[:, :, q] = α * (X3[:, :, q] * G) + β * R[:, :, q]
    end
    return reshape(R, size(X))
end

# The fiber kernel launched on the host backend as `_bare_mode!` launches it on a device, so that its index maps and
# both of its multiply-add forms run on a machine without a GPU too (the host products themselves are BLAS)
function _fiber_host!(Y, X, G, P, n, Q, α, β, τ=0.0)
    backend = KronFreeCircuits.KernelAbstractions.CPU()
    KronFreeCircuits._bare_fiber_kernel!(backend)(reshape(Y, P, n, Q), reshape(X, P, n, Q), G, ComplexF64(α), ComplexF64(β), iszero(τ) ? nothing : ComplexF64(τ), Val(n);
                                                  ndrange=(P, n, Q), workgroupsize=KronFreeCircuits._bare_fiber_groups(P, n, Q))
    KronFreeCircuits.KernelAbstractions.synchronize(backend)
    return Y
end

# Every axis in the row and in the column geometry, a real and a complex factor, three pairs (α, β) and three shares
# τ of a riding drive (Y = α X ×mid G + τ X + β Y), on both devices. The host's BLAS products refuse τ ≠ 0.
# The shapes take every branch of the work-group rule, P == 1, P up to 8, a P with a divisor up to 8
# and a prime one, a long P that 8 does not divide, n above 32, and with the slow tests a slab count above 64 and a
# group that is widened along p. A real factor on real X gives an output that is real to the bit, and the same for
# imaginary X, so the two parts of X never meet. The kernel is also launched on the host backend for every case.
@testset "bare kernels=:fast: the mode product on raw arrays" begin
    rng = MersenneTwister(71)
    shapes = _SLOW_FAST ? ([3, 4, 2], [5, 33], [11, 2, 3], [5], [8, 9], [16, 3, 2], [2, 37, 7], [67, 2], [2, 2, 5, 5]) : ([3, 4, 2], [5, 33], [11, 2, 3])
    for dims in shapes
        N = prod(dims); X = randn(rng, ComplexF64, N, N); Y0 = randn(rng, ComplexF64, N, N)
        for a in eachindex(dims), geom in (:row, :col)
            n = dims[a]
            P, Q = geom === :row ? (prod(dims[1:a-1]), prod(dims[a+1:end]) * N) : (N * prod(dims[1:a-1]), prod(dims[a+1:end]))
            for G in (randn(rng, n, n), randn(rng, ComplexF64, n, n)), (α, β) in ((1.0, 0.0), (0.3 - 0.7im, 1.0), (-0.5, 0.25 - 0.5im)),
                τ in (0.0, 0.2 + 0.4im, -0.6)
                ref = _mode_dense(Y0, X, G, P, n, Q, α, β) + τ * X
                tol = 1e-13 * (abs(α) * norm(X) * norm(G) + abs(τ) * norm(X) + abs(β) * norm(Y0))
                for on in _DEVICES
                    Gd = on === Array ? on(complex.(G)) : on(G)                # the host products take a complex factor
                    Y = on(copy(Y0))
                    if on === Array && !iszero(τ)
                        @test_throws ArgumentError KronFreeCircuits._bare_mode!(Y, on(X), Gd, P, n, Q, α, β, τ)
                    else
                        KronFreeCircuits._bare_mode!(Y, on(X), Gd, P, n, Q, α, β, τ)
                        @test norm(Array(Y) - ref) <= tol
                    end
                end
                Y = copy(Y0); _fiber_host!(Y, X, G, P, n, Q, α, β, τ)          # the fiber kernel itself, without a device
                @test norm(Y - ref) <= tol
            end
            let G = randn(rng, n, n), Y = copy(Y0)
                _fiber_host!(Y, complex.(real.(X)), G, P, n, Q, 1.0, 0.0)
                @test iszero(imag(Y))
                _fiber_host!(Y, im .* real.(X), G, P, n, Q, 1.0, 0.0)
                @test iszero(real(Y))
            end
            for on in _DEVICES
                on === Array && continue
                G = on(randn(rng, n, n)); Y = on(copy(Y0))
                KronFreeCircuits._bare_mode!(Y, on(complex.(real.(X))), G, P, n, Q, 1.0, 0.0)
                @test iszero(imag(Array(Y)))
                KronFreeCircuits._bare_mode!(Y, on(im .* real.(X)), G, P, n, Q, 1.0, 0.0)
                @test iszero(real(Array(Y)))
            end
        end
    end
end

# The work groups of the fiber kernel. At most 256 items and 64 slabs, no group ragged along a short P, and no
# tiny group on a long one (at least 40 items, which a fiber of 5 outputs and one slab gives).
@testset "bare kernels=:fast: the work groups of the fiber kernel" begin
    for P in (1, 2, 5, 8, 9, 11, 12, 22, 72, 255, 256, 257, 825, 8978, 2^21), n in (1, 2, 3, 5, 7, 24, 32, 33, 64, 870), Q in (1, 2, 21, 64, 65, 10^6)
        a, b, c = KronFreeCircuits._bare_fiber_groups(P, n, Q)
        @test 1 <= a <= min(P, 64) && 1 <= b <= n && 1 <= c <= min(Q, 64) && a * b * c <= 256
        @test P >= 256 || P % a == 0
        @test P < 256 || a * b * c >= 40
    end
    @test KronFreeCircuits._bare_fiber_groups(1000, 5, 1) == (8, 5, 1) && KronFreeCircuits._bare_fiber_groups(1000, 2, 1) == (32, 2, 1)
end

# One test decides between the fiber kernel and BLAS, at build and in every product. Off the host no program has an
# adjoint pass or a gemm from the left, whatever the sizes, and on the host the first axis is a gemm from the left.
@testset "bare kernels=:fast: one decision between the fiber kernel and BLAS" begin
    for ns in ([33, 3], [3, 4, 2])
        sys, nm, ch = _gnode(ns); dr = [_gx(nm[1]) => F0, _gy(nm[end]) => _F2]
        kw = (; c_ops=Any[1 => 0.1 * randn(MersenneTwister(5), ComplexF64, ns[1], ns[1])])
        for on in _DEVICES
            F = first(drive_liouvillian(sys, dr; basis=:bare, on, kernels=:fast, kw...)).data.op
            steps = [F.H0; (s for s in F.drives if s !== nothing)...; F.noise]
            fib = KronFreeCircuits._bare_fibers(F.ref.ρr)
            @test fib == (on !== Array)
            @test fib ? !any(s -> s.kind == 2 || s.left, steps) : any(s -> s.left, steps)
        end
    end
end

# A real factor keeps the real and the imaginary part of the density apart (found
# on the device, where a real factor above 32 levels once went through cuBLAS's Gauss form of the complex product,
# which mixes them). One real drive x alone, energies zero, ρ = 1/N + i ε A / N with A real and antisymmetric. The
# exact right-hand side is (ε/N) [H, A], a commutator of real matrices, far below the rounding of the real part of ρ.
@testset "bare kernels=:fast: a real factor keeps the parts of the density apart" begin
    for (ns, a) in (([3, 33], 2), ([40, 40], 2), ([128], 1)), ε in (1e-8, 1e-12)
        sys, nm, ch = _gnode(ns; g=0, energies=[zeros(n) for n in ns]); node = sys.root.node; N = prod(ns)
        dr = [_gx(nm[a]) => (p, t) -> 0.05]
        A = randn(MersenneTwister(N), N, N); A = (A - A') / 2; A ./= norm(A)
        ρ = Matrix{ComplexF64}(I / N, N, N) + im * (ε / N) * A; ρ = (ρ + ρ') / 2
        Hc = _dense_bare_H(sys, dr, node, 0.0); H = real(Hc)
        @test iszero(imag(Hc))
        ex = (ε / N) * (H * A - A * H)
        for on in _DEVICES
            L = first(drive_liouvillian(sys, dr, node; basis=:bare, frame=:lab, on, kernels=:fast))
            prog = L.data.op.drives[1]                      # the drive has a fast program, and every product of it a real factor
            @test prog !== nothing && any(s -> s.kind == 1, prog) && all(s -> s.kind == 2 || !isempty(s.Gr), prog)
            on === Array || @test !any(s -> s.kind == 2 || s.left, prog)
            w = reshape(Array(_rhs(L, on(vec(ρ)), 0.0)), N, N)
            @test norm(w - ex) <= 1e-13 * norm(ex)
        end
    end
end

# The reference path on the device at the suite's measure. Children [3, 64], energies and terms zero, S + iεK on
# child 2 (ε = 1e-10 and 1e-25) as a drive port and, through the port's KronFreeOperator, as a collapse operator,
# ρ = R real symmetric. On the device `:reference` loses the small part of the answer through this complex factor, and
# so does `:fast` for the KronFreeOperator (which it applies as `:reference` does), while the whole answer stays right
# to 1e-13 of the size of the terms, and so do both kernels on the host. A regression beyond that shows here.
@testset "bare kernels: the reference path on the device at the suite's measure, a complex factor of 64 levels" begin
    ns = [3, 64]; n = 64; N = 192; rng = MersenneTwister(n + 7)
    S = randn(rng, n, n); S = (S + S') / 2; S ./= maximum(abs, S)
    K = randn(rng, n, n); K = (K - K') / 2; K ./= maximum(abs, K)
    R = randn(rng, N, N); R = (R + R') / 2; R ./= norm(R)
    for ε in (1e-10, 1e-25)
        sys, nm, ch = _gnode_terms(ns, _zero_terms(ns); energies=[zeros(3), zeros(n)], extra=[Dict{Symbol,Any}(), Dict{Symbol,Any}(:v => S + im * ε * K)])
        Lv = _on_axis(ns, 2, S + im * ε * K); H = 2π * 0.05 * Lv; dr = _drv(nm, Any[(2, :v) => (p, t) -> 0.05])
        exD = Lv * R * Lv' - (Lv' * Lv * R + R * Lv' * Lv) / 2
        for on in _DEVICES, kern in (:reference, :fast)
            W = reshape(Array(_rhs(first(drive_liouvillian(sys, dr; basis=:bare, frame=:lab, on, kernels=kern)), on(vec(ComplexF64.(R))), 0.3)), N, N)
            @test norm(W - (-im * (H * R - R * H))) <= 1e-13 * opnorm(H) * norm(R)
            O = port_operator(sys, (nm[2], Port(:v, 0)); on)
            L = first(drive_liouvillian(sys, Pair[]; basis=:bare, frame=:lab, on, kernels=kern, c_ops=Any[O]))
            WD = reshape(Array(_rhs(L, on(vec(ComplexF64.(R))), 0.3)), N, N)
            @test norm(WD - exD) <= 1e-13 * opnorm(Lv)^2 * norm(R)
        end
    end
end

if _SLOW_FAST
# A child above 32 levels with a complex factor (the drive y and a complex local operator on it) on the first axis, in
# the middle and on the last axis, against the dense equation on both devices
@testset "bare kernels=:fast: complex factors above 32 levels on every axis" begin
    rng = MersenneTwister(43)
    for (ns, big) in (([65, 2], 1), ([2, 40, 3], 2), ([3, 48], 2))
        sys, nm, ch = _gnode(ns); node = sys.root.node; dr = [_gy(nm[big]) => F0, _gx(nm[1]) => _F2]
        kw = (; c_ops=Any[big => 0.05 * randn(rng, ComplexF64, ns[big], ns[big]), big => 0.05 * randn(rng, ns[big], ns[big])])
        _check_fast(sys, dr, node, kw; ts=(0.7, 1e5))
    end
end

# A grid with more groups along q than the device takes (65535) is launched on the linear grid instead. P = 2 and
# n = 2 on N = 4096 has 2^22 slabs in groups of 64.
if length(_DEVICES) > 1
@testset "bare kernels=:fast: a grid beyond the device's group count" begin
    N = 4096; P, n, Q = 2, 2, N * N ÷ 4
    rng = MersenneTwister(72); X = randn(rng, ComplexF64, N, N); G = randn(rng, ComplexF64, 2, 2)
    @test Q ÷ KronFreeCircuits._bare_fiber_groups(P, n, Q)[3] > 65535
    X3 = reshape(X, P, n, Q); R = similar(X3)
    for j in 1:2
        R[:, j, :] .= X3[:, 1, :] .* G[1, j] .+ X3[:, 2, :] .* G[2, j]
    end
    on = _DEVICES[2]; Y = on(zeros(ComplexF64, N, N))
    KronFreeCircuits._bare_mode!(Y, on(X), on(G), P, n, Q, 1.0, 0.0)
    @test norm(Array(Y) - reshape(R, N, N)) <= 1e-13 * norm(X) * norm(G)
end
end
println("kernels=:fast against the dense equation, the largest scaled difference with the slow cases of the mode products: ", _FAST_WORST[])
end # _SLOW_FAST

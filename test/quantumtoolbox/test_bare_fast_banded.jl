# ---- kernels=:fast with operators of few bands, a resonator's lowering operator above all. A collapse operator of few
#      bands is one pass of a kernel of its own, and a coupling or drive factor of few bands is a banded product.
#      `_check_fast` of test_bare_fast.jl compares each case with the dense Lindblad equation and with :reference, at
#      several times on one object, in both frames, on both devices, also for α and β other than (1, 0).
_xq(n) = _lower(n) + _lower(n)'                                       # x and p of a resonator, real and complex
_xp(n) = im * (_lower(n)' - _lower(n))
_ladder_extra(ns) = [Dict{Symbol,Any}(:q => _xq(n), :p => _xp(n)) for n in ns]
_fast_op(sys, dr, on; kw...) = first(drive_liouvillian(sys, dr; basis=:bare, on, kernels=:fast, kw...)).data.op

@testset "bare kernels=:fast: collapse operators of few bands" begin
    ns = [4, 5, 3]; rng = MersenneTwister(81); z = 0.2 * cis(0.7); g(n) = randn(rng, ComplexF64, n, n)
    sys, nm, ch = _gnode(ns); node = sys.root.node; dr = [_gx(nm[1]) => F0, _gy(nm[2]) => _F2]
    band(M) = (n = size(M, 1); KronFreeCircuits.BandedOp(n, [1], [[i < n ? M[i, i+1] : 9.9 for i in 1:n]]))    # an unused slot is no entry
    a1, a2, a3 = _lower.(ns); b(k) = (0, 0, nothing, k)
    shared(p, q) = _hand(ns, (0.3, (p, _lower(ns[p]))), (0.2im, (q, _lower(ns[q]))))
    banded = KronFreeCircuits.KronFreeOperator(ns, [KronFreeCircuits.AxisTerm(0.3, [(1, band(a1))]), KronFreeCircuits.AxisTerm(z, [(3, band(a3))])]; on=Array, hermitian=false)
    cases = Any[
        ("a on the first axis", Any[1 => 0.3a1], b(1)), ("a on the middle axis", Any[2 => 0.3a2], b(1)), ("a on the last axis", Any[3 => 0.3a3], b(1)),
        ("complex weights", Any[2 => a2 * Diagonal(0.3 .* cis.(1.0:5))], b(1)),
        ("a†", Any[2 => 0.3a2'], b(1)), ("a + c", Any[2 => z * a2 + (0.4 - 0.1im) * I], b(1)), ("a² + a†", Any[2 => 0.1 * a2^2 + z * a2'], b(1)),
        ("a shared loss, neighbors", Any[shared(1, 2)], b(1)), ("a shared loss, axes 1 and 3", Any[(shared(1, 3), 0.7 - 0.2im)], b(1)),
        ("a shared loss, factors given as bands", Any[(banded, 0.9)], b(1)),
        ("a two-mode product", Any[_hand(ns, (z, (1, a1), (2, a2' * a2)))], b(1)),
        ("several", Any[1 => 0.3a1, shared(2, 3), 2 => z * a2, 3 => 0.1a3'], b(4)),
        ("beside a dense one, a jump and dephasing", Any[2 => 0.3a2, 2 => 0.2g(5), 2 => _E(5, 1, 3, 0.4im), 2 => Matrix(Diagonal(0.1:0.1:0.5)), shared(1, 2)],
         (1, 1, Float64, 2)),
        # not on this route. Rounding-size entries off the band are entries, and weights whose products leave the normal range
        ("rounding off the band", Any[2 => 0.3a2 + 1e-17 * g(5)], (1, 1, nothing)), ("a subnormal entry", Any[2 => (M = 0.3a2; M[1, 2] = 5e-324; M)], (1, 0, Float64)),
        ("a shared loss with a tiny part", Any[_hand(ns, (0.3, (1, a1)), (1e-170, (2, a2)))], (0, 0, nothing)),
    ]
    for (label, c_ops, want) in cases
        @testset "$label" begin
            _check_fast(sys, dr, node, (; c_ops); want, ts=(0.0, 0.7))
        end
    end
    # weights whose squares nearly overflow, on a density that brings the answer back into range
    M = 1e152 * a2; ρ = 1e-300 * _herm(60; seed=7)
    for on in _DEVICES
        out(kernels) = Array(_rhs(first(drive_liouvillian(sys, dr; basis=:bare, on, kernels, c_ops=Any[2 => M])), on(vec(ρ)), 0.7))
        @test _fast_op(sys, dr, on; c_ops=Any[2 => M]).nbanded == 0 && norm(out(:fast) - out(:reference)) <= 1e-12 * norm(out(:reference))
        # a stack of two densities gives each its own answer
        L = first(drive_liouvillian(sys, dr; basis=:bare, on, kernels=:fast, c_ops=Any[2 => 0.3a2, shared(1, 3)]))
        ρs = [vec(_herm(60; seed)) for seed in (7, 8)]; S = Array(L.data * on(reduce(hcat, ρs)))
        @test all(k -> norm(S[:, k] - Array(L.data * on(ρs[k]))) <= 1e-14 * norm(S[:, k]), 1:2)
    end
end

# Couplings and drives of few bands. A real and a complex banded factor on every axis, alone and beside a dense one, a
# drive that rides on a coupling with a changing coefficient, and one with products of its own.
@testset "bare kernels=:fast: banded products of the couplings and the drives" begin
    for ns in ([4, 5, 3], [5, 18]), (u, v) in ((:q, :q), (:q, :p), (:x, :q), (:p, :x))
        n = length(ns); extra = _ladder_extra(ns)
        terms = Any[(0.07, [(1, u), (n, v)]), (0.05, [(n - 1, :q), (n, :y)]), (0.02, [(k, :p) for k in 1:n])]
        sys, nm, ch = _gnode_terms(ns, terms; extra); dr = _drv(nm, Any[(n, v) => F0, (1, u) => _FS, (1, :p) => _F2])
        _check_fast(sys, dr, sys.root.node, (;); ts=(0.0, 0.7, -2.1))
        for on in _DEVICES
            F = _fast_op(sys, dr, on); steps = [s for s in _steps(F) if s.kind == 1]
            @test any(s -> !isempty(s.os), steps) && all(s -> length(s.os) in (0, 2), steps) && !isempty(_riders(F))
            @test all(s -> isempty(s.os) || !s.left, steps)
        end
    end
end

# A last mode of one level, where a row axis of the node has as many entries before it as a column axis has.
@testset "bare kernels=:fast: a drive riding beside a mode of one level" begin
    for ns in ([4, 1], [5, 3, 1])
        n = length(ns)
        sys, nm, ch = _gnode_terms(ns, Any[(0.07, [(1, :x), (n, :x)]), (0.05, [(k, :x) for k in 1:n-1])]); dr = _drv(nm, Any[(1, :x) => F0])
        _check_fast(sys, dr, sys.root.node, (;); ts=(0.0, 0.7))
        @test all(on -> !isempty(_riders(_fast_op(sys, dr, on))), _DEVICES)
    end
end

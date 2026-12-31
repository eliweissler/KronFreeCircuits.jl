# A chain of sites on the device. Its plans, its memory and its rounding. `kept` and `plans` are those of test_kept_plans.jl.
using Random
using KronFreeCircuits: _SiteProduct, _apply_sites!, _contract_axis!

@testset "a sum of products as a chain of sites on the device" begin
    check_site_products(CuArray)
end

@testset "one chain of sites on states of several kinds on the device" begin
    check_site_product_states(CuArray)
end

# X[p, l, g, k, q] with r = (l, k), where the matrix leaves the axis g alone
@testset "a product on an axis in two parts ($T)" for T in (Float64, ComplexF32), (p, l, g, k, q) in ((4, 3, 5, 2, 6), (1, 3, 5, 2, 1), (4, 1, 5, 2, 3), (4, 3, 1, 2, 3), (4, 3, 5, 1, 3))
    r′ = 7; M, X, Y0 = rand(T, r′, l * k), rand(T, p, l, g, k, q), rand(T, p, g, r′, q)
    MX = permutedims(reshape(reshape(permutedims(X, (1, 3, 5, 2, 4)), :, l * k) * transpose(M), p, g, q, r′), (1, 2, 4, 3))
    for on in (Array, CuArray)
        @test Array(_contract_axis!(on(Y0), on(M), on(X), p, 0.7, -2; lead=l, gap=g)) ≈ T(0.7) * MX - 2Y0
        @test_throws DimensionMismatch _contract_axis!(on(Y0), on(M), on(X), p; lead=l, gap=11)                 # X is no multiple of 11
    end
end

# A star of four children with two drives, in the groups that the rule gives and with every child on its own
@testset "the plans and the memory of a chain of sites (limit $limit)" for limit in (100, 1)
    rng = MersenneTwister(3); dims = [10, 10, 10, 10]; N = 10^4
    terms = _site_terms(rng, dims, [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)], [(1,), (4,)]); ω = [40 .* rand(rng, d) for d in dims]
    S = _SiteProduct(CuArray, dims, terms, ω, randn(rng, N); limit); X = CuArray(randn(rng, ComplexF64, N, 8)); Y = similar(X)
    apply(m, t=0.4, S=S) = _apply_sites!(view(Y, :, 1:m), S, view(X, :, 1:m), t, (0.7, -0.2im), true, false)
    empty!(kept()); fresh = deepcopy(S); apply(4); taken = CUDA.@allocated apply(4, 0.4, fresh)
    @test taken <= sum(sizeof, fresh.scratch) + sum(p -> sizeof(p.workspace), plans())      # the scratch is made once, in its full size
    apply(8); made = plans()
    @test length(made) == 2length(S.sites)
    scratch = copy(S.scratch); foreach(apply, (4, 8, 4, 8))
    @test Set(plans()) == Set(made)                              # no width needs a new plan the second time
    @test all(S.scratch .=== scratch)
    # what one application takes from the pool are the workspaces of its plans
    @test (CUDA.@allocated apply(8, 1.3)) <= sum(p -> sizeof(p.workspace), made)
    # an input with gaps is copied, so that every site has a plan of the library for it too
    empty!(kept()); w = Array(_apply_sites!(similar(Y, N, 4), S, view(X, :, 1:2:7), 0.4, (0.7, -0.2im), true, false))
    @test length(plans()) == length(S.sites)
    @test w ≈ Array(apply(8))[:, 1:2:7] rtol = 1e-13
    # two arrays for all bonds, as wide as the widest bond that each of them serves
    bonds = [s.bond for s in S.sites[1:end-1]]
    @test length.(S.scratch) == 8N .* [maximum(bonds[1:2:end]), maximum(bonds[2:2:end]; init=0)]
end

# A complex contraction of the library is right to rounding of the largest part of its input. So the error is that of the whole.
@testset "a small part next to a large one" begin
    rng = MersenneTwister(8); dims = [67, 8, 9]; N = prod(dims); terms = _site_terms(rng, dims, [(1, 2), (2, 3)], [(1,)]); ω = [40 .* rand(rng, d) for d in dims]; D = randn(rng, N)
    on_both(terms, D) = [_SiteProduct(on, dims, terms, ω, D) for on in (Array, CuArray)]; apply(S, X, t, on) = Array(_apply_sites!(on(zero(X)), S, on(X), t, (0.7,), true, false))
    x = randn(rng, ComplexF64, N, 2); host, card = on_both(terms, D)
    for X in (complex.(real(x), 1e-12 .* imag(x)), x .* ifelse.(rand(rng, N, 2) .< 0.5, 1.0, 1e-12)), t in (0.0, 1.0, 1000.0)
        a, b = apply(host, X, t, Array), apply(card, X, t, CuArray)
        @test norm(b - a) <= 1e-14 * norm(a)
    end
    # couplings of 1e-6 next to a drive of 1
    drive = filter(((_, j, _),) -> j == 1, terms); weak = [(1e-6a, j, Fs) for (a, j, Fs) in terms if j == 0]
    alone, _ = on_both([weak; (0.0, 1, drive[1][3])], 0 .* D); _, both = on_both([weak; drive], D); _, without = on_both(drive, D)
    for t in (0.0, 1.0, 1000.0)
        w = apply(both, x, t, CuArray)
        @test norm(w - apply(without, x, t, CuArray) - apply(alone, x, t, Array)) <= 1e-14 * norm(w)
    end
end

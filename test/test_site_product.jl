using KronFreeCircuits: _SiteProduct, _neighbor_groups

@testset "groups of neighbors" begin
    @test _neighbor_groups([10, 10, 10, 10], 1:4, 100) == [1:2, 3:4]
    @test _neighbor_groups([22, 22, 22], 1:3, 100) == [1:1, 2:2, 3:3]
    @test _neighbor_groups([4, 5, 5, 2, 50, 3], 1:6, 100) == [1:3, 4:5, 6:6]              # a group of 100 states is still one
    @test _neighbor_groups([10, 10, 10, 10], [1, 2, 4], 100) == [1:2, 4:4]
    @test _neighbor_groups([2, 2, 2, 2], [1, 3, 4], 100) == [1:1, 3:4]                    # an idle child is never joined
    @test _neighbor_groups([300, 2], 1:2, 100) == [1:1, 2:2]                              # a large child is a group of its own
    @test _neighbor_groups([3, 4, 5], 1:3, 1) == [1:1, 2:2, 3:3] && _neighbor_groups([3, 4, 5], 1:3, 10^6) == [1:3]
    @test isempty(_neighbor_groups([3, 4], Int[], 100))
end

@testset "a sum of products as a chain of sites" begin
    check_site_products(Array)
end

@testset "one chain of sites on states of several kinds" begin
    check_site_product_states(Array)
end

# The bond has one value for the terms that have not begun, one for each left part that is open, and one for those that are done.
@testset "terms share what is open between two sites" begin
    n = [rand(d, d) for d in (3, 4, 3, 4)]; ω, D, dims = zeros.((3, 4, 3, 4)), zeros(144), [3, 4, 3, 4]
    pair(a, b) = (0.3, 0, [(a, n[a]), (b, n[b])]); one(a, k) = (1.0, k, [(a, n[a])])
    bonds(terms, limit) = [s.bond for s in _SiteProduct(Array, dims, terms, ω, D; limit).sites]
    star = [pair(1, 2), pair(1, 3), pair(1, 4), pair(2, 3), pair(2, 4), pair(3, 4), one(1, 1), one(4, 2)]
    @test bonds(star, 1) == [3, 4, 5, 1] && bonds(star, 12) == [4, 1] && bonds(star, 10^6) == [1]
    @test bonds([pair(1, 2), pair(2, 3), pair(3, 4)], 1) == [2, 3, 2, 1]
    @test bonds([one(2, 1)], 1) == [1] && bonds([pair(1, 4)], 1) == [1, 1]
end

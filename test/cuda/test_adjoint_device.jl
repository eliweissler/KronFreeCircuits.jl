using Random
using KronFreeCircuits: DenseOp, DiagonalOp, BandedOp, ShiftOp, AxisTerm, KronFreeOperator, with_shared_scratch

# The adjoint of a device operator stays on the device, and its block apply is that of the host adjoint.
@testset "adjoint of a KronFreeOperator on the device" begin
    rng = MersenneTwister(74)
    for T in (Float64, ComplexF64), dense_factor in (true, false), cap in (1, 5)
        f(d) = T <: Real ? randn(rng, d) : randn(rng, ComplexF64, d)
        terms = AxisTerm[AxisTerm(T <: Real ? 0.7 : 0.7 - 0.3im, [(1, BandedOp(3, [-1, 0, 2], [f(3) for _ in 1:3])), (2, ShiftOp(4, 1, T(1.5)))]),
                         AxisTerm(1.0, [(2, DiagonalOp(f(4)))]), AxisTerm(-0.4, [(3, ShiftOp(2, -1, T(0.9)))])]
        dense_factor && push!(terms, AxisTerm(0.5, [(1, DenseOp(randn(rng, T, 3, 3))), (3, DenseOp(randn(rng, T, 2, 2)))]))
        Oh = KronFreeOperator([3, 4, 2], terms; constant=T <: Real ? 0.2 : 0.2 + 0.1im, block_capacity=cap, hermitian=false)
        Od = KronFreeOperator([3, 4, 2], terms; constant=T <: Real ? 0.2 : 0.2 + 0.1im, block_capacity=cap, hermitian=false, on=CuArray)
        Ad = Od'
        @test Ad.on === CuArray && Ad.diag isa CuArray && eltype(Ad) == T && length(Ad.buf1) == length(Od.buf1)
        X = T <: Real ? randn(rng, 24, 3) : randn(rng, ComplexF64, 24, 3)
        Y = T <: Real ? randn(rng, 24, 3) : randn(rng, ComplexF64, 24, 3)
        @test isapprox(Array(Ad * CuArray(X)), Oh' * X; rtol=1e-13)
        @test isapprox(X' * Array(Od * CuArray(Y)), (Y' * Array(Ad * CuArray(X)))'; rtol=1e-13)
        @test isapprox(Array(Ad' * CuArray(X)), Oh * X; rtol=1e-13)
        S = with_shared_scratch(Ad, Od)
        @test S.buf1 === Od.buf1 && isapprox(Array(S * CuArray(X)), Oh' * X; rtol=1e-13)
    end
end

@testset "adjoint of a KronFreeOperator on the device, fuzzed" begin
    check_adjoint_fuzz(CuArray)
end

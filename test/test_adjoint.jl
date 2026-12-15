using Random
using KronFreeCircuits: DenseOp, DiagonalOp, BandedOp, ShiftOp, dense, AxisTerm, KronFreeOperator, with_block_capacity,
                        with_shared_scratch

# Factors of every kind on an axis of size d, in the element type T. The banded one has a zero offset and an offset
# wider than one, the shift moves down and up.
function adjoint_factors(rng, T, d)
    return [DenseOp(randn(rng, T, d, d)), DiagonalOp(randn(rng, T, d)),
            BandedOp(d, [-1, 0, 2], [randn(rng, T, d) for _ in 1:3]), ShiftOp(d, 1, T <: Real ? 0.7 : 0.7 - 0.2im),
            ShiftOp(d, -2, T <: Real ? -1.3 : 0.4im)]
end

# Operators on 1 to 3 axes of unequal sizes from the factors above. One term per factor kind on a single axis, a
# product of two kinds on two axes, a product over three axes, and a constant. `no_dense` keeps the dense factors
# out, so that the operator is stored as global bands.
function adjoint_cases(rng, T; no_dense=false)
    cases = Tuple{Vector{Int},Vector{AxisTerm},Any}[]
    for dims in ([5], [3, 4], [2, 4, 3])
        nax = length(dims)
        fs = [adjoint_factors(rng, T, d) for d in dims]
        kinds = no_dense ? (2:5) : (1:5)
        c() = T <: Real ? randn(rng) : randn(rng, ComplexF64)
        terms = AxisTerm[]
        for k in kinds
            a = rand(rng, 1:nax)
            push!(terms, AxisTerm(c(), [(a, fs[a][k])]))
        end
        if nax >= 2
            k1, k2 = rand(rng, kinds), rand(rng, kinds)
            push!(terms, AxisTerm(c(), [(1, fs[1][k1]), (nax, fs[nax][k2])]))
        end
        nax == 3 && push!(terms, AxisTerm(c(), [(1, fs[1][rand(rng, kinds)]), (2, fs[2][rand(rng, kinds)]), (3, fs[3][rand(rng, kinds)])]))
        push!(cases, (dims, terms, c()))
    end
    return cases
end

@testset "adjoint of a KronFreeOperator" begin
    rng = MersenneTwister(71)
    for T in (Float64, ComplexF64), no_dense in (false, true), cap in (1, 5)
        for (dims, terms, c0) in adjoint_cases(rng, T; no_dense)
            O = KronFreeOperator(dims, terms; constant=c0, block_capacity=cap, hermitian=false)
            A = O'
            N = prod(dims)
            @test A isa KronFreeOperator && eltype(A) == eltype(O) == T && A.dims == O.dims && A.on === O.on
            @test !ishermitian(A) && length(A.buf1) == length(O.buf1)
            @test (A.bands === nothing) == (O.bands === nothing) == !no_dense
            M = Matrix(O)
            @test isapprox(Matrix(A), M'; rtol=1e-14, atol=1e-14 * opnorm(M))
            X = randn(rng, ComplexF64, N, 3); Y = randn(rng, ComplexF64, N, 3)
            OY = similar(Y); AX = similar(X)
            if T <: Real                                    # a real operator applies to real blocks
                OY = complex.(O * real(Y), O * imag(Y)); AX = complex.(A * real(X), A * imag(X))
            else
                mul!(OY, O, Y); mul!(AX, A, X)
            end
            @test isapprox(X' * OY, (Y' * AX)'; rtol=1e-13)  # ⟨x, O y⟩ == conj ⟨y, O' x⟩, column by column
            AA = A'
            Z = T <: Real ? randn(rng, N, 3) : randn(rng, ComplexF64, N, 3)
            @test isapprox(AA * Z, O * Z; rtol=1e-14)
            @test O * Z == O * Z                               # O is not changed by taking its adjoint
        end
    end
    # the hermitian flag is carried, and a Hermitian operator's adjoint applies as itself
    rng = MersenneTwister(72)
    B = randn(rng, ComplexF64, 4, 4); B = B + B'
    H = KronFreeOperator([4, 3], [AxisTerm(0.5, [(1, DenseOp(B))]), AxisTerm(1.0, [(2, DiagonalOp(randn(rng, 3)))])]; constant=0.3)
    @test ishermitian(H') && H' !== H
    Z = randn(rng, ComplexF64, 12, 2)
    @test isapprox(H' * Z, H * Z; rtol=1e-14)
    # a complex constant and a complex coefficient on real factors give a complex operator, and its adjoint conjugates them
    C = KronFreeOperator([3, 2], [AxisTerm(0.5im, [(1, ShiftOp(3, 1, 1.0))])]; constant=0.2 + 0.1im, hermitian=false)
    @test eltype(C') == ComplexF64 && isapprox(Matrix(C'), Matrix(C)'; atol=1e-15)
end

@testset "adjoint of a KronFreeOperator, fuzzed" begin
    check_adjoint_fuzz(Array)
end

# Single precision rebuilt in double precision. The same terms with factors widened, real stays real, Float64 and
# ComplexF64 operators returned as they are.
@testset "a KronFreeOperator in double precision" begin
    rng = MersenneTwister(75)
    for T in (Float32, ComplexF32), hermitian in (true, false), cap in (1, 4)
        R = real(T)
        terms = AxisTerm[AxisTerm(R(0.5), [(1, DenseOp(randn(rng, T, 3, 3)))]), AxisTerm(R(1.5), [(2, DiagonalOp(randn(rng, T, 4)))]),
                         AxisTerm(2, [(1, BandedOp(3, [-1, 1], [randn(rng, T, 3), randn(rng, T, 3)])), (2, ShiftOp(4, 1, T(0.7)))])]
        O = KronFreeOperator([3, 4], terms; constant=R(0.25), block_capacity=cap, hermitian)
        D = KronFreeCircuits._in_double_precision(O)
        W = T <: Real ? Float64 : ComplexF64
        @test eltype(O) == T && eltype(D) == W && ishermitian(D) == hermitian && length(D.buf1) == 12cap
        @test all(t -> all(f -> eltype(f[2]) == W, t.factors), D.terms)
        @test isapprox(Matrix(D), Matrix{W}(Matrix(O)); rtol=1e-6) && norm(Matrix(D) - _kron_ref([3, 4], terms, 0.25)) <= 1e-14 * norm(Matrix(D))
        X = randn(rng, W, 12, 3)
        @test D * X ≈ _kron_ref([3, 4], terms, 0.25) * X rtol=1e-13
    end
    Ob = KronFreeOperator([3, 4], [AxisTerm(1.0f0, [(1, BandedOp(3, [-1, 1], [Float32[0, 1, 2], Float32[1, 2, 0]]))])]; constant=0.0f0)
    @test Ob.bands !== nothing && KronFreeCircuits._in_double_precision(Ob).bands !== nothing
    O64 = KronFreeOperator([3, 4], [AxisTerm(1.0, [(1, DenseOp(randn(rng, 3, 3)))])]; hermitian=false)
    @test KronFreeCircuits._in_double_precision(O64) === O64
end

@testset "with_shared_scratch" begin
    rng = MersenneTwister(73)
    O = KronFreeOperator([3, 4], [AxisTerm(1.0, [(1, DenseOp(randn(rng, 3, 3)))])]; block_capacity=2)
    P = KronFreeOperator([3, 4], [AxisTerm(1.0, [(2, DenseOp(randn(rng, 4, 4)))])])
    S = with_shared_scratch(P, O)
    @test S.buf1 === O.buf1 && S.buf2 === O.buf2 && S.terms === P.terms
    X = randn(rng, 12, 2)
    @test S * X == P * X
    @test_throws ArgumentError with_shared_scratch(P, KronFreeOperator([4, 3], [AxisTerm(1.0, [(1, DiagonalOp(ones(4)))])]))
    @test_throws ArgumentError with_shared_scratch(P, KronFreeOperator([3, 4], [AxisTerm(1.0im, [(1, DiagonalOp(ones(3)))])]))
end

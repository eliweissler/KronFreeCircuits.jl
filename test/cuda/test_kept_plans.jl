using Test, LinearAlgebra, Random, CUDA, cuTENSOR, KronFreeCircuits
using KronFreeCircuits: AxisTerm, DenseOp, DiagonalOp, KronFreeOperator, ITensors, _OperatorTerm, _contract!, _contract_axis!, _share, solve

const CUDAExt = Base.get_extension(KronFreeCircuits, :KronFreeCircuitsCUDAExt)
kept() = CUDAExt._kept_plans(cuTENSOR.handle())                 # the plans of this task
plans() = [p.plan for p in kept()]

# A factor that is no `CuArray`, so its contraction goes through the ITensors `mul!`, which makes a plan in every call.
struct Unplanned{T} <: AbstractMatrix{T}
    M::CuMatrix{T}
end
Base.size(F::Unplanned) = size(F.M)
ITensors.itensor(F::Unplanned, inds) = ITensors.itensor(F.M, inds)
unplanned(H::KronFreeOperator) = _share(H, similar(H.buf1), similar(H.buf2);
    terms=_OperatorTerm[typeof(t)(t.coeff, [(a, op, op isa DenseOp ? Unplanned(M) : M) for (a, op, M) in t.factors]) for t in H.terms])

# A device operator with one term, which has a dense factor on each of the given axes, and a block for it.
function dense_operator(T, dims, axes...; w=1)
    rng = MersenneTwister(81)
    H = KronFreeOperator(dims, [AxisTerm(T(0.7), [(k, DenseOp(randn(rng, T, dims[k], dims[k]))) for k in axes])];
                         constant=zero(T), block_capacity=w, hermitian=false, on=CuArray)
    return H, CuArray(randn(rng, T, prod(dims), w))
end

# Whether `H * x` has the bits of the ITensors `mul!`, and how many plans that application of `H` made.
function apply(H, x)
    before = plans()
    y = Array(H * x)
    made = count(p -> all(q -> q !== p, before), plans())
    return isequal(y, Array(unplanned(H) * x)), made
end

@testset "kept plans" begin

@testset "same bits as the ITensors mul! ($T)" for T in (Float32, Float64, ComplexF32, ComplexF64)
    dims = [6, 7, 18, 5]                # the first axis, a short and a long one in the middle, and the last
    for axes in (1, 2, 3, 4, 1:4), w in (1, 4)
        H, X = dense_operator(T, dims, axes...; w=w + 2)
        x = view(X, :, 2:w+1); y = view(similar(X), :, 3:w+2)   # both start inside a larger block
        reference = Array(mul!(copy(y), unplanned(H), x))
        empty!(kept())
        for _ in 1:3
            @test isequal(Array(mul!(y, H, x)), reference)
        end
        @test length(kept()) == length(axes)
    end
end

@testset "real and complex numbers in one application" begin
    empty!(kept())
    H, x = dense_operator(Float64, [6, 5], 1); Hc, z = dense_operator(ComplexF64, [6, 5], 1)
    @test apply(H, z) == (true, 1)      # the real and the imaginary part, one after another
    @test apply(Hc, x) == (true, 0)     # ITensors converts the real vector
end

@testset "a plan is made once for a contraction" begin
    empty!(kept())
    # Each case needs a plan of its own and comes after those whose plan would stay inside its arrays.
    for (T, dims, k, w) in ((Float32, [6, 7], 1, 2), (Float32, [6, 7], 1, 3), (Float32, [7, 6], 1, 3), (Float32, [6, 7], 2, 3),
                            (Float64, [6, 7], 1, 3), (ComplexF32, [6, 7], 1, 3), (ComplexF64, [6, 7], 1, 3),
                            (Float64, [4, 4, 4, 4], 2, 1), (Float64, [4, 4, 4, 4], 3, 1),
                            (Float64, [6, 4, 7], 2, 1), (Float64, [7, 4, 6], 2, 1))
        H, x = dense_operator(T, dims, k; w)
        @test apply(H, x) == (true, 1)
        @test apply(H, x) == (true, 0)
        @test apply(H, CuArray(2 .* Array(x))) == (true, 0)     # other data in another place
        H, x = dense_operator(T, dims, k; w)
        @test apply(H, x) == (true, 0)                          # another operator of the same shape
    end
    @test length(kept()) == 11
end

# An array with other strides than a `CuArray` of its size has.
struct Padded{T,N} <: AbstractArray{T,N}
    parent::CuArray{T,N}
    dims::Dims{N}
end
Base.size(A::Padded) = A.dims
Base.strides(A::Padded) = strides(A.parent)
Base.unsafe_convert(::Type{CuPtr{Cvoid}}, A::Padded) = Base.unsafe_convert(CuPtr{Cvoid}, A.parent)
cuTENSOR.CuTensorDescriptor(A::Padded{T}) where {T} =
    cuTENSOR.CuTensorDescriptor(collect(Int64, size(A)), collect(Int64, strides(A)), T)

@testset "labels, strides, options and streams have plans of their own" begin
    op = cuTENSOR.OP_IDENTITY; bits(C) = Array(C isa Padded ? C.parent : C)
    square() = CuArray(rand(4, 4)); padded() = Padded(CuArray(rand(6, 4)), (4, 4))
    function same(; C=square(), A=square(), B=square(), c=(1, 3), a=(1, 2), b=(2, 3), options...)
        CUDAExt._contract_kept!(C, c, A, a, B, b; options...)
        result = bits(C)
        # the call of the cuTENSOR.jl `mul!`, with its JIT mode
        cuTENSOR.contract!(1, A, collect(a), op, B, collect(b), op, 0, C, collect(c), op, op;
                           jit=cuTENSOR.JIT_MODE_DEFAULT, options...)
        return isequal(result, bits(C))
    end
    cases = ((;), (; c=(3, 1)), (; a=(2, 1)), (; b=(3, 2)), (; C=padded()), (; A=padded()), (; B=padded()),
             (; jit=cuTENSOR.JIT_MODE_NONE), (; workspace=cuTENSOR.WORKSPACE_DEFAULT))
    empty!(kept())
    for _ in 1:2                        # the plans are made the first time and found the second time
        @test all(case -> same(; case...), cases)
        @test length(kept()) == length(cases)
    end
    @test stream!(same, CuStream())
    @test length(kept()) == length(cases) + 1
end

@testset "one plan serves arrays that start at any element ($T)" for T in (Float64, ComplexF32)
    i, j, k = ITensors.Index.((8, 6, 4))
    at(shift, inds...) = reshape(view(CuArray(rand(T, 200)), shift .+ (1:prod(ITensors.dim.(inds)))), ITensors.dim.(inds))
    empty!(kept())
    for (c, a, b) in ((1, 0, 0), (0, 0, 0), (16, 0, 0), (0, 32, 0), (0, 3, 0), (0, 0, 8), (5, 7, 11))
        C, A, B = at(c, i, k), at(a, i, j), at(b, j, k)
        D = CuArray(zeros(T, 8, 4))
        _contract!(D, (i, k), Unplanned(A), (i, j), B, (j, k))
        contract() = _contract!(C, (i, k), A, (i, j), B, (j, k))
        contract(); CUDA.synchronize()
        @test (CUDA.@allocated contract()) == 0                 # no array is copied to another place
        @test isequal(Array(C), Array(D)) && Array(C) ≈ Array(A) * Array(B)
    end
    @test length(kept()) == 1
end

# C = α A B + β C on labels in an order that no single matrix product has.
@testset "one plan serves every α and β ($T)" for T in (Float32, Float64, ComplexF32, ComplexF64)
    i, j, k, l = ITensors.Index.((8, 6, 4, 5))
    A, B, C0 = rand(T, 8, 6), rand(T, 5, 6, 4), rand(T, 5, 8, 4)
    AB = stack(B[:, :, c] * transpose(A) for c in 1:4)
    dA, dB = CuArray(A), CuArray(B)
    contract(C, αβ...) = Array(_contract!(CuArray(C), (l, i, k), dA, (i, j), dB, (l, j, k), αβ...))
    numbers = T <: Complex ? (1, 0, -0.5, 0.3 - 2im) : (1, 0, -0.5, 3)
    empty!(kept())
    for α in numbers, β in numbers
        @test contract(C0, α, β) ≈ T(α) * AB + T(β) * C0
    end
    @test contract(C0) ≈ AB                                     # overwrites when no numbers are given
    # β = 0 overwrites whatever the output held.
    for junk in (NaN, Inf), α in (1, -0.5)
        @test contract(fill(T(junk), size(C0)), α, 0) ≈ T(α) * AB
    end
    @test length(kept()) == 1
    T <: Real && @test_throws InexactError contract(C0, 1im, 0)
end

@testset "a product on one axis with a matrix that is not square ($T)" for T in (Float64, ComplexF32), (p, r, r′, q) in ((4, 6, 9, 5), (1, 6, 2, 5), (4, 6, 9, 1), (1, 6, 2, 1))
    M, X, Y0 = rand(T, r′, r), rand(T, p, r, q), rand(T, p, r′, q)
    MX = stack(X[:, :, c] * transpose(M) for c in 1:q)
    @test Array(_contract_axis!(CuArray(Y0), CuArray(M), CuArray(X), p, 0.7, -2)) ≈ T(0.7) * MX - 2Y0
    @test Array(_contract_axis!(CuArray(fill(T(NaN), p, r′, q)), CuArray(M), CuArray(X), p)) ≈ MX
    @test _contract_axis!(copy(Y0), M, X, p, 0.7, -2) ≈ T(0.7) * MX - 2Y0          # the host takes the same form
    for on in (Array, CuArray)
        @test_throws DimensionMismatch _contract_axis!(on(Y0), on(M), on(X), 7)                     # X is no multiple of 7
        @test_throws DimensionMismatch _contract_axis!(on(zeros(T, p, r′, q + 1)), on(M), on(X), p)
    end
    x = CuArray(X); @test_throws ArgumentError _contract_axis!(x, CuArray(M[1:min(r, r′), 1:min(r, r′)]), x, length(X) ÷ min(r, r′))
end

@testset "ITensors takes a contraction that cuTENSOR refuses" begin
    empty!(kept())
    H, x = dense_operator(ComplexF64, [6, 5], 1)
    @test apply(H, x) == (true, 1)
    CUDA.unsafe_free!(only(plans()))    # a destroyed plan stands for a contraction that the library does not do
    A, X, Y = CuArray(rand(ComplexF64, 6, 6)), reshape(x, 1, 6, 5), CuArray(rand(ComplexF64, 1, 6, 5)); Y0 = Array(Y)
    @test Array(_contract_axis!(Y, A, X, 1)) ≈ reshape(Array(A) * reshape(Array(X), 6, 5), 1, 6, 5)
    # The library does not say what it left in the output, so a sum is not started again.
    copyto!(Y, Y0)
    @test_throws cuTENSOR.CUTENSORError _contract_axis!(Y, A, X, 1, 1, 1)
end

# The planner refuses a tensor of seven axes here, with the status of a contraction that the library does not support. No
# other test plans one.
cuTENSOR.CuTensorDescriptor(::CUDAExt._AnyStart{T,7}) where {T} = throw(cuTENSOR.CUTENSORError(cuTENSOR.CUTENSOR_STATUS_NOT_SUPPORTED))

@testset "a refused contraction keeps its α and β on the way through ITensors ($T)" for T in (Float64, ComplexF64)
    i, i′, rest... = ITensors.Index.((5, 4, 2, 3, 2, 1, 2, 3))
    A, B, C0 = rand(T, 4, 5), rand(T, 5, 2, 3, 2, 1, 2, 3), rand(T, 4, 2, 3, 2, 1, 2, 3)
    AB = reshape(A * reshape(B, 5, :), size(C0))
    empty!(kept())
    for (α, β) in ((1, 0), (0.7, 1), (-2, 0.3))
        @test Array(_contract!(CuArray(C0), (i′, rest...), CuArray(A), (i′, i), CuArray(B), (i, rest...), α, β)) ≈ α * AB + β * C0
    end
    @test isempty(kept())               # all of them were refused
end

@testset "tasks at the same time" begin
    H, x = dense_operator(ComplexF64, [6, 7, 5], 1:3...; w=2)
    reference = Array(unplanned(H) * x)
    started = [Base.Event() for _ in 1:2]
    results = map(1:2) do t
        Threads.@spawn begin
            Ht, right = try
                own = KronFreeCircuits.with_block_capacity(H, 2)
                own, isequal(Array(own * x), reference)
            finally
                notify(started[t])      # also after an error, so that the other task does not wait for ever
            end
            foreach(wait, started)      # both have plans, and now run at the same time
            for _ in 1:50
                right &= isequal(Array(Ht * x), reference)
                yield()
            end
            right, plans()
        end
    end
    (right1, plans1), (right2, plans2) = fetch.(results)
    @test right1 && right2
    @test length(plans1) == length(plans2) == 3
    @test !any(p === q for p in plans1, q in plans2)
end

@testset "reclaimed memory" begin
    H, x = dense_operator(ComplexF64, [6, 7, 5], 1:3...)
    empty!(kept())
    @test apply(H, x) == (true, 3)
    CUDA.reclaim()
    @test isempty(kept())               # the task has another cuTENSOR handle, for which plans are made again
    @test apply(H, x) == (true, 3)
    @test apply(H, x) == (true, 0)
end

@testset "the least recently used plan goes first" begin
    empty!(kept())
    H, x = dense_operator(Float64, [3, 2], 1; w=66)
    width(w) = apply(H, x[:, 1:w])
    @test all(width(w) == (true, 1) for w in 1:64)
    first_, second = plans()[1:2]
    @test width(1) == (true, 0)
    @test width(65) == (true, 1)        # takes the place of width 2
    @test length(kept()) == 64
    @test first_.handle != C_NULL && second.handle == C_NULL
    @test width(1) == (true, 0) && width(2) == (true, 1)
    @test length(kept()) == 64
end

@testset "no workspace is held between contractions" begin
    l, i, r = ITensors.Index.((23, 23, 600)); i′ = ITensors.prime(i)
    A, X = CuArray(rand(ComplexF32, 23, 23)), CuArray(rand(ComplexF32, 23, 23, 600)); Y = similar(X)
    contract() = _contract!(Y, (l, i′, r), A, (i′, i), X, (l, i, r))
    empty!(kept()); GC.gc(); CUDA.reclaim()
    used = CUDA.used_memory()
    contract()
    @test (CUDA.@allocated contract()) == sizeof(only(plans()).workspace)   # in each call, 32 MiB on an A4500
    CUDA.synchronize()
    @test length(kept()) == 1 && CUDA.used_memory() <= used
end

# The library permutes a large block inside. In its default setting it takes room for the whole of both blocks, 137 MiB here.
@testset "the workspace of a large contraction is bounded" begin
    A, X = CuArray(rand(ComplexF64, 23, 23)), CuArray(rand(ComplexF64, 23, 23, 8464)); Y = similar(X)     # 68 MiB each
    contract() = _contract_axis!(Y, A, X, 23)
    contract(); CUDA.synchronize()
    @test (CUDA.@allocated contract()) <= 64 * 2^20
    foreach(CUDA.unsafe_free!, (X, Y))
end

@testset "a solver on the device takes the same steps" begin
    H = KronFreeCircuits._on_storage(three_oscillators(6), CuArray)
    spectrum(H) = (Random.seed!(83); solve(LOBPCG(tol=1e-9, on=CuArray), H, 8))
    empty!(kept())
    E, V = spectrum(H)
    @test !isempty(kept())
    @test (E, V) == spectrum(unplanned(H))
    θ = three_transmons_params(; g=0.4); spec = load_spec(fixture("three_transmons.json"))
    leaf(i) = Node([Symbol("phi_$i") => ChargeBasis(10)]; solver=Dense(), keep=lowest(6))
    root(solver) = materialize(Node(leaf.(1:3); solver, compute=8, keep=lowest(8)), spec, θ)
    empty!(kept())
    @test energies(root(LOBPCG(tol=1e-10, on=CuArray))) ≈ energies(root(Dense())) atol = 1e-7
    @test !isempty(kept())
end

end

using Random
using KronFreeCircuits: ChebyshevFilterEigen, Dense, solve, product_seed, AxisTerm, DiagonalOp, DenseOp
# LinearSolve is a dependency of the package and not of the test environment, so it is reached through the package.
const LS = KronFreeCircuits.LinearSolve
const SRP = LS.EigenvalueTarget.SmallestRealPart

@testset "ChebyshevFilterEigen through LinearSolve's EigenvalueProblem" begin
    Random.seed!(77)
    H = three_oscillators(6)
    Ed, Vd = solve(Dense(), H, 0)
    m = 8
    alg = ChebyshevFilterEigen(tol=1e-9, degree=50, extra=12)
    @test alg isa LS.AbstractEigenvalueAlgorithm
    prob = LS.EigenvalueProblem(H; num_eigenpairs=m, eigentarget=SRP)
    @test prob.A === H                                           # the operator is stored as given
    sol = LS.solve(prob, alg)
    @test sol isa LS.EigenvalueSolution && LS.SciMLBase.successful_retcode(sol)
    @test sol.u isa Vector{Float64} && sol.vectors isa Matrix{ComplexF64} && size(sol.vectors) == (size(H, 1), m)
    @test sol.u ≈ Ed[1:m] atol=1e-7
    check_eigenpairs(H, sol.u, sol.vectors; tol=1e-8)
    @test sol.resid ≈ _residuals(H, sol.u, sol.vectors) atol=1e-10
    @test maximum(sol.resid) <= alg.tol
    @test sol.stats.converged == m && sol.stats.iterations >= 1 && sol.stats.locked >= m && sol.stats.matvecs > 0

    # ChebyshevFilter is the same solve.
    Random.seed!(77)
    E, V = solve(ChebyshevFilter(tol=1e-9, degree=50, extra=12), H, m)
    Random.seed!(77)
    sol2 = LS.solve(prob, alg)
    @test E == sol2.u && V == sol2.vectors

    # A warm start through the problem's keywords takes precedence over the seed and saves iterations.
    its = Int[]
    cb = ChebyshevFilterEigen(tol=1e-9, degree=50, extra=12, seed=A -> error("the seed is not read with a warm start"),
                              callback=info -> push!(its, info.iteration))
    warm = LS.solve(LS.EigenvalueProblem(H; num_eigenpairs=m, eigentarget=SRP, X0=sol.vectors), cb)
    @test warm.u ≈ Ed[1:m] atol=1e-7
    check_eigenpairs(H, warm.u, warm.vectors; tol=1e-8)
    @test warm.stats.iterations == maximum(its) <= sol.stats.iterations
    viau0 = LS.solve(LS.EigenvalueProblem(H; num_eigenpairs=m, eigentarget=SRP, u0=sol.vectors), cb)   # the problem's own start field
    @test viau0.u ≈ Ed[1:m] atol=1e-7
    @test LS.solve(prob, cb; X0=sol.vectors).u ≈ Ed[1:m] atol=1e-7                                       # a keyword of solve

    # A seed function receives the problem's operator. A matrix seed is the same block given directly.
    seen = Any[]
    seedf = A -> (push!(seen, A); product_seed(A, m))                 # m columns, filled up to the block width
    Random.seed!(5)
    sf = LS.solve(prob, ChebyshevFilterEigen(tol=1e-9, degree=50, extra=12, seed=seedf))
    @test seen == Any[H]
    @test sf.u ≈ Ed[1:m] atol=1e-7
    check_eigenpairs(H, sf.u, sf.vectors; tol=1e-8)
    Random.seed!(5)
    sm = LS.solve(prob, ChebyshevFilterEigen(tol=1e-9, degree=50, extra=12, seed=product_seed(H, m)))
    @test sm.u == sf.u && sm.vectors == sf.vectors
    wide = LS.solve(prob, ChebyshevFilterEigen(tol=1e-9, degree=50, extra=12, seed=randn(ComplexF64, size(H, 1), 40)))   # cut to the block
    @test wide.u ≈ Ed[1:m] atol=1e-7

    # A plain Hermitian matrix, real, with the row-sum bound.
    M = Matrix(Symmetric(randn(200, 200))) + 3 * Diagonal(1.0:200)
    sr = LS.solve(LS.EigenvalueProblem(M; num_eigenpairs=5, eigentarget=SRP), ChebyshevFilterEigen(tol=1e-9))
    @test sr.vectors isa Matrix{Float64}
    @test sr.u ≈ eigvals(Symmetric(M))[1:5] atol=1e-8
    @test maximum(_residuals(M, sr.u, sr.vectors)) <= 1e-9

    # What the algorithm does not solve raises.
    @test_throws ArgumentError LS.solve(LS.EigenvalueProblem(H; num_eigenpairs=m), alg)                              # LargestMagnitude
    @test_throws ArgumentError LS.solve(LS.EigenvalueProblem(H; num_eigenpairs=m, eigentarget=LS.EigenvalueTarget.LargestRealPart), alg)
    @test_throws ArgumentError LS.solve(LS.EigenvalueProblem(M, Matrix(1.0I, 200, 200); num_eigenpairs=5, eigentarget=SRP), alg)
    @test_throws ArgumentError LS.solve(LS.EigenvalueProblem(H; num_eigenpairs=m, eigentarget=SRP, shift=0.0), alg)
    @test_throws ArgumentError LS.solve(LS.EigenvalueProblem(M + triu(M); num_eigenpairs=5, eigentarget=SRP), alg)  # not Hermitian
    @test_throws ArgumentError LS.solve(LS.EigenvalueProblem(H; num_eigenpairs=m, eigentarget=SRP, tol=1e-3), alg)  # options belong to the algorithm
    @test_throws ArgumentError LS.solve(LS.EigenvalueProblem(H; num_eigenpairs=m, eigentarget=SRP, X0=randn(5, 3)), alg)
    @test_throws ArgumentError ChebyshevFilterEigen(seed=:nope)
    @test_throws ArgumentError ChebyshevFilterEigen(extra=1)
end

@testset "ChebyshevFilterEigen: Krylov cycles from the product seed" begin
    lowpairs(H, m; kw...) = LS.solve(LS.EigenvalueProblem(H; num_eigenpairs=m, eigentarget=SRP), ChebyshevFilterEigen(; kw...))
    # A coupled zero-pi leaf of 2567 states, large enough for the cycles (they need 4 times the Krylov dimension).
    spec, θ = load_spec(fixture("zero_pi.json")), zero_pi_params()
    leaf = Node([:theta => ChargeBasis(8), :phi => PhaseGrid(-6π, 6π, 151; order=6)]; solver=Dense(), keep=lowest(1))
    H = KronFreeCircuits.operator(quiet(() -> materialize(leaf, spec, θ)))
    Ed, Vd = solve(Dense(), H, 0)
    Random.seed!(21)
    its = Int[]
    sol = lowpairs(H, 12; callback=info -> push!(its, info.iteration))
    @test sol.stats.krylov.cycles >= 1 && sol.stats.krylov.matvecs > 0
    @test sol.u ≈ Ed[1:12] atol=1e-7
    check_eigenpairs(H, sol.u, sol.vectors; tol=1e-8)
    @test maximum(sol.resid) <= 1e-8
    @test its == 0:sol.stats.iterations                              # a cycle counts as an iteration
    plain = lowpairs(H, 12; krylov=0)                                  # filter steps only
    @test plain.stats.krylov === nothing
    @test plain.u ≈ sol.u atol=1e-7
    @test sol.stats.matvecs < plain.stats.matvecs
    E, V = solve(ChebyshevFilter(), H, 12)                           # the package solver runs the cycles too
    @test E ≈ Ed[1:12] atol=1e-7
    @test lowpairs(H, 12; seed=:random).stats.krylov === nothing        # the cycles start from the product seed only
    @test lowpairs(H, 12; krylov=2, maxiter=1).stats.iterations == 1
    @test_throws ArgumentError ChebyshevFilterEigen(krylov=-1)

    # Exactly degenerate levels in real arithmetic (two identical oscillators, 1600 states).
    Hr = two_identical_real_oscillators(40)
    Er, _ = solve(Dense(), Hr, 0)
    for m in (9, 10)                                                 # m = 9 cuts through a degenerate level
        Random.seed!(22)
        sr = lowpairs(Hr, m)
        @test sr.stats.krylov.cycles >= 1
        @test sr.vectors isa Matrix{Float64}
        @test sr.u ≈ Er[1:m] atol=1e-7
        check_eigenpairs(Hr, sr.u, sr.vectors; tol=1e-8)
    end

    # A level of higher multiplicity than the cycles' start block has columns. Three identical oscillators of 12
    # states have a 21-fold level at energy 5 below the 60 wanted states, and a Krylov space from 16 start columns
    # holds 16 copies of it. The check on the converged energies sends the solve back to filter iterations alone.
    nvec = collect(0.0:11)
    H3 = KronFreeCircuits.KronFreeOperator([12, 12, 12], [AxisTerm(1.0, [(a, DiagonalOp(nvec))]) for a in 1:3])
    E3 = sort(vec([i + j + k for i in nvec, j in nvec, k in nvec]))
    Random.seed!(24)
    s3 = lowpairs(H3, 60)
    @test s3.stats.krylov.block == 16 && s3.stats.krylov.fallback
    @test s3.u ≈ E3[1:60] atol=1e-7
    check_eigenpairs(H3, s3.u, s3.vectors; tol=1e-8)
    @test !sol.stats.krylov.fallback

    # A product seed that spans an exactly invariant subspace and misses the ground state. The lowest 43 product
    # states have energies 0 to 42, and a coupling between two product states at energies 200 and 201 pushes one
    # state down to −0.5. The cycles reach it through the random admixture of their start block.
    X = zeros(40, 40); X[1, 2] = X[2, 1] = 1
    Pj = zeros(40, 40); Pj[6, 6] = 1
    c = sqrt((402^2 - 1) / 4)
    Ht = KronFreeCircuits.KronFreeOperator([40, 40], [AxisTerm(1.0, [(1, DiagonalOp(collect(0.0:39)))]),
                                                      AxisTerm(40.0, [(2, DiagonalOp(collect(0.0:39)))]),
                                                      AxisTerm(c, [(1, DenseOp(X)), (2, DenseOp(Pj))])])
    Et, Vt = solve(Dense(), Ht, 0)
    @test Et[1:3] ≈ [-0.5, 0, 1] atol=1e-9
    P = product_seed(Ht, 43)
    @test norm(Ht * P - P * (P' * (Ht * P))) == 0 && norm(P' * Vt[:, 1]) == 0
    for tol in (1e-8, 1e-4)
        Random.seed!(23)
        st = lowpairs(Ht, 3; tol=tol)
        @test st.stats.krylov.cycles >= 1
        @test st.u ≈ Et[1:3] atol=10tol
        check_eigenpairs(Ht, st.u, st.vectors; tol=2tol)
    end
end

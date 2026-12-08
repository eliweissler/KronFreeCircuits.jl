using Random
using KronFreeCircuits: ChebyshevFilterEigen, Dense, solve, product_seed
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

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

    # The cycles' start blocks come from a generator of their own. A default solve is repeatable bit for bit and
    # leaves the global random stream as it found it.
    again = lowpairs(H, 12)
    @test again.u == sol.u && again.vectors == sol.vectors && again.stats.matvecs == sol.stats.matvecs
    Random.seed!(5); r1 = rand()
    Random.seed!(5); lowpairs(H, 12); r2 = rand()
    @test r1 == r2

    # The `krylov` setting of the package solver turns the cycles off, at a tree leaf too.
    @test ChebyshevFilter().krylov == 2 && ChebyshevFilter(krylov=0).krylov == 0
    @test ChebyshevFilterEigen(ChebyshevFilter(krylov=1)).krylov == 1
    @test_throws ArgumentError ChebyshevFilter(krylov=-1)
    E0, V0 = solve(ChebyshevFilter(krylov=0), H, 12)
    @test E0 == plain.u && V0 == plain.vectors
    sys0 = quiet(() -> materialize(Node(leaf.children; solver=ChebyshevFilter(krylov=0), compute=12, keep=lowest(12)), spec, θ))
    @test energies(sys0) == plain.u

    # The cycles on a complex operator.
    Hc = complexified(H)
    sc = lowpairs(Hc, 12)
    @test eltype(Hc) === ComplexF64 && sc.vectors isa Matrix{ComplexF64} && sc.stats.krylov.cycles >= 1
    @test sc.u ≈ Ed[1:12] atol=1e-7
    check_eigenpairs(Hc, sc.u, sc.vectors; tol=1e-8)

    # A rejected first cycle. Under a weak filter (a bound far above the spectrum, a low degree) the first cycle's
    # space is worse than the seed, so the solve starts again with filter iterations alone. The callback's iteration
    # numbers run on, the column applies of both attempts are counted and `maxiter` bounds them together.
    weak = (; bound=1e5, degree=60, extra=20)
    its = Int[]
    sw = lowpairs(H, 40; weak..., callback=info -> push!(its, info.iteration))
    kw = sw.stats.krylov
    @test kw.fallback && kw.cycles == 0 && kw.rejected == 1 && !kw.checked
    @test its == 0:sw.stats.iterations
    @test sw.u ≈ Ed[1:40] atol=1e-7
    check_eigenpairs(H, sw.u, sw.vectors; tol=1e-8)
    pw = lowpairs(H, 40; weak..., krylov=0)
    @test sw.stats.iterations == pw.stats.iterations + 1               # the rejected cycle, then the plain solve
    @test sw.stats.matvecs == pw.stats.matvecs + 60 + kw.matvecs       # plus the seed's image and the cycle
    @test all(>=(0), values(sw.stats.seconds)) && sw.stats.seconds.filter >= pw.stats.seconds.filter / 4
    @test lowpairs(H, 40; weak..., maxiter=sw.stats.iterations).stats.iterations == sw.stats.iterations
    err = try lowpairs(H, 40; weak..., maxiter=sw.stats.iterations - 1); nothing catch e; e end
    @test err isa ErrorException && occursin("maxiter = $(sw.stats.iterations - 1)", err.msg)

    # A rejected later cycle. The first cycle is accepted and the second is not, and the solve goes on with filter
    # iterations on the block the first one left.
    sl = lowpairs(H, 40; bound=1e4, degree=25)
    @test sl.stats.krylov.cycles == 1 && sl.stats.krylov.rejected == 1 && !sl.stats.krylov.fallback
    @test sl.u ≈ Ed[1:40] atol=1e-7
    check_eigenpairs(H, sl.u, sl.vectors; tol=1e-8)

    # Exactly degenerate levels in real arithmetic (two identical oscillators, 1600 states). The modes are uncoupled,
    # so the product states span an invariant subspace and the solve runs the filter iterations alone.
    Hr = two_identical_real_oscillators(40)
    Er, _ = solve(Dense(), Hr, 0)
    for m in (9, 10)                                                 # m = 9 cuts through a degenerate level
        Random.seed!(22)
        sr = lowpairs(Hr, m)
        @test sr.stats.krylov === nothing
        @test sr.vectors isa Matrix{Float64}
        @test sr.u ≈ Er[1:m] atol=1e-7
        check_eigenpairs(Hr, sr.u, sr.vectors; tol=1e-8)
    end

    # A level of higher multiplicity than the cycles' start block has columns, on an invariant product seed. Three
    # identical oscillators of 12 states have a 21-fold level at energy 5 below the 60 wanted states. The solve is
    # the one without cycles, plus the image of the product states that showed them invariant.
    nvec = collect(0.0:11)
    H3 = KronFreeCircuits.KronFreeOperator([12, 12, 12], [AxisTerm(1.0, [(a, DiagonalOp(nvec))]) for a in 1:3])
    E3 = sort(vec([i + j + k for i in nvec, j in nvec, k in nvec]))
    Random.seed!(24)
    s3 = lowpairs(H3, 60)
    p3 = lowpairs(H3, 60; krylov=0)
    @test s3.stats.krylov === nothing && s3.u == p3.u && s3.vectors == p3.vectors
    @test s3.stats.matvecs == p3.stats.matvecs + 100
    @test s3.u ≈ E3[1:60] atol=1e-7
    check_eigenpairs(H3, s3.u, s3.vectors; tol=1e-8)

    # The same with coupled modes, where the cycles run. Every level of the first axis comes 21 times, once for each
    # of the 21 degenerate states of the second, and a coupling that acts alike on those states keeps the levels
    # exact. A Krylov space from 16 start columns holds 16 copies of a level in exact arithmetic. The converged block
    # is tested for completeness with one filter pass, is found complete and is accepted, with no second start.
    rngc = MersenneTwister(7)
    Bc = Symmetric(randn(rngc, 40, 40)); Bc = Matrix(Bc ./ opnorm(Bc))
    Hw = KronFreeCircuits.KronFreeOperator([40, 40], [AxisTerm(1.0, [(1, DenseOp(Matrix(SymTridiagonal(collect(0.0:39), fill(0.35, 39)))))]),
                                                      AxisTerm(1.0, [(2, DiagonalOp(vcat(zeros(21), 50.0 .+ collect(1.0:19))))]),
                                                      AxisTerm(0.3, [(1, DenseOp(Bc)), (2, DiagonalOp(vcat(ones(21), 0.2 .* randn(rngc, 19))))])])
    Ew, _ = solve(Dense(), Hw, 0)
    @test Ew[21] - Ew[1] < 1e-10 && Ew[42] - Ew[22] < 1e-10 && Ew[22] - Ew[21] > 0.1
    its = Int[]
    sw3 = lowpairs(Hw, 63; callback=info -> push!(its, info.iteration))
    @test sw3.stats.krylov.block == 16 && sw3.stats.krylov.cycles >= 1 && sw3.stats.krylov.checked && !sw3.stats.krylov.fallback
    @test its == 0:sw3.stats.iterations
    @test sw3.u ≈ Ew[1:63] atol=1e-7
    check_eigenpairs(Hw, sw3.u, sw3.vectors; tol=1e-8)
    @test !sol.stats.krylov.fallback && !sol.stats.krylov.checked

    # The completeness test catches a level that is incomplete. The converged columns are exact eigenvectors of the
    # three oscillators (unit vectors), the lowest 64 or the same with one copy of the 21-fold level replaced by the
    # next state above. The first set is complete below the 60th energy, and the second lacks a state there.
    order = sortperm(vec([i + j + k for i in nvec, j in nvec, k in nvec]))
    unit(idx) = (L = zeros(1728, length(idx)); for (j, i) in enumerate(idx); L[i, j] = 1; end; L)
    alg = ChebyshevFilterEigen()
    H3w = KronFreeCircuits.with_block_capacity(H3, 100)
    incomplete(idx) = KronFreeCircuits._window_incomplete(alg, H3, H3w, unit(idx), E3[60], 1e-7, 7.0, 33.0,
                                                          KronFreeCircuits._chebyshev_degree(alg.degree, 0.0, 7.0, 33.0),
                                                          [zeros(1728, 100) for _ in 1:3], zeros(1728, 100), Random.Xoshiro(1), (phase, like) -> nothing)
    @test E3[36] == E3[56] == 5 && E3[35] == 4 && E3[57] == E3[60] == 6
    full, mv = incomplete(order[1:64])
    @test !full && mv > 0
    @test first(incomplete(order[[1:44; 46:65]]))
    @test first(incomplete(order[[1:35; 37:65]]))
    @test !first(incomplete(order[[1:59; 61:65]]))                    # a missing copy at the 60th energy itself changes no energy

    # A product seed that spans an invariant subspace and misses a wanted state. The lowest 43 product states have
    # energies 0 to 42, and a coupling between two product states at energies 200 and 201 pushes one state down, to
    # −0.5 (the ground state) or to 1.5 (the third of three wanted states, at the top of the window, and outside it
    # at m = 2). With that coupling alone the seed is exactly invariant and the solve runs filter iterations from the
    # admixed seed. A weak coupling `ε` between the axes leaves the hidden state outside the seed and lets the cycles
    # run, and they reach it through the random admixture of their start block.
    X = zeros(40, 40); X[1, 2] = X[2, 1] = 1
    Pj = zeros(40, 40); Pj[6, 6] = 1
    hop = Matrix(SymTridiagonal(zeros(40), ones(39)))
    for (hidden, k) in ((-0.5, 1), (1.5, 3)), ε in (0.0, 1e-3)
        c = sqrt((200.5 - hidden)^2 - 1 / 4)
        Ht = KronFreeCircuits.KronFreeOperator([40, 40], [AxisTerm(1.0, [(1, DiagonalOp(collect(0.0:39)))]),
                                                          AxisTerm(40.0, [(2, DiagonalOp(collect(0.0:39)))]),
                                                          AxisTerm(c, [(1, DenseOp(X)), (2, DenseOp(Pj))]),
                                                          AxisTerm(ε, [(1, DenseOp(hop)), (2, DenseOp(hop))])])
        Et, Vt = solve(Dense(), Ht, 0)
        @test Et[k] ≈ hidden atol=1e-4
        P = product_seed(Ht, 43)
        @test norm(P' * Vt[:, k]) < 1e-12                               # the seed misses the state
        ε == 0 && @test norm(Ht * P - P * (P' * (Ht * P))) == 0
        for tol in (1e-8, 1e-4), m in (3, 2)
            st = lowpairs(Ht, m; tol=tol)
            @test ε == 0 ? st.stats.krylov === nothing : st.stats.krylov.cycles >= 1
            @test st.u ≈ Et[1:m] atol=10tol
            check_eigenpairs(Ht, st.u, st.vectors; tol=2tol)
        end
    end

    # An invariant seed with a hidden state under a weak filter (degree 30). Filter iterations alone do not finish
    # within maxiter, so the cycles, held back for three filter iterations, run after all and finish the solve.
    X = zeros(120, 120); X[1, 2] = X[2, 1] = 1
    Pj = zeros(40, 40); Pj[6, 6] = 1
    Hh = KronFreeCircuits.KronFreeOperator([120, 40], [AxisTerm(1.0, [(1, DiagonalOp(collect(0.0:119)))]),
                                                       AxisTerm(150.0, [(2, DiagonalOp(collect(0.0:39)))]),
                                                       AxisTerm(sqrt((750.5 - 59.5)^2 - 1 / 4), [(1, DenseOp(X)), (2, DenseOp(Pj))])])
    held = lowpairs(Hh, 60; tol=1e-6, extra=16, degree=30)
    @test held.stats.krylov !== nothing && held.stats.krylov.cycles >= 1 && !held.stats.krylov.fallback
    @test held.stats.iterations > 3
    @test held.u ≈ 0:59 atol=1e-5
    check_eigenpairs(Hh, held.u, held.vectors; tol=2e-6)
    err = try lowpairs(Hh, 60; tol=1e-6, extra=16, degree=30, krylov=0); nothing catch e; e end
    @test err isa ErrorException && occursin("maxiter", err.msg)
end

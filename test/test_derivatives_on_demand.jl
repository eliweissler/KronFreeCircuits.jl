using Test, LinearAlgebra, KronFreeCircuits

# The root's state derivatives cost a linear solve that its energies do not need, so they are formed when first read.
@testset "the root's state derivatives are formed when they are read" begin
    for periodic in (false, true)                                                 # a real root and a complex one
        tree(solver) = dc_two_transmons(; leafkeep=12, solver, compute=8, keep=lowest(6), periodic)
        dense = derivatives(dc_solve(tree(Dense())); wrt=(:g, :n_g1), order=2, mixed=:all)
        d = derivatives(dc_solve(tree(LOBPCG(tol=1e-11))); wrt=(:g, :n_g1))
        for x in (:g, :n_g1)
            @test energies(d, x) ≈ energies(dense, x) rtol=1e-8 atol=1e-9
        end
        @test isempty(d.linear_solves)                                            # energies alone solve nothing
        P = port(d, :g, :phi_1, nport())
        @test length(d.linear_solves) == 1                                        # only the parameter that was read
        @test norm(P - port(dense, :g, :phi_1, nport()), Inf) <= 1e-6 * norm(P, Inf)
        V = eigenvectors(d, :g)
        @test eigenvectors(d, :g) === V && length(d.linear_solves) == 1           # read again without a new solve
        @test norm(V - eigenvectors(dense, :g), Inf) <= 1e-6 * norm(V, Inf)

        # second energy derivatives need the first derivatives of the states, but not the second ones
        d2 = derivatives(dc_solve(tree(LOBPCG(tol=1e-11))); wrt=(:g, :n_g1), order=2, mixed=:all)
        for pair in ((:g, :g), (:g, :n_g1))
            @test energies(d2, pair...) ≈ energies(dense, pair...) rtol=1e-6 atol=1e-7
        end
        @test length(d2.linear_solves) == 2
        V2 = eigenvectors(d2, :g, :n_g1)
        @test length(d2.linear_solves) == 3
        @test norm(V2 - eigenvectors(dense, :g, :n_g1), Inf) <= 1e-5 * norm(V2, Inf)
    end
end

@testset "state derivatives read from several tasks are solved once" begin
    d = derivatives(dc_solve(dc_two_transmons(; leafkeep=12, solver=LOBPCG(tol=1e-11), compute=8, keep=lowest(6))); wrt=(:g, :n_g1))
    tasks = [Threads.@spawn(eigenvectors(d, x)) for x in (:g, :n_g1, :g, :n_g1)]
    Vs = fetch.(tasks)
    @test Vs[1] === Vs[3] && Vs[2] === Vs[4] && length(d.linear_solves) == 2
end

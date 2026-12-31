# Kets in the dressed basis on the GPU against the same calls on the host, and the densities of noise=:master. The circuits, drives and
# losses are those of test_evolution_gradient.jl, test_master_gradient.jl and test_joint_optimization.jl.

# Every field of a gradient on the host and on the device. The steps of the solver differ by rounding, so single points of
# `drives` differ more than their sum. `points` is the tolerance of what goes with single steps.
function gk_same(a, b; rtol=1e-7, points=1e-6)
    @test b.value ≈ a.value atol = 1e-10
    @test length(b.times) == length(a.times) && isapprox(b.times, a.times; rtol=points)
    @test length(b.weights) == length(a.weights) && isapprox(b.weights, a.weights; atol=points * norm(a.times))      # differences of times
    @test all(k -> isapprox(b.parameters[k], a.parameters[k]; rtol), keys(a.parameters))
    @test b.T ≈ a.T rtol = rtol
    @test b.energies ≈ a.energies rtol = rtol
    @test b.ports ≈ a.ports rtol = rtol
    @test sum(b.drives; dims=1) ≈ sum(a.drives; dims=1) rtol = rtol
    @test b.top_population ≈ a.top_population rtol = points
    @test typeof(b) == typeof(a)                                          # everything comes back on the host
    if a.jumps !== nothing
        @test a.noise === nothing || isapprox(b.noise, a.noise; rtol)
        @test b.jumps ≈ a.jumps rtol = rtol
        @test b.dephasing ≈ a.dephasing rtol = rtol
    end
end

# three transmons with `dims` states each
function gk_three(dims)
    leaf(i) = Node([Symbol("phi_$i") => ChargeBasis(8)]; keep=lowest(dims[i]), ports=[(Symbol("phi_$i"), nport())])
    return materialize(Node(leaf.(1:3); solver=Dense(), keep=lowest(6)), load_spec(fixture("three_transmons.json")), three_transmons_params(g=0.3))
end

if CUDA.functional()
    CUDA.allowscalar(false)

    @testset "dressed kets on the GPU" begin
        sys = eg_solve(eg_root(9)); ls = [(1, 1), (2, 1)]; R = [i < j ? 1e-4 : 0.0 for i in 1:9, j in 1:9]; g = fill(2e-4, 9)
        # a ket, two and four of them, and a stack that takes the noise through the density
        for ψs in (qt_ket(sys, (2, 1)), qt_ket(sys, ls), qt_ket(sys, EG_LABELS), qt_ket(sys, collect(1:9))), kw in ((;), (; jumps=R, dephasing=g))
            a, b = (evolution_gradient(eg_loss, sys, eg_drives(), ψs, EG_T; wrt=(:E_J1, :g), EG_TIGHT..., kw..., on) for on in (Array, CuArray))
            gk_same(a, b)
        end
        H, frame = drive_hamiltonian(sys, eg_drives(); frame=:interaction, on=CuArray); h, _ = drive_hamiltonian(sys, eg_drives(); frame=:interaction)
        x, y = (evolve_states(o, [qt_ket(sys, l) for l in ls], EG_T) for o in (H, h))
        @test all(a.data isa CuArray && Array(a.data) ≈ b.data for (a, b) in zip(x, y))
        ψ = sesolve(H, qt_ket(sys, ls; on=CuArray), [0.0, EG_T]; reltol=1e-8, abstol=1e-10, progress_bar=Val(false)).states[end]
        @test to_lab(frame, ψ, EG_T).data isa CuArray
        @test Array(ψ.data) ≈ reduce(hcat, [b.data for b in y]) rtol = 1e-7
        U, V = (logical_channel(sys, o, frame, ls, EG_T) for o in (H, h))
        @test U ≈ V rtol = 1e-7
        both = [EG_KEYS => (p, t) -> 0.05eg_env(t), EG_KEYS[1] => (p, t) -> eg_f1(EG_P, t)]                    # a joint port
        a, b = (evolution_gradient(eg_loss, sys, both, qt_ket(sys, ls), EG_T; EG_TIGHT..., on) for on in (Array, CuArray))
        gk_same(a, b)
        ρ = qt_ket(sys, 1).data; ρ = Qobj(CuArray(ρ * ρ'); dims=9)
        @test_throws "Use drive_liouvillian" mesolve(H, ρ, [0.0, 0.1]; progress_bar=Val(false))
        for f in (() -> drive_hamiltonian(sys, eg_drives(); on=CuArray), () -> qt_hamiltonian(sys; on=CuArray), () -> qt_operator(sys, EG_KEYS[1]; on=CuArray))
            @test_throws "interaction" f()
            @test_throws "on = CuArray" f()
        end
    end

    # The values of a drive are taken in blocks of points. This one switches so often that some blocks hold both types.
    # The cap from shortest_feature keeps its kinks from making the steps of the host and the card differ.
    @testset "a drive that returns an Int in one branch on the GPU" begin
        sys = eg_solve(eg_root(9)); run(zero, on) = evolution_gradient(eg_loss, sys, [EG_KEYS[1] => (p, t) -> cos(80t) < 0 ? zero : 0.05cos(80t)^2],
                                                                       qt_ket(sys, EG_LABELS), 1.0; shortest_feature=0.015, on)
        gk_same(run(0, Array), run(0, CuArray))
        for on in (Array, CuArray); a, b = run(0, on), run(0.0, on); @test a.ports == b.ports && a.drives == b.drives; end
    end

    # The charge of a phase grid is imaginary, its phase is real
    @testset "a complex port on the GPU" begin
        sys = materialize(eg_grid(EG_CHARGE, EG_PHASE), EG_FLUXONIUM, EG_FLUX_θ)
        @test eltype(port(sys, EG_CHARGE...)) == ComplexF64
        drives = [EG_CHARGE => (p, t) -> 0.12eg_env(t) * cos(2π * 1.7t), EG_PHASE => (p, t) -> 0.09eg_env(t) * sin(2π * 4.1t)]
        for ds in (drives[1:1], drives), kw in ((;), (; jumps=fill(1e-4, 6, 6)))
            a, b = (evolution_gradient(eg_pop, sys, ds, EG_TWO, EG_T; wrt=(:E_J, :E_C), EG_TIGHT..., kw..., on) for on in (Array, CuArray))
            gk_same(a, b)
        end
        # the Hamiltonian with complex coefficients, its matrix and its adjoint, on a ket, a stack, and one wide enough for the sum
        complexdrives = [EG_CHARGE => (p, t) -> cis(t), EG_PHASE => (p, t) -> 0.3, EG_PHASE => (p, t) -> 0.2t, EG_PHASE => (p, t) -> 0.1 - 0.2im]
        H, h = (drive_hamiltonian(sys, complexdrives; frame=:interaction, on)[1] for on in (CuArray, Array))
        for m in (1, 3, 40)
            X = m == 1 ? cis.(1.0:6) : [cis(i * j) for i in 1:6, j in 1:m]; W = conj.(X)
            for (A, a) in ((H.data, h.data), (H.data', h.data'))
                foreach(L -> QuantumToolbox.SciMLOperators.update_coefficients!(L, nothing, nothing, 0.7), (A, a))
                @test Array(mul!(CuArray(W), A, CuArray(X), 0.5 - 0.2im, 0.3)) ≈ mul!(copy(W), a, X, 0.5 - 0.2im, 0.3) rtol = 1e-13
            end
        end
        @test Array(H(nothing, 0.7).data) ≈ h(nothing, 0.7).data rtol = 1e-13
    end

    @testset "gate_loss and optimize_pulse on the GPU" begin
        sys = eg_solve(eg_root(9)); X = [0 1; 1 0]; ls = [(1, 1), (2, 1)]
        loss = gate_loss(X, ls; correction=U -> (U isa Matrix || error("the loss got a $(typeof(U))"); Diagonal(cis.(-angle.(diag(U * X'))))))
        pulse = [EG_KEYS[1] => TonePulse(3.0; frequencies=[16.0], cosine=[0.15])]
        a, b = (optimize_pulse(loss, sys, pulse; max_amplitude=0.4, maxiters=1, free=(:cosine,), jumps=fill(1e-5, 9, 9), on) for on in (Array, CuArray))
        @test b.history ≈ a.history rtol = 1e-6
        @test b.check ≈ a.check rtol = 1e-6
        @test_throws "on must be" optimize_pulse(loss, sys, pulse; max_amplitude=0.4, on=:gpu)
        noisy = (; noise=:master, jumps=fill(1e-5, 9, 9))
        a, b = (optimize_pulse(loss, sys, pulse; max_amplitude=0.4, maxiters=1, free=(:cosine,), reltol=1e-6, noisy..., on) for on in (Array, CuArray))
        @test b.history ≈ a.history rtol = 1e-6
        @test b.check ≈ a.check rtol = 1e-6
        # with the circuit, which is solved on the host. The derivatives along it need the ports from the card
        for noise in ((;), (; noise=:master, jumps=fill(1e-5, 8, 8)))
            a, b = (OP_X._evaluate(jo_problem(JO_X, JO_SYS, JO_DRIVES, JO_CIRCUIT; noise..., on), [0.1, -0.2, 0.3, -0.4], true) for on in (Array, CuArray))
            @test b.value ≈ a.value rtol = 1e-9
            @test b.gradient ≈ a.gradient rtol = 1e-8
        end
    end

    # The two solves, the steps done again and the sums over densities
    @testset "noise=:master on the GPU" begin
        sys = eg_solve(eg_root()); loss = gate_loss(GL_X, MG_LABELS; correction=gl_x_phases); R, g = fn_jumps(9, 4e-3), fn_dephasing(9, 2e-3)
        # At the default tolerances every single point agrees too. At 1e-10 the steps differ by a little more than 1e-8
        function both(run; points=1e-8)
            host, card = run(Array), run(CuArray)
            gk_same(host, card; rtol=1e-8, points)
            points == 1e-8 && @test card.drives ≈ host.drives rtol = points
            return card
        end
        for (kw, points) in (((;), 1e-8), ((; jumps=R, dephasing=g), 1e-8), ((; jumps=R, dephasing=g, MG_TIGHT...), 1e-6))
            r = both(on -> mg_gradient(loss, sys, eg_drives(MG_P), EG_T; wrt=(:E_J1, :g), kw..., on); points)
            @test r.value == mg_value(loss, sys, eg_drives(MG_P), EG_T; kw..., on=CuArray)
        end
        # a loss of three matrices, two complex ports and both tables
        flux = materialize(eg_grid(EG_CHARGE, EG_PHASE), EG_FLUXONIUM, EG_FLUX_θ); R, g = fn_jumps(6, 0.05), fn_dephasing(6, 0.03)
        a = (mg_loss, flux, [EG_CHARGE => (p, t) -> 0.12eg_env(t) * cos(2π * 1.7t), EG_PHASE => (p, t) -> 0.09eg_env(t) * sin(2π * 4.1t)], mg_starts(6), EG_T)
        for alg in (QuantumToolbox.DP5(), QuantumToolbox.Vern7())
            r = both(on -> mg_gradient(a...; jumps=R, dephasing=g, wrt=(:E_J, :E_C), alg, on))
            @test r.value == mg_value(a...; jumps=R, dephasing=g, alg, on=CuArray)
        end
        # long steps back without a drive, which are cut at the steps of the solve forward, and a start matrix of zeros
        still(ρ) = (dJ = zero(ρ); dJ[1, 1, 1] = dJ[2, 2, 1] = 1; (real(ρ[1, 1, 1] + ρ[2, 2, 1]), dJ))
        starts = [mg_dm(mg_unit(9, 1) .+ 0im), Qobj(zeros(ComplexF64, 9, 9); dims=9)]
        host, card = (mg_gradient(still, sys, [], starts, EG_T; jumps=20mg_unit(9, 2, 1), on) for on in (Array, CuArray))
        for f in (:value, :T, :jumps, :dephasing, :times, :weights); @test getproperty(card, f) ≈ getproperty(host, f) rtol = 1e-8; end
        @test maximum(abs, card.energies) < 1e-12 && isempty(card.ports)
        @test card.jumps[3, 1] ≈ -(1 - exp(-20EG_T)) / 20 rtol = 1e-5
        @test_throws "on must be" mg_gradient(loss, sys, eg_drives(), EG_T; on=:gpu)
        calls = Ref(0); counting = [EG_KEYS[1] => (p, t) -> (calls[] += 1; (0.1 + 1e-6 * calls[]) * eg_env(t) * cos(2π * 14t))]
        @test_throws ["done again", "function of p and t alone"] mg_gradient(loss, sys, counting, EG_T; on=CuArray)
        for f in (mg_gradient, mg_value)
            @test_throws "solve forward in time" f(loss, sys, [EG_KEYS[1] => (p, t) -> t < 1 ? 0.1 : NaN], EG_T; on=CuArray)
            @test_logs (:warn, r"highest quarter of the 9 kept states") match_mode = :any f(loss, sys, [EG_KEYS[1] => (p, t) -> 2.0cos(2π * 16t)], 1.0; on=CuArray)
        end
    end

    @testset "the panels and the strength of a drive from arrays on the GPU" begin
        speeds(M², P², ω) = EG_X._drive_speeds(M², P², ω, 1e-6); device(args...) = speeds(CuArray.(args)...)
        for n in (5, 90, 1100), K in (0, 1, 3)
            M², ω = ([abs(sin(i * j + k))^4 for i in 1:n, j in 1:n] for k in 1:2); P² = [abs(cos(i * j + k))^9 for i in 1:n, j in 1:n, k in 1:K]
            @test device(M², P², ω) == speeds(M², P², ω)
            @test device(round.(M²; digits=1), round.(P²; digits=1), round.(ω; digits=1)) == speeds(round.(M²; digits=1), round.(P²; digits=1), round.(ω; digits=1))
            @test device(one.(M²), one.(P²), ω) == speeds(one.(M²), one.(P²), ω) == fill((n < 100 ? maximum(ω) : 0.0, maximum(ω)), K)
            @test device(zero(M²), P², ω) == device(NaN .* M², P², ω) == fill((0.0, 0.0), K)
        end
        n = 1100; A = CUDA.rand(Float64, n, n); As = CUDA.rand(Float64, n, n, 3)
        speeds(A, As, A); @test CUDA.@allocated(speeds(A, As, A)) < sizeof(A) / 10          # no matrix is formed in a step
        @test EG_X._size(A) ≈ EG_X._size(Array(A))
    end
    # The norm of the error sets the steps, so it is the solver's own to the last bit
    @testset "the norm of the solver on the GPU" begin
        default = QuantumToolbox.OrdinaryDiffEqCore.ODE_DEFAULT_NORM
        for x in (sin.(1:1000), cis.(1:1000) ./ (1:1000), [sin(i * j) for i in 1:60, j in 1:4], [cis(i * j) / i for i in 1:1000, j in 1:8])
            u = CuArray(x); @test EG_X._solver_options(u).internalnorm(u, 0.0) === default(u, 0.0)
            x[7] = NaN; u = CuArray(x); @test isnan(EG_X._norm(u, 0.0)) && isnan(default(u, 0.0))
        end
    end
    # CUDA counts how often the host waits for the card, at most twice for each number it reads. In a step the solver reads one norm,
    # and on the way back also the speeds of all drives at once. The cap from shortest_feature gives a step of T / steps.
    pkgversion(CUDA) < v"6.6" || @testset "a step waits for the GPU only for its norm and its panels ($basis)" for basis in (:dressed, :bare)
        sys = eg_solve(eg_root(9)); steps = 100; T = 0.5; drives = [EG_KEYS[k] => (p, t) -> 0.04cos(80t + j) for (j, k) in enumerate((1, 2, 1))]
        a = (eg_loss, sys, drives, qt_ket(sys, EG_LABELS; basis), T); options = (; basis, on=CuArray, shortest_feature=3T / steps)
        for (f, most) in ((KronFreeCircuits.TimeEvolution._loss_value, 3), (evolution_gradient, 8))
            f(a...; options...)
            @test (CUDA.@timed f(a...; options...)).gpu_syncstats.sync_count < most * steps
        end
        # the same for densities. The steps done again have no norm
        basis === :dressed && for (f, most) in ((mg_value, 3), (mg_gradient, 8))
            run() = f(gate_loss(GL_X, MG_LABELS), sys, drives, T; on=CuArray, shortest_feature=3T / steps, jumps=fn_jumps(9, 1e-3), dephasing=fn_dephasing(9, 1e-3))
            run()
            @test steps < (CUDA.@timed run()).gpu_syncstats.sync_count < most * steps
        end
    end
    @testset "the warning of the top population on the GPU" begin
        sys = eg_solve(eg_root(9)); strong = [EG_KEYS[1] => (p, t) -> 2.0cos(2π * 16.0t)]; a = (eg_loss, sys, strong, qt_ket(sys, EG_LABELS), 1.0)
        for f in (evolution_gradient, KronFreeCircuits.TimeEvolution._loss_value)
            @test_logs (:warn, r"highest quarter") match_mode = :any f(a...; on=CuArray)
        end
    end

    # Circuits of two and three children, and given systems with real, imaginary, complex and banded factors on every axis. Then two where
    # H0 is diagonal on the child in the middle, one of which drives it, and one with ports that are not Hermitian.
    ladder(ns) = (n = length(ns); _gnode_terms(ns, Any[(0.07, [(1, :q), (n, :p)]), (0.05, [(n - 1, :x), (n, :y)]), (0.02, [(k, :p) for k in 1:n])]; extra=_ladder_extra(ns)))
    given(ns, sys, nm) = ("given systems of $ns states", Tuple(ns), sys, _drv(nm, Any[(length(ns), :p) => F0, (1, :q) => _F2, (length(ns), :x) => _FC]))
    outer = [_given(name, n, n) for (name, n) in ((:a, 4), (:b, 3))]
    apart = materialize(Node([outer[1], :c => ChargeBasis(2), outer[2]]; solver=Dense(), keep=lowest(60)),
                        [Term(Coefficient(0.07), [_fx(:a), _fy(:b)]), Term(Coefficient(0.4), [Factor(:c, n2port())])], (;))
    BARE_CASES = [("two transmons", (3, 3), eg_solve(eg_root(9)), [EG_KEYS[1] => (p, t) -> 0.3cos(t), EG_KEYS => (p, t) -> 0.1 - 0.2im * t]),
        ("three transmons", (5, 4, 3), gk_three((5, 4, 3)), [(:phi_2, nport()) => (p, t) -> cis(t), [(:phi_1, nport()), (:phi_3, nport())] => (p, t) -> 0.2]),
        (given(ns, ladder(ns)[1:2]...) for ns in ([5, 18], [4, 5, 3], [12, 11, 3]))...,
        ("a child apart", (4, 5, 3), apart, [_gx(:a) => F0, _gy(:b) => _F2, [_gx(:a), _gy(:b)] => _FC]),
        ("a driven charge", (4, 5, 3), apart, [_gx(:a) => F0, (:c, nport()) => _FC]),
        ("ports that are not Hermitian", (3, 2), _BH_GIVEN[1], [_BH_GIVEN[3][:low][1] => _FC, _BH_GIVEN[3][:xlow][1] => _F2])]
    update(L, t) = (QuantumToolbox.SciMLOperators.update_coefficients!(L, nothing, nothing, t); L)

    # The driven Hamiltonian on the device is a chain of sites. The host applies H0 and the ports one after another, between the phases of the frame.
    @testset "the driven Hamiltonian on bare kets on the GPU ($name)" for (name, dims, sys, drives) in BARE_CASES
        N = prod(dims)
        for frame in (:lab, :interaction)
            H, h = (drive_hamiltonian(sys, drives; basis=:bare, frame, batch=true, on)[1].data for on in (CuArray, Array))
            @test H.op.sites isa KronFreeCircuits._SiteProduct && h.op.sites === nothing
            @test any(s -> s.gap == 5, H.op.sites.sites) == (name == "a child apart")
            for (A, a) in ((H, h), (H', h')), m in (1, 4, 1), (t, rtol) in ((0.7, 1e-12), (1000.0, 1e-10), (0.7, 1e-12))      # a phase of 1e5 rad is right to 1e-11
                foreach(L -> update(L, t), (A, a)); X, W = randn(ComplexF64, N, m), randn(ComplexF64, N, m)
                @test Array(mul!(CuArray(W), A, CuArray(X))) ≈ mul!(copy(W), a, X) rtol = rtol
                @test Array(mul!(CuArray(W), A, CuArray(X), 0.5 - 0.2im, 0.3)) ≈ mul!(copy(W), a, X, 0.5 - 0.2im, 0.3) rtol = rtol
            end
            # The host makes its adjoint with the same lines, so H and H' are compared with each other as well.
            X, W = CuArray(randn(ComplexF64, N, 2)), CuArray(randn(ComplexF64, N, 2))
            @test dot(W, update(H, 0.7) * X) ≈ dot(update(H', 0.7) * W, X) rtol = 1e-10
            # Neither the wrappers of H0 and the ports nor the frame have a block of their own.
            @test all(O -> all(isempty, (O.xr, O.yr, O.yc)), (H.op.H0, H.op.ops...)) && all(isempty, (H.op.ph, H.op.X, H.op.acc))
            # An update that makes another operator leaves the first at its time, though both have the same tables. A copy has its own.
            X = randn(ComplexF64, N, 2); ref(t) = update(h, t) * X; on(L) = Array(L * CuArray(X)); update(H, 0.7)
            later = QuantumToolbox.SciMLOperators.update_coefficients(H, nothing, nothing, 1.9); copied = update(copy(H), 2.6)
            for (L, t) in ((H, 0.7), (later, 1.9), (copied, 2.6), (H, 0.7), (copied, 2.6)); @test on(L) ≈ ref(t) rtol = 1e-12; end
        end
    end

    # H0 alone and a port go through the core operator. A real one multiplies the real and the imaginary part of the kets as one real block.
    @testset "static operators on bare kets on the GPU ($name)" for (name, dims, sys, drives) in BARE_CASES
        for O in (on -> qt_hamiltonian(sys; basis=:bare, batch=true, on), (on -> qt_operator(sys, k; basis=:bare, batch=true, on) for (k, _) in drives)...), m in (1, 4)
            A, a = O(CuArray).data, O(Array).data; X = randn(ComplexF64, prod(dims), m)
            @test Array(A * CuArray(X)) ≈ a * X rtol = 1e-12
            @test A.op.fibers === nothing && size(A.op.xr) == (eltype(A.op.H) <: Real ? (prod(dims), 2m) : (0, 0))
        end
    end

    # Without a dense factor the whole operator is a few bands, and these stay as they are.
    @testset "a driven leaf in its own basis on the GPU" begin
        sys = eg_solve(Node([Symbol("phi_$i") => ChargeBasis(4) for i in 1:2]; solver=Dense(), keep=lowest(4), ports=EG_KEYS)); X = randn(ComplexF64, 81, 2)
        for frame in (:lab, :interaction)
            H, h = (update(drive_hamiltonian(sys, [k => (p, t) -> cis(t) for k in EG_KEYS]; basis=:bare, frame, batch=true, on)[1].data, 0.7) for on in (CuArray, Array))
            @test H.op.sites === nothing
            @test Array(H * CuArray(X)) ≈ h * X rtol = 1e-12
        end
    end

    # Whole solves of the case with a gap. The steps are those of the host, since both see the same numbers to rounding.
    @testset "solves with bare kets on the GPU" begin
        _, dims, sys, drives = only(filter(c -> c[1] == "a child apart", BARE_CASES))
        N = prod(dims); T = 0.5; ψs = [Qobj(normalize!(randn(MersenneTwister(k), ComplexF64, N)); dims=N) for k in 1:4]
        for frame in (:lab, :interaction)
            H, h = (drive_hamiltonian(sys, drives; basis=:bare, frame, batch=true, on)[1] for on in (CuArray, Array))
            ref = evolve_states(h, ψs, T; reltol=1e-9, abstol=1e-11)
            for kw in ((; threads=2), (; threads=1), (; stack=true))
                @test all(isapprox(Array(a.data), b.data; rtol=1e-9) for (a, b) in zip(evolve_states(H, ψs, T; reltol=1e-9, abstol=1e-11, kw...), ref))
            end
        end
        real_drives = [first(d) => (p, t) -> 0.2sin(3t + k) for (k, d) in enumerate(drives)]
        a, b = (evolution_gradient(eg_loss, sys, real_drives, Qobj(reduce(hcat, [ψ.data for ψ in ψs[1:2]]); dims=((N,), (2,))), T; basis=:bare, EG_TIGHT..., on) for on in (Array, CuArray))
        @test b.value ≈ a.value rtol = 1e-9
        @test b.T ≈ a.T rtol = 1e-7
        @test sum(b.drives; dims=1) ≈ sum(a.drives; dims=1) rtol = 1e-7
    end
end

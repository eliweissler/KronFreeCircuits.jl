# The check for pulses that the solver steps over. The pulses here start after a long time in which nothing moves the state.

const SP_SYS = eg_solve(eg_root())
const SP_SOLVERS = (DP5=QuantumToolbox.DP5(), Vern7=QuantumToolbox.Vern7(lazy=false), Vern9=FN_SOLVERS[3])
sp_pulse(w, T; area=0.3, at=0.47T) = (_, t) -> (x = (t - at) / w; 0 < x < 1 ? area / w * sin(π * x)^2 * cos(2π * 14.0 * t) : 0.0)
sp_edges(w, T) = [0.47T, 0.47T + w]
sp_run(w, T; alg=QuantumToolbox.DP5(), kw...) =
    evolution_gradient(eg_loss, SP_SYS, [EG_KEYS[1] => sp_pulse(w, T)], qt_ket(SP_SYS, EG_LABELS), T; alg, kw...)
sp_message(run) = (try run(); "" catch e; e isa CompositeException && (e = e.exceptions[1].task.exception); sprint(showerror, e) end)
const SP_TIGHT = (reltol=1e-8, abstol=1e-10, progress_bar=Val(false))
sp_solve(H, ψ, times=[0.0, 20.0]; kw...) = (issuper(H) ? mesolve : sesolve)(H, ψ, times; SP_TIGHT..., kw...)
const SP_X = Base.get_extension(KronFreeCircuits, :KronFreeCircuitsQuantumToolboxExt)

@testset "a skipped pulse of $w ns in $T ns" for (w, T) in
        ((2, 20.0), (0.2, 20.0), (0.06, 20.0), (0.02, 20.0), (0.006, 20.0), (2, 1000.0), (0.2, 1000.0), (0.06, 1000.0))
    for alg in SP_SOLVERS
        text = sp_message(() -> sp_run(w, T; alg))
        from, to = parse.(Float64, match(r"Between t = (\S+) and t = (\S+) ", text))
        @test from < 0.47T + w && 0.47T < to
        @test occursin("drive 1, $(EG_KEYS[1])", text) && occursin("shortest_feature", text) && occursin("tstops", text)
    end
    @test_throws "stepped over a pulse" sp_run(w, T; tstops=[0.47T])       # one edge is not enough
    @test_throws "stepped over a pulse" sp_run(w, T; jumps=fn_jumps(9, 1e-4))
    if T == 20
        exact = sp_run(w, T; alg=SP_SOLVERS.Vern9, reltol=1e-10, tstops=sp_edges(w, T))
        for alg in SP_SOLVERS, help in ((; shortest_feature=w), (; tstops=sp_edges(w, T)))
            r = sp_run(w, T; alg, help...)
            @test r.value ≈ exact.value atol = 1e-5
            @test r.ports[1] ≈ exact.ports[1] rtol = 1e-3
        end
    end
end

@testset "a pulse too short for the check without shortest_feature" begin   # 0.02 of 1000 ns, found by chance only
    H, _ = drive_hamiltonian(SP_SYS, [EG_KEYS[1] => sp_pulse(0.02, 1000.0)]; frame=:interaction); ψ = qt_ket(SP_SYS, 1)
    exact = sp_solve(H, ψ, [0.0, 1000.0]; tstops=sp_edges(0.02, 1000.0)).states[end].data
    @test norm(exact - ψ.data) > 0.1
    @test sp_solve(H, ψ, [0.0, 1000.0]; callback=skipped_pulse_check(H; shortest_feature=0.02)).states[end].data ≈ exact atol = 1e-6
end

@testset "a pulse that only the solve backward in time steps over" begin
    drive = [EG_KEYS[1] => sp_pulse(0.2, 20.0; at=0.0)]
    ψ0 = qt_ket(SP_SYS, EG_LABELS); run(; kw...) = evolution_gradient(eg_loss, SP_SYS, drive, ψ0, 20.0; kw...)
    H, _ = drive_hamiltonian(SP_SYS, drive; frame=:interaction)
    sesolve(H, ψ0, [0.0, 20.0]; alg=SP_SOLVERS.DP5, reltol=1e-6, abstol=1e-7, progress_bar=Val(false), callback=skipped_pulse_check(H))    # is quiet
    @test_throws "stepped over a pulse" run()
    exact = run(; tstops=[0.2], reltol=1e-10)
    @test run(; shortest_feature=0.2).ports[1] ≈ exact.ports[1] rtol = 1e-4
end

@testset "a derivative along a tone that is absent, with shortest_feature of half its period" begin
    env(t) = sin(π * t / 20)^2; tone(t) = env(t) * cos(2π * 13.0 * t)
    run(; kw...) = (r = fn_two((p, t) -> 0.01 * env(t), nothing; kw...); [sum(r.drives .* env.(r.times)), sum(r.drives .* tone.(r.times))])
    exact = run(; alg=SP_SOLVERS.Vern9, reltol=1e-10, tstops=0.005:0.005:19.999)
    @test abs(run()[2]) > 0.01 * abs(exact[1])                             # the trouble that the docstring tells of
    @test run(; shortest_feature=0.5 / 13)[2] ≈ exact[2] atol = 1e-9 * abs(exact[1])
end

# Every operator that evolve_states takes, from a state that nothing but the drive moves. In the lab frame that is the ground
# state, and in the bare basis a product state without coupling.
const SP_FREE = eg_solve(eg_root(), merge(EG_θ, (; g=0.0)))
const SP_LOWER = [i == j - 1 ? 0.01 : 0.0 for i in 1:3, j in 1:3]
sp_operators(f; on=Array) = (d = [EG_KEYS[1] => f]; c = SP_FREE.root.children[1].node; R = fn_jumps(9, 1e-9); [
    "dressed H" => () -> drive_hamiltonian(SP_FREE, d; frame=:interaction)[1],
    "dressed H, lab frame" => () -> drive_hamiltonian(SP_FREE, d)[1],
    "bare H" => () -> drive_hamiltonian(SP_FREE, d; basis=:bare, frame=:interaction, batch=true, on)[1],
    "bare H, lab frame" => () -> drive_hamiltonian(SP_FREE, d; basis=:bare, batch=true, on)[1],
    "dressed L" => () -> drive_liouvillian(SP_FREE, d; on)[1],
    "dressed L with rates" => () -> drive_liouvillian(SP_FREE, d; jumps=R, on)[1],
    "dressed L with c_ops" => () -> drive_liouvillian(SP_FREE, d; c_ops=[1e-5 * R], on)[1],
    "bare L" => () -> drive_liouvillian(SP_FREE, d; basis=:bare, on)[1],
    "bare L with c_ops" => () -> drive_liouvillian(SP_FREE, d; basis=:bare, c_ops=[c => SP_LOWER], on)[1],
    "bare L, fast" => () -> drive_liouvillian(SP_FREE, d; basis=:bare, c_ops=[c => SP_LOWER], kernels=:fast, on)[1],
    "QuantumToolbox's L" => () -> liouvillian(drive_hamiltonian(SP_FREE, d)[1])])

const SP_FULL = ("dressed H, lab frame", "dressed L", "bare L with c_ops")    # each new kind of solve has to compile, so these stand for all
const SP_GROUND = Qobj(ComplexF64.(1:9 .== argmin(energies(SP_FREE))); dims=9)

@testset "evolve_states with a skipped pulse, $name" for (name, build) in sp_operators(sp_pulse(0.2, 20.0))
    H = build(); states = [SP_GROUND, cis(0.3) * SP_GROUND]
    exact = evolve_states(H, states, 20.0; threads=1, tstops=sp_edges(0.2, 20.0))
    for kw in (name in SP_FULL ? ((; threads=1), (; threads=2), (; stack=true)) : ((; threads=1),))
        @test occursin("stepped over a pulse", sp_message(() -> evolve_states(H, states, 20.0; kw...)))
        right = evolve_states(H, states, 20.0; shortest_feature=0.2, kw...)
        @test all(isapprox(a.data, b.data; atol=1e-6) for (a, b) in zip(right, exact))
    end
end
@testset "evolve_states with a skipped pulse on the GPU, $name" for (name, build) in
        (CUDA.functional() ? sp_operators(sp_pulse(0.2, 20.0); on=CuArray)[[3, 10]] : [])
    @test_throws "stepped over a pulse" evolve_states(build(), [SP_GROUND], 20.0)
    exact = evolve_states(build(), [SP_GROUND], 20.0; tstops=sp_edges(0.2, 20.0))[1]
    @test Array(evolve_states(build(), [SP_GROUND], 20.0; shortest_feature=0.2)[1].data) ≈ Array(exact.data) atol = 1e-6
end

@testset "a solve of one's own, $name" for (name, build) in filter(p -> p.first in SP_FULL, sp_operators(sp_pulse(0.2, 20.0)))
    H = build(); check = skipped_pulse_check(H); stops = sp_edges(0.2, 20.0); start(ψ) = issuper(H) ? ket2dm(ψ) : ψ
    @test_throws "stepped over a pulse" sp_solve(H, start(SP_GROUND); callback=check)
    # next to a callback of one's own, and the same bits as without the check
    calls = Ref(0); own = QuantumToolbox.DiscreteCallback((u, t, i) -> (calls[] += 1; false), identity; save_positions=(false, false))
    ψ = start(qt_ket(SP_FREE, (2, 1))); times = range(0, 20, 7); alone = sp_solve(H, ψ, times; tstops=stops)
    both = sp_solve(H, ψ, times; callback=QuantumToolbox.CallbackSet(check, own), tstops=stops)
    @test calls[] > 10
    @test all(a.data == b.data for (a, b) in zip(alone.states, both.states))
    observed(; kw...) = sp_solve(H, ψ, times; e_ops=[ket2dm(basis(9, 1))], tstops=stops, kw...).expect
    @test observed() == observed(; callback=check)
    before = calls[]; evolve_states(H, [SP_GROUND], 20.0; callback=own, tstops=stops)
    @test calls[] > before
    @test evolve_states(H, [SP_GROUND], 20.0; tstops=stops)[1].data == sp_solve(H, start(SP_GROUND); tstops=stops).states[end].data
end

@testset "two tasks with one check" begin
    H, _ = drive_hamiltonian(SP_SYS, eg_drives(); frame=:interaction); check = skipped_pulse_check(H)
    one(k) = sp_solve(copy(H), qt_ket(SP_SYS, EG_LABELS[k]), [0.0, EG_T]; callback=check).states[end].data
    tasks = [Threads.@spawn(one(k)) for k in 1:4]
    @test fetch.(tasks) == one.(1:4)
end

@testset "a complex coefficient and params" begin
    phase = [EG_KEYS[1] => (p, t) -> cis(0.2) * p * sp_pulse(0.2, 20.0)(p, t)]; ψ = qt_ket(SP_FREE, 1); start = qt_ket(SP_FREE, (1, 1); basis=:bare)
    for (H, ψ) in ((drive_hamiltonian(SP_FREE, phase; frame=:interaction)[1], ψ), (drive_hamiltonian(SP_FREE, phase; basis=:bare, frame=:interaction)[1], start))
        @test_throws "of drive 1. Give" sp_solve(H, ψ; params=1.0, callback=skipped_pulse_check(H))
        @test sp_solve(H, ψ; params=0.0, callback=skipped_pulse_check(H)).states[end].data ≈ ψ.data
        @test sp_solve(H, ψ; params=0.1, callback=skipped_pulse_check(H; shortest_feature=0.2)) isa QuantumToolbox.TimeEvolutionSol
    end
end

@testset "the second of two drives is the one named" begin
    H, _ = drive_liouvillian(SP_SYS, [EG_KEYS[1] => sp_pulse(0.2, 20.0; area=0.0), EG_KEYS[2] => sp_pulse(0.2, 20.0)])
    @test_throws "drive 2, $(EG_KEYS[2])" evolve_states(H, [qt_ket(SP_SYS, 1)], 20.0; tstops=[1.0])
end

@testset "shortest_feature caps the steps" begin
    H, _ = drive_hamiltonian(SP_SYS, []; frame=:interaction); ψ = qt_ket(SP_SYS, 1); longest = Ref(0.0)
    watch = QuantumToolbox.DiscreteCallback((u, t, i) -> (longest[] = max(longest[], abs(t - i.tprev)); false), identity; save_positions=(false, false))
    for (feature, dtmax, cap) in ((0.6, 20.0, 0.2), (0.6, 0.1, 0.1), (nothing, 0.3, 0.3)), times in ([0.0, 20.0], [20.0, 0.0])
        longest[] = 0; both = QuantumToolbox.CallbackSet(skipped_pulse_check(H; shortest_feature=feature), watch)
        QuantumToolbox.SciMLBase.solve(QuantumToolbox.SciMLBase.remake(sesolveProblem(H, ψ, [0.0, 20.0]; progress_bar=Val(false)).prob;
                                                                      tspan=Tuple(times)), SP_SOLVERS.DP5; callback=both, dtmax)
        @test longest[] ≈ cap
    end
    for bad in (0, -1.0, Inf, NaN, "1", 1im)
        @test_throws "shortest_feature must be" skipped_pulse_check(H; shortest_feature=bad)
        @test_throws "shortest_feature must be" evolve_states(H, [ψ], 1.0; shortest_feature=bad)
        @test_throws "shortest_feature must be" sp_run(2, 20.0; shortest_feature=bad)
    end
end

# A step of one's own from 1 to 3 ns under a drive with the given port, where `p` is the height of a pulse in its second half
sp_step(alg, reltol=1e-6; p=nothing) = (; tprev=1.0, t=3.0, p, alg, opts=(; reltol), sol=(; prob=(; tspan=(0.0, 20.0))))
sp_half(p, t) = t < 2 ? 0.0 : p
function sp_check(Ps...)                                                 # a port for each drive
    H, _ = drive_hamiltonian(SP_SYS, [k => sp_half for (k, _) in zip(EG_KEYS, Ps)]; frame=:interaction)
    foreach((O, P) -> O .= P, H.data.op.ops, Ps)
    return skipped_pulse_check(H).condition
end
sp_verdict(check, p) = sp_message(() -> check(1.0, 3.0, sp_step(SP_SOLVERS.DP5; p)))
const SP_WIDE, SP_NARROW = I(9) - fill(2 / 9, 9, 9), diagm(1.0:9)         # the bound is 2.6 times the norm of the first, and the norm of the second

@testset "the norm of a port is taken only when its bound fails" begin
    for (P, ratio) in ((SP_WIDE, 23 / 9), (SP_NARROW, 1))
        unseen = SP_X._unseen(sp_half, 1.0, 1.0, 3.0, 5, 1e-3); most = 1e-3 / (opnorm(P) * unseen)
        @test SP_X._size_bound(P) ≈ ratio * opnorm(P)
        check = sp_check(P)
        @test sp_verdict(check, 0.95most / ratio) == "" && check.exact[] === nothing
        @test sp_verdict(check, 0.95most) == "" && (check.exact[] === nothing) == (ratio == 1)
        @test sp_verdict(check, 1.05most) != "" && occursin("up to 0.0012 rad of drive 1", sp_verdict(check, 1.2most))
        @test sp_verdict(check, 0.95most) == "" && check(0.0, 3.0, sp_step(SP_SOLVERS.DP5; p=1.05most)) == false     # as before the norm was taken
    end
    # each drive is judged by the norm of its own port
    two = sp_check(SP_WIDE, 5SP_WIDE); most = 1e-3 / (5opnorm(SP_WIDE) * SP_X._unseen(sp_half, 1.0, 1.0, 3.0, 5, 1e-3))
    @test sp_verdict(two, 0.95most) == "" && occursin("up to 0.0012 rad of drive 2", sp_verdict(two, 1.2most))
    @test_throws ArgumentError sp_check(fill(NaN, 9, 9))(1.0, 3.0, sp_step(SP_SOLVERS.DP5; p=0.0))
    # a whole run that stays clear of the limit
    H, _ = drive_hamiltonian(SP_SYS, eg_drives(); frame=:interaction); check = skipped_pulse_check(H)
    sp_solve(H, qt_ket(SP_SYS, EG_LABELS), [0.0, EG_T]; callback=check)
    @test check.condition.exact[] === nothing
end

@testset "tasks that share a check judge as with checks of their own" begin
    heights = 1e-3 / SP_X._unseen(sp_half, 1.0, 1.0, 3.0, 5, 1e-3) .* range(0.1, 1.5, 24)
    alone = [sp_verdict(sp_check(SP_WIDE), p) for p in heights]
    @test 5 < count(isempty, alone) < 20
    for _ in 1:20
        check = sp_check(SP_WIDE)
        @test fetch.([Threads.@spawn(sp_verdict(check, p)) for p in heights]) == alone
    end
end

@testset "the bound of a norm holds after rounding" begin
    for P in (ones(1000, 1000), ones(700, 700), fill(0.1, 100, 100), fill(1e-170, 3, 3), cis.((1:50) .* (1:50)'), SP_WIDE)
        @test 0 < SP_X._size(P) <= SP_X._size_bound(P)
    end
end

struct SPNoOrder <: QuantumToolbox.SciMLBase.AbstractODEAlgorithm end
struct SPOrderOne <: QuantumToolbox.SciMLBase.AbstractODEAlgorithm end
QuantumToolbox.SciMLBase.alg_order(::SPOrderOne) = 1

@testset "the measure" begin
    unseen(f, order; spacing=1e-4) = SP_X._unseen((_, t) -> f(t), nothing, 1.0, 3.0, order, spacing)
    @test unseen(t -> 4.0 - t + 0.3t^4, 5) < 1e-13
    @test unseen(t -> t^4, 4) > 1e-2
    @test unseen(t -> 1.4 < t < 1.6 ? 1.0 : 0.0, 2) ≈ 0.2 rtol = 0.6       # the most that a fit takes away
    @test unseen(t -> 1.41 < t < 1.411 ? 1im : 0.0im, 5) ≈ 2e-3 rtol = 0.5 # what sticks out and what the fit leaves elsewhere
    # a solver of unknown order gets credit for a straight line only
    for (f, orders) in ((t -> t, ()), (t -> t^2, (1, 2)), (t -> t^4, (1, 2)), (t -> t^5, (1, 2, 5)))
        H, _ = drive_hamiltonian(SP_SYS, [EG_KEYS[1] => (_, t) -> f(t)]; frame=:interaction); check = skipped_pulse_check(H).condition
        for (alg, order) in ((SPNoOrder(), 1), (SPOrderOne(), 1), (SP_SOLVERS.DP5, 5))
            order in orders ? @test_throws("stepped over", check(1.0, 3.0, sp_step(alg))) : @test(check(1.0, 3.0, sp_step(alg)) == false)
        end
    end
    # the limit, on a drive that is off for the first half of the step
    size = 2π * opnorm(port(SP_SYS, EG_KEYS[1]...)) * unseen(t -> sp_half(1.0, t), 5)
    H, _ = drive_hamiltonian(SP_SYS, [EG_KEYS[1] => sp_half]; frame=:interaction); check = skipped_pulse_check(H).condition
    for (reltol, limit) in ((1e-9, 1e-3), (1e-6, 1e-3), (1e-4, 1e-2))
        @test check(1.0, 3.0, sp_step(SP_SOLVERS.DP5, reltol; p=0.95 * limit / size)) == false
        @test_throws "stepped over" check(1.0, 3.0, sp_step(SP_SOLVERS.DP5, reltol; p=1.05 * limit / size))
    end
end

@testset "the size of the drives" begin
    function sizes(H)
        strengths, bounds = ([s for (_, s) in SP_X._drives(H.data, size_of)] for size_of in (SP_X._size, SP_X._size_bound))
        @test all(bounds .>= strengths)
        return strengths
    end
    d = eg_drives(); exact = [2π * opnorm(port(SP_SYS, k...)) for k in EG_KEYS]; child = [2π * opnorm(port(SP_SYS, k..., c.node)) for (k, c) in zip(EG_KEYS, SP_SYS.root.children)]
    @test sizes(drive_hamiltonian(SP_SYS, d)[1]) ≈ exact
    @test sizes(drive_hamiltonian(SP_SYS, d; frame=:interaction)[1]) ≈ exact
    @test sizes(3 * drive_hamiltonian(SP_SYS, d; frame=:interaction)[1]) ≈ 3exact
    @test sizes(drive_liouvillian(SP_SYS, d)[1]) ≈ 2exact
    @test sizes(drive_hamiltonian(SP_SYS, d; basis=:bare)[1]) ≈ child
    @test sizes(drive_liouvillian(SP_SYS, d; basis=:bare)[1]) ≈ 2child
    @test sizes(drive_liouvillian(SP_SYS, d; basis=:bare, kernels=:fast)[1]) ≈ 2child
    L = liouvillian(drive_hamiltonian(SP_SYS, d)[1])
    @test all(exact .< sizes(L) .< 2.001exact)
    # the matrices inside the operators of QuantumToolbox get the bound too and no SVD
    bounds(H) = [s for (_, s) in SP_X._drives(H.data, SP_X._size_bound)]
    @test bounds(drive_hamiltonian(SP_SYS, d)[1]) ≈ bounds(drive_hamiltonian(SP_SYS, d; frame=:interaction)[1])
    @test all(bounds(drive_hamiltonian(SP_SYS, d)[1]) .> 1.2exact) && all(bounds(L) .> 1.2sizes(L))
    P = port(SP_SYS, EG_KEYS[1]...); bound = only(sizes(QobjEvo(to_sparse(Qobj(P)), d[1][2])))      # an upper bound for a sparse matrix
    @test opnorm(P) <= bound < 2opnorm(P)
    both = [EG_KEYS => d[1][2]]                                            # one drive on the product of two ports
    @test only(sizes(drive_hamiltonian(SP_SYS, both; basis=:bare)[1])) ≈ prod(child) / 2π
    @test isempty(sizes(drive_hamiltonian(SP_SYS, [])[1])) && isempty(sizes(qt_hamiltonian(SP_SYS; basis=:bare)))
    a = Qobj(ones(9, 9) .+ 0im); mixed = liouvillian(drive_hamiltonian(SP_SYS, d)[1], [QobjEvo((a, (a, (p, t) -> sin(t))))])
    @test_throws "cannot be read" skipped_pulse_check(mixed)
    lazy = liouvillian(drive_hamiltonian(SP_SYS, d; frame=:interaction)[1]) # H ⊗ 1 and 1 ⊗ H, each with both drives
    @test sizes(lazy) ≈ [exact; exact]
end

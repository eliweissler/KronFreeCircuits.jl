# First-order noise in evolution_gradient, on the two transmons of test_evolution_gradient.jl. The value is compared with
# the master equation of explicit collapse operators, the derivatives with finite differences.

fn_jumps(n, r=1.0) = [i == j ? 7.0 : r * (1 + sin(3i + 5j)) for i in 1:n, j in 1:n]        # the diagonal is ignored
fn_dephasing(n, r=1.0) = [r * (1 + cos(2l)) for l in 1:n]
fn_quiet(ψ) = (0.0, zero(ψ))                                                              # leaves the noise alone
fn_slopes(r, fs=(eg_f1, eg_f2), p=EG_P) =                                  # along each pulse parameter
    [eg_fd(h -> sum(r.drives .* [f(p .+ h .* (eachindex(p) .== k), t) for t in r.times, f in fs]), 1e-4) for k in eachindex(p)]

# 1 − the average over the space of the starts of ⟨ψ_c(T)| ρ_c(T) |ψ_c(T)⟩, with ψ_c without and ρ_c with the noise
function fn_infidelity(sys, ψ0, R, g)
    n = length(energies(sys)); H, _ = drive_hamiltonian(sys, eg_drives()); X = Matrix(reshape(ψ0.data, n, :)); m = size(X, 2)
    tight = (; reltol=1e-11, abstol=1e-13, progress_bar=Val(false)); e(i) = Matrix{ComplexF64}(I, n, n)[:, i]
    ψ = reshape(sesolve(H, ψ0, [0.0, EG_T]; tight...).states[end].data, n, m)
    ops = [[Qobj(sqrt(R[i, j]) .* e(i) * e(j)'; dims=n) for i in 1:n, j in 1:n if i != j]; [Qobj(sqrt(2g[l]) .* e(l) * e(l)'; dims=n) for l in 1:n]]
    ρ(a, b) = mesolve(H, Qobj(X[:, a] * X[:, b]'; dims=n), [0.0, EG_T], ops; tight...).states[end].data
    F = sum(ψ[:, a]' * ρ(a, b) * ψ[:, b] + (a == b ? tr(ψ' * ρ(a, a) * ψ) : 0) for a in 1:m, b in 1:m)
    return 1 - real(F) / (m * (m + 1))
end

@testset "first-order noise against the master equation ($name)" for (name, labels, r, s) in (
        ("a ket, jumps", (2, 1), 1e-4, 0.0), ("a stack, dephasing", EG_LABELS[1:2], 0.0, 1e-4), ("a stack, both", EG_LABELS[1:3], 1e-4, 1e-4))
    sys = eg_solve(eg_root(6)); ψ0 = qt_ket(sys, labels); R = fn_jumps(6, r); g = fn_dephasing(6, s)
    q = evolution_gradient(eg_loss, sys, eg_drives(), ψ0, EG_T; jumps=R, dephasing=g, EG_TIGHT...)
    first_order = 4 * fn_infidelity(sys, ψ0, R ./ 2, g ./ 2) - fn_infidelity(sys, ψ0, R, g)     # without the second order
    @test q.noise ≈ first_order rtol = 1e-5
    @test q.value ≈ q.noise + evolution_gradient(eg_loss, sys, eg_drives(), ψ0, EG_T; EG_TIGHT...).value rtol = 1e-8
end

@testset "gradient with first-order noise against finite differences ($keep of 9 states, $name)" for (keep, name, labels) in (
        (9, "a stack", EG_LABELS), (6, "a ket", (2, 1)))
    root = eg_root(keep); sys = eg_solve(root); ψ0 = qt_ket(sys, labels); R = fn_jumps(keep, 2e-3); g = fn_dephasing(keep, 1e-3)
    run(; sys=sys, p=EG_P, T=EG_T, R=R, g=g, loss=eg_loss, kw...) =
        evolution_gradient(loss, sys, eg_drives(p), ψ0, T; jumps=R, dephasing=g, EG_TIGHT..., kw...)
    wrt = (:E_J1, :n_g1, :g)
    for loss in (eg_loss, fn_quiet)                                       # with fn_quiet the whole gradient is the noise's
        r = run(; wrt, loss)
        for x in wrt
            fd = eg_fd(h -> run(; loss, sys=eg_solve(root, eg_shift(EG_θ, x, h))).value, 1e-4)
            @test r.parameters[x] ≈ fd atol = 1e-6 * max(1, abs(fd))
        end
        @test r.T ≈ eg_fd(h -> run(; loss, T=EG_T + h).value, 1e-4) atol = 1e-6
        pulse(p) = sum(r.drives .* [f(p, t) for t in r.times, f in (eg_f1, eg_f2)])
        for k in eachindex(EG_P)
            e = (1:5) .== k
            @test eg_fd(h -> pulse(EG_P .+ h .* e), 1e-4) ≈ eg_fd(h -> run(; loss, p=EG_P .+ h .* e).value, 1e-4) atol = 1e-8
        end
        # one rate at a time. The value is linear in the rates
        @test r.jumps[1, 2] ≈ (run(; loss, R=R .+ 1e-3 .* ((1:keep) .== 1) .* ((1:keep) .== 2)').value - r.value) / 1e-3 rtol = 1e-5
        @test r.dephasing[2] ≈ (run(; loss, g=g .+ 1e-3 .* ((1:keep) .== 2)).value - r.value) / 1e-3 rtol = 1e-5
        @test all(iszero, diag(r.jumps)) && dot(R, r.jumps) + dot(g, r.dephasing) ≈ r.noise
    end
end

@testset "first-order noise with a complex port" begin
    sys = materialize(eg_grid(EG_CHARGE), EG_FLUXONIUM, EG_FLUX_θ); drive(p) = [EG_CHARGE => (_, t) -> p * eg_env(t) * cos(2π * 1.7 * t)]
    run(p) = evolution_gradient(fn_quiet, sys, drive(p), EG_TWO, EG_T; jumps=fn_jumps(6, 2e-3), dephasing=fn_dephasing(6, 1e-3), EG_TIGHT...)
    r = run(0.12)
    @test sum(r.drives[:, 1] .* [eg_env(t) * cos(2π * 1.7 * t) for t in r.times]) ≈ eg_fd(h -> run(0.12 + h).value, 1e-4) atol = 1e-7
end

# Vern7 evaluates the right-hand side again when it interpolates
@testset "first-order noise with a solver that interpolates lazily" begin
    sys = eg_solve(eg_root(6)); ψ0 = qt_ket(sys, EG_LABELS[1:2])
    slopes(alg) = fn_slopes(evolution_gradient(fn_quiet, sys, eg_drives(), ψ0, EG_T; jumps=fn_jumps(6, 2e-3), alg, EG_TIGHT...))
    @test slopes(QuantumToolbox.Vern7()) ≈ slopes(QuantumToolbox.DP5()) rtol = 1e-7
    @test ψ0.data == qt_ket(sys, EG_LABELS[1:2]).data                     # the caller's states are left alone
end

@testset "evolution_gradient without rates, with zero rates and with tables that would go wrong" begin
    sys = eg_solve(eg_root()); ψ0 = qt_ket(sys, EG_LABELS)
    grad(ψ0=ψ0; kw...) = evolution_gradient(eg_loss, sys, eg_drives(), ψ0, EG_T; kw...)
    r = grad(); z = grad(; jumps=zeros(9, 9))
    @test r.noise == 0 && r.jumps === nothing && r.dephasing === nothing
    @test z.noise == 0 && z.value == r.value && z.T ≈ r.T && size(z.jumps) == (9, 9) && length(z.dephasing) == 9
    @test_throws "9×9" grad(; jumps=zeros(8, 8))
    @test_throws "negative rate" grad(; dephasing=fill(-1.0, 9))
    @test_throws "basis=:bare" grad(; jumps=[1 => zeros(3, 3)])
    twice = qt_ket(sys, [(1, 1), (1, 1)])
    @test_throws "orthonormal" grad(twice; dephasing=fn_dephasing(9, 1e-5))
    @test grad(twice).noise == 0                                          # without rates any start will do
    @test_logs (:warn, r"first order") match_mode=:any grad(; dephasing=fn_dephasing(9, 0.05))
end

# ---- the noise term itself, and its accuracy

const FN_X = Base.get_extension(KronFreeCircuits, :KronFreeCircuitsQuantumToolboxExt)
fn_off(a, b) = norm(a - b) / norm(b)

# n(ψ) of first_order_noise.jl written out, as its factor of each R_ij and of each g_l
function fn_factors(ψ)
    n, m = size(ψ, 1), size(ψ, 2); D = ψ * ψ'; s = real(diag(D)); c = 1 / (m * (m + 1))
    return [i == j ? 0.0 : s[j] / m - c * (abs2(D[i, j]) + s[i] * s[j]) for i in 1:n, j in 1:n], [2s[l] / m - 4c * s[l]^2 for l in 1:n]
end

@testset "the source and the rate derivatives for $m of 9 states" for m in (1, 2, 4, 8, 9)
    ψ = eg_target(9, m); ψ = m == 1 ? vec(ψ) : ψ; start = Qobj(ψ; dims=m == 1 ? 9 : ((9,), (m,)))
    R, g = fn_jumps(9), fn_dephasing(9); A = R .* (1 .- I(9)); noise = FN_X._first_order_noise(R, g, start)
    rate(ψ) = (x = fn_factors(ψ); dot(A, x[1]) + dot(g, x[2]))
    dψ = [cis(3i - j) for i in 1:9, j in 1:m]; dψ = m == 1 ? vec(dψ) : dψ
    before = copy(dψ); after = FN_X._subtract_noise!(copy(dψ), noise, ψ, 0.7)
    @test real(dot(before - after, dψ)) ≈ 0.7 * eg_fd(h -> rate(ψ .+ h .* dψ), 1e-3) rtol = 1e-9
    @test imag(dot(before - after, dψ)) ≈ -0.7 * eg_fd(h -> rate(ψ .+ (im * h) .* dψ), 1e-3) rtol = 1e-9
    @test FN_X._noise_rate(noise, ψ) ≈ rate(ψ) rtol = 1e-13
    FN_X._add_noise!(noise, ψ, 0.3); FN_X._add_noise!(noise, reverse(ψ; dims=1), 0.5)
    dR, dg = FN_X._rate_derivatives(noise)
    for (d, k) in ((dR, 1), (dg, 2))
        @test d ≈ 0.3 .* fn_factors(ψ)[k] .+ 0.5 .* fn_factors(reverse(ψ; dims=1))[k] rtol = 1e-13
    end
end

# The solver compares the error of y with its tolerances, so it has to see a y that the noise alone makes as large as the states
@testset "small rates and a loss without a slope, at the default tolerances ($name)" for (name, labels, R, off) in (
        ("a stack", EG_LABELS[1:2], fn_jumps(6, 2e-5), 1e-4), ("a ket that starts without loss", (1, 1), 2e-5 .* ((1:6) .== 1) .* ((1:6) .== 2)', 1e-3))
    sys = eg_solve(eg_root(6)); ψ0 = qt_ket(sys, labels)
    run(loss=fn_quiet; kw...) = fn_slopes(evolution_gradient(loss, sys, eg_drives(), ψ0, EG_T; jumps=R, kw...))
    exact = run(; reltol=1e-10, abstol=1e-18)
    @test fn_off(run(), exact) < off
    @test fn_off(run(; alg=QuantumToolbox.Vern7()), exact) < off
    @test fn_off(run(; reltol=1e-8), run(ψ -> 1e-13 .* eg_loss(ψ); reltol=1e-8)) < off / 10
end

@testset "a loss without a slope and rates that are zero" begin
    sys = eg_solve(eg_root(6)); r = evolution_gradient(fn_quiet, sys, eg_drives(), qt_ket(sys, EG_LABELS[1:2]), EG_T; jumps=zeros(6, 6))
    @test r.value == 0 && r.T == 0 && all(iszero, r.drives) && all(iszero, r.energies) && all(isfinite, r.jumps)
end

@testset "first-order noise is linear in the rates, and two calls agree" begin
    sys = eg_solve(eg_root(6)); ψ0 = qt_ket(sys, EG_LABELS[1:2]); R = fn_jumps(6, 2e-4); g = fn_dephasing(6, 1e-4)
    run(R, g) = evolution_gradient(eg_loss, sys, eg_drives(), ψ0, EG_T; jumps=R, dephasing=g)
    r = run(R, g); twice = run(2R, 2g); one = 2e-4 .* ((1:6) .== 2) .* ((1:6) .== 1)'; alone = run(one, nothing)
    @test dot(R, r.jumps) + dot(g, r.dephasing) ≈ r.noise rtol = 1e-12
    @test twice.noise ≈ 2r.noise rtol = 1e-5
    @test twice.jumps ≈ r.jumps rtol = 1e-5
    @test alone.jumps ≈ r.jumps rtol = 1e-5                               # also along the rates that are zero
    @test alone.dephasing ≈ r.dephasing rtol = 1e-5
    @test alone.noise ≈ 2e-4 * r.jumps[2, 1] rtol = 1e-5
    again = run(R, g)
    @test all(k -> getfield(again, k) == getfield(r, k), keys(r))
    @test ψ0.data == qt_ket(sys, EG_LABELS[1:2]).data
end

@testset "rates that add too much for the first order" begin
    sys = eg_solve(eg_root())
    @test_logs (:warn, r"too much for the first order.*noise=:master or drive_liouvillian") match_mode = :any evolution_gradient(
        fn_quiet, sys, eg_drives(), qt_ket(sys, EG_LABELS), EG_T; jumps=fn_jumps(9, 0.1))
end

@testset "first-order noise without a drive is T times the noise of the start ($name)" for (name, drives) in (
        ("no drive", []), ("zero amplitude", eg_drives([0, 14.0, 0.3, 0, 12.0])))
    sys = eg_solve(eg_root()); ψ = eg_target(9, 3); R = fn_jumps(9, 1e-3) .* (1 .- I(9)); g = fn_dephasing(9, 1e-3); dR, dg = fn_factors(ψ)
    r = evolution_gradient(eg_loss, sys, drives, Qobj(ψ; dims=((9,), (3,))), EG_T; jumps=R, dephasing=g)
    @test r.noise ≈ EG_T * (dot(R, dR) + dot(g, dg)) rtol = 1e-10
    @test r.jumps ≈ EG_T .* dR rtol = 1e-10
    @test r.dephasing ≈ EG_T .* dg rtol = 1e-10
end

# The solver and the points of the quadrature both have to follow the tolerance. The reference has a step every 0.002 ns, so
# that its quadrature is right with any number of points.
const FN_SOLVERS = (QuantumToolbox.DP5(), QuantumToolbox.Vern7(), parentmodule(typeof(QuantumToolbox.Vern7())).Vern9())
fn_exact(run, T) = run(; reltol=1e-12, abstol=1e-14, tstops=0.002:0.002:T-0.001)
fn_errors(a, b) = Dict(k => fn_off(getfield(a, k), getfield(b, k)) for k in (:noise, :energies, :ports, :jumps, :dephasing))

@testset "every error follows the tolerance ($(nameof(typeof(alg))))" for alg in FN_SOLVERS
    sys = eg_solve(eg_root(6)); ψ0 = qt_ket(sys, EG_LABELS[1:2]); R = fn_jumps(6, 2e-3); R[diagind(R)] .= 0; g = fn_dephasing(6, 1e-3)
    p = copy(EG_P); p[2] = energies(sys)[dressed_index(sys, (2, 1))] - energies(sys)[dressed_index(sys, (1, 1))]     # resonant, 94 periods
    run(; kw...) = evolution_gradient(eg_loss, sys, eg_drives(p), ψ0, EG_T; jumps=R, dephasing=g, kw...)
    slopes(r) = fn_slopes(r, (eg_f1, eg_f2), p)
    exact = fn_exact(run, EG_T); right = slopes(exact)
    for reltol in (1e-6, 1e-8, 1e-10)
        r = run(; alg, reltol)
        for (k, off) in fn_errors(r, exact)
            @test (k, off) < (k, 100reltol)
        end
        @test maximum(abs.(slopes(r) ./ right .- 1)) < 100reltol
        @test issorted(r.times)
        @test sum(r.weights) ≈ EG_T rtol = 1e-12
        @test dot(R, r.jumps) + dot(g, r.dephasing) ≈ r.noise rtol = 1e-12
    end
end

# Two levels 0.03 GHz apart. The phase of the panels hardly turns, so the points alone have to resolve what a step does.
const FN_TWO = materialize(Node([:phi_1 => PhaseGrid(-6π, 6π, 301)]; solver=Dense(), keep=lowest(2), ports=[EG_PHASE]), EG_FLUXONIUM,
                           (E_C=1.0, E_J=8.0, E_L=0.5, varphi_ext=1.0π))
fn_two_loss(ψ) = (abs2(ψ[1]) + 0.3 * real(ψ[1] * conj(ψ[2])), [2ψ[1] + 0.3ψ[2], 0.3ψ[1]])
fn_two(f, p; kw...) = evolution_gradient(fn_two_loss, FN_TWO, [EG_PHASE => (_, t) -> f(p, t)], Qobj(ComplexF64[1, 0]; dims=2), 20.0;
                                         jumps=[0 3e-4; 1e-4 0], dephasing=[0, 2e-4], kw...)

@testset "a slow drive between two close levels, with a solver that takes long steps" begin
    f(p, t) = p[1] + p[2] * t / 20; p = [0.05, 0.02]; run(; kw...) = fn_two(f, p; kw...)
    exact = fn_exact(run, 20.0); r = run(; alg=FN_SOLVERS[3])
    @test maximum(values(fn_errors(r, exact))) < 1e-6
    @test fn_slopes(r, (f,), p) ≈ fn_slopes(exact, (f,), p) rtol = 1e-6
end

# A weak tone at 9 GHz, far above the transition, and one at 13 GHz that is off. A step resolves the first and not the second.
@testset "the derivatives along a weak tone far off resonance" begin
    f(p, t) = p[1] * sin(π * t / 20)^2 + p[2] * cos(2π * p[3] * t + p[4]) + p[5] * cos(2π * 13.0 * t); p = [0.05, 0.02, 9.0, 0.4, 0.0]
    run(; kw...) = fn_two(f, p; kw...); slopes(r) = fn_slopes(r, (f,), p)
    right = slopes(fn_exact(run, 20.0)); off(r) = abs.(slopes(r) ./ right .- 1)
    @test maximum(off(run(; alg=FN_SOLVERS[2], reltol=1e-8))[1:4]) < 1e-5
    quarters = 1/52:1/52:19.99                                             # as the docstring says. This slope is 3e-6 of the largest
    @test off(run(; alg=FN_SOLVERS[2], reltol=1e-7, tstops=quarters))[5] < 1e-4
    @test off(run(; tstops=quarters))[5] < 1e-2
end

# A slow drive and levels that lie close, so the solver takes long steps
@testset "first-order noise under a slow drive" begin
    sys = materialize(eg_grid(EG_PHASE), EG_FLUXONIUM, (E_C=1.0, E_J=8.0, E_L=0.5, varphi_ext=0.99π)); drive = [EG_PHASE => (_, t) -> 0.02 * eg_env(8t / 25)]
    run(; kw...) = evolution_gradient(eg_pop, sys, drive, EG_TWO, 20.0; jumps=fn_jumps(6, 2e-4), dephasing=fn_dephasing(6, 1e-4), kw...)
    exact = run(; reltol=1e-11); r = run(; alg=QuantumToolbox.Vern7()); slope(r) = sum(r.drives[:, 1] .* eg_env.(8 .* r.times ./ 25))
    @test r.noise ≈ exact.noise rtol = 1e-5
    @test r.jumps ≈ exact.jumps rtol = 1e-5
    @test slope(r) ≈ slope(exact) rtol = 1e-5
end

@testset "first-order noise under a pulse with jumps" begin
    sys = eg_solve(eg_root()); ψ0 = qt_ket(sys, EG_LABELS); edges = [2.0, 4.0]; drive = [EG_KEYS[1] => (_, t) -> (0.3, -0.2, 0.4)[searchsortedlast(edges, t)+1]]
    run(; kw...) = evolution_gradient(eg_loss, sys, drive, ψ0, EG_T; jumps=fn_jumps(9, 2e-3), dephasing=fn_dephasing(9, 1e-3), reltol=1e-8, kw...)
    parts(r) = [sum(r.drives[2(k - 1) .< r.times .< 2k, 1]) for k in 1:3]
    exact = run(; tstops=edges, reltol=1e-11)
    for (r, off) in ((run(; tstops=edges), 1e-5), (run(), 1e-5))
        @test r.noise ≈ exact.noise rtol = 1e-5
        @test r.jumps ≈ exact.jumps rtol = 1e-5
        @test parts(r) ≈ parts(exact) atol = off
    end
end

# The circuit of "the state moves while the cotangent sits still". Rates far below the tolerance leave the cotangent still too, and the state
# moves much faster than any transition turns. The noise is linear in the rates, so its differences are exact.
@testset "first-order noise while the cotangent sits still ($name)" for (name, alg) in EG_BOTH_SOLVERS
    sys = EG_SLOW; ψ0 = eg_dark_state(sys, 1, 0, 0.6); drives = eg_dark_drives((p, t) -> 10.0); none = zeros(3, 3), zeros(3)
    value(R, g; kw...) = TimeEvolution._loss_value(eg_dark_loss(sys), sys, drives, ψ0, 3.0; jumps=R, dephasing=g, alg, kw...)
    for (R, g) in ((fn_jumps(3, 1e-9), fn_dephasing(3, 1e-9)), none)
        r = evolution_gradient(eg_dark_loss(sys), sys, drives, ψ0, 3.0; jumps=R, dephasing=g, alg)
        @test r.value ≈ value(R, g) atol = 1e-9
        @test r.noise ≈ value(R, g) - value(none...) rtol = 1e-5
        slope(R1, g1) = value(R .+ R1, g .+ g1; EG_TIGHT...) - value(R, g; EG_TIGHT...)
        for (i, j) in ((2, 1), (1, 2), (3, 1))
            R1 = zeros(3, 3); R1[i, j] = 1
            @test r.jumps[i, j] ≈ slope(R1, none[2]) atol = 1e-4
        end
        for l in 1:3
            g1 = zeros(3); g1[l] = 1
            @test r.dephasing[l] ≈ slope(none[1], g1) atol = 1e-4
        end
    end
end

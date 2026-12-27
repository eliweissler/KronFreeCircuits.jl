# First-order noise in evolution_gradient, on the two transmons of test_evolution_gradient.jl. The value is compared with
# the master equation of explicit collapse operators, the derivatives with finite differences.

fn_jumps(n, r=1.0) = [i == j ? 7.0 : r * (1 + sin(3i + 5j)) for i in 1:n, j in 1:n]        # the diagonal is ignored
fn_dephasing(n, r=1.0) = [r * (1 + cos(2l)) for l in 1:n]
fn_quiet(ψ) = (0.0, zero(ψ))                                                              # leaves the noise alone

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
            @test eg_fd(h -> pulse(EG_P .+ h .* e), 1e-4) ≈ eg_fd(h -> run(; loss, p=EG_P .+ h .* e).value, 1e-4) atol = 1e-5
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
    slope(alg) = (r = evolution_gradient(fn_quiet, sys, eg_drives(), ψ0, EG_T; jumps=fn_jumps(6, 2e-3), alg, EG_TIGHT...);
                  sum(r.drives[:, 1] .* [eg_f1([1.0; EG_P[2:5]], t) for t in r.times]))
    @test slope(QuantumToolbox.Vern7()) ≈ slope(QuantumToolbox.DP5()) rtol = 1e-4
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
fn_slopes(r) = [eg_fd(h -> sum(r.drives .* [f(EG_P .+ h .* ((1:5) .== k), t) for t in r.times, f in (eg_f1, eg_f2)]), 1e-4) for k in 1:5]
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

@testset "first-order noise without a drive is T times the noise of the start ($name)" for (name, drives) in (
        ("no drive", []), ("zero amplitude", eg_drives([0, 14.0, 0.3, 0, 12.0])))
    sys = eg_solve(eg_root()); ψ = eg_target(9, 3); R = fn_jumps(9, 1e-3) .* (1 .- I(9)); g = fn_dephasing(9, 1e-3); dR, dg = fn_factors(ψ)
    r = evolution_gradient(eg_loss, sys, drives, Qobj(ψ; dims=((9,), (3,))), EG_T; jumps=R, dephasing=g)
    @test r.noise ≈ EG_T * (dot(R, dR) + dot(g, dg)) rtol = 1e-10
    @test r.jumps ≈ EG_T .* dR rtol = 1e-10
    @test r.dephasing ≈ EG_T .* dg rtol = 1e-10
end

@testset "the error of the noise follows the tolerance" begin
    sys = eg_solve(eg_root(6)); ψ0 = qt_ket(sys, EG_LABELS[1:2]); R = fn_jumps(6, 2e-3); g = fn_dephasing(6, 1e-3)
    run(; kw...) = evolution_gradient(eg_loss, sys, eg_drives(), ψ0, EG_T; jumps=R, dephasing=g, kw...)
    exact = run(; reltol=1e-11); slopes = fn_slopes(exact)
    for alg in (QuantumToolbox.DP5(), QuantumToolbox.Vern7()), reltol in (1e-4, 1e-6, 1e-8, 1e-10)
        r = run(; alg, reltol)
        @test abs(r.noise - exact.noise) < 100reltol * exact.noise
        @test fn_off(r.jumps, exact.jumps) < 100reltol
        @test fn_off(r.dephasing, exact.dephasing) < 100reltol
        reltol == 1e-10 && @test fn_off(fn_slopes(r), slopes) < 1e-5
    end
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

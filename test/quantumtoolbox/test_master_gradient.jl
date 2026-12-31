# noise=:master of evolution_gradient. The values are compared with the package's own master equation and with one of explicit
# collapse operators, the derivatives with central differences. The circuits and the helpers come from the files before this one.

const MG_TE = KronFreeCircuits.TimeEvolution
const MG_X = Base.get_extension(KronFreeCircuits, :KronFreeCircuitsQuantumToolboxExt)
const MG_P, MG_LABELS = [0.3, 16.0, 0.3, 0.05, 12.0], [(1, 1), (2, 1)]
const MG_TIGHT = (alg=QuantumToolbox.Vern7(), reltol=1e-10, abstol=1e-11)
mg_gradient(args...; kw...) = evolution_gradient(args...; noise=:master, kw...)
mg_value(args...; kw...) = MG_TE._loss_value(args...; noise=:master, kw...)
mg_unit(n, k...) = Float64.((1:n) .== k[1]) .* (length(k) == 1 ? 1.0 : Float64.((1:n) .== k[2])')
mg_dm(ψ) = Qobj(ψ * ψ' / real(dot(ψ, ψ)); dims=length(ψ))

mg_matrix(n, s) = [cis(s * i * j^2) / (i + j) for i in 1:n, j in 1:n]        # without any symmetry
# It sees every entry in the lab frame. The cotangent is not Hermitian and depends on the state
function mg_loss(ρ)
    B, C = (stack(mg_matrix(size(ρ, 1), s + shift) for s in axes(ρ, 3)) for shift in (0.3, 0.8))
    z = sum(conj.(C) .* ρ; dims=(1, 2))
    return real(dot(B, ρ)) + sum(abs2, z) / 2, B .+ z .* C
end
# a pure state, a mixed one and a matrix without a trace
function mg_starts(n)
    X = mg_matrix(n, 0.7)
    return [mg_dm(X[:, 2]), Qobj(X * X' / real(tr(X * X')); dims=n), Qobj(ComplexF64.(mg_unit(n, 1, 2) + mg_unit(n, 2, 1)); dims=n)]
end

# The final densities in the lab frame, from the numbers that the gradient has derivatives along and with explicit collapse operators
function mg_final(E, ports, fs, ρ0, T, R, g)
    n = length(E); op(A) = Qobj(ComplexF64.(A); dims=n)
    H = QobjEvo((op(2π .* Diagonal(E .- minimum(E))), ((op(2π .* P), (p, t) -> f(t)) for (P, f) in zip(ports, fs))...))
    ops = [[op(sqrt(R[i, j]) .* mg_unit(n, i, j)) for i in 1:n for j in 1:n if i != j]; [op(sqrt(2g[l]) .* mg_unit(n, l, l)) for l in 1:n]]
    return stack(mesolve(H, ρ, [0.0, T], ops; reltol=1e-11, abstol=1e-13, progress_bar=Val(false)).states[end].data for ρ in ρ0)
end

@testset "the gradient of a noisy gate against central differences" begin
    root = eg_root(); sys = eg_solve(root); loss = gate_loss(GL_X, MG_LABELS; correction=gl_x_phases); R, g = fn_jumps(9, 4e-3), fn_dephasing(9, 2e-3)
    value(; sys=sys, p=MG_P, T=EG_T, R=R, g=g) = mg_value(loss, sys, eg_drives(p), T; jumps=R, dephasing=g, MG_TIGHT...)
    r = mg_gradient(loss, sys, eg_drives(MG_P), EG_T; jumps=R, dephasing=g, wrt=(:E_J1, :g), MG_TIGHT...)
    L, frame = drive_liouvillian(sys, eg_drives(MG_P); jumps=R, dephasing=g)
    channel = logical_channel(sys, L, frame, MG_LABELS, EG_T; reltol=1e-11, abstol=1e-13)
    correction = gl_x_phases(MG_TE._main_kraus(stack(channel.(MG_TE._hermitian_basis(2)))))
    @test r.value ≈ 1 - average_gate_fidelity(channel, GL_X; correction) atol = 1e-9
    @test r.value == value() && r.noise === nothing && 0.01 < r.value < 0.9
    @test fn_slopes(r, (eg_f1, eg_f2), MG_P) ≈ [eg_fd(h -> value(; p=MG_P .+ h .* ((1:5) .== k)), 2e-4) for k in 1:5] atol = 1e-6
    @test r.T ≈ eg_fd(h -> value(; T=EG_T + h), 2e-4) atol = 1e-6
    for x in (:E_J1, :g)
        @test r.parameters[x] ≈ eg_fd(h -> value(; sys=eg_solve(root, eg_shift(EG_θ, x, h))), 2e-4) atol = 1e-6
    end
    for (i, j) in ((1, 2), (3, 1), (4, 3))                                  # rates that are not almost zero, or the differences would go below
        @test r.jumps[i, j] ≈ eg_fd(h -> value(; R=R + h * mg_unit(9, i, j)), 2e-4) atol = 1e-6
    end
    for l in (1, 2)
        @test r.dephasing[l] ≈ eg_fd(h -> value(; g=g + h * mg_unit(9, l)), 2e-4) atol = 1e-6
    end
    @test size(r.jumps) == (9, 9) && all(iszero, diag(r.jumps)) && abs(sum(r.energies)) < 1e-10
    # what optimize_pulse asks for
    run = MG_TE._loss_gradient(:run, loss, sys, eg_drives(MG_P), EG_T, sys.root.node; noise=:master, jumps=R, dephasing=g, wrt=(), MG_TIGHT...)
    @test keys(run) == keys(r) && run.ports === nothing && all(k -> getfield(run, k) == getfield(r, k), filter(k -> !(k in (:ports, :parameters)), keys(r)))
end

# The charge of a fluxonium is a complex port
@testset "a loss of three matrices with a complex port and both tables" begin
    sys = materialize(eg_grid(EG_CHARGE, EG_PHASE), EG_FLUXONIUM, EG_FLUX_θ); E = energies(sys); ports = [port(sys, k...) for k in (EG_CHARGE, EG_PHASE)]
    fs = [t -> 0.12eg_env(t) * cos(2π * 1.7t), t -> 0.09eg_env(t) * sin(2π * 4.1t)]; ρ0 = mg_starts(6); R, g = fn_jumps(6, 0.05), fn_dephasing(6, 0.03)
    value(; E=E, ports=ports, fs=fs, T=EG_T, R=R, g=g) = first(mg_loss(mg_final(E, ports, fs, ρ0, T, R, g)))
    dP = [cis(i - j) / (i + j) for i in 1:6, j in 1:6]; change = (dP, real(dP)); bump(t, k) = eg_env(t) * cos(2π * 3.3t + k)
    levels, rates, lines = (1, 2, 5), ((1, 2), (3, 1), (4, 3)), (1, 3)
    slopes(r) = [r.T; [sum(r.drives[:, k] .* bump.(r.times, k)) for k in 1:2]; [real(dot(r.ports[k], change[k])) for k in 1:2];
                 [r.energies[a] for a in levels]; [r.jumps[i, j] for (i, j) in rates]; [r.dephasing[l] for l in lines]]
    fd = [eg_fd(h -> value(; T=EG_T + h), 2e-4)
          [eg_fd(h -> value(; fs=[t -> fs[l](t) + h * (l == k) * bump(t, k) for l in 1:2]), 1e-3) for k in 1:2]
          [eg_fd(h -> value(; ports=[ports[l] .+ (h * (l == k)) .* change[l] for l in 1:2]), 1e-3) for k in 1:2]
          [eg_fd(h -> value(; E=E + h * mg_unit(6, a)), 1e-3) for a in levels]
          [eg_fd(h -> value(; R=R + h * mg_unit(6, i, j)), 1e-3) for (i, j) in rates]
          [eg_fd(h -> value(; g=g + h * mg_unit(6, l)), 1e-3) for l in lines]]
    drives = [EG_CHARGE => (p, t) -> fs[1](t), EG_PHASE => (p, t) -> fs[2](t)]
    for kw in (EG_TIGHT, MG_TIGHT)                                          # DP5 and Vern7
        r = mg_gradient(mg_loss, sys, drives, ρ0, EG_T; jumps=R, dephasing=g, kw...)
        @test r.value ≈ value() atol = 1e-8
        @test r.value == mg_value(mg_loss, sys, drives, ρ0, EG_T; jumps=R, dephasing=g, kw...)
        for (a, b) in zip(slopes(r), fd)
            @test a ≈ b atol = 1e-6
        end
        @test all(ishermitian, r.ports)
        # the diagonal of jumps is ignored
        bare = mg_gradient(mg_loss, sys, drives, ρ0, EG_T; jumps=R .* (1 .- I(6)), dephasing=g, kw...)
        @test R[1, 1] > 0 && all(iszero, diag(r.jumps)) && bare.jumps == r.jumps && bare.drives == r.drives
    end
end

@testset "without rates noise=:master agrees with noise=:first_order" begin
    sys = eg_solve(eg_root()); tight = (; MG_TIGHT..., reltol=1e-12, abstol=1e-13)
    for loss in (gate_loss(GL_X, MG_LABELS), gate_loss(GL_X, MG_LABELS; correction=gl_x_phases))
        a, b = (evolution_gradient(loss, sys, eg_drives(MG_P), EG_T; noise, wrt=:g, tight...) for noise in (:master, :first_order))
        @test a.value ≈ b.value atol = 1e-9
        @test fn_slopes(a, (eg_f1, eg_f2), MG_P) ≈ fn_slopes(b, (eg_f1, eg_f2), MG_P) atol = 1e-9
        @test a.T ≈ b.T && a.energies ≈ b.energies && a.parameters.g ≈ b.parameters.g
        @test a.jumps === a.dephasing === a.noise === nothing
    end
end

# The target is the corrected evolution itself, on all kept states. So nothing leaks, and the loss is zero without rates.
@testset "noise=:master and noise=:first_order differ in the second order of the rates" begin
    sys = eg_solve(eg_root()); H, frame = drive_hamiltonian(sys, eg_drives(MG_P); frame=:interaction)
    V = logical_channel(sys, H, frame, 1:9, EG_T; reltol=1e-12, abstol=1e-13); phases(U) = Diagonal(cis.(-angle.(diag(U * V'))))
    value(noise, s) = MG_TE._loss_value(gate_loss(V, 1:9; correction=phases), sys, eg_drives(MG_P), EG_T; noise,
                                        jumps=fn_jumps(9, 1e-3s), dephasing=fn_dephasing(9, 5e-4s), MG_TIGHT...)
    @test abs(value(:master, 0.0)) < 1e-10
    off = [value(:first_order, s) - value(:master, s) for s in (1.0, 0.5, 0.25)]
    @test off[1] > 1e-5
    @test off[1] / off[2] ≈ 4 atol = 0.2
    @test off[2] / off[3] ≈ 4 atol = 0.2
end

@testset "a gate on a child of the root, with states by number" begin
    leaf = Node([:phi_1 => ChargeBasis(8)]; keep=lowest(7), ports=[EG_KEYS[1]])
    sys = eg_solve(Node([leaf, eg_leaf(2)]; solver=Dense(), keep=lowest(9)))
    drive = eg_drives(MG_P)[1:1]; R = fn_jumps(7, 1e-3); V = gl_unitary(2, 1.7)
    L, frame = drive_liouvillian(sys, drive, leaf; jumps=R); channel = logical_channel(sys, L, frame, [2, 1], EG_T, leaf; reltol=1e-11, abstol=1e-13)
    r = mg_gradient(gate_loss(V, [2, 1]; correction=gl_unitary(2, 0.9)), sys, drive, EG_T, leaf; jumps=R, MG_TIGHT...)
    @test r.value ≈ 1 - average_gate_fidelity(channel, V; correction=gl_unitary(2, 0.9)) atol = 1e-9
    @test size(r.jumps) == (7, 7) && length(r.dephasing) == 7
end

@testset "top_population is that of the densities" begin
    sys = eg_solve(eg_root()); ρ0 = [mg_dm(ones(ComplexF64, 9)), 0.5mg_dm(mg_unit(9, 1) .+ 0im)]; R = fn_jumps(9, 1e-2)
    L, _ = drive_liouvillian(sys, eg_drives(MG_P); jumps=R)
    at_end(ρ) = top_population(sys, evolve_states(L, [ρ], EG_T)[1]; density=true)
    path(ρ) = top_population(sys, mesolve(L, ρ, range(0, EG_T, 3001); reltol=1e-9, abstol=1e-10, progress_bar=Val(false)).states; density=true)
    for ρs in (ρ0, ρ0[2:2])
        r = @test_logs (:warn, r"highest quarter of the 9 kept states") match_mode = :any mg_gradient(mg_loss, sys, eg_drives(MG_P), ρs, EG_T; jumps=R)
        @test r.top_population ≈ maximum(path, ρs) rtol = 1e-3
        @test r.top_population >= maximum(at_end, ρs) * (1 - 1e-6)
    end
end

# This start has no trace, and its two populations cancel in a sum
@testset "top_population sees a start matrix without a trace" begin
    sys = eg_solve(eg_root()); a, b = partialsortperm(energies(sys), 1:2; rev=true); still(ρ) = (0.0, zero(ρ))
    r = @test_logs (:warn, r"highest quarter of the 9 kept states") mg_gradient(still, sys, [], [Qobj(ComplexF64.(mg_unit(9, a, a) - mg_unit(9, b, b)); dims=9)], EG_T)
    @test r.top_population ≈ 2 rtol = 1e-12
end

# ---- the generator of the cotangents

@testset "_reversed gives the adjoint" begin
    sys = materialize(eg_grid(EG_CHARGE, EG_PHASE), EG_FLUXONIUM, EG_FLUX_θ); drives = [EG_CHARGE => (p, t) -> cos(3t), EG_PHASE => (p, t) -> 0.3 + t]
    build(; kw...) = drive_liouvillian(sys, drives; jumps=fn_jumps(6, 0.4), dephasing=fn_dephasing(6, 0.3), kw...)[1].data.op
    L = build(); R = MG_X._reversed(L); herm(s) = (X = mg_matrix(6, s); X + X'); A, ρ = herm(0.3), herm(1.1)
    apply(L, X, t) = (MG_X._update!(L, nothing, t); MG_X._apply!(L, zero(X), X, true, false))
    for t in (0.0, 0.7)
        Lρ = apply(L, ρ, t); LA = apply(R, A, t)
        @test tr(A * Lρ) ≈ tr(LA * ρ) rtol = 1e-13
        @test apply(L, ρ, t) == Lρ                                          # the two share no buffer
    end
    @test R.damp === L.damp && R.rates == L.rates' && R.c == -L.c
    shared = [f for f in fieldnames(typeof(L)) if getfield(L, f) isa Array && !isempty(getfield(L, f)) && getfield(L, f) === getfield(R, f)]
    @test shared == [:Ω, :damp]
    @test_throws ["ArgumentError", "frame=:interaction"] MG_X._reversed(build(; frame=:lab))
end

# ---- sizes that the solver must not judge loosely, at the default tolerances

@testset "the size of the loss, of the start and of its parts does not change the accuracy" begin
    sys = eg_solve(eg_root()); ρ0 = mg_starts(9); R, g = fn_jumps(9, 1e-2), fn_dephasing(9, 1e-2)
    linear(ρ) = (B = stack(mg_matrix(9, 0.3 + s) for s in axes(ρ, 3)); (real(dot(B, ρ)), B))
    run(loss, ρ0; kw...) = mg_gradient(loss, sys, eg_drives(MG_P), ρ0, EG_T; jumps=R, dephasing=g, wrt=:g, kw...)
    all_of(r) = [fn_slopes(r, (eg_f1, eg_f2), MG_P); r.T; r.parameters.g; vec(r.jumps); r.dephasing]
    a = all_of(run(linear, ρ0))
    for c in (1e-6, 1e6)
        @test all_of(run(ρ -> c .* linear(ρ), ρ0)) ≈ c .* a rtol = 1e-9
        @test all_of(run(linear, c .* ρ0)) ≈ c .* a rtol = 1e-9
    end
    # a cotangent with a large multiple of 1, which the evolution does not move
    @test all_of(run(ρ -> (first(linear(ρ)), last(linear(ρ)) .+ 1e4 .* I(9)), ρ0)) ≈ a rtol = 1e-7
    # The loss sees the small one of two matrices alone. The other has a cotangent of zero
    second(ρ) = (y = zero(ρ); y[:, :, 2] = last(linear(ρ))[:, :, 1]; (real(dot(y, ρ)), y))
    alone = all_of(run(linear, ρ0[1:1])); exact = all_of(run(linear, ρ0[1:1]; MG_TIGHT...))
    small = 1e4 .* all_of(run(second, [ρ0[2], 1e-4ρ0[1]]))
    @test fn_off(small, exact) < 3 * fn_off(alone, exact) < 1e-3
    # Two matrices of very different size, which the loss weighs the other way around, are the same as two alike
    weighed(ρ) = (y = last(linear(ρ)) .* reshape([1, 1e6], 1, 1, 2); (real(dot(y, ρ)), y))
    @test all_of(run(weighed, [ρ0[1], 1e-6ρ0[2]])) ≈ all_of(run(linear, ρ0[1:2])) rtol = 1e-9
    # nothing to do
    zero_loss = run(ρ -> (1.0, zero(ρ)), ρ0)
    @test zero_loss.value == 1 && all(iszero, all_of(zero_loss))
end

# The error of a step is that of the matrices that are not zero. Counting the others too would take it for smaller than it is
@testset "matrices that are zero do not loosen the solve ($name)" for (name, alg) in EG_BOTH_SOLVERS
    sys = eg_solve(eg_root()); ρ = mg_starts(9)[1]; R = fn_jumps(9, 4e-3); C = mg_matrix(9, 0.4); others(f) = [f(mg_dm(mg_matrix(9, 0.1i)[:, 1])) for i in 1:99]
    # the loss sees the first one alone, and the trace of the others, which never moves
    seen(c) = ρ -> (dJ = zero(ρ); dJ[:, :, 2:end] .= c .* I(9); dJ[:, :, 1] = C; (real(dot(dJ, ρ)), dJ))
    run(ρ0, c=0.0; kw...) = (r = mg_gradient(seen(c), sys, eg_drives(MG_P), ρ0, EG_T; jumps=R, alg, kw...); [fn_slopes(r, (eg_f1, eg_f2), MG_P); vec(r.jumps)])
    exact, alone = run([ρ]; MG_TIGHT...), run([ρ])
    @test run([ρ; others(zero)]) ≈ alone rtol = 1e-10                       # the same steps in both directions
    unseen = run([ρ; others(identity)])
    @test norm(unseen - exact) < 2.5 * norm(alone - exact)                  # 12 and 5 times with a mean over all
    @test run([ρ; others(identity)], 0.1) ≈ unseen rtol = 1e-10             # 0.1 less the mean of nine times 0.1 is 4e-17 and not zero
end

# ---- the points of the integrals

# The evolution of a circuit that sits still, where a drive that is off has the derivative 4π Im tr(A(t) O ρ(t))
function mg_exact(Ω, O, ρ, A, ν, T; n=10_000, loss=0.0)                   # `loss` is the rate at which each entry of ρ falls
    turned(X, t) = X .* cis.(-(Ω .- Ω') .* t)
    ts = T / n .* ((1:n) .- 0.5); d = [4π * imag(dot(turned(A, t - T), O * (turned(ρ, t) .* exp.(-loss .* t)))) for t in ts]
    return [sum(d .* f.(2π * ν .* ts)) * T / n for f in (cos, sin)]
end

# The loss counts what leaves the state q, which turns freely until the time T. A state that has almost not left it gives products of the
# entries of the two matrices that are large and cancel, next to a slow term and a small fast one that are all there is.
@testset "a weak fast transition under a loss that counts leakage ($shift added)" for shift in (0.0, 1e4)
    sys = eg_still(); V = Matrix{ComplexF64}(eigenvectors(sys)); Ω = 2π .* (energies(sys) .- minimum(energies(sys))); O = port(sys, EG_COS[1]...)
    state(terms...) = V' * eg_columns([terms...])[:, 1]
    q = state((1, 1) => 1 / √2, (1, 2) => 1 / √2); v = normalize(q + 1e-3 * state((1, 1) => 1im / √2, (1, 2) => -1im / √2) + 2e-4 * state((3, 1) => 1))
    qT = cis.(-3.0 .* Ω) .* q; A = I(36) - qT * qT'; ν = Ω[dressed_index(sys, (3, 1))] / 2π; ρ = v * v'
    loss(ρ) = (real(dot(A, ρ[:, :, 1])), reshape(A + shift * I, 36, 36, 1))
    r = mg_gradient(loss, sys, [EG_COS[1] => (p, t) -> 0.0], [Qobj(ρ; dims=36)], 3.0; reltol=1e-3, abstol=1e-9)
    @test [sum(r.drives[:, 1] .* f.(2π * ν .* r.times)) for f in (cos, sin)] ≈ mg_exact(Ω, O, ρ, A, ν, 3.0) rtol = 1e-4
end

# The coherence of the two states is gone at the time T, where the solve back begins. The population does not move
@testset "a fast transition that decays while the cotangent sits still ($name)" for (name, alg) in EG_BOTH_SOLVERS
    sys = eg_still(); Ω = 2π .* (energies(sys) .- minimum(energies(sys))); O = port(sys, EG_COS[1]...); a, c = dressed_index(sys, (1, 1)), dressed_index(sys, (3, 1))
    ψ = zeros(ComplexF64, 36); ψ[[a, c]] .= 1 / √2; ρ = ψ * ψ'; A = mg_unit(36, c, c); g = 10 * mg_unit(36, c); ν = Ω[c] / 2π
    r = mg_gradient(ρ -> (real(ρ[c, c, 1]), reshape(A, 36, 36, 1)), sys, [EG_COS[1] => (p, t) -> 0.0], [Qobj(ρ; dims=36)], 3.0; dephasing=g, alg)
    exact = mg_exact(Ω, O, ρ, A, ν, 3.0; n=30_000, loss=(g .+ g') .* (1 .- I(36)))
    @test [sum(r.drives[:, 1] .* f.(2π * ν .* r.times)) for f in (cos, sin)] ≈ exact rtol = 1e-4
end

# The drive empties the state 00 of EG_FAST at the time T, in one last step forward. The speed at its end is zero
@testset "a fast term that goes within one step" begin
    T = 0.6; sys = EG_FAST; ν = energies(sys)[3] - energies(sys)[1]; d = dressed_index(sys, (1, 2))
    backwards = drive_hamiltonian(sys, eg_dark_drives((p, t) -> 5t^2))[1]                   # H is real, so conj(ψ) runs back in time
    ψ0 = conj(sesolve(backwards, eg_dark_state(sys, 0, 1, 1), [0.0, T]; reltol=1e-12, abstol=1e-13, progress_bar=Val(false)).states[end])
    f = (p, t) -> 5 * (T - t)^2; loss(ρ) = (dJ = zero(ρ); dJ[d, d, 1] = -1; (1 - real(ρ[d, d, 1]), dJ))
    r = mg_gradient(loss, sys, eg_dark_drives(f), [ket2dm(ψ0)], T; reltol=1e-9, abstol=1e-5)
    @test eg_tone(r, ν) ≈ eg_tone_fd(sys, f, ψ0, T, ν) rtol = 1e-4
end

# The large matrix gives nothing, since it is not in the loss. The small one has the whole derivative. The same with a start matrix of zeros
@testset "a start matrix that gives nothing next to a small one ($name)" for (name, first_start, B) in (
        ("not in the loss", Matrix{ComplexF64}(I, 36, 36) / 36, zeros(36, 36)), ("zero", zeros(ComplexF64, 36, 36), mg_matrix(36, 0.3)))
    sys = eg_still(); Ω = 2π .* (energies(sys) .- minimum(energies(sys))); O = port(sys, EG_COS[1]...); a, c = dressed_index(sys, (1, 1)), dressed_index(sys, (3, 1))
    ψ = zeros(ComplexF64, 36); ψ[a] = √0.8; ψ[c] = √0.2; ρ = ψ * ψ'; ν = Ω[c] / 2π
    A = zeros(ComplexF64, 36, 36); A[a, c] = cis(3.0 * Ω[c]); A[c, a] = conj(A[a, c]); dJ = stack((B, A))
    r = mg_gradient(ρ -> (real(dot(dJ, ρ)), copy(dJ)), sys, [EG_COS[1] => (p, t) -> 0.0], [Qobj(x; dims=36) for x in (first_start, 1e-8ρ)], 3.0)
    @test 1e8 .* [sum(r.drives[:, 1] .* f.(2π * ν .* r.times)) for f in (cos, sin)] ≈ mg_exact(Ω, O, ρ, A, ν, 3.0) rtol = 1e-4
end

# The cotangent is conserved, so the steps back in time are long, while the density decays within the first of the steps forward
@testset "a cotangent that sits still while the density decays ($name)" for (name, alg) in EG_BOTH_SOLVERS
    sys = eg_solve(eg_root()); Γ = 20.0; loss(ρ) = (real(ρ[1, 1, 1] + ρ[2, 2, 1]), reshape(mg_unit(9, 1, 1) + mg_unit(9, 2, 2), 9, 9, 1))
    r = mg_gradient(loss, sys, [], [mg_dm(mg_unit(9, 1) .+ 0im)], EG_T; jumps=Γ * mg_unit(9, 2, 1), alg)
    @test r.jumps[3, 1] ≈ -(1 - exp(-Γ * EG_T)) / Γ rtol = 1e-5
    @test r.jumps[3, 2] ≈ -(EG_T - (1 - exp(-Γ * EG_T)) / Γ) rtol = 1e-5
end

# ---- the steps that are done again

@testset "a drive that jumps on a tstop ($name)" for (name, alg) in EG_BOTH_SOLVERS
    sys = eg_solve(eg_root()); edges = [2.0, 4.0]; p0 = [0.3, -0.2, 0.4]; loss = gate_loss(GL_X, MG_LABELS); R = fn_jumps(9, 1e-2)
    steps(p) = [EG_KEYS[1] => (_, t) -> p[searchsortedlast(edges, t)+1]]
    r = mg_gradient(loss, sys, steps(p0), EG_T; tstops=edges, jumps=R, alg, reltol=1e-9)
    for k in 1:3
        fd = eg_fd(h -> mg_value(loss, sys, steps(p0 .+ h .* ((1:3) .== k)), EG_T; tstops=edges, jumps=R, MG_TIGHT...), 1e-3)
        @test sum(r.drives[2(k - 1) .< r.times .< 2k, 1]) ≈ fd atol = 1e-6
    end
end

@testset "a drive that is not a function of time alone ($name)" for (name, alg) in EG_BOTH_SOLVERS
    sys = eg_solve(eg_root()); calls = Ref(0); drive = [EG_KEYS[1] => (p, t) -> (calls[] += 1; (0.1 + 1e-6 * calls[]) * eg_env(t) * cos(2π * 14t))]
    @test_throws ["done again", "function of p and t alone"] mg_gradient(gate_loss(GL_X, MG_LABELS), sys, drive, EG_T; alg)
end

@testset "a pulse that a solver steps over" begin
    loss = gate_loss(GL_X, MG_LABELS); run(at; kw...) = mg_gradient(loss, SP_SYS, [EG_KEYS[1] => sp_pulse(0.2, 20.0; at)], 20.0; kw...)
    @test_throws ["stepped over a pulse", "shortest_feature"] run(9.4)      # the states sit still before it
    @test_throws "stepped over a pulse" mg_value(loss, SP_SYS, [EG_KEYS[1] => sp_pulse(0.2, 20.0; at=9.4)], 20.0)
    @test mg_value(loss, SP_SYS, [EG_KEYS[1] => sp_pulse(0.2, 20.0; at=0.0)], 20.0) isa Float64       # is quiet, so the next one is the solve back
    @test_throws "stepped over a pulse" run(0.0)                            # the cotangent sits still after it
    a, b = run(9.4; shortest_feature=0.2), run(9.4; tstops=[9.4, 9.6], MG_TIGHT...)
    @test a.value ≈ b.value atol = 1e-5
    @test a.ports[1] ≈ b.ports[1] rtol = 1e-3
end

# ----

# Its columns fit as 9 kets, and the value would be that of the loss of ρ ⋅ U'
@testset "a density without a vector is not read as kets ($basis)" for basis in (:dressed, :bare)
    sys = eg_solve(eg_root()); d = eg_drives(); H = Matrix{ComplexF64}(I, 9, 9) - fill(2 / 9, 9, 9)       # H is Hermitian and unitary
    for f in (evolution_gradient, MG_TE._loss_value)
        # a density on the product states would be read as another one on the kept states, so the way out has to say where to build it
        way_out = basis === :dressed ? ["[ρ0] with noise=:master"] : ["from qt_ket in the dressed basis", "[ρ0] with noise=:master and basis=:dressed"]
        for ρ in (mg_starts(9)..., Qobj(ComplexF64.(I(9)) ./ 9; dims=9), ket2dm(qt_ket(sys, (1, 1); basis)), 1e-8 * mg_starts(9)[1],
                  mg_starts(9)[1] + Qobj(1e-6 * mg_matrix(9, 0.3); dims=9))                               # Hermitian to 1e-6 only
            @test_throws ["ArgumentError", "looks like a density", way_out...] f(fn_quiet, sys, d, ρ, EG_T; basis)
        end
        # mg_matrix is not Hermitian, and a solver can leave norms like those of the last one
        for U in (I(9), reverse(I(9); dims=2), H, gl_unitary(9, 0.7), mg_matrix(9, 0.3), (1 + 1e-6) * H)
            @test f(fn_quiet, sys, d, Qobj(ComplexF64.(U); dims=9), 0.1; basis) isa Union{NamedTuple,Float64}
        end
    end
end

@testset "noise=:master refuses requests that would go wrong" begin
    sys = eg_solve(eg_root()); ρ0 = mg_starts(9); d = eg_drives(); gate = gate_loss(GL_X, MG_LABELS)
    for f in ((ρ0=ρ0; kw...) -> evolution_gradient(mg_loss, sys, d, ρ0, EG_T; kw...), (ρ0=ρ0; kw...) -> MG_TE._loss_value(mg_loss, sys, d, ρ0, EG_T; kw...))
        @test_throws ["ArgumentError", "needs noise=:master"] f()
        @test_throws ["ArgumentError", "needs noise=:master"] f(; noise=:first_order)
        @test_throws ["ArgumentError", "vector of densities", "ket2dm"] f(qt_ket(sys, 1); noise=:master)
        @test_throws ["ArgumentError", "vector of densities"] f(ρ0[1]; noise=:master)
        @test_throws ["ArgumentError", "ket2dm"] f([qt_ket(sys, 1)]; noise=:master)
        @test_throws ["ArgumentError", "Qobj"] f([ρ0[1].data]; noise=:master)
        @test_throws ["ArgumentError", "no start densities"] f(ρ0[1:0]; noise=:master)
        @test_throws ["ArgumentError", "start matrix 2 is not Hermitian"] f([ρ0[1], Qobj(mg_matrix(9, 0.3); dims=9)]; noise=:master)
        @test_throws ["DimensionMismatch", "start matrix 2", "keeps 9 states"] f([ρ0[1], mg_starts(8)[1]]; noise=:master)
        @test_throws ["ArgumentError", "not finite"] f([NaN * ρ0[1]]; noise=:master)
    end
    for f in ((; kw...) -> evolution_gradient(gate, sys, d, EG_T; kw...), (; kw...) -> MG_TE._loss_value(gate, sys, d, EG_T; kw...),
              (; kw...) -> mg_gradient(mg_loss, sys, d, ρ0, EG_T; kw...))
        @test_throws ["ArgumentError", "noise must be :first_order or :master"] f(; noise=:lindblad)
        @test_throws ["ArgumentError", "noise must be :first_order or :master"] f(; noise=3)
        @test_throws ["ArgumentError", "noise=:master works with basis=:dressed only", "density of your own from qt_ket there"] f(; noise=:master, basis=:bare)
        @test_throws ["ArgumentError", "9×9"] f(; noise=:master, jumps=zeros(8, 8))
        @test_throws ["ArgumentError", "negative rate"] f(; noise=:master, dephasing=fill(-1.0, 9))
        @test_throws ["ArgumentError", "on must be"] f(; noise=:master, on=:gpu)
    end
    @test_throws ["ArgumentError", "has no keyword c_ops", "jumps, dephasing"] mg_gradient(gate, sys, d, EG_T; c_ops=[zeros(9, 9)])
    @test_throws "leave out" mg_gradient(gate, sys, d, ρ0, EG_T)
    @test_throws "T must be" mg_gradient(mg_loss, sys, d, ρ0, 0.0)
    @test_throws "size (9, 9, 3)" mg_gradient(ρ -> (1.0, ρ[:, :, 1]), sys, d, ρ0, EG_T)
    @test_throws "return real numbers" mg_gradient(gate, sys, [EG_KEYS[1] => (p, t) -> 0.1im], EG_T)
    @test_logs (:warn,) match_mode = :any (@test_throws "solve forward in time stopped" mg_gradient(gate, sys, [EG_KEYS[1] => (p, t) -> t < 1 ? 0.1 : NaN], EG_T))
end

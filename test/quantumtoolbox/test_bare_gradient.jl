# evolution_gradient, gate_loss and optimize_pulse in the bare basis, against the dressed basis with every state kept. The
# circuit, its drives and `eg_loss` are those of test_evolution_gradient.jl, here with enough states in each child.
bg_leaf(i, keep=6, b=ChargeBasis(8); ports=[(Symbol("phi_$i"), nport())]) = Node([Symbol("phi_$i") => b]; solver=Dense(), keep=lowest(keep), ports)
bg_root(keep=36) = Node([bg_leaf(1), bg_leaf(2)]; solver=Dense(), keep=lowest(keep), ports=EG_KEYS)
const BG_SYS = eg_solve(bg_root())

@testset "the bare gradient against the dressed one with every state kept" begin
    sys = BG_SYS; X = [0 1; 1 0]; ls = [(1, 1), (2, 1)]; loss = gate_loss(X, ls)
    a = evolution_gradient(loss, sys, eg_drives(), EG_T; EG_TIGHT...)
    slopes(r) = [eg_fd(h -> sum(r.drives .* [f(EG_P .+ h .* ((1:5) .== k), t) for t in r.times, f in (eg_f1, eg_f2)]), 1e-4) for k in 1:5]
    short = evolution_gradient(loss, sys, eg_drives(), 1.0; EG_TIGHT...)   # for the GPU, which takes a millisecond per point
    for (on, T, a) in ((Array, EG_T, a), (CuArray, 1.0, short)), alg in (QuantumToolbox.DP5(), QuantumToolbox.Vern7())
        on === Array || CUDA.functional() || continue
        b = evolution_gradient(loss, sys, eg_drives(), T; basis=:bare, on, alg, EG_TIGHT...)
        @test b.value ≈ a.value atol = 1e-8
        @test slopes(b) ≈ slopes(a) rtol = 1e-6
        @test b.T ≈ a.T rtol = 1e-6
        @test b.energies === nothing && b.ports === nothing && b.parameters == (;)
    end
    # a function as the loss gets lab-frame amplitudes on the product basis, on the host
    V = eigenvectors(sys); W = V[:, [dressed_index(sys, l) for l in ls]]; ψ0 = Qobj(ComplexF64.(W); dims=((36,), (2,)))
    f = ψ -> (M = W' * ψ; (J, B) = KronFreeCircuits.TimeEvolution._gate_cotangent(loss, M); (J, W * B))
    @test evolution_gradient(f, sys, eg_drives(), ψ0, EG_T; basis=:bare, EG_TIGHT...).value ≈ a.value atol = 1e-8
    # dressed labels, not product states, where the two differ
    product = evolution_gradient(f, sys, eg_drives(), qt_ket(sys, ls; basis=:bare), EG_T; basis=:bare, EG_TIGHT...)
    @test abs(product.value - a.value) > 1e-6
    @test_throws "first order" evolution_gradient(loss, sys, eg_drives(), EG_T; basis=:bare, jumps=zeros(36, 36))
    @test_throws "wrt" evolution_gradient(loss, sys, eg_drives(), EG_T; basis=:bare, wrt=:g)
end
@testset "too few states of a child in the bare gradient" begin
    strong = [EG_KEYS[1] => (p, t) -> 2.0 * eg_env(t) * cos(2π * 16.0t)]
    @test_logs (:warn, r"child") match_mode = :any evolution_gradient(gate_loss([0 1; 1 0], [(1, 1), (2, 1)]), eg_solve(eg_root(9)), strong, EG_T; basis=:bare)
end
# A drive far from resonance reaches the third state of the first child, and the end of the evolution does not show it.
@testset "the top population is the largest of all children and of all times ($on)" for on in (CUDA.functional() ? (Array, CuArray) : (Array,))
    sys = eg_solve(eg_root(9)); T = 2.0; ψ0 = qt_ket(sys, (1, 1); basis=:bare); pulse = [EG_KEYS[1] => (p, t) -> 3.0 * sin(π * t / T)^2]
    r = evolution_gradient(eg_loss, sys, pulse, ψ0, T; basis=:bare, on, reltol=1e-8)
    sol = sesolve(drive_hamiltonian(sys, pulse; basis=:bare)[1], ψ0, range(0, T, 401); reltol=1e-9, abstol=1e-11, progress_bar=Val(false))
    top(ψ) = (p = reshape(abs2.(ψ.data), 3, 3); max(sum(p[3, :]), sum(p[:, 3])))
    @test r.top_population ≈ maximum(top, sol.states) rtol = 0.05
    @test r.top_population > 2top(sol.states[end])
    @test_logs (:warn, r"child on modes phi_1") match_mode = :any KronFreeCircuits.TimeEvolution._loss_value(eg_loss, sys, pulse, ψ0, T; basis=:bare, on)
    grids = eg_solve(Node([:phi_1 => PeriodicGrid(9), :phi_2 => PeriodicGrid(9)]; solver=Dense(), keep=lowest(4), ports=EG_KEYS))    # no state is missing
    @test evolution_gradient(eg_loss, grids, [EG_KEYS[1] => (p, t) -> 0.1], qt_ket(grids, (1, 1); basis=:bare), 0.1; basis=:bare, on).top_population == 0
end
@testset "optimize_pulse in the bare basis" begin
    X = [0 1; 1 0]; l = gate_loss(X, [(1, 1), (2, 1)]; correction=U -> Diagonal(cis.(-angle.(diag(U * X')))))
    p = TonePulse(5.0; frequencies=[16.0], cosine=[0.1])
    a, b = (optimize_pulse(l, BG_SYS, [EG_KEYS[1] => p]; max_amplitude=0.4, maxiters=3, basis) for basis in (:dressed, :bare))
    @test a.history ≈ b.history rtol = 1e-4
end

# With every product state kept the two bases describe one circuit. `eg_loss` of the dressed amplitudes V'ψ sees every phase of
# the lab frame. The derivatives along the drives are compared through pulses at the frequencies νs, also those that the drive
# does not contain.
function bg_check(sys, keys, node=sys.root.node; T=3.0, amp=0.05, start=N -> Matrix{ComplexF64}(I, N, 2), νs=(0.0, 14.0, 27.0), rtol=1e-6, kw=EG_TIGHT)
    V = Matrix{ComplexF64}(eigenvectors(sys, node)); N = size(V, 1)
    @test size(V, 2) == N
    drives = [k => (_, t) -> amp / j * eg_env(t) * cos(2π * 14.0t + 0.4j) for (j, k) in enumerate(keys)]
    X = start(N); block(X) = X isa Vector ? Qobj(X; dims=N) : Qobj(X; dims=((N,), (size(X, 2),)))
    bare_loss(ψ) = ((J, y) = eg_loss(V' * ψ); (J, V * y))
    slopes(r) = [sum(r.drives[:, k] .* eg_env.(r.times) .* f.(2π * ν .* r.times)) for f in (cos, sin), ν in νs, k in eachindex(keys)]
    a = evolution_gradient(eg_loss, sys, drives, block(X), T, node; alg=QuantumToolbox.Vern7(), shortest_feature=0.05, EG_TIGHT...)
    b = evolution_gradient(bare_loss, sys, drives, block(V * X), T, node; basis=:bare, kw...)
    @test b.value ≈ a.value atol = 1e-2rtol
    @test b.T ≈ a.T atol = rtol * max(1, abs(a.T))
    @test slopes(b) ≈ slopes(a) rtol = rtol
    @test issorted(b.times) && sum(b.weights) ≈ T && size(b.drives) == (length(b.times), length(keys))
    @test KronFreeCircuits.TimeEvolution._loss_value(bare_loss, sys, drives, block(V * X), T, node; basis=:bare, kw...) ≈ b.value rtol = 1e-12
    return b
end
bg_trig(i) = [(Symbol("phi_$i"), cosphi()), (Symbol("phi_$i"), sinphi())]

@testset "the bare gradient of other nodes and ports" begin
    both = [EG_KEYS[1], EG_KEYS[2]]; g0 = merge(EG_θ, (; g=0.0))
    @testset "defaults" begin bg_check(BG_SYS, EG_KEYS; rtol=1e-3, kw=(;)) end
    # nothing moves the solver's steps here, and the panels alone follow the transitions of the children, up to 100 GHz
    @testset "still states" begin
        still = eg_solve(Node([bg_leaf(1, 8), bg_leaf(2, 5)]; solver=Dense(), keep=lowest(40)), g0)
        bg_check(still, [EG_KEYS[1], both]; amp=0.0, νs=(0.0, 14.0, 40.0), rtol=1e-5, kw=(;))
    end
    @testset "a joint port and a ket" begin bg_check(BG_SYS, [both, EG_KEYS[2]]; start=N -> ComplexF64[0, 1, zeros(N - 2)...]) end
    θ = three_transmons_params(g=0.3); three(root) = materialize(root, load_spec(fixture("three_transmons.json")), θ)
    @testset "three children" begin
        sys = three(Node([bg_leaf(1, 4), bg_leaf(2, 4), bg_leaf(3, 4)]; solver=Dense(), keep=lowest(64)))
        bg_check(sys, [EG_KEYS[2], [EG_KEYS[1], (:phi_3, nport())]])
    end
    @testset "a child with children, and that child itself" begin
        mid = Node([bg_leaf(1, 4), bg_leaf(2, 4)]; solver=Dense(), keep=lowest(16), ports=EG_KEYS)
        sys = three(Node([mid, bg_leaf(3, 4)]; solver=Dense(), keep=lowest(64)))
        bg_check(sys, [EG_KEYS[1], [EG_KEYS[2], (:phi_3, nport())]])
        bg_check(sys, [EG_KEYS[1], both], mid)
    end
    @testset "a leaf in its own basis" begin
        leaf = bg_leaf(1, 17); bg_check(eg_solve(Node([leaf, eg_leaf(2)]; solver=Dense(), keep=lowest(6))), [EG_KEYS[1]], leaf)
    end
    @testset "complex charges, cosphi and sinphi, and a mode without a node" begin
        ports = [EG_KEYS[1]; bg_trig(1)]
        sys = eg_solve(Node([bg_leaf(1, 5, PeriodicGrid(24); ports), :phi_2 => PeriodicGrid(9)]; solver=Dense(), keep=lowest(45)))
        @test eltype(port_operator(sys, EG_KEYS[1])) == ComplexF64
        bg_check(sys, [ports; EG_KEYS[2]; bg_trig(2)])
        CUDA.functional() && bg_check(sys, [[EG_KEYS[1], (:phi_2, sinphi())], EG_KEYS[2]]; T=1.0, rtol=1e-3, kw=(; on=CuArray))
    end
end

# As in test_evolution_gradient.jl. In the joint port both children move at once.
@testset "the bare gradient sees a fast term that is small next to the others ($name)" for (name, key, fast, starts, cotangent) in (
        ("one child", EG_COS[1], (3, 1), [[(1, 1) => 1]], δ -> [[(1, 2) => 1, (3, 1) => δ]]),
        ("one child, next to a diagonal element", EG_COS[1], (3, 1), [[(1, 1) => 1]], δ -> [[(1, 1) => 1, (3, 1) => δ]]),
        ("a joint port", EG_COS, (3, 3), [[(1, 1) => 1], [(2, 2) => 1]], δ -> [[(3, 3) => δ], [(1, 1) => 1]]),
        ("a joint port, next to a diagonal element", EG_COS, (3, 3), [[(1, 1) => 1]], δ -> [[(1, 1) => 1, (3, 3) => δ]]))
    sys = eg_still(); Ω = drive_hamiltonian(sys, []; basis=:bare, frame=:interaction)[2].ω
    O = port_operator(sys, key) * Matrix{ComplexF64}(I, 36, 36)
    for δ in (0.1, 0.02)
        eg_check_hidden(sys, key, Ω, O, eg_columns(starts...), eg_columns(cotangent(δ)...), [Ω[LinearIndices((6, 6))[fast...]] / 2π]; basis=:bare)
    end
end

# The sizes of the terms by their definition, on the axes of the children. The second port is a constant and moves no child.
@testset "the speeds of the terms of all ports in the bare basis ($on)" for on in (CUDA.functional() ? (Array, CuArray) : (Array,))
    dims = (3, 4, 5); children = [(; left=prod(dims[1:a-1]), n, turns=[abs(i^2 - j^2) + 0.1a for i in 1:n, j in 1:n]) for (a, n) in enumerate(dims)]
    factor(a, s) = (P = [abs(sin(s * i + j^2))^6 for i in 1:dims[a], j in 1:dims[a]]; (; a, P=on(P), P²=abs2.(P)))
    ports = [[factor(1, 0.3)], [factor(1, 0.3)][1:0], [factor(3, 0.7), factor(2, 1.1)], [factor(2, 1.3), factor(1, 0.2), factor(3, 0.4)]]
    y, x = ([abs(cos(s * i * j))^5 for i in 1:60, j in 1:2] for s in (0.9, 1.7)); Y, X = (reshape(v, dims..., 2) for v in (y, x))
    function speeds((; a, P²), port, r)
        moved = foldl((v, q) -> mapslices(w -> Array(q.P) * w, v; dims=q.a), filter(q -> q.a != a, port); init=X)
        M = [sum(selectdim(Y, a, i) .* selectdim(moved, a, j)) for i in 1:dims[a], j in 1:dims[a]]
        return EG_X._term_speeds(M .^ 2, P², children[a].turns, r)
    end
    for r in (1e-6, 0.3), ks in (1:4, 2:3, 2:2, 1:0)
        @test EG_X._product_speeds(ports[ks], on(y), on(x), children, r) == [reduce((s, f) -> s .+ speeds(f, p, r), p; init=(0.0, 0.0)) for p in ports[ks]]
    end
end

# Equal steps that fill the last block of points to the end
@testset "a last block of points that is full ($basis, $on)" for basis in (:dressed, :bare), on in (CUDA.functional() ? (Array, CuArray) : (Array,))
    sys = eg_still(); V = basis === :bare ? I : Matrix{ComplexF64}(eigenvectors(sys)); Ω = drive_hamiltonian(sys, []; basis, frame=:interaction)[2].ω
    O = V' * (port_operator(sys, EG_COS[1]) * Matrix{ComplexF64}(I, 36, 36)) * V; X, C = eg_columns([(1, 1) => 1]), eg_columns([(1, 1) => 1, (3, 1) => 0.1])
    Euler = parentmodule(typeof(QuantumToolbox.DP5())).Euler()             # exact for states that sit still
    r = eg_check_hidden(sys, EG_COS[1], Ω, O, V' * X, V' * C, [Ω[basis === :bare ? 3 : dressed_index(sys, (3, 1))] / 2π]; basis, on, alg=Euler, tstops=range(0, 3, 65))
    @test length(r.times) % 16 == 0
end

@testset "a phase correction gives the same loss in both bases, at the default tolerances" begin
    X = [0 1; 1 0]; loss = gate_loss(X, [(1, 1), (2, 1)]; correction=U -> Diagonal(cis.(-angle.(diag(U * X')))))
    sys = BG_SYS; d = eg_drives([0.3, 16.0, 0.3, 0.05, 12.0])
    slope(r) = sum(r.drives[:, 1] .* [eg_f1([1.0, 16.0, 0.3], t) for t in r.times])
    a = evolution_gradient(loss, sys, d, EG_T; EG_TIGHT...); b = evolution_gradient(loss, sys, d, EG_T; basis=:bare)
    @test b.value ≈ a.value atol = 1e-5
    @test slope(b) ≈ slope(a) rtol = 1e-3
    @test abs(evolution_gradient(gate_loss(X, [(1, 1), (2, 1)]), sys, d, EG_T; basis=:bare).value - b.value) > 1e-2   # the phases matter here
end

# A root that drops states, where the bare basis is a larger model than the dressed one
@testset "optimize_pulse keeps the basis up to its last check" begin
    sys = eg_solve(bg_root(5)); loss = gate_loss([0 1; 1 0], [(1, 1), (2, 1)]); drives = [EG_KEYS[1] => TonePulse(6.0; frequencies=[16.0], cosine=[0.15])]
    for solver in (nothing, NelderMead())
        r = optimize_pulse(loss, sys, drives; max_amplitude=0.4, maxiters=2, free=(:cosine,), basis=:bare, solver)
        value(basis) = evolution_gradient(loss, sys, r.drives, 6.0; basis, EG_TIGHT...).value
        @test r.value ≈ value(:bare) atol = 1e-6
        @test r.check ≈ value(:bare) atol = 1e-8
        dressed = @test_logs (:warn, r"5 kept states") value(:dressed)
        @test abs(dressed - r.check) > 1e-5
    end
    if CUDA.functional()
        short = [EG_KEYS[1] => TonePulse(1.5; frequencies=[16.0], cosine=[0.15])]
        device, host = (optimize_pulse(loss, sys, short; max_amplitude=0.4, maxiters=1, free=(:cosine,), basis=:bare, on, reltol=1e-6) for on in (CuArray, Array))
        @test device.history ≈ host.history rtol = 1e-6
        @test device.check ≈ host.check rtol = 1e-6
    end
end

# With every state kept a state of the dressed basis fits the bare one by its size. The logger counts as in a session.
@testset "a start state that may be in the wrong basis gives a warning" begin
    ls = [(1, 1), (2, 1)]; ψ0 = qt_ket(BG_SYS, ls; basis=:bare); loss = gate_loss([0 1; 1 0], ls)
    few = eg_solve(bg_root(5)); pulse = [EG_KEYS[1] => TonePulse(1.0; frequencies=[16.0], cosine=[0.1])]; V = eigenvectors(BG_SYS)
    io = IOBuffer(); logger = Test.Logging.ConsoleLogger(io, Test.Logging.Warn)
    said(f) = (Test.Logging.with_logger(f, logger); count("ψ0 is read as amplitudes on the 36 product states", String(take!(io))))
    grad(sys, ψ0...; loss=eg_loss, basis=:bare) = evolution_gradient(loss, sys, pulse, ψ0..., 1.0; basis)
    run(loss, ψ0...) = optimize_pulse(loss, BG_SYS, pulse, ψ0...; max_amplitude=0.4, maxiters=4, basis=:bare)
    @test said(() -> foreach(_ -> grad(BG_SYS, ψ0), 1:5)) == 5
    @test said(() -> grad(BG_SYS, qt_ket(BG_SYS, (2, 1)))) == 1          # a dressed ket, the case that it is for
    @test_logs (:warn, r"Ignore this if ψ0 comes from qt_ket with basis=:bare or") match_mode=:any grad(BG_SYS, ψ0)
    @test said(() -> KronFreeCircuits.TimeEvolution._loss_value(eg_loss, BG_SYS, pulse, ψ0, 1.0; basis=:bare)) == 1
    @test said(() -> run(eg_loss, ψ0)) == 4                              # three times for the trial pulses and once for the final one
    @test said(() -> run(eg_loss, ψ0)) == 4
    columns(k) = Qobj(ComplexF64.(V[:, k]); dims=k isa Int ? 36 : ((36,), (length(k),)))
    for silent in (() -> grad(BG_SYS; loss), () -> run(loss), () -> grad(BG_SYS, columns([4, 2])), () -> grad(BG_SYS, columns(3)),
                   () -> grad(few, qt_ket(few, ls; basis=:bare)), () -> grad(BG_SYS, qt_ket(BG_SYS, ls); basis=:dressed))
        @test said(silent) == 0
    end
    # Without coupling the dressed states are product states in another order, so the columns of V tell nothing. (1, 1) is the first in both.
    alone = eg_solve(bg_root(), merge(EG_θ, (; g=0.0))); V0 = eigenvectors(alone); k = dressed_index(alone, (1, 2))
    @test V0[:, 1] == (1:36 .== 1) && count(!iszero, V0[:, k]) == 1 && iszero(V0[k, k])
    for ψ in (qt_ket(alone, (1, 2)), qt_ket(alone, (1, 2); basis=:bare), Qobj(ComplexF64.(V0[:, k]); dims=36), qt_ket(alone, [(1, 1), (1, 2)]))
        @test said(() -> grad(alone, ψ)) == 1
    end
    @test said(() -> grad(alone, qt_ket(alone, (1, 1)))) == 0
    @test said(() -> grad(alone; loss=gate_loss([0 1; 1 0], [(1, 1), (1, 2)]))) == 0
    @test said(() -> KronFreeCircuits.TimeEvolution._loss_value(gate_loss([0 1; 1 0], [(1, 1), (1, 2)]), alone, pulse, 1.0; basis=:bare)) == 0
end

@testset "the bare gradient refuses requests that would go wrong" begin
    sys = BG_SYS; ls = [(1, 1), (2, 1)]; loss = gate_loss([0 1; 1 0], ls); ψ0 = qt_ket(sys, ls; basis=:bare)
    grad(d=eg_drives(), ψ0=ψ0, loss=eg_loss, T=EG_T; kw...) = evolution_gradient(loss, sys, d, ψ0, T; basis=:bare, kw...)
    value(; kw...) = KronFreeCircuits.TimeEvolution._loss_value(loss, sys, eg_drives(), EG_T; kw...)
    @test_throws "jumps works with basis=:dressed" value(; basis=:bare, jumps=zeros(36, 36))
    @test_throws "dephasing works with basis=:dressed" grad(; dephasing=zeros(36))
    @test_throws "wrt works with basis=:dressed" grad(; wrt=(:g, :E_J1))
    @test_throws "jumps works with basis=:dressed" optimize_pulse(loss, sys, [EG_KEYS[1] => TonePulse(4.0; frequencies=[16.0], cosine=[0.06])];
                                                                  max_amplitude=0.4, basis=:bare, jumps=zeros(36, 36))
    for f in (value, (; kw...) -> evolution_gradient(loss, sys, eg_drives(), EG_T; kw...))
        @test_throws "basis must be" f(; basis=:product)
        @test_throws "on must be" f(; basis=:bare, on=:gpu)
    end
    @test_throws "36 product states" grad(eg_drives(), qt_ket(eg_solve(eg_root(9)), ls))
    @test_throws "leave out ψ0" grad(eg_drives(), ψ0, loss)
    @test_throws "drives must be a Vector" grad(eg_drives()[1])
    @test_throws "return real numbers" grad([EG_KEYS[1] => (p, t) -> 0.1im])
    @test_throws "size (2, 36)" grad(eg_drives(), ψ0, ψ -> (1.0, permutedims(ψ)))
    @test_throws "cosphi(k) and sinphi(k)" evolution_gradient(eg_loss, materialize(eg_grid(), EG_FLUXONIUM, EG_FLUX_θ), [(:phi_1, expiphi(1.0)) => (p, t) -> 0.1],
                                                              Qobj(Matrix{ComplexF64}(I, 301, 2); dims=((301,), (2,))), 1.0; basis=:bare)
    @test_logs (:warn,) match_mode = :any (@test_throws "solve forward in time stopped" grad([EG_KEYS[1] => (p, t) -> t < 1 ? 0.1 : NaN]))
    # a pulse after an idle time, in a circuit without coupling where the solver takes long steps
    idle = eg_solve(bg_root(), merge(EG_θ, (; g=0.0))); late = [EG_KEYS[1] => (p, t) -> 80 < t < 80.5 ? 0.5sinpi(2(t - 80))^2 : 0.0]
    @test_throws "stepped over a pulse" evolution_gradient(loss, idle, late, 100.0; basis=:bare)
    zero_loss = grad(eg_drives(), ψ0, ψ -> (1.0, zero(ψ)))
    @test zero_loss.T == 0 && all(iszero, zero_loss.drives)
end

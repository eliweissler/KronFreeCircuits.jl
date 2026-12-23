# logical_channel and evolve_states against solves written out by hand, on two coupled transmons with a drive and decay.

lc_leaf(m) = Node([m => ChargeBasis(8)]; keep=lowest(3), ports=[(m, nport())])
const LC_T = 5.0
const LC_LABELS = [(1, 1), (1, 2), (2, 1), (2, 2)]
lc_t1, lc_t2 = lc_leaf(:phi_1), lc_leaf(:phi_2)
lc_sys = materialize(Node([lc_t1, lc_t2]; solver=Dense(), keep=lowest(9), ports=[(:phi_1, nport())]),
                     load_spec(fixture("two_transmons.json")),
                     (E_J1=30.0, E_C1=1.2, n_g1=0.25, E_J2=25.0, E_C2=1.0, n_g2=0.0, g=0.3))
lc_drive = [(:phi_1, nport()) => (p, t) -> 0.05 * cos(2π * 13.0 * t)]
const LC_TOL = (reltol=1e-10, abstol=1e-12)
lc_jump = [0 0.05 0; 0 0 0.1; 0 0 0]
lc_noisy(; kw...) = drive_liouvillian(lc_sys, lc_drive; basis=:bare, jumps=[lc_t1 => lc_jump, lc_t2 => lc_jump], kw...)
lc_index = [dressed_index(lc_sys, l) for l in LC_LABELS]
lc_density = [cis(0.7 * i * j^2) / (i + j) for i in 1:4, j in 1:4] |> Z -> Z * Z'

@testset "logical_channel of a master equation ($basis, $frame)" for basis in (:bare, :dressed), frame in (:lab, :interaction)
    L, fr = basis === :bare ? lc_noisy(; frame) :
            drive_liouvillian(lc_sys, lc_drive; frame, jumps=[i < j ? 0.02 * (i + j) : 0.0 for i in 1:9, j in 1:9])
    W = basis === :bare ? eigenvectors(lc_sys)[:, lc_index] : Matrix(1.0I, 9, 9)[:, lc_index]
    sol = mesolve(L, Qobj(W * lc_density * W'; dims=9), [0.0, LC_T]; LC_TOL..., progress_bar=Val(false))
    byhand = W' * to_lab(fr, sol.states[end], LC_T).data * W
    channel = logical_channel(lc_sys, L, fr, LC_LABELS, LC_T; LC_TOL...)
    @test channel(lc_density) ≈ byhand atol = 1e-8
end

@testset "logical_channel of a Hamiltonian ($basis, $frame)" for basis in (:bare, :dressed), frame in (:lab, :interaction)
    H, fr = drive_hamiltonian(lc_sys, lc_drive; basis, frame, batch=basis === :bare)
    U = logical_channel(lc_sys, H, fr, LC_LABELS, LC_T; LC_TOL...)
    Hd, _ = drive_hamiltonian(lc_sys, lc_drive)                    # reference in the dressed basis and the lab frame
    byhand = sesolve(Hd, qt_ket(lc_sys, LC_LABELS), [0.0, LC_T]; LC_TOL..., progress_bar=Val(false)).states[end].data[lc_index, :]
    @test U ≈ byhand atol = 1e-7
end

@testset "logical_channel without noise is ρ → UρU†, for any input" begin
    H, fh = drive_hamiltonian(lc_sys, lc_drive; basis=:bare, frame=:interaction, batch=true)
    U = logical_channel(lc_sys, H, fh, LC_LABELS, LC_T; LC_TOL...)
    L, fl = drive_liouvillian(lc_sys, lc_drive; basis=:bare)
    channel = logical_channel(lc_sys, L, fl, LC_LABELS, LC_T; LC_TOL...)
    ρ = zeros(4, 4); ρ[1, 3] = 1                                   # |i⟩⟨j|, which L itself would get wrong
    @test channel(ρ) ≈ U * ρ * U' atol = 1e-8
    @test channel(lc_density) ≈ U * lc_density * U' atol = 1e-8
    target = Matrix(qr(U).Q) * Diagonal(sign.(diag(qr(U).R)))      # a unitary near the gate
    @test average_gate_fidelity(channel, target) ≈ average_gate_fidelity(U, target) atol = 1e-8
end

@testset "logical_channel on the device equals the host" begin
    if CUDA.functional()
        host = logical_channel(lc_sys, lc_noisy()..., LC_LABELS, LC_T; LC_TOL...)
        device = logical_channel(lc_sys, lc_noisy(; on=CuArray)..., LC_LABELS, LC_T; LC_TOL...)
        @test device(lc_density) ≈ host(lc_density) atol = 1e-8
        U(on) = logical_channel(lc_sys, drive_hamiltonian(lc_sys, lc_drive; basis=:bare, batch=true, on)..., LC_LABELS, LC_T; LC_TOL...)
        @test U(CuArray) ≈ U(Array) atol = 1e-8
    end
end

@testset "logical_channel refuses requests that would go wrong" begin
    L, fr = lc_noisy()
    H, fh = drive_hamiltonian(lc_sys, lc_drive; basis=:bare)
    @test_throws "batch=true" logical_channel(lc_sys, H, fh, LC_LABELS, LC_T; stack=true)
    @test_throws "same dressed state" logical_channel(lc_sys, L, fr, [(1, 1), (1, 1)], LC_T)
    @test_throws "frame does not belong" logical_channel(lc_sys, L, fh, LC_LABELS, LC_T)
    @test_throws "frame does not belong" logical_channel(lc_sys, H, fr, LC_LABELS, LC_T)
    @test_throws "frame has no basis" logical_channel(lc_sys, L, Frame(fr.ω, true), LC_LABELS, LC_T)
    @test_throws "no labels" logical_channel(lc_sys, L, fr, Tuple{Int,Int}[], LC_T)
    Hn, fn = drive_hamiltonian(lc_sys, lc_drive; n=2)
    @test_throws "outside the" logical_channel(lc_sys, Hn, fn, LC_LABELS, LC_T)
    @test_throws "logical states" logical_channel(lc_sys, lc_noisy()..., [(1, 1)], LC_T)(lc_density)
end

# ---- evolve_states: every division of the work against one plain solve per state

const LC_SHORT = 0.5                                                 # a GPU solve per state is slow at LC_TOL
const LC_SPLITS = [(;), (; threads=1), (; threads=3), (; threads=8), (; stack=true), (; stack=true, threads=1)]
lc_kets = [normalize([cis(k * i^2) / (i + k) for i in 1:9]) for k in 1:5]
const LC_M = [0.1 0.2im 0; 0.3 0 0.1; 0 0.2 -0.1im]
const LC_C = [0.1cis(i * j) / (i + j) for i in 1:9, j in 1:9]
const LC_RATES = [i < j ? 0.02 : 0.0 for i in 1:9, j in 1:9]
lc_alone(L, ψ) = (issuper(L) ? mesolve : sesolve)(L, ψ, [0.0, LC_SHORT]; LC_TOL..., progress_bar=Val(false)).states[end]

@testset "evolve_states equals one solve per state ($name)" for (name, build) in (
        ("bare master equation", on -> lc_noisy(; on)[1]),
        ("bare master equation, fast kernels", on -> lc_noisy(; on, kernels=:fast)[1]),
        ("dressed master equation", on -> drive_liouvillian(lc_sys, lc_drive; on, jumps=[i < j ? 0.02 : 0.0 for i in 1:9, j in 1:9])[1]),
        ("bare Hamiltonian", on -> drive_hamiltonian(lc_sys, lc_drive; basis=:bare, batch=true, on)[1]),
        ("dressed Hamiltonian", on -> drive_hamiltonian(lc_sys, lc_drive)[1]))
    L = build(Array)
    states = [Qobj(ψ; dims=9) for ψ in lc_kets]
    issuper(L) && (states = [states[1:2]; ket2dm.(states[3:5])])      # a master equation takes kets and densities
    alone = [lc_alone(L, ψ) for ψ in states]
    for split in LC_SPLITS
        out = evolve_states(L, states, LC_SHORT; LC_TOL..., split...)
        @test all(o.type == a.type && o.dims == a.dims for (o, a) in zip(out, alone))
        @test all(isapprox(o.data, a.data; atol=1e-8) for (o, a) in zip(out, alone))
    end
    if CUDA.functional() && name != "dressed Hamiltonian"
        Ld = build(CuArray)
        for split in ((;), (; threads=2))
            out = evolve_states(Ld, states, LC_SHORT; LC_TOL..., split...)
            @test all(o.data isa CuArray && isapprox(Array(o.data), a.data; atol=1e-8) for (o, a) in zip(out, alone))
        end
    end
end

# Every form of noise, against one plain solve per state.
@testset "evolve_states takes every form of noise ($name)" for (name, build, dev) in (
        ("bare tables", on -> drive_liouvillian(lc_sys, lc_drive; basis=:bare, on, jumps=[lc_t1 => lc_jump], dephasing=[lc_t2 => [0, 0.1, 0.2]])[1], true),
        ("bare c_ops", on -> drive_liouvillian(lc_sys, lc_drive; basis=:bare, on, c_ops=[lc_t1 => LC_M, (port_operator(lc_sys, (:phi_1, nport())), 0.05)])[1], true),
        ("bare c_ops and tables, fast kernels", on -> drive_liouvillian(lc_sys, lc_drive; basis=:bare, on, kernels=:fast, c_ops=[lc_t2 => LC_M],
            jumps=[lc_t1 => lc_jump], dephasing=[lc_t2 => [0, 0.1, 0.2]])[1], true),
        ("dressed tables", on -> drive_liouvillian(lc_sys, lc_drive; on, jumps=LC_RATES, dephasing=0.01 .* (1:9))[1], true),
        ("dressed c_ops and tables", on -> drive_liouvillian(lc_sys, lc_drive; on, c_ops=[LC_C, Qobj(LC_C'; dims=9)], jumps=LC_RATES)[1], true),
        ("QuantumToolbox's own liouvillian", on -> liouvillian(drive_hamiltonian(lc_sys, lc_drive)[1], [Qobj(LC_C; dims=9)]), false))
    L = build(Array)
    states = [Qobj(ψ; dims=9) for ψ in lc_kets[1:3]]
    alone = [lc_alone(L, ψ).data for ψ in states]
    quiet = lc_alone(drive_liouvillian(lc_sys, lc_drive; basis=startswith(name, "bare") ? :bare : :dressed,
                                       frame=dev ? :interaction : :lab)[1], states[1]).data
    @test norm(alone[1] - quiet) > 1e-3                                # the noise does something
    for split in ((;), (; threads=2), (; stack=true))
        @test all(isapprox(o.data, a; atol=1e-8) for (o, a) in zip(evolve_states(L, states, LC_SHORT; LC_TOL..., split...), alone))
    end
    if dev && CUDA.functional()
        out = evolve_states(build(CuArray), states, LC_SHORT; LC_TOL...)
        @test all(isapprox(Array(o.data), a; atol=1e-8) for (o, a) in zip(out, alone))
    end
end

@testset "logical_channel gives the same gate for every split" begin
    whole = logical_channel(lc_sys, lc_noisy()..., LC_LABELS, LC_SHORT; LC_TOL..., stack=true)(lc_density)
    H, fh = drive_hamiltonian(lc_sys, lc_drive; basis=:bare)          # one state per solve needs no batch=true
    U = logical_channel(lc_sys, H, fh, LC_LABELS, LC_SHORT; LC_TOL...)
    Hb, fb = drive_hamiltonian(lc_sys, lc_drive; basis=:bare, batch=true)
    for split in LC_SPLITS
        @test logical_channel(lc_sys, lc_noisy()..., LC_LABELS, LC_SHORT; LC_TOL..., split...)(lc_density) ≈ whole atol = 1e-8
        @test logical_channel(lc_sys, Hb, fb, LC_LABELS, LC_SHORT; LC_TOL..., split...) ≈ U atol = 1e-8
    end
end

@testset "evolve_states refuses requests that would go wrong" begin
    L, _ = lc_noisy()
    H, _ = drive_hamiltonian(lc_sys, lc_drive; basis=:bare)
    ψs = [Qobj(ψ; dims=9) for ψ in lc_kets]
    @test_throws "threads must be" evolve_states(L, ψs, LC_SHORT; threads=0)
    @test_throws "no states" evolve_states(L, ψs[1:0], LC_SHORT)
    @test_throws "not Hermitian" evolve_states(L, [ψs[1] * ψs[2]'], LC_SHORT)
    @test_throws "takes kets" evolve_states(H, ket2dm.(ψs), LC_SHORT)
    @test_throws "batch=true" evolve_states(H, ψs, LC_SHORT; stack=true)
    @test_throws "needs stack = false" evolve_states(L, ψs, LC_SHORT; threads=2, stack=true)
    @test_throws "c_ops" evolve_states(L, ψs, LC_SHORT; c_ops=[LC_C])   # noise belongs in L
    @test_throws "same dimensions" evolve_states(L, [ψs[1], Qobj(ones(3); dims=3)], LC_SHORT)
    if CUDA.functional()                                              # a GPU stacks by default
        @test_throws "batch=true" evolve_states(drive_hamiltonian(lc_sys, lc_drive; basis=:bare, on=CuArray)[1], ψs, LC_SHORT)
    end
end

# A block whose columns are vec(ρ) of several densities must give what each density gives alone, at every width.
@testset "a stack of densities in one apply ($name, $frame, $(on === Array ? "host" : "device"))" for
        name in ("dressed", "reference", "fast"), frame in (:lab, :interaction), on in (CUDA.functional() ? (Array, CuArray) : (Array,))
    O2 = port_operator(materialize(Node([lc_t1, lc_t2]; solver=Dense(), keep=lowest(9)), lc_sys.spec, lc_sys.θ), (:phi_2, nport()))
    M = [0.1 0.2im 0; 0.3 0 0.1; 0 0.2 -0.1im]
    drives = [lc_drive; [(:phi_2, nport()) => (p, t) -> 0.03 * sin(2t)]]
    noises = name == "dressed" ?
        [(; jumps=[i == j ? 0.0 : 0.001 * (i + 2j) for i in 1:9, j in 1:9], dephasing=0.001 .* (1:9)),
         (; c_ops=[0.1 * [cis(i * j) / (i + j) for i in 1:9, j in 1:9], 0.2 * Matrix(1.0I, 9, 9)[:, [2:9; 1]]])] :
        [(; jumps=[lc_t1 => lc_jump], dephasing=[lc_t2 => [0, 0.1, 0.2]]), (; c_ops=Any[lc_t1 => M, lc_t2 => real(M), (O2, 0.05)])]
    for noise in noises
        extra = name == "dressed" ? (;) : (; basis=:bare, kernels=name == "fast" ? :fast : :reference)
        L = drive_liouvillian(lc_sys, drives; frame, on, noise..., extra...)[1].data
        ρs = [(Z = [cis(k + i * j^2) / (i + j + k) for i in 1:9, j in 1:9]; vec(Z + Z')) for k in 1:4]
        QuantumToolbox.SciMLOperators.update_coefficients!(L, on(ρs[1]), nothing, 0.7)
        one = [Array(L * on(ρ)) for ρ in ρs]
        for m in (3, 1, 4)                                          # the buffers change width in between
            @test Array(L * on(reduce(hcat, ρs[1:m]))) ≈ reduce(hcat, one[1:m]) rtol = 1e-13
        end
        W = on(ones(ComplexF64, 81, 2))
        @test Array(mul!(W, L, on(reduce(hcat, ρs[1:2])), 0.5, 2.0)) ≈ 0.5 * reduce(hcat, one[1:2]) .+ 2 rtol = 1e-13
        @test Array(L * on(ρs[1])) ≈ one[1] rtol = 1e-13
    end
end

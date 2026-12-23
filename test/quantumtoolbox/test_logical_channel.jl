# logical_channel against solves written out by hand, on two coupled transmons with a drive and decay.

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
    @test_throws "batch=true" logical_channel(lc_sys, H, fh, LC_LABELS, LC_T)
    @test_throws "same dressed state" logical_channel(lc_sys, L, fr, [(1, 1), (1, 1)], LC_T)
    @test_throws "frame does not belong" logical_channel(lc_sys, L, fh, LC_LABELS, LC_T)
    @test_throws "frame does not belong" logical_channel(lc_sys, H, fr, LC_LABELS, LC_T)
    @test_throws "frame has no basis" logical_channel(lc_sys, L, Frame(fr.ω, true), LC_LABELS, LC_T)
    @test_throws "no labels" logical_channel(lc_sys, L, fr, Tuple{Int,Int}[], LC_T)
    Hn, fn = drive_hamiltonian(lc_sys, lc_drive; n=2)
    @test_throws "outside the" logical_channel(lc_sys, Hn, fn, LC_LABELS, LC_T)
    @test_throws "logical states" logical_channel(lc_sys, lc_noisy()..., [(1, 1)], LC_T)(lc_density)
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

# drive_liouvillian: the secular master equation in the dressed basis, on vec(ρ), against QuantumToolbox's own mesolve
# with explicit collapse operators. Uses SYSTEMS, P0, F0, drive_of, _extra from test_quantumtoolbox.jl.
using SparseArrays

# Seeded rates on n states: jumps[i, j] (j → i), both directions, and a dephasing rate per state.
function test_rates(n; seed=1)
    R = zeros(n, n); g = zeros(n)
    for j in 1:n, i in 1:n
        i == j && continue
        R[i, j] = 0.002 * (1 + mod(7i + 3j + seed, 5)) * (i < j ? 1 : 0.1)
    end
    for l in 2:n
        g[l] = 0.001 * (1 + mod(5l + seed, 3))
    end
    return R, g
end

# The same model as explicit collapse operators √R_ij |i⟩⟨j| and √(2g_l) |l⟩⟨l|.
function collapse_ops(R, g)
    n = length(g)
    c = QuantumObject[]
    for j in 1:n, i in 1:n
        i != j && R[i, j] > 0 && push!(c, Qobj(sqrt(R[i, j]) * sparse([i], [j], [1.0 + 0im], n, n); dims=n))
    end
    for l in 1:n
        g[l] > 0 && push!(c, Qobj(sqrt(2g[l]) * sparse([l], [l], [1.0 + 0im], n, n); dims=n))
    end
    return c
end

# A Hermitian, unit-trace, full-rank density on n states.
function test_density(n; seed=3)
    Z = [cis(0.7 * (i * j + seed)) * (1 + mod(i + 2j + seed, 4)) for i in 1:n, j in 1:2]
    ρ = Z * Z' + 0.1I
    return Qobj(ρ / tr(ρ); dims=n)
end

const TL_ME = [0.0, 5.0, 10.0]
me(L, ρ0; c_ops=nothing) = mesolve(L, ρ0, TL_ME, c_ops; reltol=1e-10, abstol=1e-12, progress_bar=Val(false)).states[end]

@testset "Frame for densities" begin
    fr = Frame([0.0, 1.0], true)
    ρ = [1.0 2.0; 3.0 4.0]
    @test to_lab(fr, ρ, π / 2) ≈ cis.(-[0.0, 1.0] .* π / 2) .* ρ .* transpose(cis.([0.0, 1.0] .* π / 2))
    @test to_lab(Frame([0.0, 1.0]), ρ, π; density=false) ≈ [1 2; -3 -4]        # a ket block: rows only
    @test Frame([0.0, 1.0]).density === false
    @test to_lab(Frame(nothing, true), ρ, 1.0) === ρ
end

@testset "drive_liouvillian against explicit collapse operators ($kind)" for (kind, sys) in SYSTEMS
    n = 10
    R, g = test_rates(n)
    # a stored port and one projected from the children (complex on the periodic-grid system)
    drives = [(:phi_1, nport()) => drive_of(sys), (:phi_2, nport()) => (p, t) -> 0.02 * sin(3t)]
    ρ0 = test_density(n)
    H, _ = drive_hamiltonian(sys, drives; n)
    ref = me(H, ρ0; c_ops=collapse_ops(R, g))

    Ll, frl = drive_liouvillian(sys, drives; jumps=R, dephasing=g, n, frame=:lab)
    @test frl.ω === nothing
    ρl = me(Ll, ρ0)
    @test isapprox(ρl.data, ref.data; atol=1e-8)

    Li, fri = drive_liouvillian(sys, drives; jumps=R, dephasing=g, n)                  # default frame = :interaction
    @test fri.density && fri.ω ≈ 2π * (energies(sys)[1:n] .- energies(sys)[1])
    ρi = to_lab(fri, me(Li, ρ0), TL_ME[end])
    @test isapprox(ρi.data, ref.data; atol=1e-7)                                      # a different ODE, solver error
    @test isapprox(tr(ρi.data), 1; atol=1e-10)
    @test opnorm(ρi.data - ρi.data') < 1e-12

    # one RHS, against QuantumToolbox's Liouvillian at a fixed t, both frames
    t = 0.7
    Lref = liouvillian(H(P0, t), collapse_ops(R, g)).data
    v = vec(ρ0.data); w = similar(v)
    Ll.data(w, v, v, P0, t)
    @test w ≈ Lref * v
    Ω = fri.ω; ρm = ρ0.data
    D = cis.(Ω .* t)                                                                   # ρ_I = D ρ D†
    vI = vec(D .* ρm .* D'); Li.data(w, vI, vI, P0, t)
    noH0 = reshape(Lref * v, n, n) + im * (Ω .* ρm - ρm .* transpose(Ω))                # H_I leaves out H0
    @test reshape(w, n, n) ≈ D .* noH0 .* D'
    w5 = randn(ComplexF64, n^2); w0 = copy(w5)
    Ll.data(w5, v, v, P0, t, 2.0, -0.5)
    @test w5 ≈ 2 * (Lref * v) - 0.5 * w0
end

@testset "drive_liouvillian without noise is the von Neumann equation ($kind)" for (kind, sys) in SYSTEMS
    n = 8
    drives = [(:phi_1, nport()) => drive_of(sys)]
    ψ0 = qt_ket(sys, (2, 1); n)
    L, fr = drive_liouvillian(sys, drives; n)
    ρ = to_lab(fr, me(L, ket2dm(ψ0)), TL_ME[end])
    ψT = sesolve(first(drive_hamiltonian(sys, drives; n)), ψ0, TL_ME; reltol=1e-10, abstol=1e-12, progress_bar=Val(false)).states[end]
    @test isapprox(ρ.data, ψT.data * ψT.data'; atol=1e-7)
end

@testset "drive_liouvillian on a child node ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node.children[1]
    n = 5
    R, g = test_rates(n; seed=2)
    drives = [(:phi_1, nport()) => F0]
    ρ0 = test_density(n)
    H, _ = drive_hamiltonian(sys, drives, node; n)
    ref = mesolve(H, ρ0, [0.0, 2.0], collapse_ops(R, g); reltol=1e-10, abstol=1e-12, progress_bar=Val(false)).states[end]
    L, fr = drive_liouvillian(sys, drives, node; jumps=R, dephasing=g, n)
    ρ = mesolve(L, ρ0, [0.0, 2.0]; reltol=1e-10, abstol=1e-12, progress_bar=Val(false)).states[end]
    @test isapprox(to_lab(fr, ρ, 2.0).data, ref.data; atol=1e-7)
end

@testset "drive_liouvillian argument checks" begin
    sys = SYSTEMS[1][2]
    drives = [(:phi_1, nport()) => F0]
    @test occursin("jumps", errmsg(() -> drive_liouvillian(sys, drives; n=4, jumps=zeros(3, 3))))
    @test occursin("dephasing", errmsg(() -> drive_liouvillian(sys, drives; n=4, dephasing=zeros(5))))
    @test occursin("negative", errmsg(() -> drive_liouvillian(sys, drives; n=4, dephasing=[0, -1.0, 0, 0])))
    @test occursin("bogus", errmsg(() -> drive_liouvillian(sys, drives; n=4, frame=:bogus)))
    @test occursin("Hermitian", errmsg(() -> drive_liouvillian(sys, [(:phi_1, exp2pin(0.1)) => F0]; n=4)))
end

@testset "drive_liouvillian on the GPU ($kind)" for (kind, sys) in SYSTEMS
    if !CUDA.functional()
        @test_skip "no functional CUDA device"
    else
        n = 10
        R, g = test_rates(n)
        drives = [(:phi_1, nport()) => drive_of(sys)]
        ρ0 = test_density(n)
        for frame in (:lab, :interaction)
            Lc, frc = drive_liouvillian(sys, drives; jumps=R, dephasing=g, n, frame)
            Lg, frg = drive_liouvillian(sys, drives; jumps=R, dephasing=g, n, frame, on=CuArray)
            ρg0 = Qobj(CuArray(ρ0.data); dims=n)
            ρc = mesolve(Lc, ρ0, [0.0, 1.0]; reltol=1e-10, abstol=1e-12, progress_bar=Val(false)).states[end]
            ρg = mesolve(Lg, ρg0, [0.0, 1.0]; reltol=1e-10, abstol=1e-12, progress_bar=Val(false)).states[end]
            @test ρg.data isa CuArray
            @test isapprox(Array(ρg.data), ρc.data; atol=1e-8)
            lg = to_lab(frg, ρg, 1.0)
            @test lg.data isa CuArray && isapprox(Array(lg.data), to_lab(frc, ρc, 1.0).data; atol=1e-8)
        end
    end
end

@testset "average_gate_fidelity of a decaying, dephasing qubit ($basis)" for basis in (:bare, :dressed)
    t1, t2 = (Node([m => ChargeBasis(8)]; keep=lowest(3)) for m in (:phi_1, :phi_2))
    root = Node([t1, t2]; solver=Dense(), keep=lowest(9))
    sys = materialize(root, load_spec(fixture("two_transmons.json")),
                      (E_J1=30.0, E_C1=1.2, n_g1=0.25, E_J2=25.0, E_C2=1.0, n_g2=0.0, g=0.0))       # no coupling
    T1, Tφ, T = 40.0, 25.0, 10.0                                    # noise on transmon 1, transmon 2 stays in its state 1
    W = hcat((vec(qt_ket(sys, (k, 1); basis).data) for k in 1:2)...)
    if basis === :bare
        jumps, dephasing = [t1 => [0 1/T1 0; 0 0 0; 0 0 0]], [t1 => [0, 1/Tφ, 0]]
    else
        a, b = (findfirst(!iszero, W[:, k]) for k in 1:2)
        jumps, dephasing = zeros(9, 9), zeros(9)
        jumps[a, b] = 1 / T1; dephasing[b] = 1 / Tφ
    end
    L, _ = drive_liouvillian(sys, []; basis, jumps, dephasing)       # in the interaction frame only the noise is left
    F = average_gate_fidelity(Matrix(1.0I, 2, 2)) do ρ
        W' * mesolve(L, Qobj(W * ρ * W'; dims=9), [0.0, T]; reltol=1e-10, abstol=1e-12, progress_bar=Val(false)).states[end].data * W
    end
    @test F ≈ 1 / 2 + exp(-T / T1) / 6 + exp(-T / 2T1 - T / Tφ) / 3 atol = 1e-8
end

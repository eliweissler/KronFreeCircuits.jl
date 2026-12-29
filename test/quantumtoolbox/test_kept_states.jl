# States named by their number, which is how the eigenstates of a single leaf are named, and the population that reaches
# the highest kept states. Uses the helpers of test_evolution_gradient.jl.
const KS_FLUX = (:phi_1, phiport())
ks_leaf(keep; N=161) = Node([:phi_1 => PhaseGrid(-8π, 8π, N)]; solver=Dense(), keep=lowest(keep), ports=[KS_FLUX])
ks_solve(root) = materialize(root, EG_FLUXONIUM, EG_FLUX_θ)

@testset "an integer names a kept state" begin
    sys = ks_solve(ks_leaf(8))
    @test qt_ket(sys, 2).data == ComplexF64.(1:8 .== 2)
    @test qt_ket(sys, [1, 3]).data == ComplexF64[i == j for i in 1:8, j in (1, 3)]
    @test qt_ket(sys, 1:3) == qt_ket(sys, [1, 2, 3])
    pair = eg_solve(eg_root())                                       # on a branch too, next to a label
    @test qt_ket(pair, [2, (1, 1)]).data[:, 1] == qt_ket(pair, 2).data
    @test_throws "9 is not one of the 8 kept states" qt_ket(sys, 9)
    @test_throws "0 is not one of the 8 kept states" qt_ket(sys, [0, 1])
    @test_throws "3 is not one of the 2 kept states" qt_ket(sys, 3; n=2)
    @test_throws "names a kept state" qt_ket(sys, 1; basis=:bare)
    @test_throws "names a kept state" qt_ket(sys, [1, 2]; basis=:bare)
    # a tuple on a leaf is still a grid point, and the error says what to give instead
    @test qt_ket(sys, (3,); basis=:bare).data == ComplexF64.(1:161 .== 3)
    @test_throws "give its number as an integer" qt_ket(ks_solve(ks_leaf(2)), (1,))
end

@testset "logical_channel of a single leaf" begin
    sys = ks_solve(ks_leaf(8)); T = 1.5; tol = (reltol=1e-10, abstol=1e-12)
    drive = [KS_FLUX => (p, t) -> 0.3 * sin(π * t / T)^2]
    H, fr = drive_hamiltonian(sys, drive; frame=:interaction)
    U = logical_channel(sys, H, fr, [1, 2], T; tol...)
    Hl, _ = drive_hamiltonian(sys, drive)
    byhand = sesolve(Hl, qt_ket(sys, [1, 2]), [0.0, T]; tol..., progress_bar=Val(false)).states[end].data[1:2, :]
    @test U ≈ byhand atol = 1e-8
    Hb, fb = drive_hamiltonian(sys, []; basis=:bare)                 # the same states on the grid itself, without a drive
    E = energies(sys)
    @test logical_channel(sys, Hb, fb, [1, 2], T; tol...) ≈ Diagonal(cis.(-2π * T .* (E[1:2] .- E[1]))) atol = 1e-7
    @test_throws "same dressed state" logical_channel(sys, H, fr, [1, 1], T)
end

@testset "top_population" begin
    sys = ks_solve(ks_leaf(8))                                       # the highest quarter is states 7 and 8
    a = ComplexF64[0.6, 0, 0, 0, 0, 0.64, 0.48im, 0]; b = ComplexF64[0, 0, 0, 0, 0, 0, 0.6, 0.8]
    ket(x) = Qobj(x; dims=8)
    @test top_population(sys, ket(a)) ≈ 0.48^2
    @test top_population(sys, Qobj([a b]; dims=((8,), (2,)))) ≈ 1    # the largest of a stack
    @test top_population(sys, [ket(a), ket(b)]) ≈ 1                  # and of the saved states of a solution
    @test top_population(sys, ket(a * a'); density=true) ≈ 0.48^2
    @test_throws "density" top_population(sys, ket(a * a'))          # 8 kets or a density
    @test top_population(sys, qt_ket(sys, 4; n=4)) == 1              # of a basis cut to n = 4
    @test_throws DimensionMismatch top_population(sys, qt_ket(sys, (3,); basis=:bare))
    # the highest in energy, whatever the kept order
    root = Node([:phi_1 => PhaseGrid(-8π, 8π, 161)]; solver=Dense(), keep=indices([4, 1, 2, 3]), compute=4, ports=[KS_FLUX])
    swapped = ks_solve(root)
    @test top_population(swapped, qt_ket(swapped, argmax(energies(swapped)))) == 1
    @test top_population(swapped, qt_ket(swapped, argmin(energies(swapped)))) == 0
end

# A flux pulse that moves the minimum of the potential by about a radian and back. In the eigenstates at rest this
# reaches high states, although the final state does not show it.
@testset "evolution_gradient warns when a drive reaches the highest kept states" begin
    T = 6.0; pulse = [KS_FLUX => (p, t) -> 3.0 * sin(π * t / T)^2]
    loss(ψ) = (J = abs2(ψ[1]); y = zero(ψ); y[1] = 2ψ[1]; (J, y))
    run(keep) = (sys = ks_solve(ks_leaf(keep)); (sys, evolution_gradient(loss, sys, pulse, qt_ket(sys, 1), T; reltol=1e-8)))
    few, r = @test_logs (:warn, r"highest quarter of the 6 kept states") run(6)
    many, R = @test_logs run(24)
    @test abs(r.value - R.value) > 1e-3                              # the warning is right
    @test R.top_population < 1e-6 < 1e-4 < r.top_population
    @test_logs (:warn, r"highest quarter of the 6 kept states") KronFreeCircuits.TimeEvolution._loss_value(loss, few, pulse, qt_ket(few, 1), T)
    # the same number from an ordinary solve
    H, _ = drive_hamiltonian(few, pulse; frame=:interaction)
    sol = sesolve(H, qt_ket(few, 1), range(0, T, 401); reltol=1e-9, abstol=1e-11, progress_bar=Val(false))
    @test top_population(few, sol.states) ≈ r.top_population rtol = 0.05
end

# The recipe of the manual. With φ' = φ + κδ(t) a flux pulse δ on E_L (φ + φ_ext + δ)²/2 − E_J cos φ becomes four drives,
# and every κ gives the same evolution once enough states are kept.
@testset "a flux pulse in a moving frame" begin
    T = 6.0; θ = EG_FLUX_θ; δ(t) = 3.0 * sin(π * t / T)^2; dδ(t) = 3.0 * π / T * sin(2π * t / T)
    root = Node([:phi_1 => PhaseGrid(-8π, 8π, 161)]; solver=Dense(), keep=lowest(32), ports=[(:phi_1, p) for p in (phiport(), cosphi(), sinphi(), nport())])
    sys = ks_solve(root)
    function final(κ)
        drives = [(:phi_1, phiport()) => (p, t) -> θ.E_L * (1 - κ) * δ(t), (:phi_1, cosphi()) => (p, t) -> -θ.E_J * (cos(κ * δ(t)) - 1),
                  (:phi_1, sinphi()) => (p, t) -> -θ.E_J * sin(κ * δ(t)), (:phi_1, nport()) => (p, t) -> κ * dδ(t) / 2π]
        H, _ = drive_hamiltonian(sys, drives; frame=:interaction)
        return sesolve(H, qt_ket(sys, 1), [0.0, T]; reltol=1e-9, abstol=1e-11, progress_bar=Val(false)).states[end].data
    end
    rest = final(0.0); moved = final(0.4)
    @test abs2(rest[1]) < 0.99                                       # the pulse does something
    @test abs(dot(rest, moved)) ≈ 1 atol = 1e-6                      # equal up to a global phase
end

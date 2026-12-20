# Time evolution of two transmons

This page runs each time-evolution workflow of the QuantumToolbox extension once, on two capacitively coupled transmons.
The Schrödinger equation comes first, in the dressed basis and in the bare basis, and then the master equation with decay and dephasing given in each of the ways the extension takes them.
The last section puts these together in a noisy CZ gate.
The rules behind each call, the frames and the conversions are in [Time evolution with QuantumToolbox](@ref), and this page links to it where a rule matters.

Each transmon keeps its five lowest states, and the root keeps all 25 product states, so the dressed and the bare basis span the same space and their results can be compared.
Time is in ns and frequencies in GHz.

```@example te
using KronFreeCircuits, QuantumToolbox, LinearAlgebra, CairoMakie
CairoMakie.activate!(type="png") # hide
figdir = mkpath(joinpath(pkgdir(KronFreeCircuits), "docs", "build", "examples")) # hide

spec = load_spec("two_transmons.json")
leaf(i) = Node([Symbol("phi_$i") => ChargeBasis(15)]; keep=lowest(5), ports=[(Symbol("phi_$i"), nport())])
t1, t2 = leaf(1), leaf(2)
root = Node([t1, t2]; solver=Dense(), keep=lowest(25), ports=[(:phi_1, nport()), (:phi_2, nport())])
sys = materialize(root, spec, (E_J1=16.0, E_C1=0.25, n_g1=0.0, E_J2=13.0, E_C2=0.25, n_g2=0.0, g=0.02))

E = energies(sys)
d(a, b) = dressed_index(sys, root, (a, b))      # the dressed state closest to transmon 1 in level a and transmon 2 in level b
ω1 = E[d(2, 1)] - E[d(1, 1)]
ω2 = E[d(1, 2)] - E[d(1, 1)]
(ω1=ω1, ω2=ω2, α1=E[d(3, 1)] - E[d(1, 1)] - 2ω1, α2=E[d(1, 3)] - E[d(1, 1)] - 2ω2,
 ZZ_MHz=1e3 * (E[d(2, 2)] - E[d(2, 1)] - E[d(1, 2)] + E[d(1, 1)]))
```

Levels are counted from 1, so `d(2, 1)` is the state with transmon 1 excited, written `|10⟩` below.
The two transmons sit at 5.4 and 4.8 GHz with anharmonicities near −0.28 GHz, and the coupling gives a static ZZ of about −3 MHz.

## Schrödinger equation

### Dressed basis

A Gaussian π pulse on the charge of transmon 1, at its transition frequency, takes `|00⟩` to `|10⟩`.
The drive enters as `2π f(t) n₁`, so a pulse of area π needs `∫ f dt = 1 / (2 |⟨00|n₁|10⟩|)`.
`drive_hamiltonian` gives the Hamiltonian in the dressed basis and the lab frame by default, and `sesolve` takes it as it is.
Populations of dressed states are the same in every frame, so the projectors serve as `e_ops` here.

```@example te
tol = (reltol=1e-8, abstol=1e-10)
σx = 8.0
Tx = 6σx                                                 # a 48 ns pulse
n01 = abs(port(sys, :phi_1, nport(), root)[d(1, 1), d(2, 1)])
Ax = 1 / (2 * n01 * σx * sqrt(2π))                       # GHz, for an area of π
fx(p, t) = Ax * exp(-(t - Tx / 2)^2 / (2σx^2)) * cos(2π * ω1 * t)
xdrive = [(:phi_1, nport()) => fx]

H, _ = drive_hamiltonian(sys, xdrive)
proj(a, b) = ket2dm(qt_ket(sys, (a, b)))
tlist = range(0, Tx; length=97)
sol = sesolve(H, qt_ket(sys, (1, 1)), tlist; e_ops=[proj(1, 1), proj(2, 1), proj(3, 1)], tol..., progress_bar=Val(false))
pops = real.(sol.expect)
fig = Figure(size=(600, 300))
ax = Axis(fig[1, 1]; xlabel="time (ns)", ylabel="population")
for (k, label) in enumerate(["|00⟩", "|10⟩", "|20⟩"])
    lines!(ax, tlist, pops[k, :]; label)
end
axislegend(ax; position=:rc)
save(joinpath(figdir, "te_pi_pulse.png"), fig) # hide
nothing # hide
```

![The populations during the π pulse](te_pi_pulse.png)

```@example te
(P00=pops[1, end], P10=pops[2, end], P20=pops[3, end])
```

### Bare basis, matrix free

`basis=:bare` evolves the product basis of the two transmons' own eigenstates, and the `KronFreeOperator` applies the Hamiltonian without forming it.
The interaction frame of the bare basis rotates each transmon at its own frequencies, and the coupling stays in the evolution.
With `batch=true` one solve evolves several states at once, here the four product states with each transmon in level 1 or 2.
`to_lab` takes the result back to the lab frame, and `to_dressed` then gives it in the dressed basis, in that order (see [Frames and conversions](@ref)).
The same four states, given to the dressed solve by `to_dressed`, check the result.

```@example te
comp = [(1, 1), (1, 2), (2, 1), (2, 2)]                  # |00⟩, |01⟩, |10⟩, |11⟩
idx = [d(c...) for c in comp]
Hb, fb = drive_hamiltonian(sys, xdrive; basis=:bare, frame=:interaction, batch=true)
ψ0 = qt_ket(sys, comp; basis=:bare)                      # a 25×4 block of product states
ψb = sesolve(Hb, ψ0, [0.0, Tx]; tol..., progress_bar=Val(false)).states[end]
Ub = to_dressed(sys, to_lab(fb, ψb, Tx)).data            # dressed amplitudes, one column per start state

Hd, _ = drive_hamiltonian(sys, xdrive)
Ud = sesolve(Hd, to_dressed(sys, ψ0), [0.0, Tx]; tol..., progress_bar=Val(false)).states[end].data
(populations=round.(abs2.(Ub[idx, :]); digits=4), bare_vs_dressed=maximum(abs, Ub - Ud))
```

Each column is a start state and each row a dressed computational state.
The pulse swaps transmon 1 between its two levels.
With transmon 2 excited it does so a few percent less well, since the ZZ shift detunes the pulse and the product states are not quite the dressed ones.
The two bases agree to the solver's tolerance.

## Master equation

The noise is a decay time `T₁` and a pure dephasing time `T_φ` for each transmon.
Level `k` of a transmon decays to level `k − 1` at the rate `(k − 1)/T₁`, as for a harmonic oscillator, and every coherence between two levels of one transmon decays at `1/T_φ`.

```@example te
T1, Tφ = 50e3, 50e3                                      # ns
γ, Γφ = 1 / T1, 1 / Tφ
nothing # hide
```

`drive_liouvillian` builds the master equation for `mesolve` in the interaction frame by default.
Every example here applies the π pulse from `|00⟩` and follows the population of `|10⟩`.

### Dressed basis, rate tables

In the dressed basis the noise can be given as rate tables on the kept states (see [Noisy evolution](@ref)).
`jumps[i, j]` is the rate from state `j` to state `i`, and `dephasing[l]` stands for the collapse operator `√(2 dephasing[l]) |l⟩⟨l|`, so a value of `Γφ/2` on every state makes every coherence decay at `Γφ`.
The table here takes each dressed state to the states with one transmon one level lower.
The populations come from the `e_ops`, which are right in the interaction frame for projectors onto dressed states.
In this frame nothing rotates once the drive is off, so the solver takes long steps, and following the decay for 100 μs costs little.

```@example te
R = zeros(25, 25)
for a in 1:5, b in 1:5
    a > 1 && (R[d(a - 1, b), d(a, b)] = (a - 1) * γ)
    b > 1 && (R[d(a, b - 1), d(a, b)] = (b - 1) * γ)
end
times = [0.0; Tx; Tx .+ range(1e3, 100e3; length=100)]
ρ0 = proj(1, 1)

L, _ = drive_liouvillian(sys, xdrive; jumps=R, dephasing=fill(Γφ / 2, 25))
P10_tables = real.(mesolve(L, ρ0, times; e_ops=[proj(2, 1)], saveat=times, tol..., progress_bar=Val(false)).expect[1, :])
(after_pulse=P10_tables[2], after_100us=P10_tables[end], exp_decay=P10_tables[2] * exp(-100e3 / T1))
```

After 100 μs the population of `|10⟩` has fallen by the factor `e^{−2}` of a 50 μs `T₁`.

```@example te
fig = Figure(size=(600, 300))
ax = Axis(fig[1, 1]; xlabel="time (μs)", ylabel="population of |10⟩")
lines!(ax, times ./ 1e3, P10_tables; label="dressed tables")
lines!(ax, times ./ 1e3, P10_tables[2] .* exp.(-(times .- Tx) ./ T1); label="exp(−t/T₁)", linestyle=:dash, color=:black)
axislegend(ax)
save(joinpath(figdir, "te_decay.png"), fig) # hide
nothing # hide
```

![The decay of |10⟩ after the π pulse](te_decay.png)

The other routes below keep terms that rotate at GHz frequencies after the drive is off, a dressed collapse operator between states of different energy, or the coupling of the two transmons in the bare frame.
The solver then takes steps of a fraction of a nanosecond throughout, so these examples stop 500 ns after the pulse and compare with the dressed tables there.

```@example te
tshort = [0.0, Tx, Tx + 500.0]
P10_short = real.(mesolve(L, ρ0, tshort; e_ops=[proj(2, 1)], saveat=tshort, tol..., progress_bar=Val(false)).expect[1, :])
```

### Dressed basis, collapse operators

Any collapse operator on the kept states can be given in `c_ops`, as a dense matrix with its rate inside.
A transmon decays through its charge, so this takes the upper triangle of the charge of transmon 1 in the dressed basis, scaled so that `|10⟩` decays at `γ`.
Transmon 2 keeps the decay of the table, and the dephasing table stays as it was, since `c_ops` and the tables can be given together.

```@example te
P1 = port(sys, :phi_1, nport(), root)                    # charge of transmon 1, dressed
C1 = sqrt(γ) / n01 * triu(P1, 1)
R2 = zeros(25, 25)
for a in 1:5, b in 2:5
    R2[d(a, b - 1), d(a, b)] = (b - 1) * γ
end
Lc, _ = drive_liouvillian(sys, xdrive; c_ops=[C1], jumps=R2, dephasing=fill(Γφ / 2, 25))
P10_cops = real.(mesolve(Lc, ρ0, tshort; e_ops=[proj(2, 1)], saveat=tshort, tol..., progress_bar=Val(false)).expect[1, :])
maximum(abs, P10_cops - P10_short)
```

The charge of a transmon is close to that of an oscillator, so this agrees with the table to the printed difference.

### Bare basis, local rate tables

In the bare basis the tables belong to each transmon, as `child => table` pairs in the transmon's own kept order.
They describe noise local to each transmon, the model of this page, and they act on the density in one pass with no rotation of the full space.
The start state goes to the bare basis as `V ρ V'`, with `V = eigenvectors(sys)`, since every product state is kept.
The results come back with `to_lab` and then `to_dressed`, as in the Schrödinger case.

```@example te
Rq = zeros(5, 5)
for k in 2:5
    Rq[k - 1, k] = (k - 1) * γ
end
gq = fill(Γφ / 2, 5)
V = eigenvectors(sys)
ρ0b = Qobj(V * ρ0.data * V'; dims=25)

Lb, fbm = drive_liouvillian(sys, xdrive; basis=:bare, jumps=[t1 => Rq, t2 => Rq], dephasing=[t1 => gq, t2 => gq])
solb = mesolve(Lb, ρ0b, tshort; saveat=tshort, tol..., progress_bar=Val(false))
ρd = to_dressed.(Ref(sys), to_lab.(Ref(fbm), solb.states, solb.times_states); density=true)
P10_local = [real(ρ[d(2, 1), d(2, 1)]) for ρ in ρd]
maximum(abs, P10_local - P10_short)
```

The local tables and the dressed tables are different noise models, and they agree on this population to the printed difference since the coupling is weak.

`kernels=:fast` applies the same equation with kernels that fold the drives and the tables into fewer passes over the density.
It gives the same result to rounding and is the faster choice for larger systems.

```@example te
Lf, ff = drive_liouvillian(sys, xdrive; basis=:bare, jumps=[t1 => Rq, t2 => Rq], dephasing=[t1 => gq, t2 => gq], kernels=:fast)
ρf = mesolve(Lf, ρ0b, tshort; tol..., progress_bar=Val(false)).states[end]
maximum(abs, ρf.data - solb.states[end].data)
```

### Bare basis, local collapse operators

A local collapse operator is `child => M`, a matrix in the kept eigenbasis of one transmon.
Here each transmon decays through its lowering operator `√γ Σ √(k − 1) |k − 1⟩⟨k|`.
That is one operator where the table has one per level, so the two agree on populations, which is what this compares.
Local operators cost far more with the default kernels than with `kernels=:fast`, which applies them along their own axis, so this uses the fast kernels.
An operator that acts on both transmons goes in as a `KronFreeOperator` (see [The bare basis](@ref)).

```@example te
a = diagm(1 => sqrt.(1.0:4.0))                           # lowering operator on five levels
Ll, fl = drive_liouvillian(sys, xdrive; basis=:bare, c_ops=[t1 => sqrt(γ) * a, t2 => sqrt(γ) * a],
                         dephasing=[t1 => gq, t2 => gq], kernels=:fast)
soll = mesolve(Ll, ρ0b, tshort; saveat=tshort, tol..., progress_bar=Val(false))
P10_lowering = [real(to_dressed(sys, to_lab(fl, ρ, t); density=true)[d(2, 1), d(2, 1)]) for (ρ, t) in zip(soll.states, soll.times_states)]
maximum(abs, P10_lowering - P10_local)
```

### On the GPU

With `using CUDA, cuTENSOR` and `on=CuArray` the bare objects and every Liouvillian live on the GPU, and the state must be put there too.
This block is not run when the documentation is built.

```julia
using CUDA, cuTENSOR
Lg, fg = drive_liouvillian(sys, xdrive; basis=:bare, jumps=[t1 => Rq, t2 => Rq], dephasing=[t1 => gq, t2 => gq],
                           kernels=:fast, on=CuArray)
ρg = mesolve(Lg, Qobj(CuArray(ρ0b.data); dims=25), [0.0, Tx]; tol..., progress_bar=Val(false)).states[end]
ρ_host = Qobj(Array(ρg.data); dims=25)                   # back to the host
```

## A noisy CZ gate

A 2π pulse on the transition from `|11⟩` to `|21⟩` returns `|11⟩` with its sign flipped.
The same pulse is off resonance for the transition from `|10⟩` to `|20⟩`, since the coupling shifts the second transition of transmon 1 when transmon 2 is excited, so the other computational states come back.
Over the pulse the static ZZ adds a conditional phase of its own, and the width of the pulse is set so that the total is π.
A few steps of the secant method find that width.

```@example te
ω12 = E[d(3, 2)] - E[d(2, 2)]
n12 = abs(P1[d(2, 2), d(3, 2)])
function czdrive(σ)
    T = 6σ
    A = 1 / (n12 * σ * sqrt(2π))                         # an area of 2π
    f(p, t) = A * exp(-(t - T / 2)^2 / (2σ^2)) * cos(2π * ω12 * t)
    return [(:phi_1, nport()) => f], T
end
function cz(σ)
    drive, T = czdrive(σ)
    H, fr = drive_hamiltonian(sys, drive; frame=:interaction)
    ψ = sesolve(H, qt_ket(sys, comp), [0.0, T]; tol..., progress_bar=Val(false)).states[end]
    return to_lab(fr, ψ, T).data[idx, :]                 # the gate on the computational states
end
cphase(U) = mod(angle(U[4, 4]) - angle(U[2, 2]) - angle(U[3, 3]) + angle(U[1, 1]), 2π)

s = [50.0, 55.0]
c = [cphase(cz(x)) - π for x in s]
for _ in 1:3
    push!(s, s[end] - c[end] * (s[end] - s[end - 1]) / (c[end] - c[end - 1]))
    push!(c, cphase(cz(s[end])) - π)
end
σcz = s[end]
U = cz(σcz)
ph = angle.(diag(U))
Vcz = Diagonal(cis.([ph[1], ph[2], ph[3], ph[2] + ph[3] - ph[1] + π]))   # CZ up to single-qubit phases
(σ=σcz, T=6σcz, cphase_deg=rad2deg(cphase(U)), leakage=1 - minimum(sum(abs2, U; dims=1)),
 error=1 - real(abs2(tr(Vcz' * U)) + tr(U' * U)) / 20)
```

The error is the average gate infidelity against a CZ with the single-qubit phases of the gate.
Most of it is the leakage out of the computational states.

The noisy gate runs in the bare basis with the local tables and the fast kernels.
It starts from `|++⟩` and compares the result with the coherent final state, so the number printed is the error the noise adds.

```@example te
drive, Tcz = czdrive(σcz)
ψpp = sum(qt_ket(sys, c) for c in comp) / 2              # |++⟩ in the dressed basis
Hcz, fcz = drive_hamiltonian(sys, drive; frame=:interaction)
ψT = to_lab(fcz, sesolve(Hcz, ψpp, [0.0, Tcz]; tol..., progress_bar=Val(false)).states[end], Tcz)
ρpp = Qobj(V * ket2dm(ψpp).data * V'; dims=25)

function noisy_error(T1, Tφ)
    Rq = zeros(5, 5)
    for k in 2:5
        Rq[k - 1, k] = (k - 1) / T1
    end
    gq = fill(1 / (2Tφ), 5)
    L, fr = drive_liouvillian(sys, drive; basis=:bare, jumps=[t1 => Rq, t2 => Rq], dephasing=[t1 => gq, t2 => gq], kernels=:fast)
    ρ = mesolve(L, ρpp, [0.0, Tcz]; tol..., progress_bar=Val(false)).states[end]
    ρT = to_dressed(sys, to_lab(fr, ρ, Tcz); density=true)
    return 1 - real(dot(ψT.data, ρT.data, ψT.data))
end
[(T1_us=t, error=noisy_error(t * 1e3, t * 1e3)) for t in (20, 50, 100)]
```

The error the noise adds falls as `1/T₁`, and with `T_φ = T₁` it is a little under `2T/T₁` for this gate of length `T`.

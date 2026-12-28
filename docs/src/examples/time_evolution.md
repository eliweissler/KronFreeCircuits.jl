# Time evolution of two transmons

This page drives two capacitively coupled transmons with QuantumToolbox.
It solves the Schrödinger equation and then the master equation, each in the dressed and in the bare basis, and ends with a noisy CZ gate.
[Time evolution with QuantumToolbox](@ref) explains the frames and conversions used here.

Each transmon keeps its five lowest states, and the root keeps all 25 product states, so the dressed and the bare basis span the same space and their results can be compared.
Time is in ns and frequencies in GHz.

```@example te
using KronFreeCircuits, KronFreeCircuits.TimeEvolution, QuantumToolbox, LinearAlgebra, CairoMakie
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
The drive enters as `2π f(t) n₁` with `f = A g(t) cos(2π ω₁ t)`, so in the rotating-wave approximation a π pulse needs `A ∫ g dt = 1 / (2 |⟨00|n₁|10⟩|)`.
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

`basis=:bare` evolves the product states of the two transmons and never forms the Hamiltonian.
Its interaction frame rotates each transmon at its own frequencies and keeps the coupling in the evolution.
With `batch=true` one solve evolves several start states, here the four computational states.
To read the result in the dressed basis, apply `to_lab` and then `to_dressed`, in that order (see [Frames and conversions](@ref)).
A dressed solve from the same four states checks the result.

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
The pulse flips transmon 1, a few percent less well when transmon 2 is excited, since the ZZ shift detunes the pulse.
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
`jumps[i, j]` is the rate from state `j` to state `i`, and `dephasing[l]` set to `Γφ/2` on every state makes every coherence decay at `Γφ`.
The table here takes each dressed state to the states with one transmon one level lower.
Projectors onto dressed states are safe `e_ops` in the interaction frame.
Nothing rotates in this frame once the drive is off, so the solver can take long steps and follow the decay for 100 μs.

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

The routes below keep terms that oscillate at GHz frequencies after the pulse, so the solver must take short steps throughout.
They stop 500 ns after the pulse.
The dressed tables are run again over this window as the reference.

```@example te
tshort = [0.0, Tx, Tx + 500.0]
P10_short = real.(mesolve(L, ρ0, tshort; e_ops=[proj(2, 1)], saveat=tshort, tol..., progress_bar=Val(false)).expect[1, :])
```

### Dressed basis, collapse operators

Any collapse operator on the kept states can go in `c_ops`, as a dense matrix with its rate inside.
A transmon decays through its charge, so this takes the upper triangle of the dressed charge of transmon 1, scaled so that `|10⟩` decays at `γ`.
Transmon 2 keeps its decay table and both keep the dephasing table, since `c_ops` and tables can be given together.

```@example te
P1 = port(sys, :phi_1, nport(), root)                    # charge of transmon 1, dressed
C1 = sqrt(γ) / n01 * triu(P1, 1)
R2 = zeros(25, 25)
for a in 1:5, b in 2:5
    R2[d(a, b - 1), d(a, b)] = (b - 1) * γ
end
Lc, _ = drive_liouvillian(sys, xdrive; c_ops=[C1], jumps=R2, dephasing=fill(Γφ / 2, 25))
P10_cops = real.(mesolve(Lc, ρ0, tshort; e_ops=[proj(2, 1)], saveat=tshort, tol..., progress_bar=Val(false)).expect[1, :])
nothing # hide
```

### Bare basis, local rate tables

In the bare basis the tables belong to each transmon, as `child => table` pairs in the transmon's own kept order.
They describe noise local to each transmon, the model of this page.
Every product state is kept, so the start state goes to the bare basis as `V ρ V'` with `V = eigenvectors(sys)`.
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
nothing # hide
```

### Bare basis, local collapse operators

A local collapse operator is `child => M`, a matrix in the kept eigenbasis of one transmon.
Here each transmon decays through its lowering operator `√γ Σ √(k − 1) |k − 1⟩⟨k|`.
That is one operator where the table has one per level, so the two differ only in how they treat coherences between levels.
This block and the CZ gate use `kernels=:fast`, and an operator that acts on both transmons would go in as a `KronFreeOperator`.
[The bare basis](@ref) explains both.

```@example te
a = diagm(1 => sqrt.(1.0:4.0))                           # lowering operator on five levels
Ll, fl = drive_liouvillian(sys, xdrive; basis=:bare, c_ops=[t1 => sqrt(γ) * a, t2 => sqrt(γ) * a],
                         dephasing=[t1 => gq, t2 => gq], kernels=:fast)
soll = mesolve(Ll, ρ0b, tshort; saveat=tshort, tol..., progress_bar=Val(false))
P10_lowering = [real(to_dressed(sys, to_lab(fl, ρ, t); density=true)[d(2, 1), d(2, 1)]) for (ρ, t) in zip(soll.states, soll.times_states)]
nothing # hide
```

The four routes give these populations of `|10⟩` 500 ns after the pulse.

```@example te
(dressed_tables=P10_short[end], dressed_c_ops=P10_cops[end], bare_tables=P10_local[end], bare_c_ops=P10_lowering[end])
```

The two dressed routes agree to within 1e-6, and so do the two bare routes.
The dressed `c_ops` match the tables because a transmon's charge is close to an oscillator's, so its upper triangle is nearly the lowering operator.
The dressed and the local tables are different noise models, but here they differ by only about 1e-4, since the coupling is weak.

### On the GPU

With `using CUDA, cuTENSOR` and `on=CuArray` the Liouvillian lives on the GPU, and the state must be put there too.
The docs build does not run this block.

```julia
using CUDA, cuTENSOR
Lg, fg = drive_liouvillian(sys, xdrive; basis=:bare, jumps=[t1 => Rq, t2 => Rq], dephasing=[t1 => gq, t2 => gq],
                           kernels=:fast, on=CuArray)
ρg = mesolve(Lg, Qobj(CuArray(ρ0b.data); dims=25), [0.0, Tx]; tol..., progress_bar=Val(false)).states[end]
ρ_host = Qobj(Array(ρg.data); dims=25)                   # back to the host
```

## A noisy CZ gate

A 2π pulse on the `|11⟩` to `|21⟩` transition returns `|11⟩` with its sign flipped.
The coupling shifts that transition away from `|10⟩` to `|20⟩`, so the same pulse leaves the other computational states alone.
The static ZZ adds its own conditional phase over the pulse, so a few secant steps tune the pulse width until the total is π.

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
undo = Diagonal(cis.([-ph[1], -ph[2], -ph[3], ph[1] - ph[2] - ph[3]]))   # takes out the single-qubit phases
(σ=σcz, T=6σcz, cphase_deg=rad2deg(cphase(U)), leakage=1 - minimum(sum(abs2, U; dims=1)),
 error=1 - average_gate_fidelity(U, Diagonal([1, 1, 1, -1]); correction=undo))
```

The error is the average gate infidelity against a CZ (see [`average_gate_fidelity`](@ref)), after a correction that takes out the single-qubit phases.
Most of it is leakage out of the computational states.
The printed `leakage` is that of the worst start state, so it is larger than the average error.

The noisy gate runs in the bare basis with the local tables and the fast kernels.
It starts from `|++⟩` and prints the infidelity of the noisy final state with the coherent one, the part of the error that the noise adds.

```@example te
drive, Tcz = czdrive(σcz)
ψpp = sum(qt_ket(sys, c) for c in comp) / 2              # |++⟩ in the dressed basis
Hcz, fcz = drive_hamiltonian(sys, drive; frame=:interaction)
ψT = to_lab(fcz, sesolve(Hcz, ψpp, [0.0, Tcz]; tol..., progress_bar=Val(false)).states[end], Tcz)
ρpp = Qobj(V * ket2dm(ψpp).data * V'; dims=25)

function noisy_cz(T1, Tφ)
    Rq = zeros(5, 5)
    for k in 2:5
        Rq[k - 1, k] = (k - 1) / T1
    end
    gq = fill(1 / (2Tφ), 5)
    return drive_liouvillian(sys, drive; basis=:bare, jumps=[t1 => Rq, t2 => Rq], dephasing=[t1 => gq, t2 => gq], kernels=:fast)
end
function noisy_error(T1, Tφ)
    L, fr = noisy_cz(T1, Tφ)
    ρ = mesolve(L, ρpp, [0.0, Tcz]; tol..., progress_bar=Val(false)).states[end]
    ρT = to_dressed(sys, to_lab(fr, ρ, Tcz); density=true)
    return 1 - real(dot(ψT.data, ρT.data, ψT.data))
end
[(T1_us=t, infidelity=noisy_error(t * 1e3, t * 1e3)) for t in (20, 50, 100)]
```

That infidelity falls as `1/T₁`, and with `T_φ = T₁` it is a little under `2T/T₁` for this gate of length `T`.

One start state does not give the error of the gate.
[`logical_channel`](@ref) evolves the 16 start matrices that determine the noisy gate on the computational states, and `average_gate_fidelity` then averages over all start states.
The target and the correction are those of the coherent gate above.

```@example te
channel = logical_channel(sys, noisy_cz(50e3, 50e3)..., comp, Tcz; tol...)
target = Diagonal([1, 1, 1, -1])
(coherent=1 - average_gate_fidelity(U, target; correction=undo), noisy=1 - average_gate_fidelity(channel, target; correction=undo))
```

With noise the error is about 1%, so nearly all of it comes from decay and dephasing.

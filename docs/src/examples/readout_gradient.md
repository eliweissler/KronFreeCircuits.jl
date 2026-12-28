# Tuning a readout with gradients

This page differentiates a readout error with respect to the circuit and the drive, through the master equation, and uses the gradient to improve the device.

The device is a transmon with a readout resonator, as in [Qubit and resonator](@ref).
A drive fills the resonator, whose frequency depends on the qubit state, and the field that leaks out tells the two states apart.
For a fixed drive strength and readout time, a small shift separates the two fields too little and a large one keeps the drive from filling the resonator.
The best shift lies in between, and only the circuit parameters can change it.

## How the gradient works

In the dressed basis the evolution depends on the circuit only through its energies `E` and the resonator's charge port `P`.
[`derivatives`](@ref) gives the derivatives of both, and ForwardDiff carries them through QuantumToolbox's `mesolve`.

```@example rg
using KronFreeCircuits, KronFreeCircuits.TimeEvolution, QuantumToolbox, ForwardDiff, Optim, SpecialFunctions, SparseArrays, CairoMakie
CairoMakie.activate!(type="png") # hide
figdir = mkpath(joinpath(pkgdir(KronFreeCircuits), "docs", "build", "examples")) # hide

spec = load_spec("transmon_resonator.json")
θ0 = (E_C=0.25, g=0.06, E_Cr=0.25, E_Lr=24.5, n_g=0.0, E_J=12.5)          # GHz
nzpf = sqrt(sqrt(8θ0.E_Cr * θ0.E_Lr) / (16θ0.E_Cr))
nr = (:phi_r, nport())                                                     # the resonator's charge

qubit = Node([:phi_q => ChargeBasis(15)]; keep=lowest(4))
res = Node([:phi_r => FockBasis(25; phi_zpf=1 / (2nzpf))]; keep=lowest(10), ports=[nr])
root = Node([qubit, res]; solver=Dense(), keep=lowest(40), ports=[nr])
labels = [(q, n) for q in 1:2 for n in 1:7]                                # the qubit's two lowest states, up to 6 photons
nothing # hide
```

`build` solves the circuit at given `E_J` and `g` and returns `E` and `P` on the 14 states of `labels` as functions of a small shift `δ` of the two parameters.
They are first order in `δ`, so their derivatives at `δ = 0` are exact.

```@example rg
function build(E_J, g)
    sys = materialize(root, spec, merge(θ0, (; E_J, g)))
    d = derivatives(sys; wrt=(:E_J, :g))
    idx = [dressed_index(sys, l) for l in labels]
    E(δ) = energies(sys)[idx] .+ δ[1] .* energies(d, :E_J)[idx] .+ δ[2] .* energies(d, :g)[idx]
    P(δ) = port(sys, nr...)[idx, idx] .+ δ[1] .* port(d, :E_J, nr...)[idx, idx] .+ δ[2] .* port(d, :g, nr...)[idx, idx]
    return E, P
end
nothing # hide
```

## The readout error

The drive has a constant amplitude `ε` at a frequency `Δ` above the midpoint of the two resonator frequencies.
In the frame of the drive, and keeping only the terms that conserve energy up to the drive (the rotating-wave approximation), the Hamiltonian does not depend on time.
The resonator decays at the rate `κ` through the same part of the port, `a`, that lowers the photon number.

An ideal homodyne detector then assigns the wrong state with the probability `erfc(√(S/2)) / 2`, where `S = κ ∫ |⟨a⟩₁ − ⟨a⟩₀|² dt` measures how far apart the two output fields are.

```@example rg
κ = 2π * 2e-3                                                              # 1/ns
ε, T = 3e-3, 300.0                                                         # GHz and ns
ts = range(0, T; length=101)
photons = [q + n - 2 for (q, n) in labels]                                 # excitations of each state
lower = [CartesianIndex(i, j) for i in 1:14, j in 1:14 if photons[j] - photons[i] == 1]

shift(E) = (E[9] - E[8]) - (E[2] - E[1])                                   # the resonator's shift, in GHz

function readout_error(E, P, Δ)
    ωd = (E[2] - E[1] + E[9] - E[8]) / 2 + Δ
    a = sparse(getindex.(lower, 1), getindex.(lower, 2), complex(P[lower] ./ nzpf), 14, 14)
    H = 2π * (spdiagm(complex(E .- E[1] .- ωd .* photons)) + ε / 2 * (a + sparse(a')))
    field(k) = mesolve(Qobj(H), basis(14, k - 1), ts, [Qobj(sqrt(κ) * a)]; e_ops=[Qobj(a)], reltol=1e-7, abstol=1e-9,
                       progress_bar=Val(false)).expect[1, :]
    s = abs2.(field(8) .- field(1))                                        # the qubit starts in state 1 or 0
    S = κ * step(ts) * (sum(s) - (s[1] + s[end]) / 2)
    return erfc(sqrt(S / 2)) / 2
end
nothing # hide
```

The parameters are `E_J`, `g` and `Δ`, in units that change the error by similar amounts.
The gradient rebuilds the circuit once and needs no step size.

```@example rg
unit = [0.2, 5e-3, 2e-4]                                                   # GHz
start = [θ0.E_J, θ0.g, 1e-3]                                               # the drive starts 1 MHz off
function loss(x)
    E_J, g, Δ = start .+ unit .* x
    E, P = build(E_J, g)
    return log(readout_error(E([0, 0]), P([0, 0]), Δ))
end
function gradient!(G, x)
    E_J, g, Δ = start .+ unit .* x
    E, P = build(E_J, g)
    return ForwardDiff.gradient!(G, δ -> log(readout_error(E(unit .* δ), P(unit .* δ), Δ + unit[3] * δ[3])), zeros(3))
end

G = gradient!(zeros(3), zeros(3))
h = 1e-3
G_fd = [(loss(h .* (1:3 .== k)) - loss(-h .* (1:3 .== k))) / 2h for k in 1:3]    # solves the circuit again for each step
(gradient=G, finite_differences=G_fd)
```

## Improving the device

Optim's BFGS first tunes the drive frequency alone, and then the drive and the circuit together.

```@example rg
options = Optim.Options(iterations=15, g_tol=1e-3, f_abstol=1e-4, store_trace=true, extended_trace=true)
g_drive!(G, x) = G[1] = gradient!(zeros(3), [0, 0, x[1]])[3]
drive = optimize(x -> loss([0, 0, x[1]]), g_drive!, zeros(1), BFGS(initial_stepnorm=0.5), options)
both = optimize(loss, gradient!, zeros(3), BFGS(initial_stepnorm=0.5), options)

E_J, g, Δ = start .+ unit .* Optim.minimizer(both)
E0, E1 = build(θ0.E_J, θ0.g)[1]([0, 0]), build(E_J, g)[1]([0, 0])
(drive_only=exp(Optim.minimum(drive)), with_circuit=exp(Optim.minimum(both)), E_J, g, shift_MHz=1e3 .* (shift(E0), shift(E1)))
```

The drive alone finds the midpoint of the two resonator frequencies, which hardly helps.
With the circuit free as well, the error falls from about 20% to 2%.

## Comparison with a linear resonator

For a linear resonator whose frequency differs by a fixed shift between the two qubit states, the two fields have a closed form.
The curve on the right is its error for this `ε`, `κ` and `T`, with the drive at the midpoint.

```@example rg
function linear_error(χ)                                                   # χ is the full shift in GHz
    t = range(0, T; length=2001)
    α(c) = @. -im * π * ε * (1 - exp(-(κ / 2 + im * c) * t)) / (κ / 2 + im * c)
    s = abs2.(α(π * χ) .- α(-π * χ))
    return erfc(sqrt(κ * step(t) * (sum(s) - (s[1] + s[end]) / 2) / 2)) / 2
end
χs = range(0.2e-3, 10e-3; length=300)
path = [start .+ unit .* x for x in Optim.x_trace(both)]
χpath = [abs(shift(build(x[1], x[2])[1]([0, 0]))) for x in path]
errors = exp.(Optim.f_trace(both))

fig = Figure(size=(900, 360))
yticks = ([0.02, 0.05, 0.1, 0.2, 0.4], ["2%", "5%", "10%", "20%", "40%"])
ax = Axis(fig[1, 1]; xlabel="BFGS iteration", ylabel="readout error", yscale=log10, yticks)
scatterlines!(ax, 0:length(Optim.f_trace(drive))-1, exp.(Optim.f_trace(drive)); label="drive only")
scatterlines!(ax, 0:length(errors)-1, errors; label="drive, E_J and g")
axislegend(ax; position=:rc)
ax = Axis(fig[1, 2]; xlabel="resonator shift (MHz)", ylabel="readout error", yscale=log10, yticks)
lines!(ax, 1e3 .* χs, linear_error.(χs); color=:gray, label="linear resonator")
scatterlines!(ax, 1e3 .* χpath, errors; color=Makie.wong_colors()[2], label="the optimizer's path")
axislegend(ax; position=:rt)
save(joinpath(figdir, "rg_readout.png"), fig) # hide
nothing # hide
```

![The readout error during the optimization, and against the resonator shift](rg_readout.png)

```@example rg
(linear_best_MHz=1e3 * χs[argmin(linear_error.(χs))], optimizer_MHz=1e3 * χpath[end], κ_MHz=1e3 * κ / 2π)
```

The optimizer finds nearly the shift that is best for a linear resonator, without being told that the shift is what matters.
For a long readout the best shift is the linewidth `κ/2π`, here 2 MHz.
At 300 ns the fields have not settled, which favors a larger one.

## What to keep in mind

- `drive_hamiltonian` and `drive_liouvillian` take plain numbers only, so this page writes its Hamiltonian from `E` and `P`.
- ForwardDiff's cost grows with the number of parameters.
- The error counts only the detector noise and the decay through the resonator, not a decay of the qubit itself.
  At stronger drives the evolution also needs more photon states in `labels`.

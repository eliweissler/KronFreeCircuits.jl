# Qubit and resonator

A transmon coupled to a readout resonator shifts the resonator frequency by an amount that depends on the qubit state.
This page redraws Fig. 9(b) of Koch et al., [Phys. Rev. A 76, 042319 (2007)](https://doi.org/10.1103/PhysRevA.76.042319), which plots that dispersive shift against the qubit-resonator detuning for several `E_J/E_C`.

![A transmon, junction J shunted by Cs, coupled through Cc to an LC resonator Cr, Lr](../assets/circuits/transmon_resonator.svg)

The coupling capacitor puts `g` off the diagonal of the charging matrix `[E_C g/8; g/8 E_Cr]`, so the coupling is `g n_q n_r`.
The resonator frequency is `ω_r = √(8 E_Cr E_Lr)`.

```@example tr
using KronFreeCircuits, CairoMakie
CairoMakie.activate!(type="png") # hide
figdir = mkpath(joinpath(pkgdir(KronFreeCircuits), "docs", "build", "examples")) # hide

spec = load_spec("transmon_resonator.json")
spec.modes, spec.parameters
```

## The tree

The resonator is a harmonic mode, so it goes in a `FockBasis`.
Its charge zero-point width is `n_zpf = 1/(2φ_zpf)`, with `n_zpf² = ω_r/(16 E_Cr)`.
Each child keeps a few states and the root couples them.

```@example tr
nzpf(θ) = sqrt(sqrt(8θ.E_Cr * θ.E_Lr) / (16θ.E_Cr))

function tree(θ)
    qubit = Node([:phi_q => ChargeBasis(20)]; keep=lowest(6))
    res = Node([:phi_r => FockBasis(12; phi_zpf=1 / (2nzpf(θ)))]; keep=lowest(5))
    return Node([qubit, res]; keep=lowest(16)), qubit, res
end
nothing # hide
```

## The dispersive shift

`χ = E₁₁ − E₁₀ − E₀₁ + E₀₀` is the change in the resonator frequency when the qubit is excited.
It is read by bare labels with `dressed_index`, whose labels count each child's kept states from 1.
Koch et al. compute it at second order, `χ₀₁ − χ₁₂/2` with `χ_ij = g_ij²/(ω_ij − ω_r)`, and the same sum over the children's energies and kept charge ports gives the perturbative value here.

```@example tr
function chi(θ; exact=true)
    root, qubit, res = tree(θ)
    sys = materialize(root, spec, θ)
    E = energies(sys)
    i(l) = dressed_index(sys, root, l)
    χ = exact ? (E[i((2, 2))] - E[i((2, 1))]) - (E[i((1, 2))] - E[i((1, 1))]) : NaN
    Eq, Er = energies(sys, qubit), energies(sys, res)
    nq, nr = port(sys, :phi_q, nport(), qubit), port(sys, :phi_r, nport(), res)
    E2(j, n) = sum(abs2(θ.g * nq[j, k] * nr[n, m]) / (Eq[j] + Er[n] - Eq[k] - Er[m])
                   for k in eachindex(Eq), m in eachindex(Er) if (k, m) != (j, n))
    χ2 = (E2(2, 2) - E2(2, 1)) - (E2(1, 2) - E2(1, 1))
    return (; χ, χ2, ω01=Eq[2] - Eq[1], α=(Eq[3] - Eq[2]) - (Eq[2] - Eq[1]))
end
nothing # hide
```

The figure holds `ω₀₁` fixed at `n_g = 1/2`, so each `E_J/E_C` gets its own `E_C`.
It plots against `Δ₀/ω₀₁`, with `Δ₀ = ω₀₁ − ω_r`, in units of `(eV⁰_rms)²/ħω₀₁`.
Two conventions differ from this page.
Koch et al.'s `χ` multiplies `σ_z a†a`, so it is half the frequency change above.
Their coupling `g_ij = eV⁰_rms ⟨i|n|j⟩/ħ` (at `β = 1/2`) corresponds here to `eV⁰_rms = g n_zpf`.
The coupling is set so that `g n_zpf = 10` MHz, small enough for second order to hold away from the poles.

```@example tr
ω01, geff = 6.0, 0.01
transmon = load_spec("transmon.json")
function E_C_for(r)                          # ω₀₁ is proportional to E_C at fixed E_J/E_C
    E = energies(materialize(Node([:phi_1 => ChargeBasis(20)]; keep=lowest(2)), transmon, (E_J=r, E_C=1.0, n_g=0.5)))
    return ω01 / (E[2] - E[1])
end
function θ_at(r, EC, x; ECr=0.1)             # x = Δ₀/ω₀₁
    ωr = ω01 * (1 - x)
    θ = (E_J=r * EC, E_C=EC, n_g=0.5, E_Cr=ECr, E_Lr=ωr^2 / (8ECr), g=0.0)
    return merge(θ, (g=geff / nzpf(θ),))
end

unit = geff^2 / ω01
fig = Figure(size=(650, 420))
ax = Axis(fig[1, 1]; xlabel="Δ₀ / ω₀₁", ylabel="ħχ  [(eV⁰_rms)² / ħω₀₁]")
minima = map(zip((20, 40, 60, 80), "abcd", (:black, :blue, :red, :goldenrod))) do (r, label, color)
    EC = E_C_for(r)
    pole = -chi(θ_at(r, EC, -0.1)).α / ω01                       # the second pole, at Δ₀ = −α
    # Second order on a fine grid up to the poles, where it leaves the plot.
    xl = filter(x -> min(abs(x), abs(x - pole)) > 1e-3, range(-0.15, 0.2; length=701))
    koch = [chi(θ_at(r, EC, x); exact=false).χ2 for x in xl] ./ 2unit
    for seg in (xl .< 0, 0 .< xl .< pole, xl .> pole)
        lines!(ax, xl[seg], koch[seg]; color, label=seg[1] ? "($label) E_J/E_C = $r" : nothing)
    end
    # The coupled spectrum, denser inside the straddling window, and kept away from the poles where labels fail.
    xd = [filter(x -> min(abs(x), abs(x - pole)) > 0.006, -0.15:0.01:0.2); range(0.006, pole - 0.006; length=12)]
    pts = [chi(θ_at(r, EC, x)) for x in xd]
    exact = getfield.(pts, :χ) ./ 2unit
    scatter!(ax, xd, exact; color, markersize=6)
    k = argmin(ifelse.(0 .< xd .< pole, exact, Inf))
    (curve=label, EJ_over_EC=r, pole=pole, straddling_min=exact[k], at=xd[k], second_order=getfield(pts[k], :χ2) / 2unit)
end
ylims!(ax, -70, 150); xlims!(ax, -0.15, 0.2)
axislegend(ax; position=:rt)
save(joinpath(figdir, "dispersive_shift.png"), fig); nothing # hide
minima
```

![The transmon's dispersive shift against detuning for E_J/E_C = 20, 40, 60 and 80, in the units of Koch et al. Fig. 9(b). Lines are second order and dots the coupled spectrum.](dispersive_shift.png)

Lines are second-order perturbation theory, the quantity Koch et al. plot, and dots are the coupled spectrum.
The shift is negative outside the two poles at `Δ₀ = 0` and `Δ₀ = −α` and positive between them, in what Koch et al. named the straddling regime.
The straddling minima, about 27, 58, 92 and 126 for curves (a) to (d), and the pole positions agree with the published figure as far as it can be read.
Near the poles the coupled spectrum departs from second order, and its bare labels become ambiguous, so the dots stop short of each pole.

## Vacuum Rabi splitting

On resonance, `|1,0⟩` and `|0,1⟩` split by `2 g |⟨0|n_q|1⟩| n_zpf`.

```@example tr
θ = (E_J=15.0, E_C=0.3, n_g=0.0, E_Cr=0.1, E_Lr=0.0, g=0.03)
ωq = chi(merge(θ, (E_Lr=7.0^2 / 0.8,))).ω01                     # the qubit frequency, with the resonator far away
θ = merge(θ, (E_Lr=ωq^2 / (8θ.E_Cr),))
root, qubit, res = tree(θ)
sys = materialize(root, spec, θ)
E = energies(sys) .- energies(sys)[1]
(splitting=E[3] - E[2], predicted=2θ.g * abs(port(sys, :phi_q, nport(), qubit)[1, 2]) * nzpf(θ))
```

# Two tunable transmons

Two capacitively coupled transmons exchange an excitation at resonance, and their static ZZ interaction depends on the detuning.
This page tunes the second transmon's `E_J` through the first and redraws the two-transmon curve of Fig. 3(a) of Zhao et al., [Phys. Rev. Lett. 125, 200503 (2020)](https://doi.org/10.1103/PhysRevLett.125.200503).
That figure uses anharmonicities of −250 MHz and an exchange coupling of 15 MHz.

```@example zz
using KronFreeCircuits, CairoMakie
CairoMakie.activate!(type="png") # hide
figdir = mkpath(joinpath(pkgdir(KronFreeCircuits), "docs", "build", "examples")) # hide

spec = load_spec("two_transmons.json")
q(i) = Node([Symbol("phi_$i") => ChargeBasis(15)]; keep=lowest(6), ports=[(Symbol("phi_$i"), nport())])
q1, q2 = q(1), q(2)
root = Node([q1, q2]; keep=lowest(6), phase=:follow)
nothing # hide
```

At `E_J/E_C = 50` the anharmonicity is proportional to `E_C`, so one solve of a lone transmon fixes the `E_C` that gives −250 MHz.
The exchange coupling is `J = g |⟨0|n₁|1⟩⟨0|n₂|1⟩|`, set to 15 MHz with the transmons at resonance.

```@example zz
transmon = load_spec("transmon.json")
E = energies(materialize(Node([:phi_1 => ChargeBasis(20)]; keep=lowest(3)), transmon, (E_J=50.0, E_C=1.0, n_g=0.0)))
EC = 0.25 / abs((E[3] - E[2]) - (E[2] - E[1]))
θ0 = (E_J1=50EC, E_C1=EC, n_g1=0.0, E_J2=50EC, E_C2=EC, n_g2=0.0, g=1e-6)
n01 = abs(port(materialize(root, spec, θ0), :phi_1, nport(), q1)[1, 2])
θ0 = merge(θ0, (g=0.015 / n01^2,))
(E_C=EC, g=θ0.g)
```

`phase=:follow` takes each point's state signs from the previous point, which `previous=` passes in.
Without it the root fixes each state's sign from its largest product amplitude, which is ambiguous for the strongly hybridized states at resonance, and `materialize` logs a note there.

The static ZZ is `ζ = E₁₁ − E₁₀ − E₀₁ + E₀₀`.
`E₁₀ + E₀₁` is the sum of the two single-excitation levels, so only `|1,1⟩` needs a label, which `dressed_index` finds everywhere except exactly on the resonances of `|1,1⟩` with `|2,0⟩` and `|0,2⟩`.

```@example zz
sweep = let prev = nothing
    map(range(0.75, 1.3; length=551) .* θ0.E_J1) do EJ2
        sys = materialize(root, spec, merge(θ0, (E_J2=EJ2,)); previous=prev)
        prev = sys
        E, E1, E2 = energies(sys), energies(sys, q1), energies(sys, q2)
        Δ = (E1[2] - E1[1]) - (E2[2] - E2[1])                    # ω₁ − ω₂
        α1, α2 = (E1[3] - E1[2]) - (E1[2] - E1[1]), (E2[3] - E2[2]) - (E2[2] - E2[1])
        n1, n2 = port(sys, :phi_1, nport(), q1), port(sys, :phi_2, nport(), q2)
        J = θ0.g * abs(n1[1, 2] * n2[1, 2])
        ζ = min(abs(Δ + α1), abs(Δ - α2)) > 1e-3 ? E[dressed_index(sys, root, (2, 2))] - E[2] - E[3] + E[1] : NaN
        (; Δ, α1, α2, J, ζ, split=E[3] - E[2], n12_over_n01=abs(n1[2, 3] / n1[1, 2]))
    end
end
sweep = filter(p -> abs(p.Δ) <= 0.5, sweep)
nothing # hide
```

Zhao et al. model each transmon as a three-level anharmonic oscillator with an exchange coupling.
Their Eq. (2) gives `ζ` in closed form, and its second-order limit is the formula of Magesan and Gambetta, [Phys. Rev. A 101, 052308 (2020)](https://doi.org/10.1103/PhysRevA.101.052308).

```@example zz
second_order(p) = 2p.J^2 * (p.α1 + p.α2) / ((p.Δ + p.α1) * (p.Δ - p.α2))
function zhao(p)                                   # Eq. (2), with tan θ_a,b = 2J'/(Δ ± α_a,b) and J' = √2 J
    Jp = sqrt(2) * p.J
    return Jp * (tan(atan(2Jp / (p.Δ - p.α2)) / 2) - tan(atan(2Jp / (p.Δ + p.α1)) / 2))
end
Δ = 1e3 .* getfield.(sweep, :Δ)                   # MHz

fig = Figure(size=(900, 360))
ax1 = Axis(fig[1, 1]; xlabel="Δ/2π (MHz)", ylabel="E₂ − E₁ (MHz)", title="single-excitation splitting")
lines!(ax1, Δ, 1e3 .* getfield.(sweep, :split); color=:black)
hlines!(ax1, [30]; color=:gray, linestyle=:dash)
xlims!(ax1, -150, 150); ylims!(ax1, 0, 300)
ax2 = Axis(fig[1, 2]; xlabel="Δ/2π (MHz)", ylabel="|ζ|/2π (MHz)", title="static ZZ")
lines!(ax2, Δ, 1e3 .* abs.(second_order.(sweep)); color=:gray, label="second order (Magesan and Gambetta)")
lines!(ax2, Δ, 1e3 .* abs.(zhao.(sweep)); color=:orange, linestyle=:dash, label="Zhao et al. Eq. (2)")
scatter!(ax2, Δ[1:5:end], 1e3 .* abs.(getfield.(sweep[1:5:end], :ζ)); markersize=6, label="coupled spectrum")
xlims!(ax2, -500, 500); ylims!(ax2, -1, 35)
axislegend(ax2; position=:ct)
save(joinpath(figdir, "two_transmon_zz.png"), fig); nothing # hide
```

![The single-excitation splitting near resonance, and the static ZZ against detuning compared with Zhao et al. Eq. (2) and second order](two_transmon_zz.png)

At resonance the single-excitation splitting is `2J = 30` MHz, the dashed line.
The ZZ curve has the shape of the published one, with peaks near 20 MHz where `|1,1⟩` meets `|2,0⟩` or `|0,2⟩` at `Δ = ±250` MHz.
Between the peaks the coupled spectrum lies about 7% below the three-level model.
A transmon's `⟨1|n|2⟩` is a little less than the `√2 ⟨0|n|1⟩` that model assumes, and the ZZ scales with its square, which accounts for the difference.

```@example zz
p = sweep[argmin(abs.(getfield.(sweep, :Δ)))]
(Δ_MHz=1e3p.Δ, splitting=1e3p.split, ζ=1e3p.ζ, zhao=1e3zhao(p), second_order=1e3second_order(p),
 n12_over_sqrt2_n01_squared=(p.n12_over_n01 / sqrt(2))^2)
```

# Fluxonium flux sweep

A fluxonium's mode is extended, so it goes on a `PhaseGrid`.
This page sweeps the external flux over one flux quantum, reads transition matrix elements from extra ports, and then uses [`derivatives`](@ref) for the flux sensitivity of the qubit frequency.
It ends with the two lowest wavefunctions at half flux.
The parameters are those of the [Wavefunctions](../manual/wavefunctions.md) page.

## Spectrum and matrix elements

In this spec the flux enters as `E_L φ_ext φ`, so the inductive well is centered at `φ = −φ_ext`.
A grid over `±10π` holds the kept states at every flux in the period.

```@example fluxonium
using KronFreeCircuits, CairoMakie
CairoMakie.activate!(type="png") # hide
figdir = mkpath(joinpath(pkgdir(KronFreeCircuits), "docs", "build", "examples")) # hide

spec = load_spec("fluxonium.json")
θ = (E_J=8.9, E_C=2.5, E_L=0.5, varphi_ext=0.0)
leaf = Node([:phi_1 => PhaseGrid(-10π, 10π, 601)]; keep=lowest(6), ports=[(:phi_1, phiport()), (:phi_1, nport())])

fluxes = range(0, 1; length=41)                                     # Φ_ext / Φ₀
sweep = map(fluxes) do f
    sys = materialize(leaf, spec, merge(θ, (varphi_ext=2π * f,)))
    E = energies(sys)
    (E=E[2:end] .- E[1], φ01=abs(port(sys, :phi_1, phiport())[1, 2]), n01=abs(port(sys, :phi_1, nport())[1, 2]))
end

fig = Figure(size=(900, 330))
ax = Axis(fig[1, 1]; xlabel="Φ_ext / Φ₀", ylabel="E_i − E_0 (GHz)")
for i in 1:5
    lines!(ax, fluxes, getindex.(getfield.(sweep, :E), i); label="0 → $i")
end
Legend(fig[1, 2], ax; framevisible=false)
ax2 = Axis(fig[1, 3]; xlabel="Φ_ext / Φ₀", ylabel="|⟨0|O|1⟩|", yscale=log10)
lines!(ax2, fluxes, getfield.(sweep, :φ01); label="O = φ")
lines!(ax2, fluxes, getfield.(sweep, :n01); label="O = n")
axislegend(ax2; position=:cb, framevisible=false)
save(joinpath(figdir, "fluxonium_sweep.png"), fig); nothing # hide
```

![Fluxonium transition energies and the 0-1 matrix elements of φ and n against flux](fluxonium_sweep.png)

At half flux the qubit frequency is lowest and `⟨0|φ|1⟩` is large.
The charge matrix element follows from the phase one, `n₀₁ = (E₀₁/8E_C) φ₀₁`, since `[H, φ] = −8iE_C n`.

```@example fluxonium
h = sweep[findfirst(==(0.5), fluxes)]
(f01=h.E[1], φ01=h.φ01, n01=h.n01, n01_over_φ01=h.n01 / h.φ01, E01_over_8EC=h.E[1] / (8θ.E_C))
```

## Flux sensitivity

The slope and curvature of `f₀₁` against flux set first- and second-order flux-noise dephasing.
`derivatives` gives both by perturbation theory, and finite differences of `materialize` check them.
In units of the flux quantum, `∂/∂(Φ/Φ₀) = 2π ∂/∂φ_ext`.

```@example fluxonium
leaf4 = Node([:phi_1 => PhaseGrid(-10π, 10π, 601)]; keep=lowest(4))
freq01(x) = (E = energies(materialize(leaf4, spec, merge(θ, (varphi_ext=x,)))); E[2] - E[1])
function sensitivity(x)
    sys = materialize(leaf4, spec, merge(θ, (varphi_ext=x,)))
    d = derivatives(sys; wrt=(:varphi_ext,), order=2)
    d1, d2 = energies(d, :varphi_ext), energies(d, :varphi_ext, :varphi_ext)
    return (∂f01=d1[2] - d1[1], ∂²f01=d2[2] - d2[1])
end

δ = 1e-3
s = sensitivity(π)                                  # the sweet spot, with zero slope and large curvature
(s..., ∂²f01_finite_difference=(freq01(π + δ) - 2 * freq01(π) + freq01(π - δ)) / δ^2)
```

```@example fluxonium
xs = range(0.6π, 1.4π; length=97)                  # odd, so the sweet spot π is a sample
sens = sensitivity.(xs)
xf = xs[1:6:end]                                   # 17 points, also centered on π
fd = map(xf) do x
    f₋, f₀, f₊ = freq01(x - δ), freq01(x), freq01(x + δ)
    (d1=(f₊ - f₋) / 2δ, d2=(f₊ - 2f₀ + f₋) / δ^2)
end

fig = Figure(size=(800, 330))
ax = Axis(fig[1, 1]; xlabel="Φ_ext / Φ₀", ylabel="∂f₀₁/∂(Φ/Φ₀) (GHz)")
lines!(ax, xs ./ 2π, 2π .* getfield.(sens, :∂f01); label="derivatives")
scatter!(ax, xf ./ 2π, 2π .* getfield.(fd, :d1); color=:black, label="finite differences")
axislegend(ax; position=:lt)
ax2 = Axis(fig[1, 2]; xlabel="Φ_ext / Φ₀", ylabel="∂²f₀₁/∂(Φ/Φ₀)² (GHz)")
lines!(ax2, xs ./ 2π, (2π)^2 .* getfield.(sens, :∂²f01))
scatter!(ax2, xf ./ 2π, (2π)^2 .* getfield.(fd, :d2); color=:black)
save(joinpath(figdir, "flux_sensitivity.png"), fig); nothing # hide
```

![The slope and curvature of the fluxonium qubit frequency against flux, with finite-difference checks of both](flux_sensitivity.png)

## Wavefunctions at half flux

At half a flux quantum the fluxonium's potential is a symmetric double well.
Its two lowest states are the even and odd combinations of the two wells' ground states.
Both spread over the two wells in phase, and in charge `|0⟩` is even and `|1⟩` odd.
The spec leaves out the flux-only constant `E_L φ_ext²/2`, so we add it back to put the levels on the potential.
The states are shown in the coordinate `x = φ + φ_ext`, where the wells sit at `±x₀`.

```@example fluxonium
θ = (E_J=8.9, E_C=2.5, E_L=0.5, varphi_ext=π)
leaf = Node([:phi_1 => PhaseGrid(-15π, 15π, 901)]; keep=lowest(2))
sys = materialize(leaf, spec, θ)
level(sys, θ) = energies(sys) .+ θ.E_L * θ.varphi_ext^2 / 2

E = level(sys, θ)
φ, ψ = phase_wavefunction(sys)
n, ψn = charge_wavefunction(sys)
x = φ .+ θ.varphi_ext                                    # ψ(x) = ψ(φ), and ψ̃_x(n) = e^{-inφ_ext} ψ̃(n)
ψ, ψn = complex.(ψ), cis.(-n .* θ.varphi_ext) .* ψn

# Fix global phases so the largest value is real and positive (in charge, the largest with n ≤ 0)
phasefix(v, keep=trues(length(v))) = v .* (c = v[argmax(ifelse.(keep, abs.(v), -1.0))]; conj(c) / abs(c))
ψ = reduce(hcat, phasefix(ψ[:, i]) for i in 1:2)
ψn = reduce(hcat, phasefix(ψn[:, i], n .<= 0) for i in 1:2)

# The two levels near half flux, with a dot at the operating point
f = range(0.44, 0.56, 49)
Es = map(f) do fi
    θf = merge(θ, (varphi_ext=2π * fi,))
    level(materialize(leaf, spec, θf), θf)
end
E
```

The potential is gray, `|0⟩` blue and `|1⟩` orange.
In charge, dashed lines are imaginary parts.

```@example fluxonium
V = θ.E_L / 2 .* x .^ 2 .- θ.E_J .* cos.(φ)
colors, styles = (Makie.RGB(0.12, 0.47, 0.71), Makie.RGB(1.0, 0.5, 0.05)), (:solid, :dash)
fig = Figure(size=(1000, 330))

ax1 = Axis(fig[1, 1]; xlabel="phase φ + φ_ext", ylabel="energy (GHz)")
sel = abs.(x) .< 2.2π
lines!(ax1, x[sel], V[sel]; color=:gray60)
for i in 1:2
    y = E[i] .+ 5 .* real.(ψ[sel, i])
    band!(ax1, x[sel], fill(E[i], count(sel)), y; color=(colors[i], 0.25))
    lines!(ax1, x[sel], y; color=colors[i], linestyle=styles[i], linewidth=2, label="|$(i - 1)⟩")
end
axislegend(ax1; position=:ct, framevisible=false)
ylims!(ax1, minimum(V[sel]) - 1, E[1] + 14)

ax2 = Axis(fig[1, 2]; xlabel="charge n", ylabel="ψ(n)")
seln = abs.(n) .< 4.5
for i in 1:2
    off = 2.5 * (i - 1)
    hlines!(ax2, off; color=colors[i], linestyle=:dot, linewidth=1)
    band!(ax2, n[seln], fill(off, count(seln)), off .+ real.(ψn[seln, i]); color=(colors[i], 0.25))
    lines!(ax2, n[seln], off .+ real.(ψn[seln, i]); color=colors[i], linewidth=2)
    lines!(ax2, n[seln], off .+ imag.(ψn[seln, i]); color=colors[i], linewidth=2, linestyle=:dash)
end
hideydecorations!(ax2; label=false)

ax3 = Axis(fig[1, 3]; xlabel="flux Φ_ext / Φ₀", ylabel="E₀, E₁ (GHz)")
for i in 1:2
    lines!(ax3, f, getindex.(Es, i); color=colors[i], linewidth=2)
    scatter!(ax3, [0.5], [E[i]]; color=colors[i], markersize=10)
end
save(joinpath(figdir, "fluxonium_half_flux.png"), fig); nothing # hide
```

![A fluxonium at half flux. The left panel shows the double-well potential and its two lowest states in phase, the middle panel the same states in charge, and the right panel the two levels against flux.](fluxonium_half_flux.png)

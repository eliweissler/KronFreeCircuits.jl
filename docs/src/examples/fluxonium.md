# Fluxonium flux sweep

A fluxonium's mode is extended, so it goes on a `PhaseGrid`.
This page sweeps the external flux over one flux quantum, reads transition matrix elements from extra ports, and then uses [`derivatives`](@ref) for the flux sensitivity of the qubit frequency.
The parameters are those of the [Wavefunctions](../manual/wavefunctions.md) page.

## Spectrum and matrix elements

In this spec the flux enters as `E_L φ_ext φ`, so the inductive well is centred at `φ = −φ_ext`.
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
xf = xs[1:6:end]                                   # 17 points, also centred on π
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

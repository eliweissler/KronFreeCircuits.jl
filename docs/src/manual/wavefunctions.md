# Wavefunctions

`phase_wavefunction` and `charge_wavefunction` return the kept states of a leaf as function values in the phase or the charge representation.
The convention is `⟨φ|n⟩ = e^{inφ}/√2π`, the one the port operators already use (`e^{ikφ}|n⟩ = |n+k⟩`, `n = -i∂_φ`).

## One mode

Here is a fluxonium on a phase grid, and the same fluxonium in a Fock basis.

```@example wf
using KronFreeCircuits, CairoMakie
CairoMakie.activate!(type="png") # hide
figdir = mkpath(joinpath(pkgdir(KronFreeCircuits), "docs", "build", "manual")) # hide

spec = load_spec("fluxonium.json")
θ = (E_J=8.9, E_C=2.5, E_L=0.5, varphi_ext=2.0)

leaf = Node([:phi_1 => PhaseGrid(-10π, 10π, 601)]; keep=lowest(5))
sys = materialize(leaf, spec, θ)
φ, ψ = phase_wavefunction(sys)          # ψ[:, i] = ψ_i(φ) on the grid, Δφ Σ|ψ|² = 1
n, ψn = charge_wavefunction(sys)        # ψn[:, i] = ψ̃_i(n) at n_k = 2πk/(NΔφ), Δn Σ|ψ̃|² = 1

fock = Node([:phi_1 => FockBasis(200; phi_zpf=(2 * 2.5 / 0.5)^0.25)]; keep=lowest(5))
sysF = materialize(fock, spec, θ)
_, ψF = phase_wavefunction(sysF, φ)     # a Fock basis has no grid: pass the points
_, ψnF = charge_wavefunction(sysF, n)
maximum(abs, ψF .- ψ), maximum(abs, ψnF .- ψn)
```

The two agree to the accuracy of the discretization.

### A fluxonium at half flux

At half a flux quantum the fluxonium's potential is a symmetric double well.
Its two lowest states are the even and odd combinations of the two wells' ground states.
Both spread over the two wells in phase, and in charge `|0⟩` is even and `|1⟩` odd.
The spec leaves out the flux-only constant `E_L φ_ext²/2`, so we add it back to put the levels on the potential.
The states are shown in the coordinate `x = φ + φ_ext`, where the wells sit at `±x₀`.

```@example wf
θ = (E_J=8.9, E_C=2.5, E_L=0.5, varphi_ext=π)
leaf = Node([:phi_1 => PhaseGrid(-15π, 15π, 901)]; keep=lowest(2))
sys = materialize(leaf, spec, θ)
level(sys, θ) = energies(sys) .+ θ.E_L * θ.varphi_ext^2 / 2

E = level(sys, θ)
φ, ψ = phase_wavefunction(sys)
n, ψn = charge_wavefunction(sys)
x = φ .+ θ.varphi_ext                                    # ψ(x) = ψ(φ), and ψ̃_x(n) = e^{-inφ_ext} ψ̃(n)
ψ, ψn = complex.(ψ), cis.(-n .* θ.varphi_ext) .* ψn

# Global phases: the largest value real and positive (in charge, the largest with n ≤ 0).
phasefix(v, keep=trues(length(v))) = v .* (c = v[argmax(ifelse.(keep, abs.(v), -1.0))]; conj(c) / abs(c))
ψ = reduce(hcat, phasefix(ψ[:, i]) for i in 1:2)
ψn = reduce(hcat, phasefix(ψn[:, i], n .<= 0) for i in 1:2)

# The two levels near half flux; the dot marks the operating point.
f = range(0.44, 0.56, 49)
Es = map(f) do fi
    θf = merge(θ, (varphi_ext=2π * fi,))
    level(materialize(leaf, spec, θf), θf)
end
E
```

The potential is gray, `|0⟩` blue and `|1⟩` orange.
In charge, dashed lines are imaginary parts.

```@example wf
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

![A fluxonium at half flux, with the double-well potential with its two lowest states in phase, the same states in charge, and the two levels against flux with a sweet spot at half flux](fluxonium_half_flux.png)

Both functions also take a basis and a vector or a matrix of column states, `phase_wavefunction(basis, V)`, and a leaf of a larger tree, `phase_wavefunction(sys, node)`.

## Several modes

On a leaf with several modes you get a `NamedTuple` of grids and an array with one axis per mode, states last.
`charge=` (or `phase=`) switches named modes to the other representation.

Here is a zero-pi qubit's `(θ, φ)` leaf, inside a tree that also holds its decoupled `ζ` mode.

```@example wf
spec = load_spec("zero_pi.json")
θ = (E_J=10.0, E_L=0.04, E_CJ=20.0, E_CS=0.5, varphi_ext=2π * 0.23, n_g=0.1)
leaf = Node([:theta => ChargeBasis(6), :phi => PhaseGrid(-10π, 10π, 151)]; solver=Dense(), keep=lowest(4))
zeta = Node([:zeta => FockBasis(10; phi_zpf=2.0)]; keep=lowest(2))
sys = materialize(Node([leaf, zeta]; keep=lowest(4)), spec, θ)
grids, ψ = phase_wavefunction(sys, leaf)             # θ on 13 phases, φ on 151
size(ψ)
```

```@example wf
grids, ψ = phase_wavefunction(sys, leaf; charge=:theta)   # θ in charge (-6..6), φ in phase
grids.theta, (grids.phi[2] - grids.phi[1]) * sum(abs2, ψ[:, :, 1])   # weight 1 per charge, Δφ per phase point
```

Normalization is the product of the one-mode rules below.
Only leaves are supported.
A branch state on the full product grid is usually too large to hold.
[A soft zero-pi qubit](@ref) plots these two-dimensional wavefunctions, evaluated on a fine θ grid.

## Grids and normalization

The values are on the basis's own grid, so nothing is interpolated or oversampled.

| basis | phase | charge |
|:------|:------|:-------|
| `ChargeBasis(ncut)`, `N = 2ncut + 1` | `ψ(φ_j) = (1/√2π) Σ_n c_n e^{inφ_j}` on `φ_j = -π + 2πj/N`, the grid of `PeriodicGrid(N)` | `c_n` |
| `PeriodicGrid(N)`, `Δ = 2π/N` | `v_j/√Δ` on its grid | `c_ℓ = (√2π/N) Σ_j ψ(φ_j) e^{-iℓφ_j}`, integer `ℓ` |
| `PhaseGrid(a, b, N)`, spacing `Δ` | `v_j/√Δ` on its grid | `ψ̃(n_k) = (Δ/√2π) Σ_j ψ(φ_j) e^{-i n_k φ_j}`, `n_k = 2πk/(NΔ)` |
| `FockBasis(N; phi_zpf)` | `Σ_m c_m h_m(φ; φ_zpf)` at the points passed | `Σ_m c_m (-i)^m h_m(n; n_zpf)`, `n_zpf = 1/(2φ_zpf)` |

`h_m(x; s) = (2π s²)^{-1/4} (2^m m!)^{-1/2} H_m(x/(√2 s)) e^{-x²/(4s²)}` is the oscillator function, and `ℓ` and `k` run over `-(N-1)/2..(N-1)/2` for odd `N` and `-N/2..N/2-1` for even `N`.
The grid sums are one fast Fourier transform.

The transforms have a few limits.

- The charge resolution of a `PhaseGrid` is fixed by its window, `Δn = 2π/(NΔ)` over `|n| ≤ π/Δ`, about `0.1` for the grid above.
  A finer charge grid needs a wider phase window.
- A `PhaseGrid` holds both endpoints, so the transform's period is `NΔ`, one step more than `b - a`.
- The charges of an even-`N` `PeriodicGrid` are not those of a `ChargeBasis`, which always has an odd dimension.
- A grid basis discretizes `n` by finite differences, so the result is the state's representation in charge, not an eigenvector of the Hamiltonian written in a charge basis.

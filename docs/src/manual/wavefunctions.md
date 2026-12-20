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
_, ψF = phase_wavefunction(sysF, φ)     # a Fock basis has no grid, so pass the points
_, ψnF = charge_wavefunction(sysF, n)
maximum(abs, ψF .- ψ), maximum(abs, ψnF .- ψn)
```

The two agree to the accuracy of the discretization.

[Fluxonium flux sweep](@ref) draws these states in a double well at half flux.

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

The charge resolution of a `PhaseGrid` is fixed by its window, `Δn = 2π/(NΔ)` over `|n| ≤ π/Δ`, about `0.1` for the grid above.
A finer charge grid needs a wider phase window.
The transforms have a few other limits, listed on [Limitations and pitfalls](@ref).

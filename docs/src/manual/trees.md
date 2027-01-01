# Trees and truncation

A tree says how to split a circuit into pieces, how to solve each piece, and how many of its states to pass up.

## Nodes

A [`Node`](@ref) has children, each a `mode => basis` pair, another `Node`, or a [`GivenSystem`](@ref).
Its product basis has one axis per child.

- A **leaf** has only `mode => basis` children.
  Its product basis is the tensor product of its mode bases, so a leaf with two modes diagonalizes both modes together.
- A **branch** has at least one node child.
  Its product basis is the tensor product of its children's kept states.

Each mode can appear only once in the tree, and every mode that appears in a Hamiltonian term must be in it.
`materialize(root, spec, θ)` solves the tree bottom-up and returns a `System`.
Results are read at the root by default, or at any node by passing it.
Displaying a node or a `System` prints its tree, and the `name` keyword labels a node there.

```@example trees
using KronFreeCircuits

spec = load_spec("two_transmons.json")
θ = (E_J1=30.0, E_C1=1.2, n_g1=0.25, E_J2=25.0, E_C2=1.0, n_g2=0.0, g=0.3)
q1 = Node([:phi_1 => ChargeBasis(30)]; keep=lowest(6), ports=[(:phi_1, nport())], name="qubit 1")
q2 = Node([:phi_2 => ChargeBasis(30)]; keep=lowest(6), name="qubit 2")
root = Node([q1, q2]; keep=lowest(12), name="root")
sys = materialize(root, spec, θ)
```

```@example trees
energies(sys, q1)                       # q1's kept energies
```

```@example trees
size(eigenvectors(sys)), size(eigenvectors(sys, q1))   # the root keeps 12 of 36 product states, q1 keeps 6 of 61 charges
```

The spec's scalar constant is added once, at the root, so the `energies` of child nodes exclude it.

### Leaf bases

Each mode of a leaf gets one of these bases.

| basis | for | holds |
|:------|:----|:------|
| `ChargeBasis(ncut)` | a compact mode | the charges `-ncut..ncut` |
| `PhaseGrid(a, b, N; order=8)` | an extended mode | `N` points on `[a, b]`, finite-difference stencils of order 2 to 8 |
| `PeriodicGrid(N; order=8, sectors=1)` | a compact mode with a non-standard potential | `N` points on `[-π, π)` |
| `FockBasis(N; phi_zpf)` | a harmonic or weakly anharmonic mode | the `N` lowest oscillator states of zero-point width `phi_zpf` |

A `PhaseGrid` must be wide enough for every kept state.
`materialize` warns when a kept state has weight at the grid's edges, so widen the grid until the warning goes away.
`suggest_bases(spec, θ)` proposes a basis for each mode from its zero-point width and junction energies.

#### Periodic phase grid

`PeriodicGrid` discretizes a compact mode on the circle, with finite-difference stencils that wrap around.
Use it when the potential isn't a single cos φ, such as a cos 2φ element, higher harmonics, or a measured periodic potential given as a Fourier series.
For a plain cos φ the charge basis is better.
The offset charge enters through the coefficients of the charging term, as on every basis, so the grid itself has no parameters.
`N` must be divisible by every harmonic of a cosine on the mode, and by `sectors`.

```julia
spec = load_spec("../cos2phi.json")                  # 4 E_C (n - n_g)^2 - E_2 cos 2φ - E_1 cos φ, mode phi
θ = (E_C=1.0, n_g=0.3, E_1=0.5, E_2=10.0)
sys = materialize(Node([:phi => PeriodicGrid(128)]; keep=lowest(8), ports=[(:phi, nport())]), spec, θ)
port(sys, :phi, nport())                             # the charge n in the kept eigenbasis (8 × 8, complex)
```

A gate drive `n_g → n_g + n_g^{AC}(t)` on a single mode adds `-8 E_C n_g^{AC}(t) n̂`, so the kept `nport()` matrix is the drive operator.
The grid's charge operator is imaginary, so a node whose `n_g` is a parameter runs in complex arithmetic (see [Real arithmetic](real_arithmetic.md)).

## Computing and keeping

`compute` is how many of the lowest eigenpairs the solver finds (by default all of them, which only `Dense` can do).
`keep` is the rule that chooses the kept states among them.

| rule | keeps |
|:-----|:------|
| `lowest(k)` | the `k` lowest computed states |
| `indices(list)` | the states at the given indices, in the given order |
| `within(window; max=0)` | the states within `window` (energy units of the spec) of the node's lowest, and at most `max` of them when `max` is positive |
| `connected(core, (mode, port), thresh)` | `core` and every state reachable from it through matrix elements of `port` above `thresh`, to closure |
| `follow(reference=nothing; minoverlap=0.5)` | one state per reference state, by overlap, for adiabatic following in a sweep |

`within` truncates by energy rather than count, so dense spectra keep more states.
It warns if `compute` is too small to close the window.
This keeps the states of `q1` within 40 GHz of its ground state.

```@example trees
q1w = Node([:phi_1 => ChargeBasis(30)]; compute=12, keep=within(40.0))
sysw = materialize(Node([q1w, q2]; keep=lowest(12)), spec, θ)
energies(sysw, q1w) .- energies(sysw, q1w)[1]
```

`connected` keeps the states a drive or a coupling reaches from a core, such as the states that `n` connects to the two lowest with matrix elements above `1e-3`.

```julia
Node([:phi_1 => ChargeBasis(30)]; compute=12, keep=connected([1, 2], (:phi_1, nport()), 1e-3))
```

## Ports

A port is an operator on one mode, such as `nport()` (charge), `n2port()`, `phiport()`, `phi2port()`, `expiphi(k)` (`e^{ikφ}`), `cosphi(k)` (`cos(kφ)`), `sinphi(k)` (`sin(kφ)`) and `exp2pin(k)` (`e^{2πikn}`).
As drives, `cosphi()` and `sinphi()` serve a flux pulse on a SQUID (see [A flux pulse on a SQUID](@ref)).
A node forms, in its kept eigenbasis, the ports its parent needs to build its Hamiltonian.
`ports=[(mode, port), ...]` asks for more.
`port(sys, mode, p)` reads one at the root and `port(sys, mode, p, node)` at a node.

```@example trees
round.(abs.(port(sys, :phi_1, nport(), q1)); digits=3)
```

A term with two or more factors inside one child and others outside it, such as a cosine of several modes, uses a joint port of that child, formed before truncation.
Read one with `port(sys, [(:phi_1, expiphi(1)), (:phi_4, expiphi(-1))], node)`.
`port_operator(sys, key, node)` returns a port as a matrix-free operator on a node's product basis.

## Phases

By default each kept state's global phase makes one of its largest amplitudes real and positive (see [`Node`](@ref)).
In a sweep, `phase = :follow` instead aligns each state with the previous solution, which keeps signs continuous.

## Bare-state bookkeeping

These functions relate dressed and bare states.
`decompose` expands one dressed state in its children's kept states, and `dressed_index` finds the dressed state closest to a bare label.
`bare_labels` lists the labels of all product states, and `bare_overlaps` gives the weight of each of them in every dressed state.

```@example trees
bare_labels(sys, root)[1:4]
```

A bare label names a dressed state only while that state is mostly one product state.
On a resonance two product states mix equally, and `dressed_index` warns when the best overlap falls below 0.5.
A sweep that reads states by label should skip a small window around each resonance, as [Qubit and resonator](@ref) and [Two tunable transmons](@ref) do.

## Given subsystems

A subsystem diagonalized elsewhere, such as a resonator or an scqubits export, enters as a `GivenSystem`.
You supply its energies and its operators in that eigenbasis, and all its states are kept.
Coupling terms name its mode and one of its port kinds.
Pass them to `materialize` as `extra_terms`.

```@example trees
using LinearAlgebra
spec = load_spec("transmon.json")                             # mode phi_1
θ = (E_J=30.0, E_C=1.2, n_g=0.25)
a = diagm(1 => sqrt.(1.0:4.0))                                # resonator annihilation operator, 5 levels
res = GivenSystem(:res; energies=6.0 .* (0:4), operators=Dict(:x => a + a'))
qubit = Node([:phi_1 => ChargeBasis(30)]; keep=lowest(6))
root = Node([qubit, res]; keep=lowest(12))
coupling = [Term(Coefficient(0.05), [Factor(:phi_1, nport()), Factor(:res, Port(:x, 0))])]      # 0.05 n (a + a†)
sys = materialize(root, spec, θ; extra_terms=coupling)
energies(sys)[1:4] .- energies(sys)[1]
```

The energies you supply must not include the constant of the spec they came from.
For a subsystem solved with this package, pass `energies(sys) .- real(sys.constant(sys.θ))`.
A term whose factors all lie on the given mode (a drive or a Stark shift) is applied at its parent through the given operators.

## Sweeps and warm starts

`materialize(root, spec, θ; previous=sys)` reuses a previous solution at nearby parameters.
Only `LOBPCG` nodes start from it, which includes an `Auto()` branch above 1000 states.
They begin with their previous kept vectors, or cold when the node's dimensions changed.
With any solver, `previous` also feeds the `follow` rule and the `:follow` phase convention.

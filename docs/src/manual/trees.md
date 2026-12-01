# Trees and truncation

A tree says how to split a circuit into pieces, how to solve each piece, and how many of its states to pass up.

## Nodes

A [`Node`](@ref) has children, each a `mode => basis` pair, another `Node`, or a [`GivenSystem`](@ref).
Its product basis has one axis per child.

- A **leaf** has only `mode => basis` children. Its product basis is the tensor product of its mode bases, so a leaf with two modes diagonalizes both modes together.
- A **branch** has at least one node child. Its product basis is the tensor product of its children's kept states.

Each mode can appear only once in the tree, and every mode that appears in a Hamiltonian term must be in it.
`materialize(root, spec, θ)` solves the tree bottom-up and returns a `System`.
Results are read at the root by default, or at any node by passing it.

```@example trees
using KronFreeCircuits

spec = load_spec("two_transmons.json")
θ = (E_J1=30.0, E_C1=1.2, n_g1=0.25, E_J2=25.0, E_C2=1.0, n_g2=0.0, g=0.3)
q1 = Node([:phi_1 => ChargeBasis(30)]; keep=lowest(6), ports=[(:phi_1, nport())])
q2 = Node([:phi_2 => ChargeBasis(30)]; keep=lowest(6))
root = Node([q1, q2]; keep=lowest(12))
sys = materialize(root, spec, θ)
energies(sys, q1)                       # q1's kept energies
```

```@example trees
size(eigenvectors(sys)), size(eigenvectors(sys, q1))   # root: 36 product states × 12 kept; q1: 61 charges × 6 kept
```

The spec's scalar constant is added once, at the root, so the `energies` of child nodes exclude it.

## Computing and keeping

`compute` is how many of the lowest eigenpairs the solver finds (by default all of them, which only `Dense` can do).
`keep` is the rule that chooses the kept states among them.

| rule | keeps |
|:-----|:------|
| `lowest(k)` | the `k` lowest computed states |
| `indices(list)` | the states at the given indices, in the given order |
| `within(window; max=0)` | the states within `window` (energy units of the spec) of the node's lowest, at most `max` of them |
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

A port is an operator on one mode, such as `nport()` (charge), `n2port()`, `phiport()`, `phi2port()`, `expiphi(k)` (`e^{ikφ}`) and `exp2pin(k)` (`e^{2πikn}`).
A node forms, in its kept eigenbasis, the ports its parent needs to build its Hamiltonian.
`ports=[(mode, port), ...]` asks for more.
`port(sys, mode, p)` reads one at the root and `port(sys, mode, p, node)` at a node.

```@example trees
round.(abs.(port(sys, :phi_1, nport(), q1)); digits=3)
```

A term whose factors all live in one child, such as a cosine of several modes, uses a joint port formed before truncation.
Read one with `port(sys, [(:phi_1, expiphi(1)), (:phi_4, expiphi(-1))], node)`.
`port_operator(sys, key, node)` returns a port as a matrix-free operator on a node's product basis.

## Phases

By default each kept state's phase makes its full-space amplitude real and positive at one point.
At a leaf that point is its largest entry with nonnegative coordinates, and at a branch the joint peak of its dominant product component.
`phase = :follow` instead aligns each state with the previous solution of a sweep.

## Bare-state bookkeeping

Four functions relate dressed and bare states.
`decompose` expands one dressed state in its children's kept states, `dressed_index` finds the dressed state closest to a bare label, and `bare_labels` and `bare_overlaps` do the same for all states at once.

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
top = Node([qubit, res]; keep=lowest(12))
coupling = [Term(Coefficient(0.05), [Factor(:phi_1, nport()), Factor(:res, Port(:x, 0))])]      # 0.05 n (a + a†)
sys = materialize(top, spec, θ; extra_terms=coupling)
energies(sys)[1:4] .- energies(sys)[1]
```

Don't include the spec constant in its energies, since `materialize` adds it once at the root.
For a `GivenSystem` built from a `System`, use `energies(sys) .- real(sys.constant(sys.θ))`.
A term whose factors all lie on the given mode (a drive or a Stark shift) is applied at its parent through the given operators.

## Sweeps and warm starts

`materialize(root, spec, θ; previous=sys)` reuses a previous solution at nearby parameters.
Each `LOBPCG` node, including any `Auto()` branch, starts from its previous kept vectors.
A node whose dimensions changed starts cold.
`previous` also feeds the `follow` rule and the `:follow` phase convention.

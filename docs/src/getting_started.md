# Getting started

The examples load specs that [`circuit-quantization`](https://github.com/eliweissler/circuit-quantization) wrote for a few test circuits.
[Building circuits](manual/circuits.md) shows how to write your own.
The specs ship in the package's `test/fixtures/generated`, so run the examples from there.

```julia
cd(joinpath(pkgdir(KronFreeCircuits), "test", "fixtures", "generated"))
```

## One transmon

![A transmon, a junction J with capacitance C_J in parallel with a shunt capacitor Cs from node 1 to ground](assets/circuits/transmon.svg)

A transmon is a junction `J`, with capacitance `C_J`, shunted by `Cs` from node 1 to ground.
Only the total `C_J + Cs` enters, through the charging energy `E_C`.
The spec lists the modes and the parameters you must supply.

```@example start
using KronFreeCircuits

spec = load_spec("transmon.json")
spec.modes, spec.parameters
```

There is one compact mode, `phi_1`, the phase across the junction.
A single leaf solves it.
The leaf gives the mode a basis, says how many eigenstates to keep, and names the operators (ports) to form in the kept eigenbasis, here the charge `n` and `e^{iφ}`.

```@example start
leaf = Node([:phi_1 => ChargeBasis(30)]; keep=lowest(6), ports=[(:phi_1, nport()), (:phi_1, expiphi(1))])
θ = (E_J=30.0, E_C=1.2, n_g=0.25)
sys = materialize(leaf, spec, θ)
energies(sys)
```

`ChargeBasis(30)` holds the charges `-30..30`, and `materialize` solves the tree at `θ`, in GHz.
Ports come back as matrices on the kept states.

```@example start
n = port(sys, :phi_1, nport())
round.(abs.(n); digits=3)
```

The diagonal of `cos φ = (e^{iφ} + e^{-iφ})/2` is `⟨cos φ⟩` in each kept state.
It is closest to 1 in the ground state, which is the most localized in the cosine well.

```@example start
using LinearAlgebra
E = port(sys, :phi_1, expiphi(1))
cosφ = (E + E') / 2
round.(real.(diag(cosφ)); digits=3)
```

## Two coupled transmons

![Two transmons, junctions J1 and J2 shunted by Cs1 and Cs2 to ground, coupled by the capacitor Cc between nodes 1 and 2](assets/circuits/two_transmons.svg)

The coupling capacitor `Cc` puts `g` off the diagonal of the charging matrix, `[E_C1 g/8; g/8 E_C2]`, which couples the transmons through `g n_1 n_2`.
The tree has one leaf per transmon and a root that couples them.
Each leaf keeps 8 states, so the root diagonalizes a 64-dimensional product space.

```@example start
spec = load_spec("two_transmons.json")
θ = (E_J1=30.0, E_C1=1.2, n_g1=0.25, E_J2=25.0, E_C2=1.0, n_g2=0.0, g=0.3)

transmon(i) = Node([Symbol("phi_$i") => ChargeBasis(30)]; keep=lowest(8))
root = Node([transmon(1), transmon(2)]; keep=lowest(20), ports=[(:phi_1, nport())])
sys = materialize(root, spec, θ)
energies(sys)[1:6] .- energies(sys)[1]
```

The ports a parent needs to couple its children are added to the children automatically, so `ports=` only names the ones you want to read.
Every node defaults to `Auto()`, which picks dense diagonalization for nodes this small (see [Solvers](manual/solvers.md)).

### Reading states

`decompose` expands a dressed state in products of the children's kept states, largest weight first.

```@example start
decompose(sys, root, 2)
```

Functions take Julia indices from 1, with one exception.
`dressed_state_string` counts from 0, in its argument and in its labels, as a paper would.
So `dressed_state_string(sys, 1)` writes the state that `decompose(sys, root, 2)` expands.

```@example start
println(dressed_state_string(sys, 1))   # the same state as decompose(sys, root, 2)
println(dressed_state_string(sys, 2))
```

`dressed_index` goes the other way.
Given a bare label, such as `(2, 1)` for the first transmon excited and the second in its ground state, it returns the dressed state that overlaps it most.

```@example start
dressed_index(sys, root, (2, 1)), dressed_index(sys, root, (1, 2))
```

Pass a node to read its own results.

```@example start
energies(sys, root.children[1]) .- energies(sys, root.children[1])[1]
```

Next, [Trees and truncation](manual/trees.md) covers other selection rules and given subsystems such as a resonator, and [A soft zero-pi qubit](@ref) solves a published three-mode device.
[Time evolution of two transmons](@ref) drives these two transmons in time with QuantumToolbox.

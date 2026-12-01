# Saving and loading

`save_system` writes a solved `System` to a JLD2 file, and `load_system` reads it back, ready for `energies`, `port`, derivatives and time evolution.
`load_metadata`, `system_nodes` and `load_node` read parts of a file without loading the whole system.

```@example save
using KronFreeCircuits
spec = load_spec("two_transmons.json")
θ = (E_J1=30.0, E_C1=1.2, n_g1=0.25, E_J2=25.0, E_C2=1.0, n_g2=0.0, g=0.3)
leaf(i) = Node([Symbol("phi_$i") => ChargeBasis(20)]; keep=lowest(6))
sys = materialize(Node([leaf(1), leaf(2)]; keep=lowest(10)), spec, θ)

path = joinpath(mktempdir(), "two_transmons.jld2")
save_system(path, sys; metadata=(note="g = 0.3",))
sys2 = load_system(path)
energies(sys2) == energies(sys), load_metadata(path)
```

## The file

The file is plain HDF5 (numbers, strings and arrays only), so h5py can read it without Julia (see below).

```julia
save_system("kite.jld2", sys; metadata=(note="optimum",))   # retained=false drops the retained eigenvectors
system_nodes("kite.jld2")                                   # positions of the solved nodes: [[], [1], [2], ...]
load_node("kite.jld2", [1])                                 # (; energies, kept, vectors, dims, ports, solver, custom, on) of one node
```

!!! details "File layout"
    ```
    format                  "KronFreeCircuits.System"
    format_version          1
    package_version         e.g. "0.1.0"
    saved_without_retained  true; present only when saved with retained=false
    metadata/<key>          your notes (numbers, Bool, String, or arrays of them)
    spec                    the spec as JSON text (spec_json); absent for a system built without a spec
    constant, constant_deps the constant term as a coefficient string and its parameter names; present only
                            when terms/from_spec is false
    terms/from_spec         true: the terms are rebuilt from `spec`, and `terms/*` holds only the extra terms
    terms/coefficients      one coefficient string per stored term
    terms/deps/<i>          parameter names of coefficient i
    terms/factor_term       one entry per factor: its term index
    terms/factors/{modes,kinds,ks}
                            one entry per factor: its mode, port kind and port k
    theta/names             parameter names
    theta/values/<i>        the parameter point, one tagged value each
    root/                   the root node (below)
    augmented/count         number of augmented children
    augmented/<i>/          node_path (child indices from the root), solved/ (a node group), basis, terms/ (as
                            above), theta/, report/labels, report/taken, report/dropped
    ```

    A node group (`root`, `<node>/children/<i>`, `augmented/<i>/solved`) holds these.

    ```
    kind                    "node" or "given" (a GivenSystem)
    eltype                  "Float64" or "ComplexF64"
    dims, energies, vectors, kept, peak_component, peak_amplitudes
    ports/count             ports/<i>/{modes,kinds,ks} (one entry each) and ports/<i>/matrix
    joint_ports/count       joint_ports/<i>/{modes,kinds,ks} (the factor list) and joint_ports/<i>/matrix
    retained/energies, unkept, complete, followed
    retained/vectors        absent when nothing was retained, or when saved with retained=false
    settings/solver, settings/keep      a struct: `type`, then `fields/<field>`; the solver also has
                                        `custom` (true for a user-defined solver)
    settings/solver_used    the solver that ran, when it differs from settings/solver (what `Auto` picked)
    settings/{compute,phase,arithmetic,retain}   tagged values
    settings/ports/{modes,kinds,ks}     the node's port list
    children/count          children/<i> is a node group, or a leaf:
                            kind "leaf", mode, basis (a struct)
    ```

    A `given` node has no children.
    It has instead `settings/mode`, `settings/given_energies`, `settings/operator_names` and `settings/operators/<name>`.

    A struct is `<name>/type` (a solver, selection rule or basis name such as `"Lanczos"`) and `<name>/fields/<field>`, one tagged value per field.
    A tagged value is `<name>/kind` plus `<name>/value`.
    The kinds are `int`, `float`, `bool`, `string`, `ints`, `floats`, `strings`, `matrix_real`, `matrix_complex`, `symbol` (stored as a string), `nothing` (no value), `port` (`value` is the port kind, plus `k`), `modeport` (`mode`, `port_kind`, `k`), `arraytype` (the array type's name) and `unsaved` (a custom solver's setting of none of these kinds, with its type as `value`).
    The saved device is at `settings/solver/fields/on/value`, and callbacks are stored as `nothing`.

## Behaviour

- **Coefficients** are stored as strings in the spec grammar, plus `Complex(re, im)` and `Rational(num, den)` literals.
  `save_system` refuses a coefficient that would not parse back identically.
- **Spec-built systems** store the spec and only the terms added to it afterwards.
- **`retained=false`** drops the retained eigenvectors.
  Derivatives of the loaded system then take slower paths and agree with the original to solver tolerance.
- **Callbacks** are not saved.
  A loaded solver's callback is `nothing`.
- **Device.** `load_system(path; on=Array)` sets the device of every solver that has one.
  The saved device is only recorded, and [`load_node`](@ref) returns it.
- **Custom solvers** are saved by name and settings, so the file loads without the solver's code.
  Results, ports and derivatives work, and only a new solve fails.
  Pass `solvers=[MySolver]` to `load_system` to get the solver back.
- **Versions.** The format is version 1.
  Newer packages will keep reading it, and an unknown version is an error.

## Reading with h5py

```python
import h5py

h5py.get_config().complex_names = ("re", "im")      # complex arrays are stored as (re, im) compounds
with h5py.File("kite.jld2", "r") as f:
    E = f["root/energies"][()]                       # eigenvalues
    V = f["root/vectors"][()]                        # transposed: Julia is column-major, so V[j] is eigenvector j
    kind = f["root/kind"][()].decode()               # strings come back as bytes
    n_leaves = f["root/children/count"][()]
    # Bool comes back as uint8
    complete = bool(f["root/retained/complete"][()])
```

# Building circuits

A circuit reaches this package as a `Spec`, which holds its modes, its parameters and the coefficient matrices of
`H = 4 (n - n_g)ᵀ E_C (n - n_g) + ½ φᵀ E_L φ + flux_linear ⋅ φ - Σ E_k cos(ω_k ⋅ φ + offset_k) + constant`.
Each entry is a function of the parameters.
[circuit-quantization](https://github.com/eliweissler/circuit-quantization) derives it from a lumped-element circuit.
You hand it over either as a spec file or, through PythonCall, directly in a Julia session.

## Spec files

circuit-quantization's `save_spec` writes a `kronfree-spec` version 1 file. Its [exporting page](https://circuit-quantization.readthedocs.io/en/latest/exporting.html) gives the Hamiltonian the file holds and lists its main fields.

```python
from circuit_quantization.io import save_spec
save_spec(res, "my_circuit.json")   # res: a quantization result
```

`load_spec` reads the file.

```@example circuits
using KronFreeCircuits
spec = load_spec("fluxonium.json")
spec.modes
```

Each mode is compact (`:c`, a charge-like island), extended (`:e`) or harmonic (`:h`, decoupled from junctions).
The parameters are the names `θ` must supply to [`materialize`](@ref).

```@example circuits
spec.parameters
```

`substitute` replaces parameters by numbers or expressions, and `save_spec` / `spec_json` write a spec back out.
`numeric_spec` builds a `Spec` of constants from plain arrays, without Python.

## Mode bases

Each mode of a leaf gets one of these bases.

| basis | for | holds |
|:------|:----|:------|
| `ChargeBasis(ncut)` | a compact mode | the charges `-ncut..ncut` |
| `PhaseGrid(a, b, N; order=8)` | an extended mode | `N` points on `[a, b]`, finite-difference stencils of order 2 to 8 |
| `PeriodicGrid(N; order=8, sectors=1)` | a compact mode with a non-standard potential | `N` points on `[-π, π)` |
| `FockBasis(N; phi_zpf)` | a harmonic or weakly anharmonic mode | the `N` lowest oscillator states of zero-point width `phi_zpf` |

A `PhaseGrid` must be wide enough for every kept state.
`materialize` warns when a kept state has weight at the grid's edges, so widen the grid until the warning goes away.
`suggest_bases(spec; ...)` proposes a basis for each mode from its zero-point width and junction energies.

### Periodic phase grid

`PeriodicGrid` discretizes a compact mode on the circle, with finite-difference stencils that wrap around.
Use it when the potential isn't a single cos φ, such as a cos 2φ element, higher harmonics, or a measured periodic potential given as a Fourier series.
For a plain cos φ the charge basis is better.
The offset charge enters through the coefficients of the charging term, as on every basis, so the grid itself has no parameters.
`N` must be divisible by every harmonic of a cosine on the mode, and by `sectors`.

```julia
spec = load_spec("cos2phi.json")                     # 4 E_C (n - n_g)^2 - E_2 cos 2φ - E_1 cos φ, mode phi
θ = (E_C=1.0, n_g=0.3, E_1=0.5, E_2=10.0)
sys = materialize(Node([:phi => PeriodicGrid(128)]; keep=lowest(8), ports=[(:phi, nport())]), spec, θ)
port(sys, :phi, nport())                             # the charge n in the kept eigenbasis (8 × 8, complex)
```

A gate drive `n_g → n_g + n_g^{AC}(t)` on a single mode adds `-8 E_C n_g^{AC}(t) n̂`, so the kept `nport()` matrix is the drive operator.
This gauge makes the grid operators complex (see [Real arithmetic](real_arithmetic.md)).
At `n_g = ½` it also leaves the sweet-spot doublets degenerate only to discretization error, `O(Δ^order)`.

## Defining circuits from Julia

You can also skip the spec file and call circuit-quantization from Julia through [PythonCall](https://github.com/JuliaPy/PythonCall.jl).
`Spec(res)` then turns the quantization result into a `Spec` in memory.
The interface is a package extension that loads with PythonCall.
It installs no Python packages, so install circuit-quantization (0.1.0 or later, Python ≥ 3.11) into a virtual environment and point PythonCall at it before loading.

```bash
python3 -m venv ~/.venvs/cq && ~/.venvs/cq/bin/python -m pip install "circuit-quantization>=0.1.0"
export JULIA_CONDAPKG_BACKEND=Null                        # use an existing Python, do not let CondaPkg make one
export JULIA_PYTHONCALL_EXE=~/.venvs/cq/bin/python        # the Python that has circuit-quantization installed
```

This session defines the KITE (the cos 2φ transmon of circuit-quantization's [KITE example](https://circuit-quantization.readthedocs.io/en/latest/examples/kite.html), with a junction asymmetry `epsilon`), builds its spec in two frames and writes a run record.

```julia
using KronFreeCircuits, PythonCall

cq = circuit_quantization()                                   # the Python module, imported once
sympy = pyimport("sympy")

E_J, E_CJ, E_CS, E_L = sympy.symbols("E_J E_CJ E_CS E_L"; positive=true)
eps, delta = sympy.Symbol("epsilon"; real=true), sympy.Symbol("delta"; real=true)
L(E) = cq.ghz_to_henry(E)
C(E) = cq.ghz_to_farad(E)
circuit = cq.Circuit(pylist([
    cq.Branch("L1", 1, 2; L=L(2 * E_L)),
    cq.Branch("L2", 1, 3; L=L(2 * E_L)),
    cq.Branch("CS", 1, 6; C=C(E_CS)),
    cq.Branch("J1", 2, 4; C=C(E_CJ) * (1 + eps), EJ=E_J * (1 + eps)),
    cq.Branch("J2", 3, 5; C=C(E_CJ) * (1 - eps), EJ=E_J * (1 - eps)),
    cq.Branch("L3", 5, 6; L=L(2 * E_L)),
    cq.Branch("L4", 4, 6; L=L(2 * E_L)),
]); ground=6)
cycles = pydict(Dict("kite" => pydict(Dict("L1" => 1, "J1" => 1, "L4" => 1, "L2" => -1, "J2" => -1, "L3" => -1)),
                     "cb" => pydict(Dict("CS" => 1, "L1" => -1, "J1" => -1, "L4" => -1))))
fluxes = pydict(Dict("kite" => cq.phase_to_weber(sympy.pi + delta), "cb" => cq.phase_to_weber(0)))
loops = cq.Loops.from_branch_dict(circuit, cycles, fluxes)
q, h = sympy.Rational(1, 4), sympy.Rational(1, 2)
shares = pydict(Dict("kite" => pydict(Dict("L1" => q, "L4" => q, "L2" => -q, "L3" => -q, "CS" => h)),
                     "cb" => pydict(Dict("CS" => 1))))
B = cq.B_from_shares(circuit, loops, shares)
Z = sympy.Matrix(pylist([pylist(r) for r in ([1, 0, 0, 0, 0], [1, -h, h, 1, 0], [1, -h, -h, 0, 1],
                                             [0, h, -h, 1, 0], [0, h, h, 0, 1])]))
res = cq.quantize(circuit, loops, Z, pytuple(("c", "e", "e", "fz", "fz")); B)   # modes varphi_1 (c), varphi_2, varphi_3 (e)

spec = Spec(res)                                              # symbolic parameters, in memory

θ = (E_J=16.83, E_CJ=4.82, E_CS=0.072, E_L=1.27, epsilon=0.03, delta=0.0, n_g1=0.0)
S = [1.0 0.2354 0.2306; 0.0 0.6962 0.7339; 0.0 -0.5719 0.629]   # the paper's optimum frame, φ = S φ′

qc = QuantizedCircuit(res; values=θ)                          # evaluated once, for many frames
spec_S = Spec(qc, S)                                          # numeric, in the frame S
spec_Ssym = Spec(res; frame=S)                                # symbolic, in the frame S

save_record("kite_optimum.json", spec_S; circuit=res, frame=S, values=θ, metadata=(note="KITE at the optimum frame",))
rec = load_record("kite_optimum.json")                        # (; result, spec, frame, values, zero_rtol, zero_atol)
```

### Changing frames

`Spec` can rewrite a circuit in new coordinates `φ = S φ′` in two ways.
`S` must be an admissible change of variables (see [`Spec`](@ref)).

`Spec(res; frame=S)` keeps the parameters symbolic and returns exactly what `load_spec` reads from the corresponding file.
It takes about a second, which suits a frame fixed once before a parameter sweep.

`QuantizedCircuit(res; values=θ)` evaluates the circuit once, after which `Spec(qc, S)` gives a numeric spec in about 0.13 ms.
Use it inside a loop that optimizes the frame.

Offset charges transform as `S_ccᵀ n_g`, with `S_cc` the compact block of `S`.
The new frame reuses the names `n_g1`, `n_g2`, … for the transformed offsets, so `n_g1` in the new frame isn't the old `n_g1`.
`Spec(qc, S)` does this substitution for you.
With `Spec(res; frame=S)` you pass the transformed values yourself.

### Round-off zeroing

A floating-point frame change leaves round-off where there should be zeros, and each would be treated as a coupling.
The numeric constructors zero entries below `zero_rtol` (default `1e-12`) times the matrix scale, for example `Spec(qc, S; zero_rtol=1e-9)`.
On the symbolic route the tolerance goes to circuit-quantization, which zeroes only fully numeric matrices.

### Run records

`save_record` writes everything needed to reproduce a run. That is the solved spec, circuit-quantization's record of the circuit, the frame, values and tolerances, the package version and commit, and your metadata.
By default it first rebuilds the spec from those inputs and refuses a mismatch.
`load_record` reads it back.
See the docstrings for the exact contents.

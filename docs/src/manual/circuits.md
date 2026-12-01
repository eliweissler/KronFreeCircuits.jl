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

This session builds the fluxonium of [Spec files](@ref), a junction `J` and an inductor `L` from node 1 to ground.
The loop they close carries the external flux `varphi_ext`.

```julia
using KronFreeCircuits, PythonCall

cq = circuit_quantization()                                   # the Python module, imported once
sympy = pyimport("sympy")

E_C, E_L, E_J = sympy.symbols("E_C E_L E_J"; positive=true)
varphi_ext = sympy.Symbol("varphi_ext"; real=true)
circuit = cq.Circuit(pylist([
    cq.Branch("J", 1, 0; C=cq.ghz_to_farad(E_C), EJ=E_J),
    cq.Branch("L", 1, 0; L=cq.ghz_to_henry(E_L)),
]); ground=0)
loop = pydict(Dict("L" => pydict(Dict("L" => 1, "J" => -1))))         # the loop L − J, named after L
loops = cq.Loops.from_branch_dict(circuit, loop, pydict(Dict("L" => cq.phase_to_weber(varphi_ext))))
res = cq.quantize(circuit, loops, sympy.eye(1), pytuple(("e",)))     # one extended mode

spec = Spec(res)                                              # the spec, in memory
spec.modes, spec.parameters
```

This is the spec of `fluxonium.json`, except that its mode is named `varphi_1`.
Pass `mode_names=[:phi_1]` to `Spec` to rename it.
From here it goes into a tree like any other spec.

### Changing frames

`Spec` can rewrite a circuit in new coordinates `φ = S φ′` in two ways.
`S` must be an admissible change of variables (see [`Spec`](@ref)).
circuit-quantization's [KITE example](https://circuit-quantization.readthedocs.io/en/latest/examples/kite.html) is a circuit whose levels converge much faster in a rotated frame.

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

`save_record` writes everything needed to reproduce a run.
That is the solved spec, circuit-quantization's record of the circuit, the frame, values and tolerances, the package version and commit, and your metadata.
By default it first rebuilds the spec from those inputs and refuses a mismatch.
`load_record` reads it back.
See the docstrings for the exact contents.

```julia
save_record("fluxonium_record.json", spec; circuit=res, metadata=(note="fluxonium from Julia",))
rec = load_record("fluxonium_record.json")                    # (; result, spec, frame, values, zero_rtol, zero_atol)
```

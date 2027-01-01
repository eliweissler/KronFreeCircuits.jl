# Development

## Tests

```bash
julia --project=. -e 'using Pkg; Pkg.test()'                                   # fast tier, a few minutes
KRONFREE_SLOW_TESTS=1 julia --project=. -e 'using Pkg; Pkg.test()'             # every file
julia --project=. -e 'using Pkg; Pkg.test(test_args=["test_bo.jl"])'           # only the named files
```

`KRONFREE_SLOW_TESTS=1` adds three things to `Pkg.test()`.
- The files listed as `SLOW_FILES` in `test/runtests.jl`, such as the solver, end-to-end, iterative-derivative and KITE tests.
- Two testsets inside those files that compare real with complex arithmetic.
- The two files that reproduce reference results, listed as `REFERENCE_FILES`.
  One compares two coupled zero-pi qubits with scqubits, and the other repeats a published Born–Oppenheimer reduction of the zero-pi.

Run the slow tier before merging.
A run of named files skips those two testsets unless `KRONFREE_SLOW_TESTS=1` is also set.
The fast tier also checks that nothing under `src/` loads PythonCall.

Five more tiers have their own environments under `test/` and are never run by `Pkg.test()`.
Instantiate each, then run its `runtests.jl`.

| tier | environment | needs |
|---|---|---|
| Python interface | `test/python` | circuit-quantization 0.1.0 or later, and the Python environment of [Defining circuits from Julia](@ref) |
| ChainRules and Zygote, the `rrule` and `frule` of `spectrum` | `test/chainrules` | |
| ITensorMPS, `Experimental.dmrg_levels` and `Experimental.tree_mpo` | `test/itensormps` | |
| QuantumToolbox, with more cases under `KRONFREE_SLOW_TESTS=1` | `test/quantumtoolbox` | |
| CUDA | `test/cuda` | a CUDA device |

Set the two environment variables for the Python tier's `Pkg.instantiate()` too.
Without them, precompiling the extension can make CondaPkg install a Python of its own.

```bash
JULIA_CONDAPKG_BACKEND=Null JULIA_PYTHONCALL_EXE=~/.venvs/cq/bin/python julia --project=test/python -e 'using Pkg; Pkg.instantiate()'
JULIA_CONDAPKG_BACKEND=Null JULIA_PYTHONCALL_EXE=~/.venvs/cq/bin/python julia --project=test/python test/python/runtests.jl
julia --project=test/chainrules -e 'using Pkg; Pkg.instantiate()'
julia --project=test/chainrules test/chainrules/runtests.jl
julia --project=test/itensormps -e 'using Pkg; Pkg.instantiate()'
julia --project=test/itensormps test/itensormps/runtests.jl
julia --project=test/quantumtoolbox -e 'using Pkg; Pkg.instantiate()'
julia --project=test/quantumtoolbox test/quantumtoolbox/runtests.jl
julia --project=test/cuda -e 'using Pkg; Pkg.instantiate()'
julia --project=test/cuda test/cuda/runtests.jl
```

On every push to `main` and every pull request, CI runs the fast tier (on Julia 1.11, the latest release, and the lowest compatible dependency versions) and the ChainRules, ITensorMPS and QuantumToolbox tiers.
It runs the slow tier weekly.
The Python and CUDA tiers need circuit-quantization or a GPU, so they run locally.

## Test fixtures

The tests use hand-written specs in `test/fixtures`.
`test/test_generated_specs.jl` cross-checks them against the specs circuit-quantization generates from the same lumped circuits, committed in `test/fixtures/generated/`, and asserts the documented convention differences.
The documentation's examples use the generated specs too.
`test/fixtures/generate_specs.py` regenerates them.
Run it with circuit-quantization's Python environment, and only when regenerating, since Python is not a test dependency.

## Building this documentation

```bash
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

The examples run with the working directory set to `test/fixtures/generated`.
The site is in `docs/build`.
The `Documentation` workflow builds it on every push to `main` and every pull request, and deploys `main` and each release to GitHub Pages.
Circuit figures are drawn by circuit-quantization's `draw_circuit_diagram` from `docs/draw_circuits.py`, with node positions placed by hand.

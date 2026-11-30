# KITE fixtures

The KITE (cos 2φ transmon) of `test/python/kite.jl`, in three frames.

- `published.json`, `normal.json`, `optimum.json`: the numeric spec `Spec(QuantizedCircuit(res; values=θ), S)` of each frame.
- `meanfield_reference.json`: per frame, the reference calculation's grid, its 33 mean-field runs and its wells.
- `optimum_symbolic.json`: the symbolic spec in the optimum frame, written by `test/python/generate_kite_symbolic.jl`.

The first four were written on 2026-11-10 by `test/python/generate_kite_fixtures.jl`, with circuit-quantization at commit
`c8c8714` (recorded as `_circuit_quantization` in `meanfield_reference.json`).
That generator was removed when this package moved to circuit-quantization 0.1.0, which no longer has the
`product_state` module the reference calculation ran; the generator is in this repository's history up to commit
`e39ab2d`, and `product_state` is in circuit-quantization's history up to commit `f34b611`.
The fixtures are kept as committed and are not regenerated.

The reference is the Python prototype `circuit_quantization.product_state`, run with the settings that produced
Figure 8(b): `default_bases(h, charge_cutoff=16, max_points=120, extent_scale=1.5)`, no adaptive growth, and
`_scf(h, bases, 1e-11, 300, _initial(h, start))` from 33 starts: the compact mode at 0 or π and each extended mode at
0, π/2, π or -π/2, plus the delocalized start.
The distinct solutions are the runs sorted by energy (stable), each kept when its ⟨φ⟩ or its cosine expectations `X`
differ by more than 1e-3 from every solution kept before it; the wells are the distinct solutions below the lowest
plus 0.5 GHz, at most four.
The levels of a mode in a well are the three lowest eigenvalues of `_mode_hamiltonian` at the well's expectations.
Each well also records those expectations, `ex` of `_scf`: ⟨n⟩ and ⟨φ⟩ of every mode, and for each cosine the
expectation `X` of its factor exp(i omega[j] φ_j) on every mode j, as real and imaginary parts (1 where omega[j] = 0).

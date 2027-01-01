# Master equation right-hand side

`rhs_timing.jl` measures the milliseconds per call of the operators of `drive_liouvillian` applied to a density, on the host and on the GPU.
One call is what `mesolve` asks for per right-hand side, `L.data(w, v, v, p, t)` on `v = vec(ρ)`, which updates the drive coefficients at `t` and applies the operator.
Each case is warmed up with three calls and then timed at times spread over the gate, with the GPU synchronized after every call.
The repeats fill about `--budget` seconds (3 by default, at least 15 and at most 1000 calls), and the script reports their median and minimum.
The floor of 15 calls sets the cost of the slowest case, the 96 local operators on the host at about 0.6 s per call, so a full run of every case on both devices takes about 2 minutes besides compilation.

`hermiticity.jl` measures how far a solution drifts from a Hermitian density at `mesolve`'s default tolerances, in the dressed and the bare basis.
It is a measurement for the project owner and has no target.
It raises `maxiters` to 10⁸ and otherwise solves as `mesolve` does.
It prints two counts of right-hand-side calls per solve.
`calls` is the solver's own count of function evaluations, `stats.nf` of the ODE solution, from the problem that QuantumToolbox's `mesolveProblem` builds and `SciMLBase.solve` solves as `mesolve` does.
`coefficient` counts the calls of the first drive's coefficient function, which the operator evaluates once per call.
The two agree in every row of the smoke run.
In the rows with a callback that makes the state Hermitian after every step, the drift is the largest anti-Hermitian norm removed by a projection, since the final state is Hermitian by construction.
Those rows take more calls because DP5 recomputes its first stage after a step whose state the callback changed.
The variant `tables` gives the dressed basis the same noise model as the bare per-child tables, as the 20 rank-one operators of the tables rotated into the dressed basis, and `dressed_table` is the dressed secular model, a different one.
The package's one-time `[ Info:` reminder of the order of `to_lab` and `to_dressed` appears once in the output and is not a warning.

## Cases

| case | basis | model | noise |
|---|---|---|---|
| `dressed_tables` | dressed | the zero-pi X gate at K = 300, the spike's ranked levels | the paper's decay and dephasing as rate tables |
| `dressed_cops10`, `dressed_cops50` | dressed | the X gate at K = 60, the lowest levels | 10 or 50 dense random collapse operators |
| `bare_none` | bare | the packet's two qubits, 24 states each, N = 576 | none, the commutator alone |
| `bare_tables` | bare | the same | the packet's local noise as per-child tables |
| `bare_local4` | bare | the same | four local collapse operators, one decay and one dephasing matrix per qubit, a cost example and not the noise model of the tables |
| `bare_local_equiv` | bare | the same | the noise of `bare_tables` with every rank-one table entry as its own local operator, 96 of them |

Both models come from a `GivenSystem` (one for the X gate, one per qubit for the packet) under a root that keeps every state, so the dressed and the bare bases are those of the study's arrays.
Every case has one drive, the study's pulse.
`--smoke` shrinks every case to check the script (K = 40, K = 20 with 2 and 5 operators, 6 states per qubit).

Besides the cases the script prints three figures at N = 576 per device.
The extra cost of the tables over the call without noise, as a fraction of it.
It is a difference of two medians, and when it is not larger than the sum of the two spreads between median and minimum it is printed as within scatter, with the percentage, the difference and the scatter beside it.
The whole call with the same noise as 96 local operators against the whole call with the tables, and the same ratio for the noise parts alone where the tables cost more than 2 % of the commutator.
The cost of the four local operators over the commutator, flagged in the same way.
On the GPU the call with the tables is checked against 5.1 ms, three times the 1.7 ms of the matrix-free spike in the zero-pi study.

## Inputs

The input files are not in the repository, and neither is the study that makes them.
The models are read from two files of plain Julia arrays, `xgate_inputs.jls` and `cz_inputs.jls`.
They are made once from the zero-pi study's `drive_liouvillian_gate/gate_inputs.jls`, `paper_dephasing_theta.csv`, `cz_error_budget/bare/bare_noise_T30.npz` and `bare_inputs.npz` by `convert_inputs.jl` of the study's `library_checks/` folder, which needs NPZ.
`--inputs DIR` (or the environment variable `ME_BENCH_INPUTS`) names the folder that holds them.

## Running

From the repository root, in the QuantumToolbox test environment, which has QuantumToolbox, CUDA, cuTENSOR and JSON3.

```bash
julia --project=test/quantumtoolbox -t 8 bench/master_equation/rhs_timing.jl --inputs DIR --out results.json
julia --project=test/quantumtoolbox -t 8 bench/master_equation/hermiticity.jl --out hermiticity.json
```

| option | meaning | default |
|---|---|---|
| `--inputs DIR` | the folder with the two input files | `ME_BENCH_INPUTS` |
| `--cases a,b` | the cases to run | all |
| `--devices cpu,gpu` | the devices to run them on | both |
| `--smoke` | small sizes | off |
| `--budget S` | seconds of timed calls per case | 3 |
| `--blas N` | BLAS threads on the host (the GPU runs use one) | 8 |
| `--kernels K` | `reference` or `fast`, the `kernels` of the bare cases (the dressed cases ignore it) | `reference` |
| `--out FILE` | the JSON file of the results | `results/<host>-<date>/rhs_timing.json` here |

The JSON file holds the run's identity (commit, host, threads, devices) and for every case and device the median and minimum milliseconds per call and the number of calls.
`results/` is not tracked.

## Baseline against an older checkout

The dressed table path must stay within 5 % of commit d43e7d5 (the former `master-equation` branch).
That commit has the dressed tables but neither `c_ops` nor `basis=:bare`, so only `dressed_tables` runs there.
It has no `KronFreeCircuits.TimeEvolution` module either, so copy the script and delete `KronFreeCircuits.TimeEvolution` from the `using` line of the copy.
Run the copy in the older checkout's own QuantumToolbox test environment, whose `[sources]` entry loads the package from that checkout.
The older checkout is only read.
Below `OLD_CHECKOUT` is the path of the older checkout and `COPY` that of the script.

```bash
cd OLD_CHECKOUT
julia --project=test/quantumtoolbox -t 8 COPY \
    --inputs DIR --cases dressed_tables --budget 10 --out baseline.json
```

The header of the run prints the package path and commit it loaded, d43e7d5 for that baseline.
Compare it with the same command in this checkout, from fresh processes, several of each.

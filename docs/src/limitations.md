# Limitations and pitfalls

KronFreeCircuits is pre-alpha research code, and this page collects what to watch for.
Items marked **No error** run normally and return wrong or misleading numbers, so read them before relying on a result.
The rest are limits, things that are not supported yet or that throw an error.
Features whose interface may still change are on [Experimental](experimental.md).

## Name clashes

- QuantumToolbox exports `Lanczos` and `spectrum` too.
  After loading both packages, write `KronFreeCircuits.Lanczos()` and `KronFreeCircuits.spectrum`.
- ITensorMPS exports `energies` too.
  Import it as `using KronFreeCircuits: energies` next to ITensorMPS.

## Time evolution

This package's functions for time evolution come with `using KronFreeCircuits.TimeEvolution`.
They used to come with `using KronFreeCircuits` alone, so older code needs this line too.

- **No error.** In an interaction frame `e_ops` are evaluated on the rotated state, so only populations of the frame's basis states come out right.
  For other observables solve with `frame=:lab`, or convert the saved states with `to_lab` and call `expect`.
- **No error.** A frame belongs to the basis it was built in.
  To take a bare solution to the dressed basis, call `to_lab` first and `to_dressed` second, since the other order gives wrong amplitudes.
- **No error.** Pair saved states with `sol.times_states`, not `sol.times`.
  With `e_ops`, QuantumToolbox saves only the final state unless you pass `saveat=tlist`.
- **No error.** Frame phases count from `t = 0`.
  A solve in an interaction frame that starts at `t0 ≠ 0` needs its initial state rotated as `to_lab(frame, ψ0, -t0)`.
- **No error.** The bare product state `(i, j)` is `tensor(child 2 state j, child 1 state i)` in QuantumToolbox's terms.
  A `tensor` written in the order of the children has the right size and the wrong content, so build states with `qt_ket`.
- **No error.** States are numbered in kept order, which is energy order only with `lowest`.
  With a rule such as `indices`, the first `n` states need not be the `n` lowest.
- **No error.** Collapse operators given to `mesolve` are not rotated into the interaction frame.
  With `mesolve(L, ρ0, tlist, c_ops)` they also come on top of the dissipators already in `L`.
  Give them to `drive_liouvillian`, or use QuantumToolbox's own route with a lab-frame dressed `H`.
- **No error.** Per-child rate tables in the bare basis are local noise, a different model from dressed tables even without coupling.
  Without coupling the two agree on populations only, since a local jump carries the other subsystems' coherences along and a dressed jump does not.
  With coupling the populations differ too.
- **No error.** `drive_liouvillian` objects assume a Hermitian density and do not check.
  To build a channel or a process matrix, evolve Hermitian inputs and combine them, rather than evolving `|i⟩⟨j|`.
  [`logical_channel`](@ref) does this for you, and [`evolve_states`](@ref) refuses a density that is not Hermitian.
- **No error.** QuantumToolbox's two-time correlation functions and spectra evolve `A ρ`, which is not Hermitian, and return wrong numbers with these objects.
  Use a lab-frame dressed `H` from `drive_hamiltonian` with dense collapse operators, which works up to a few tens of levels.
- **No error.** On a child node that keeps fewer states than its children's product, the dressed solve is the truncated model and the bare solve is not, so they drift apart as the drive reaches the dropped states.
  A `qt_ket` label there can return a poor match, and `dressed_index` warns when the overlap is below one half.
- **No error, sometimes.** One object used by two tasks at once usually throws an `ArgumentError`.
  Two tasks that take turns, one updating the object's time while the other applies it, are not caught.
  Give each task its own `copy(L)`, and give a threaded `mcsolve` dense observables and collapse operators or run it with `ensemblealg=EnsembleSerial()`.
- **No error.** A solver can step over a pulse that follows an idle time, and a solve of your own notices it only with the callback of [`skipped_pulse_check`](@ref).
  The functions that solve for you throw an error, except for a pulse shorter than about a ten thousandth of the evolution (see [Short pulses and idle times](@ref)).
- **No error.** A flux pulse can need many more kept states than the circuit at rest, and only `evolution_gradient` and `optimize_pulse` warn about it.
  Check the saved states of any other solve with [`top_population`](@ref) (see [Enough kept states for a flux pulse](@ref)).
- **No error.** `evolution_gradient` holds the coefficients of the drives fixed.
  Where a coefficient contains a circuit parameter, its part of the derivative is added by hand.
  The same goes for the rates in `jumps` and `dephasing`.
  [`optimize_pulse`](@ref) with `circuit` adds the part of the coefficients by itself, from the form in which each drive is given.
- **No error.** The rates of `evolution_gradient` count to first order by default, which is good for a gate close to its target.
  It warns when they add more than 0.1 to the loss, but it cannot tell how far the gate is from its target.
  With `noise=:master` the rates count in full.
- **No error.** The errors of `evolution_gradient` at a given `reltol` and `abstol` are absolute and do not shrink with the loss or with the gradient.
  A very small loss, or the small gradient near an optimum, can therefore be off by a large part of itself at the defaults, so compare two tolerances there.
- **No error.** The solvers of `evolution_gradient` stop at the knots and edges of a [`WaveformPulse`](@ref) or a [`TonePulse`](@ref) that is given as the drive.
  A function of yours that calls such a pulse adds no stops, and the errors can then be much larger at the same tolerance, above all for a `WaveformPulse`.
  The drives that `optimize_pulse` returns keep their stops.
- **No error.** [`optimize_pulse`](@ref) returns a minimum near its start, and nothing says whether another start leads to a better one.
  BFGS may also stall on a waveform with hundreds of parameters.
- **No error.** An optimized pulse fits the model it was optimized in, with its kept states and, by default, its noise to first order.
  Its `check` only repeats the simulation at a tighter tolerance, so check the rest as in [Checking the pulse](@ref).
- **No error.** When a node keeps every state, there are as many dressed states as product states, and a start state in the wrong basis fits [`evolution_gradient`](@ref) by its size.
  With `basis=:bare` there is a warning when `ψ0` could be a dressed state.
  In the dressed basis there is none, neither for a ket nor for a density on the product states given as `[ρ0]`.
  [`gate_loss`](@ref) makes the right start states itself.
- **No error.** In a run of `optimize_pulse` with `circuit`, levels can cross while the circuit moves, and a label or a start state may then stand for another state.
  The warning about this compares only the final circuit with the given one, and only the states that a label or `ψ0` names.
- **No error.** The rates in `jumps` and `dephasing` keep their numbers while `optimize_pulse` moves the circuit, although the decay of a real device would change with it.
- **No error.** `optimize_pulse` does not check the slopes that your `penalty` returns.
  With wrong slopes the loss stays right and the search gets worse, so compare them with a difference once.
- **No error.** The gradient of [`evolution_gradient`](@ref) converges later than the fidelity when a node drops states, so compare gradients at two numbers of kept states.
- The lab frame needs tighter `reltol` and `abstol` than the interaction frame for the same accuracy.
- Only the root and its direct children can be evolved.
- Not supported yet
  - `mesolve` with a bare Hamiltonian and a density
  - forming the matrix of a bare Hamiltonian or a Liouvillian
  - dividing by a bare Hamiltonian, a dressed interaction-frame Hamiltonian or a Liouvillian, as `L \ x` or `ldiv!` do, which throws an error
  - a driven Hamiltonian as an observable
  - rate tables from one basis in the other
  - `kernels=:fast` in the dressed basis
  - `evolution_gradient` and `optimize_pulse` in the bare basis with noise of either kind or with circuit parameters, which throws an error
  - the lab frame of a dressed Hamiltonian on a GPU, which throws an error and names `frame=:interaction` instead
- `sesolve_map` has not been tested on a GPU.

## Eigensolvers

- **No error.** `ChebyshevFilter`, the default for large coupled leaves, has no completeness check and can miss a state.
  Keep `tol ≤ 1e-6` and the default `extra`, and use `ShiftInvert()` or `Dense()` when a missed state would matter.
- **No error.** `Lanczos()` can return too few copies of an exactly degenerate level.
  Use `Dense()` or a block solver for degenerate levels.
- **No error.** `LOBPCG(guard=0)` drops the columns that guard against a missed lower state.
- By default `ShiftInvert()` raises an error on exactly degenerate levels rather than miss one.
  Use `Dense()` or `ChebyshevFilter()` on such a leaf.
- **No error.** `ShiftInvert(certify=false)` skips the completeness check and can undercount a degenerate level.
- `LOBPCG()` works poorly on phase-grid leaves, whose diagonal it relies on.
- `Dense()` warns above about 10 000 states.

## Trees, bases and labels

- **No error.** The spec's constant is added once at the root, so the energies of child nodes exclude it.
- **No error.** A `GivenSystem`'s energies must leave out the spec's constant.
  For one built from a `System`, use `energies(sys) .- real(sys.constant(sys.θ))`.
- A `PhaseGrid` must hold every kept state.
  `materialize` warns when a kept state reaches the grid's edges, so widen the grid until the warning goes away.
- **No error.** A leaf that keeps every state of its `PhaseGrid` is warned about only when its lowest state reaches the edges, since the highest ones always do.
  Repeat the calculation on a wider grid to check the states in between.
- A bare label names a dressed state only while that state is mostly one product state.
  `dressed_index` warns below an overlap of one half, so a sweep that reads states by label should skip a small window around each resonance.
- On a `PeriodicGrid` at `n_g = ½`, the sweet-spot doublets are degenerate only to discretization error.
- A circuit that is complex by structure stays complex even at parameters where it is real, such as a charge-basis SQUID at zero flux.

## Circuits and frames

- **No error.** After a frame change, the names `n_g1`, `n_g2`, … refer to the transformed offsets.
  `Spec(qc, S)` substitutes them, and with `Spec(res; frame=S)` you pass the transformed values yourself.
- **No error.** A floating-point frame change leaves round-off where zeros belong, and each entry would become a coupling.
  The numeric constructors zero entries below `zero_rtol`, so raise it if a frame leaves larger round-off.

## Derivatives and gradients

- **No error.** Derivatives are of the calculation as performed, with the kept states, bases, frame, solvers, arithmetic and phase convention held fixed.
- **No error.** For second derivatives use `derivatives(...; order=2)`, not the ChainRules rule differentiated twice.
- **No error.** With retention, the rotation inside an exactly degenerate pair of kept states can differ from the one without it.
- Kept states that mix strongly over `scale` form a near-degenerate block whose Taylor expansion is not trusted, so read their levels with `block_levels`.
  Exactly degenerate coupled states give `NaN` derivatives and a warning.
- Not supported yet
  - nodes phased by `phase=:follow` with `previous`
  - `GivenSystem` children unless `given_independent=true`
  - third order
  - derivatives with respect to the frame or the bases
  - reverse mode

## Wavefunction transforms

- A grid basis discretizes `n` by finite differences, so its charge wavefunction is the state's charge representation, not an eigenvector of the Hamiltonian in a charge basis.
- The charge resolution of a `PhaseGrid` is fixed by its window.
  A finer charge grid needs a wider phase window.
- A `PhaseGrid` holds both endpoints, so its transform's period is one step more than `b - a`.
- The charges of an even-`N` `PeriodicGrid` are not those of a `ChargeBasis`.
- Only leaves are supported, since a branch state on the full product grid is usually too large to hold.

## Saved files

- Callbacks are not saved, and a loaded solver's callback is `nothing`.
- A custom solver is saved by name and settings.
  Results and derivatives load without its code, and a new solve needs `load_system(path; solvers=[MySolver])`.

## Experimental features

- **No error.** Pass the same bare solves to `mean_field_solutions` and to `augment`, since the solutions' states are coordinates on that solve.
- Mean field acts one level deep, among the children of one node, and mean-field and augmented nodes run in complex arithmetic.
- Derivatives hold an augmented child's basis fixed and do not differentiate through the mean-field bases.
  `KronFreeCircuits.operator(sys, node)` throws for an augmented node.
- Born–Oppenheimer promotion rejects a charge coupling between slow and fast modes, and it uses one surface at a time, the lowest by default, with no derivative couplings.

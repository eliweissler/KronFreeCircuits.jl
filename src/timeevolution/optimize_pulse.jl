const _OPTIMIZE_HINT = "load QuantumToolbox and OptimizationOptimJL to use optimize_pulse (`using QuantumToolbox, OptimizationOptimJL`)"

"""
    optimize_pulse(gate_loss(target, labels), sys, drives, node=root; max_amplitude, circuit=nothing, penalty=nothing,
                   free=(:cosine, :sine, :frequencies), bounds=(;), logarithm=true, solver=nothing, maxiters=200,
                   maxtime=nothing, callback=nothing, reltol=1e-8, abstol=reltol/10, alg=Vern7(), kwargs...)
    optimize_pulse(loss, sys, drives, ψ0, node=root; max_amplitude, kwargs...)
        -> (; pulses, drives, circuit, sys, value, start_value, check, history, retcode, solution)

Change the pulses in `drives`, and the circuit too if asked for, so that the loss gets small, with the gradient of
[`evolution_gradient`](@ref) and a solver of Optimization.jl. The defaults are a quick start. They find a minimum near
the start and not the best pulse there is, so a good gate may take several starts.

The first form is for a gate and takes a [`gate_loss`](@ref). The second form takes a loss of your own and its start
states `ψ0`, both as in [`evolution_gradient`](@ref). With `noise=:master` a vector of densities takes the place of `ψ0`.
A run may call the loss twice for one pulse, once for its value and once more for the gradient, and both calls must give
the same answer.

```julia
using KronFreeCircuits, KronFreeCircuits.TimeEvolution, QuantumToolbox, OptimizationOptimJL

pulse = TonePulse(25.0; frequencies=[0.5, 7.0], cosine=[0.3, 0.3])
rough = optimize_pulse(loss, sys, [(:phi_1, nport()) => pulse]; max_amplitude=0.8)

full = WaveformPulse(rough.pulses[1], 25.0; band=(0, 10))            # then the whole waveform, with decay
fine = optimize_pulse(loss, sys, [(:phi_1, nport()) => full]; max_amplitude=0.8, jumps=R)
```

`drives` is a vector with one entry per port.
- `port => pulse` is a [`TonePulse`](@ref) or a [`WaveformPulse`](@ref) that moves.
- `port => (pulse, (x, θ) -> value)` drives the port with a function of the value `x` of the pulse and of the circuit
  parameters `θ`, which are `sys.θ` or those of the circuit that is tried. A flux pulse on an inductor is
  `(pulse, (x, θ) -> θ.E_L * x)`. ForwardDiff takes the derivative along `x`. The gradient resolves tones up to four
  times the highest one of the pulse. A map with sharper structure, such as a kink, a clip or a sine that the pulse drives
  through more than two periods, needs `shortest_feature`.
- `port => f` with a function `f(p, t)` stays fixed, and so does `port => (f, (x, θ) -> value)`.
- The same pulse object under several ports is one pulse. Two pulses with equal numbers are two.

At least one drive must be a pulse, and all pulses must have the same length. The gate ends with them.

What moves
- `free` names the parameters of a `TonePulse` that move. A name from its `shape`, such as `:sigma`, may be among them
  and then needs an entry in `bounds`. A `WaveformPulse` always moves with all its coefficients. An empty tuple keeps a
  pulse of either kind fixed.
- `max_amplitude` limits `|pulse(t)|` at all times, in the units of the pulse and before the map of its drive. The
  penalty of the amplitude, which is added to the loss, keeps the limit, so a start above it is allowed. The result can
  still pass the limit a little, and by more if the loss stays large. Above 1% there is a warning. A pulse that is held
  fixed gets the warning and no penalty of the amplitude.
- `bounds` gives limits by name, as in `bounds=(frequencies=(-0.05, 0.05), sigma=(2.0, 8.0))`. The limits of
  `:frequencies` count from the start value of each tone, in GHz. All others are absolute, so `sigma` stays between 2
  and 8 ns here. An entry holds for every tone. A frequency without an entry has no limit.
- A start value outside its bounds throws an error. One closer to a limit than 1% of the range is moved in to there,
  since it could not leave the limit otherwise. A free `ramp` or `sigma` needs a lower limit above zero.
- With several different pulses, `max_amplitude`, `free` and `bounds` may each be a vector with one entry per pulse, in
  the order in which the pulses appear in `drives`.

The circuit
- `circuit` frees parameters of the circuit within limits, as in `circuit=(E_C=(0.8, 2.0), E_L=(0.4, 1.4))`. They start
  from `sys.θ`, and one closer to a limit than 1% of the range is moved in to there. `free=()` keeps the pulses and tunes
  the circuit to them.
- Every drive must then say how it depends on the circuit, as `port => (pulse, (x, θ) -> θ.E_L * x)` does. Write
  `port => (pulse, (x, θ) -> x)` for one that does not depend on it. The same goes for a fixed drive `port => (f, map)`.
  ForwardDiff takes the derivatives along `θ` too. `node` must form the port of every drive (its `ports` keyword).
- Each circuit that is tried is solved from scratch, with the solvers, grids and truncation of the tree in `sys`, so
  these must be good enough within all of the limits. The tree may not hold augmented children, a [`GivenSystem`](@ref),
  a custom solver that is missing after [`load_system`](@ref), or nodes that took their states or their phases from a
  `previous` solution. The basis must be the dressed one.
- `on` is for the evolution alone. Each circuit and its derivatives are solved where the solver of each node runs. A large
  leaf of two or more modes gains when its `Node` in the tree of `sys` has `solver=Auto(on=CuArray)`, also when the
  evolution stays on the host.
- The rates in `jumps` and `dephasing` stay the numbers that were given. They do not follow the circuit, and they count
  the kept states.
- The labels of a [`gate_loss`](@ref) are assigned again at each circuit. An integer label and `ψ0` count the kept states,
  so where two levels cross they go over to another state. A product label counts the kept states of the children. It
  goes over too when two levels cross inside a child. The loss jumps there, and it can get small for another gate than
  the one you meant.
- There is a warning when a label or a state in `ψ0` is another state in the final circuit than in `sys`, or when a state
  that is not kept could be closer to it. Keep more states to see which it is. The ways out are limits that leave the
  crossing out, product labels, or `keep=follow(eigenvectors(sys, node))` for the node where the levels cross.
- With rates there is also a warning when a label is still the same state but has another number now, since the rates then
  belong to other states. Set limits that leave the crossing out, or start a second run from the result with the rates in
  the new order.
- Both warnings compare the final circuit with `sys` and look only at the states of the labels or of `ψ0`. They do not see
  a crossing that the run came back from, or a state that no label and no `ψ0` names, not even if it has a rate.
- The states of a complex node, such as a transmon with a charge offset on a `PeriodicGrid`, have arbitrary
  phases, and each circuit sets them anew. The loss of a gate such as a Hadamard sees them and can jump by a little from
  one circuit to the next. A run warns at its start when this can happen. A `correction` in the [`gate_loss`](@ref) that
  takes out the relative phases avoids it, if the gate allows one. In a real node only the sign of a state can flip, and
  there is no warning.
- A small change of a level can need a new pulse, since a shift `δ` of a transition turns its phase by `2π δ T` during the
  gate. The circuit therefore moves slowly for long gates.

Your `penalty`
- `penalty` holds a property of the circuit, such as the frequency of a qubit, while the pulse and the circuit move. It is
  a function of the [`Derivatives`](@ref) of each circuit that is tried, along the names in `circuit`. It returns a value
  and the slopes of this value, one for each of these names in any order. It must give the same answer for the same
  circuit, whatever was called before. One that changes between calls makes the search worse without an error.
- The value is added to the loss, and `logarithm=true` takes the logarithm of the sum. The value must not be negative
  then. Its size next to the loss decides how firmly it holds. With the factor 100 below, a shift by 10 MHz counts as much
  as a loss of 0.01. It should be near zero where it is satisfied, since the solver sees the sum and may stop while the
  loss itself still falls.
- An energy that is counted by its number, as below, goes over to another state where two levels cross. The number
  `dressed_index(D.sys, label)` follows a product label.

```julia
f0 = 0.5                                                             # GHz
function hold(D)
    E = energies(D.sys); d = E[2] - E[1] - f0
    slope(x) = (dE = energies(D, x); 200d * (dE[2] - dE[1]))
    return 100d^2, (E_C=slope(:E_C), E_L=slope(:E_L))
end
r = optimize_pulse(loss, sys, drives; max_amplitude=0.8, circuit=(E_C=(0.8, 2.0), E_L=(0.4, 1.4)), penalty=hold)
hold(derivatives(r.sys; wrt=keys(r.circuit)))                        # your penalty and its slopes at the result
```

The solver
- `logarithm=true` minimizes the logarithm of the loss, which must not be negative then. A loss below 1e-12 counts as
  zero. Pass `logarithm=false` for a loss with another sign.
- `solver` is an algorithm of Optimization.jl. The default is BFGS with a backtracking line search, which stops when
  three steps in a row leave the loss as it is. For solvers other than those of Optim load their package too. A solver
  that needs second derivatives throws an error.
- A solver that uses no gradient, such as `ParticleSwarm()`, needs `bounds` for `:frequencies` as well. The amplitudes
  then stay within `±max_amplitude`, or 1.1 times the start if that is more. Give `bounds` for them if the envelope is a
  function of yours with a peak below one.
- `maxiters`, `maxtime` in seconds and `callback` go to `solve` of Optimization.jl. `callback(state, l)` gets the value
  `l` that the solver sees, which is the logarithm to base 10 of the loss with both penalties, and ends the run when it
  returns `true`. `state.u` holds the changes of the parameters from the start in scaled units.
- `reltol`, `abstol` and `alg` are for the evolution. It stops at the knots of a waveform and at the edges of a pulse of
  tones, also under a map. All other keywords go to [`evolution_gradient`](@ref), such as `jumps`, `dephasing`, `noise`,
  `shortest_feature` and `tstops`. With `basis=:bare` every simulation has all product states of the children and no
  noise. `on=CuArray` runs the simulations on a GPU in either basis.

The result is a named tuple.
- `pulses` has the distinct pulses in the order of `drives`.
- `drives` has these pulses and their maps as plain `port => f` pairs, for [`drive_hamiltonian`](@ref),
  [`drive_liouvillian`](@ref) or `evolution_gradient`. A drive with a map holds the circuit of this result and throws an
  error next to another one, so pass `sys` of the result with it. One without a map is the pulse alone and fits any
  system.
- `circuit` has the final values of the free circuit parameters, and `nothing` without them. `sys` is the final
  [`System`](@ref), which is the one that was given if the circuit did not move.
- `value` is the loss of these pulses and this circuit alone, without the penalty of the amplitude and without your
  `penalty`. The same holds for `start_value`, `check` and `history`. `start_value` is the loss at the start, after any
  move away from a limit. There is a warning when the run finds nothing better than the start.
- `check` is `value` again at a hundred times tighter tolerances. There is a warning when the two differ by more than 10%
  and by more than 1e-8. Run again from the result with a smaller `reltol` then.
- `history` has the loss of every point that the run tried, a pulse with its circuit. The first one is the start.
- `retcode` and `solution` are those of the solver. A stop by the callback or by `maxtime` gives `Failure`, and so does a
  line search that finds nothing better. The pulses are good all the same.

The result is the best point of the run, by the loss with both penalties. An error or an interrupt during the run gives a
warning and not a lost result. Then `retcode` is `Failure`, `check` is `NaN` and `solution` is `nothing`. The best pulse
may then be one whose gradient failed. If only the last check fails, `check` alone is `NaN`. An error at the start is
thrown.

Some things to look at before you trust a pulse
- Repeat the last evolution with more kept states, or with `basis=:bare`. A strong pulse can use more of them than the
  start did. A warning comes when the final pulse reaches the highest quarter of the kept states. During the run a
  similar warning can come up to three times and says that the pulse was only tried.
- The noise of `jumps` and `dephasing` counts to first order in the rates unless you pass `noise=:master`, which takes
  the rates in full and much longer. After a run to first order, check the `value` of the result with
  `evolution_gradient` and `noise=:master`.
- The limit of the amplitude is kept on a grid with at least 400 points and 32 per period of the highest tone at the
  start. The width of an envelope of yours is not known, so a peak narrower than a few hundredths of the pulse can pass
  the limit. The last check for the warning has at least 2000 points and 160 per period of the final pulse.
- A tone at zero frequency with zero `sine` keeps both, since the loss has no slope along them. Start such a tone at a
  small frequency if it should move.

Defined by an extension, so $_OPTIMIZE_HINT.
"""
function optimize_pulse end

# The `value` of `evolution_gradient` from the solve forward in time alone, with the name of a run as the keyword `run`. The method is
# in the QuantumToolbox extension.
function _loss_value end

# `evolution_gradient` with one more argument in front, `nothing` or the name of a run of `optimize_pulse`. In a run `ports` is
# `nothing` unless `wrt` needs it, which saves 7 to 25 % of the time, and each warning comes a few times for all of its pulses together.
# `wrt` may also be the `Derivatives` of `sys`. The methods are in the same extension.
function _loss_gradient end

# The keywords of both, read off the method in the same extension, so that there is one list of them
function _evolution_keywords end

# Refuses a keyword that the function `name` does not have. The error of Julia would name a function inside the package.
function _check_keywords(name, given, known)
    for key in keys(given)
        key in known || throw(ArgumentError("$name has no keyword $key. Its keywords are $(join(known, ", "))"))
    end
end

# A gate loss with the numbers of the kept states as its labels, so that a run looks these up once for each circuit. That method is in
# the same extension. Any other loss stays as it is.
_numbered(loss, sys, node) = loss

# optimize_pulse through Optimization.jl (docstring in src/timeevolution/optimize_pulse.jl).
#
# The solver sees one vector u of scaled changes, zero at the start. A line search asks for the loss at many u and for the
# gradient at few of them, so a point gets the loss alone until its gradient is asked for. The gradient starts from the
# cotangent along each drive, and the chain rule takes that through the map of the drive, the pulse and the scales to u. With free
# circuit parameters, which are the last ones in u, each trial circuit is solved from scratch, so that the loss at a point does not
# depend on the way there. The last one is kept, since most points of a line search and every late gradient come at the same circuit.
module KronFreeCircuitsOptimizationExt

using ForwardDiff: ForwardDiff
using OptimizationOptimJL: OptimizationOptimJL, Optim
using QuantumToolbox: QuantumToolbox, QuantumObject
using KronFreeCircuits: System, Node, Solver, Derivatives, derivatives, materialized, _rematerialize, _check_same_kept, _child_overlap, arithmetic
using KronFreeCircuits.TimeEvolution: TonePulse, WaveformPulse, GateLoss, _loss_value, _loss_gradient, _numbered, _sees_phases, _is_cut,
                                      _parameters, _with_parameters, _pull, _check_keywords, _evolution_keywords
import KronFreeCircuits.TimeEvolution: optimize_pulse, _top_frequency, _edges, _jumps, _knots, _made_for

const OptimizationBase = OptimizationOptimJL.OptimizationBase
const SciMLBase = OptimizationOptimJL.SciMLBase
const Pulse = Union{TonePulse,WaveformPulse}
const Start = Union{QuantumObject,AbstractVector}                          # kets, or densities for noise=:master

const FLOOR = 1e-12                       # in the logarithm of the loss
const LIMIT = 0.998                       # the penalty of the amplitude starts at this part of max_amplitude
const LEAST_GAIN = 1e-6                   # of a run, in the logarithm of the loss or as a part of the loss. Below it there is a warning
const SAME_LOSS = 1e-3                    # between two values of one pulse. With rates they differ by up to 1e-4 of what the noise adds
const EDGE = 0.01                         # a start this near a limit, per range, moves in, since the smooth map has no slope there

optimize_pulse(loss::GateLoss, sys::System, drives, node::Node=sys.root.node; kwargs...) =
    _optimize(loss, sys, drives, (), node; kwargs...)
optimize_pulse(loss, sys::System, drives, ψ0::Start, node::Node=sys.root.node; kwargs...) =
    _optimize(loss, sys, drives, (ψ0,), node; kwargs...)
# with the time that evolution_gradient takes there
optimize_pulse(loss, ::System, drives, ::Real, node...; kwargs...) = _no_time()
optimize_pulse(loss, ::System, drives, ::Start, ::Real, node...; kwargs...) = _no_time()
_no_time() = throw(ArgumentError("optimize_pulse takes no time T, since the gate ends with the pulses. Leave out the time"))

function _optimize(loss, sys, drives, ψ0, node; max_amplitude, circuit=nothing, penalty=nothing, free=(:cosine, :sine, :frequencies),
                   bounds=(;), logarithm=true, solver=nothing, maxiters=200, maxtime=nothing, callback=nothing, reltol=1e-8,
                   abstol=reltol / 10, alg=QuantumToolbox.Vern7(), kwargs...)
    haskey(kwargs, :wrt) && throw(ArgumentError(
        "wrt asks for derivatives that optimize_pulse does not return. Leave it out and call evolution_gradient on the final drives. " *
        "To move circuit parameters give their limits in circuit"))
    _check_keywords("optimize_pulse", kwargs, union(KEYWORDS, setdiff(_evolution_keywords(), [:wrt])))
    penalty === nothing || circuit !== nothing || throw(ArgumentError("penalty holds a property of the circuit, and no parameter of the " *
        "circuit moves here. Give their limits in circuit, or leave penalty out"))
    solver isa Union{Type,Symbol} && throw(ArgumentError("solver must be an algorithm of Optimization.jl and not its name, got " *
        "$(repr(solver)). Pass an instance, as in BFGS()"))
    solver isa Solver && throw(ArgumentError(
        "solver is the optimizer here. An eigensolver belongs to the Node of the tree, as Node(...; solver=...)"))
    solver !== nothing && SciMLBase.requireshessian(solver) && throw(ArgumentError("solver = $(nameof(typeof(solver))) needs second " *
        "derivatives, which optimize_pulse does not have. Take one that needs the gradient at most, such as BFGS() or LBFGS()"))
    gradient = solver === nothing || SciMLBase.requiresgradient(solver)
    boxed = !gradient || SciMLBase.requiresbounds(solver)                  # every parameter then needs limits
    # Optim takes no limits for these two, so the smooth map of a Parameter keeps them
    mapped = !boxed || solver isa Union{Optim.NelderMead,Optim.SimulatedAnnealing}
    moving, parts = _moving(drives, max_amplitude, free, bounds, boxed)
    of_circuit = circuit === nothing ? (;) : _circuit_parameters(circuit, sys, first.(drives), parts, get(kwargs, :basis, :dressed))
    parameters = Parameter[reduce(vcat, [m.parameters for m in moving]); of_circuit...]
    isempty(parameters) && throw(ArgumentError(
        "free is empty, so no pulse can move. Name a parameter in it, or free the circuit with circuit"))
    T = first(moving).start.T
    problem = PulseProblem(loss, sys, ψ0, T, node, first.(drives), parts, moving, mapped, logarithm,
                           (; kwargs..., reltol, abstol, alg), gensym(:run), of_circuit, penalty)
    run = Run(problem); given = problem.latest[]
    u = zeros(length(parameters))
    first_point = _visit!(run, u, gradient)                                # an error here is thrown
    circuit !== nothing && loss isa GateLoss && arithmetic(sys, node) === :complex && _sees_phases(loss) && @warn "optimize_pulse: each " *
        "circuit sets the phases of its states anew, and this gate_loss sees them. So the loss can jump by a little from one circuit to " *
        "the next. If the gate allows it, give the gate_loss a correction that takes out the relative phases"
    for (port, (f, _)) in zip(problem.ports, parts)                        # the pulses are as long as the gate, but a drive that is held may be longer
        _is_cut(f, T) && @warn "optimize_pulse: the drive of $port is held and $(last(_edges(f))) ns long. The gate ends with the pulses " *
            "after $T ns, so the drive is cut there"
    end

    f = (u, _) -> _visit!(run, u, false).objective
    grad = (G, u, _=nothing) -> copyto!(G, _visit!(run, u, true).gradient)
    objective = gradient ? OptimizationBase.OptimizationFunction(f; grad) : OptimizationBase.OptimizationFunction(f)
    box = mapped ? (;) : _box(parameters)
    options = solver === nothing ? _default_options(logarithm) : (;)
    solution, check, stopped = nothing, NaN, Ref(false)
    told = (state, l) -> (stop = callback(state, l); stopped[] = stop === true; stop)
    try
        solution = OptimizationBase.solve(OptimizationBase.OptimizationProblem(objective, u; box...),
                                          solver === nothing ? _default_solver() : solver; maxiters, maxtime,
                                          options..., (callback === nothing ? (;) : (; callback=told))...)
        (; pulses, at) = run.best
        check = _loss_value(at.loss, at.sys, _drives_at(problem, pulses, at.sys.θ), ψ0..., T, node; problem.kwargs...,
                            reltol=reltol / 100, abstol=abstol / 100)
    catch e
        solution === nothing && run.visits == 1 && rethrow()               # the solver itself failed, and nothing is lost
        @warn "optimize_pulse: stopped by an error. The result is the best pulse up to there, without the check at a " *
              "tighter tolerance" exception = (e, catch_backtrace())
    end
    best = run.best
    gain = (first_point.objective - best.objective) / (logarithm ? 1 : abs(first_point.objective))
    solution !== nothing && !stopped[] && !(gain > LEAST_GAIN) && @warn "optimize_pulse: the run ended with retcode " *
        "$(solution.retcode) and nothing better than the start. The start may be an optimum, or the loss may have no slope there " *
        "along the free parameters, as for a pulse that moves nothing. In the second case start from another pulse or free other " *
        "parameters"
    abs(check - best.value) > max(0.1abs(best.value), 1e-8) && @warn "optimize_pulse: the loss is $(best.value), but $check at a " *
        "hundred times tighter tolerance. Run again from the result with a smaller reltol than $reltol"
    for (m, pulse) in zip(moving, best.pulses)
        _warn_peak(pulse, m.amplitude)
    end
    _warn_other_states(problem, given, best.at)
    sys = best.at.sys
    return (; best.pulses, drives=_drives_at(problem, best.pulses, sys.θ), circuit=circuit === nothing ? nothing : sys.θ[keys(circuit)],
            sys, best.value, start_value=first_point.value, check, run.history,
            retcode=solution === nothing ? SciMLBase.ReturnCode.Failure : solution.retcode, solution)
end
const KEYWORDS = filter(!=(Symbol("kwargs...")), Base.kwarg_decl(only(methods(_optimize))))

# BFGS with a line search that needs no gradient, and a first step of a tenth of the scales
_default_solver() = Optim.BFGS(; linesearch=Optim.LineSearches.BackTracking(order=3), initial_stepnorm=0.1)
# It stops after three steps in a row that change the loss by about 1e-7 of its value. Without this, half of the
# simulations of a run can go into steps that change nothing.
_default_options(logarithm) = (; successive_f_tol=2, (logarithm ? (; abstol=1e-7) : (; reltol=1e-7))...)

# ---- the free parameters

struct Parameter
    name::Symbol
    start::Float64
    scale::Float64
    limits::Union{Nothing,Tuple{Float64,Float64}}
end

# x and dx/du for a solver that keeps the limits itself or a parameter without any, x = start + scale u. The smooth map is
# x = middle + half sin(φ + scale u/half), which starts with the slope scale if it starts in the middle.
function _moved(q::Parameter, u, mapped)
    mapped && q.limits !== nothing || return (q.start + q.scale * u, q.scale)
    lo, hi = q.limits; middle, half = (lo + hi) / 2, (hi - lo) / 2
    s, c = sincos(asin((q.start - middle) / half) + q.scale * u / half)
    return (clamp(middle + half * s, lo, hi), q.scale * c)
end

function _box(parameters)
    side(i) = [(q.limits[i] - q.start) / q.scale for q in parameters]
    return (; lb=side(1), ub=side(2))
end

# One distinct pulse, its free parameters and the numbers of its drives
struct Moving{P<:Pulse,F}
    start::P
    free::F
    amplitude::Float64
    points::Int                            # of the grid of the penalty, which would jump if this went with the pulse
    parameters::Vector{Parameter}
    drives::Vector{Int}
end

# The distinct pulses in the order of the drives, and for each drive its function and its map or nothing
function _moving(drives, max_amplitude, free, bounds, boxed)
    drives isa AbstractVector && all(d -> d isa Pair, drives) || throw(ArgumentError(
        "drives must be a Vector of pairs port => pulse, as [(:phi_1, nport()) => pulse], got a $(typeof(drives))"))
    parts = map(d -> _parts(d.second), drives)
    for (d, (f, g)) in zip(drives, parts)
        g === nothing || _made_for(f) === nothing || _has_map(d.first)
    end
    pulses = Pulse[]
    for (f, _) in parts
        f isa Pulse && !any(p -> p === f, pulses) && push!(pulses, f)
    end
    isempty(pulses) && throw(ArgumentError("no drive is a pulse, and the gate ends with the pulses. Give port => pulse with " *
                                           "a TonePulse or a WaveformPulse, or port => (pulse, (x, θ) -> value). A second run " *
                                           "starts from result.pulses and not from result.drives"))
    allequal(p.T for p in pulses) || throw(ArgumentError(
        "all pulses must have the same length T, got $(join([p.T for p in pulses], ", ", " and ")) ns"))
    free isa AbstractVector{Symbol} && throw(ArgumentError(
        "free takes its names in a tuple, as in free=$(Tuple(free)). A vector holds one tuple per pulse"))
    A, names, limits = _per_pulse.((max_amplitude, free, bounds), (:max_amplitude, :free, :bounds), length(pulses))
    shared = !(bounds isa AbstractVector) && any(p -> p isa TonePulse, pulses)
    moving = map(pulses, A, names, limits) do pulse, a, free, b
        a isa Real && 0 < a < Inf || throw(ArgumentError("max_amplitude must be positive and finite, got $(repr(a))"))
        free isa Tuple{Vararg{Symbol}} || throw(ArgumentError(
            "free must be a tuple of names, such as (:cosine,) with the comma, or a vector with one tuple per pulse, got $(repr(free))"))
        allunique(free) || throw(ArgumentError("free names a parameter twice, in $free. Give each name once"))
        b isa NamedTuple || throw(ArgumentError("bounds must be a NamedTuple such as (sigma=(2.0, 8.0),) with the comma, or a " *
                                                "vector with one per pulse, got $(repr(b))"))
        for (name, limit) in pairs(b)
            _check_limits(:bounds, name, limit)
            name in (pulse isa TonePulse ? free : ()) || pulse isa WaveformPulse && shared || throw(ArgumentError(
                "bounds holds $name, which is not a free parameter of the $(nameof(typeof(pulse))). Leave it out" *
                (pulse isa TonePulse ? " or add it to free" : ", since max_amplitude is the limit of a waveform")))
        end
        parameters = isempty(free) ? Parameter[] : _free_parameters(pulse, free, b, a, boxed)
        points = length(_grid(pulse, 2))                                  # still fine enough if the frequencies double
        Moving(pulse, free, Float64(a), points, parameters, findall(p -> p[1] === pulse, parts))
    end
    return moving, parts
end
_parts(f) = f isa Tuple ? throw(ArgumentError(
    "a drive must be port => pulse or port => (pulse, (x, θ) -> value), got a tuple of $(join(typeof.(f), ", "))")) : (f, nothing)
_parts(f::Tuple{Any,Any}) = f[2] isa Pulse ? throw(ArgumentError(
    "a drive with a map has the pulse first, as port => (pulse, (x, θ) -> value)")) : f

# The inner map would keep the numbers of its own circuit, whatever circuit is tried
_has_map(port) = throw(ArgumentError("the drive of $port has a map already and holds the circuit of its result. Give the pulse from " *
                                      "result.pulses with one map, as port => (pulse, (x, θ) -> value)"))

_check_limits(keyword, name, limit) = limit isa Tuple{Real,Real} && all(isfinite, limit) && limit[1] < limit[2] ||
    throw(ArgumentError("$keyword must give a finite (low, high) with low < high for $name, got $(repr(limit))"))

function _per_pulse(x, name, n)
    x isa AbstractVector || return fill(x, n)
    length(x) == n || throw(ArgumentError("$name has $(length(x)) entries and the drives hold $n distinct pulse(s). Give one entry for each"))
    return x
end

_names(pulse::WaveformPulse, free) = fill(:coefficients, length(pulse.coefficients))
_names(pulse::TonePulse, free) = [name for name in free for _ in 1:(haskey(pulse.shape, name) ? 1 : length(pulse.frequencies))]

function _free_parameters(pulse, free, bounds, A, boxed)
    return map(_parameters(pulse, free), _names(pulse, free)) do x, name
        frequency = name === :frequencies; amplitude = name in (:cosine, :sine, :coefficients)
        limits = if haskey(bounds, name)
            Float64.(bounds[name]) .+ (frequency ? x : 0.0)
        elseif amplitude
            boxed ? (-1, 1) .* max(A, 1.1abs(x)) : nothing
        else
            frequency && !boxed ? nothing : _no_limits(name)
        end
        limits === nothing && return Parameter(name, x, frequency ? 1 / pulse.T : A, nothing)
        lo, hi = limits
        lo <= x <= hi || throw(ArgumentError("the start value $x of $name lies outside its bounds ($lo, $hi). " *
            (frequency ? "Those of the frequencies count from the start, so low must not be above zero nor high below it" : "Change one of the two")))
        if pulse isa TonePulse && pulse.envelope isa Symbol && name in (:sigma, :ramp)       # a pulse on the way would throw
            lo > 0 || throw(ArgumentError("bounds for $name must start above zero, got $lo"))
            name === :ramp && hi > pulse.T / 2 && throw(ArgumentError(
                "bounds for ramp must end at T/2 = $(pulse.T / 2) ns or below, since there is a ramp at each end, got $hi"))
        end
        scale = amplitude ? A : frequency ? 1 / pulse.T : (hi - lo) / 2
        return Parameter(name, _moved_in(x, limits), scale, limits)
    end
end
_moved_in(x, (lo, hi)) = clamp(x, lo + EDGE * (hi - lo), hi - EDGE * (hi - lo))
_no_limits(name) = throw(ArgumentError(name === :frequencies ?
    "bounds has no limits for frequencies, which this solver needs. Give them relative to the start, as (frequencies=(-0.05, 0.05),)" :
    "bounds has no limits for $name, which a free shape parameter needs. Give them as ($name=(low, high),)"))

# The free parameters of the circuit by name, after a look at what could go wrong with them
function _circuit_parameters(circuit, sys, ports, parts, basis)
    circuit isa NamedTuple && !isempty(circuit) || throw(ArgumentError("circuit must be a NamedTuple with the limits of each free " *
        "parameter, such as (E_L=(0.4, 1.4),) with the comma, got $(repr(circuit))"))
    basis === :bare && throw(ArgumentError("circuit needs the derivatives along the circuit, which basis=:bare does not have. Leave out " *
                                           "basis, and compare the result with basis=:bare in evolution_gradient"))
    _check_same_kept(sys)
    plain = findfirst(((f, g),) -> g === nothing, parts)
    plain === nothing || _made_for(parts[plain][1]) === nothing || _has_map(ports[plain])
    plain === nothing || throw(ArgumentError("the drive of $(ports[plain]) does not say how it depends on the circuit, which a free " *
        "circuit needs. Give port => (f, (x, θ) -> θ.E_L * x) for a drive with a factor E_L, and port => (f, (x, θ) -> x) for one " *
        "that does not depend on the circuit"))
    return NamedTuple{keys(circuit)}(map(keys(circuit), values(circuit)) do name, limits
        haskey(sys.θ, name) || throw(ArgumentError(
            "circuit holds $name, which is not a parameter of the system. Its parameters are $(join(keys(sys.θ), ", "))"))
        any(t -> name in t.coeff.deps, sys.terms) || throw(ArgumentError(
            "circuit holds $name, but no term of the circuit depends on $name. Leave it out"))
        _check_limits(:circuit, name, limits)
        lo, hi = Float64.(limits); x = Float64(sys.θ[name])
        lo <= x <= hi || throw(ArgumentError("the system has the value $x of $name, outside its limits ($lo, $hi) in circuit. Change the " *
                                             "limits or start from another circuit"))
        Parameter(name, _moved_in(x, (lo, hi)), (hi - lo) / 2, (lo, hi))
    end)
end

# ---- one simulation

# The circuit at one set of its free parameters
mutable struct Circuit
    const sys::System
    const loss::Any                        # a gate loss has the numbers here that its labels stand for in this circuit
    derivatives::Union{Nothing,Derivatives}    # along the free parameters, once a gradient or the penalty of the user needs them
    penalty::NamedTuple                    # that of the user, its value and its slopes along these parameters
end
Circuit(sys, loss) = Circuit(sys, loss, nothing, (; value=0.0, slopes=0.0))

struct PulseProblem{L,S<:Tuple,K<:NamedTuple}
    loss::L                                # as it was given
    sys::System                            # the circuit at the start
    ψ0::S                                  # empty for a gate loss, which makes its own start states
    T::Float64
    node::Node
    ports::Vector
    parts::Vector                          # of each drive, its function and its map or nothing
    moving::Vector
    mapped::Bool                           # whether the smooth map keeps the limits
    logarithm::Bool
    kwargs::K                              # of evolution_gradient
    run::Symbol                            # a name for the count of the warnings
    circuit::NamedTuple                    # the free parameters of the circuit, a Parameter for each name
    penalty::Any                           # a function of the Derivatives along these parameters, or nothing
    latest::Base.RefValue{Circuit}         # the only circuit that is kept here, since a System can be large
end
PulseProblem(loss, sys, ψ0, T, node, ports, parts, moving, mapped, logarithm, kwargs, run, circuit, penalty) =
    PulseProblem(loss, sys, ψ0, T, node, ports, parts, moving, mapped, logarithm, kwargs, run, circuit, penalty,
                 Ref(Circuit(sys, _numbered(loss, sys, node))))

# The circuit at the scaled changes u of its free parameters. At u = 0 the smooth map may be off by rounding, and the circuit would no
# longer be the one that was given.
function _circuit_at(problem, u)
    x = map((q, v) -> iszero(v) ? q.start : first(_moved(q, v, problem.mapped)), values(problem.circuit), u)
    θ = merge(problem.sys.θ, NamedTuple{keys(problem.circuit)}(x))
    problem.latest[].sys.θ == θ && return problem.latest[]
    sys = problem.sys.θ == θ ? problem.sys : _rematerialize(problem.sys, θ)
    return problem.latest[] = Circuit(sys, _numbered(problem.loss, sys, problem.node))
end

# The derivatives of a circuit and the penalty that the user makes of them, once for all of its points
function _differentiate!(at::Circuit, problem)
    at.derivatives === nothing || return nothing
    D = derivatives(at.sys; wrt=keys(problem.circuit))
    problem.penalty === nothing || (at.penalty = _user_penalty(problem, D))
    at.derivatives = D                                                     # last, so that nobody takes a penalty that failed for zero
    return nothing
end

# What the function of the user gives for one circuit, checked and with the slopes in the order of the parameters
function _user_penalty(problem, D)
    names = keys(problem.circuit); here = join(("$n = $(D.sys.θ[n])" for n in names), ", ")
    form = "penalty must return its value and one slope for each name in circuit, as (value, (; $(join(("$n=slope" for n in names), ", "))))"
    applicable(problem.penalty, D) || throw(ArgumentError("$form, from the Derivatives of a circuit as its one argument"))
    y = problem.penalty(D)
    y isa Tuple{Any,NamedTuple} || throw(ArgumentError("$form, got a $(typeof(y))"))
    value, slopes = y
    issetequal(keys(slopes), names) || throw(ArgumentError("$form, got the names $(keys(slopes))"))
    for (what, x) in [("value", value); [("slope along $n", slopes[n]) for n in names]]
        x isa Real && isfinite(x) || throw(ArgumentError("penalty gave $(repr(x)) as the $what at $here, and it must be a finite real " *
            "number" * (x isa Real ? ". Levels that cross have no derivative, so if two of them cross there, start from another circuit " *
            "or change the limits" : "")))
    end
    problem.logarithm && value < 0 && throw(ArgumentError(
        "penalty gave $value as the value at $here, and the logarithm of the loss needs one that is not negative. Pass logarithm=false"))
    return (; value=Float64(value), slopes=[Float64(slopes[n]) for n in names])
end

# A drive with a map, which goes to QuantumToolbox as it is and so must be a Function. evolution_gradient asks each drive for its
# highest frequency, to resolve the derivatives along the pulse. A map that is not linear adds harmonics. Up to the fourth one counts
# here. A sine that the pulse drives through two periods is then off by at most about 1e-4. A fifth one would cost 15 to 19% more
# points on a driven gate with DP5.
struct MappedPulse{F,G,Θ} <: Function
    pulse::F
    map::G
    θ::Θ
end
(d::MappedPulse)(p, t) = d.map(d.pulse(p, t), d.θ)
_top_frequency(d::MappedPulse) = 4 * _top_frequency(d.pulse)
_edges(d::MappedPulse) = _edges(d.pulse)                                   # the map acts on the value at one time
_jumps(d::MappedPulse) = _jumps(d.pulse)
_knots(d::MappedPulse) = _knots(d.pulse)
_made_for(d::MappedPulse) = d.θ                                            # next to another circuit it would drive with the numbers of this one

# The drives as port => f(p, t), with other pulses in place of those of the start and the parameters θ of the circuit
function _drives_at(problem, pulses, θ)
    return map(eachindex(problem.ports)) do k
        i = findfirst(m -> k in m.drives, problem.moving); fixed, g = problem.parts[k]
        f = i === nothing ? fixed : pulses[i]
        problem.ports[k] => (g === nothing ? f : MappedPulse(f, g, θ))
    end
end

function _evaluate(problem, u, with_gradient)
    moving = problem.moving
    i = 0
    moved = map(moving) do m
        n = length(m.parameters); part = u[i+1:i+n]; i += n
        _moved.(m.parameters, part, problem.mapped)
    end
    pulses = [isempty(x) ? m.start : _with_parameters(m.start, m.free, first.(x)) for (m, x) in zip(moving, moved)]
    of_circuit = Tuple(u[i+1:end])
    at = _circuit_at(problem, of_circuit); θ = at.sys.θ; drives = _drives_at(problem, pulses, θ)
    (with_gradient || problem.penalty !== nothing) && !isempty(of_circuit) && _differentiate!(at, problem)
    args = (at.loss, at.sys, drives, problem.ψ0..., problem.T, problem.node)
    r = with_gradient ? _loss_gradient(problem.run, args...; problem.kwargs..., wrt=something(at.derivatives, ())) :
        (; value=_loss_value(args...; problem.kwargs..., problem.run))
    problem.logarithm && r.value < -1e-6 && throw(ArgumentError(
        "the loss is $(r.value), and its logarithm needs a loss that is not negative. Pass logarithm=false"))
    # nothing in the run can lower a pulse that is held, so it gets no penalty
    penalties = [isempty(m.parameters) ? (; value=0.0) : _amplitude_penalty(pulse, m) for (m, pulse) in zip(moving, pulses)]
    total = (problem.logarithm ? max(r.value, 0) : r.value) + sum(p -> p.value, penalties) + at.penalty.value
    point = (; pulses, value=Float64(r.value), objective=problem.logarithm ? log10(total + FLOOR) : total)
    with_gradient || return point

    outer = problem.logarithm ? 1 / (log(10) * (total + FLOOR)) : 1.0
    seen = problem.logarithm && r.value < 0 ? 0.0 : 1.0                    # the logarithm takes a loss below zero as zero
    gradient = reduce(vcat, map(moving, moved, pulses, penalties) do m, x, pulse, penalty
        isempty(x) && return Float64[]
        d = seen .* sum(r.drives[:, k] .* _slopes(problem.parts[k][2], pulse, r.times, θ) for k in m.drives)
        g = _pull(pulse, m.free, [r.times; penalty.times], [d; penalty.slope])
        bad = findfirst(!isfinite, g)
        bad === nothing || throw(ArgumentError("the derivative along $(m.parameters[bad].name) is $(g[bad]). The envelope or the " *
                                               "map of a drive may have no derivative at one of its values"))
        outer .* last.(x) .* g
    end)
    isempty(of_circuit) && return (; point..., gradient)
    scales = [last(_moved(q, v, problem.mapped)) for (q, v) in zip(problem.circuit, of_circuit)]
    return (; point..., gradient=[gradient; outer .* scales .* (seen .* _along_circuit(problem, last.(drives), r, θ) .+ at.penalty.slopes)])
end

# The derivatives along the circuit parameters. `r.parameters` holds every drive fixed, and the other part stands in the maps, as the
# E_L of a flux pulse E_L x(t).
function _along_circuit(problem, drives, r, θ)
    params = get(problem.kwargs, :params, QuantumToolbox.NullParameters())
    x = [d.pulse.(Ref(params), r.times) for d in drives]
    return map(collect(keys(problem.circuit))) do name
        in_maps = ForwardDiff.derivative(Float64(θ[name])) do value
            trial = merge(θ, NamedTuple{(name,)}((value,)))
            sum(sum(r.drives[:, k] .* d.map.(x[k], Ref(trial))) for (k, d) in enumerate(drives))
        end
        slope = r.parameters[name] + in_maps
        isfinite(slope) || throw(ArgumentError("the derivative along $name is $slope. Two kept levels that cross at this circuit can " *
            "cause it, and so can the map of a drive without a derivative there. Start from another circuit or change the limits"))
        slope
    end
end

# the derivative of the map of a drive along the value of its pulse
_slopes(::Nothing, pulse, times, θ) = 1.0
_slopes(g, pulse, times, θ) = [ForwardDiff.derivative(x -> g(x, θ), pulse(t)) for t in times]

# 100 times the mean of (|f| − 0.998A)² where it is positive, over A², and its derivative along f at each time
function _amplitude_penalty(pulse, m)
    A, n = m.amplitude, m.points; times = range(0, pulse.T; length=n)
    f = pulse.(times); over = max.(abs.(f) .- LIMIT * A, 0.0)
    return (; value=100 * sum(abs2, over) / (n * A^2), times, slope=200 / (n * A^2) .* over .* sign.(f))
end
_grid(pulse, finer) = range(0, pulse.T; length=finer * max(200, ceil(Int, 16 * pulse.T * _top_frequency(pulse))))

# The finer grid also finds a peak of a user's envelope that is too narrow for the grid of the penalty.
function _warn_peak(pulse, A)
    peak = maximum(t -> abs(pulse(t)), _grid(pulse, 10))
    peak > 1.01A && @warn "optimize_pulse: the pulse reaches $peak, above max_amplitude = $A. The loss may need a larger " *
        "amplitude. Run again with a longer pulse, or with a lower max_amplitude to stay below this one"
    return nothing
end

# Labels, ψ0 and rates count the kept states of the node or of its children, and where two levels cross a number goes over to another state.
# The loss may then be good for another gate than the one that was asked for. So each state that is named must have its largest overlap with
# the state of the same name in the final circuit. Only these are looked at, since high states mix and change their order without harm. A label
# can also stay with its state while the number of the state changes, and then only the rates belong to other states.
#
# The squares of the overlaps with all final states sum to one. So what the kept ones leave out is the most that a state can have that is not
# kept, here or in a child. The state of the same name must have at least that much.
function _warn_other_states(problem, given::Circuit, final::Circuit)
    final.sys === given.sys && return nothing
    rated = any(k -> get(problem.kwargs, k, nothing) !== nothing, (:jumps, :dephasing))
    rates = rated ? " The rates in jumps and dephasing count the kept states too." : ""
    overlaps = try                                                         # squared
        abs2.(_child_overlap(materialized(given.sys, problem.node), materialized(final.sys, problem.node)))
    catch e
        e isa ArgumentError || rethrow()
        @warn "optimize_pulse: the states of the final circuit could not be compared with those of the given system. Look whether the " *
              "labels or ψ0 still name the same states.$rates A child that keeps the same number of states at every circuit, as with " *
              "keep=lowest(n), can be compared" exception = e
        return nothing
    end
    named = _named_states(problem, given.loss, final.loss)
    is_same(row, j) = argmax(row) == j && row[j] >= 1 - sum(row)
    same = [is_same(view(overlaps, i, :), j) for (_, i, j) in named]
    other = first.(named[.!same])
    isempty(other) || @warn "optimize_pulse: at the final circuit there may be other states than in the given system behind " *
        "$(join(other, ", ", " and ")), as after a crossing of levels. It can also be a crossing with a state that is not kept, and " *
        "keeping more states shows which it is. The loss may be that of another gate.$rates Set limits in circuit that leave the " *
        "crossing out, use product labels, or give the node where the levels cross keep=follow(eigenvectors(sys, node))"
    moved = ["the number of $name went from $i to $j" for (name, i, j) in named[same] if i != j]
    rated && !isempty(moved) && @warn "optimize_pulse: $(join(moved, ", ", " and ")) among the kept states. Such a label is still the same " *
        "state as in the given system, but the rates in jumps and dephasing count the old numbers, so they belong to other states now. Set " *
        "limits in circuit that leave the crossing out, or start a second run from the result with the rates in the new order"
    return nothing
end
# The states that a loss names, each with its number in the given system and in the final circuit
_named_states(problem, given::GateLoss, final) =
    [("label $l", i, j) for (l, i, j) in zip(problem.loss.labels, given.labels, final.labels)]
function _named_states(problem, given, final)
    ψ0 = only(problem.ψ0)
    weights = ψ0 isa QuantumObject ? abs2.(Array(ψ0.data)) : mapreduce(ρ -> abs.(Array(ρ.data)), hcat, ψ0)
    return [("state $i of ψ0", i, i) for i in findall(>(1e-3), vec(maximum(weights; dims=2)))]
end

# ---- a run

mutable struct Run{P<:PulseProblem}
    const problem::P
    const history::Vector{Float64}
    const points::Dict{Vector{Float64},Any}    # u => what `_evaluate` returned
    visits::Int                                # the points, also one whose first simulation failed
    best::Any
    Run(problem) = new{typeof(problem)}(problem, Float64[], Dict{Vector{Float64},Any}(), 0, nothing)
end

# The point at u, from memory if a solver asks again. If it has no gradient yet and the solver wants it, both are simulated
# once more. The point keeps its first value and objective, which the solver has seen.
function _visit!(run::Run, u, with_gradient)
    key = copy(u)
    point = get!(run.points, key) do
        run.visits += 1
        point = _evaluate(run.problem, u, with_gradient)
        push!(run.history, point.value)
        (run.best === nothing || point.objective < run.best.objective) && (run.best = (; point..., at=run.problem.latest[]))
        point
    end
    with_gradient && !haskey(point, :gradient) || return point
    late = _evaluate(run.problem, u, true)
    abs(late.value - point.value) <= SAME_LOSS * max(abs(late.value), abs(point.value)) + 1e-12 || throw(ArgumentError(
        "the loss gave two different values for the same pulse, $(point.value) and then $(late.value). It must not depend on " *
        "earlier calls or on random numbers. If it does not, run again with a smaller reltol"))
    return run.points[key] = (; point..., late.gradient)
end

end # module

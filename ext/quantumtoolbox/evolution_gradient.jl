# The gradient of a loss of the final states by the adjoint method (docstring in src/timeevolution/quantumtoolbox.jl).
#
# With J a function of the final states x(T) and y(T) its cotangent, a change dH(t) of the Hamiltonian changes J by
#     dJ = ∫ Im ⟨y(t)| dH(t) |x(t)⟩ dt,     H = 2π [E − E₀ + Σ_k f_k(t) P_k],
# where y(t) solves the same Schrödinger equation backwards from y(T). All that enters is the matrix G_ab = i y_a conj(x_b),
# summed over the states of a stack, since Im ⟨y|dP|x⟩ = Re Σ_ab conj(G_ab) dP_ab. The derivatives of J are the time
# integrals of 2π Re G_aa for the energy E_a, of 2π f_k G for P_k, and 2π Re Σ_ab conj(P_ab) G_ab for f_k(t) itself. When
# every port is real only the real part of G matters, and only that is formed. The points of the integrals are collected and
# added in blocks, with one product of matrices for each block. The states and all matrices live on `on`, and the loss and the
# result are on the host. In each step only the error norm of the solver and the choice of the panels wait for a device. All
# else stays there until the solve is over.
#
# G_ab turns at the frequency E_a − E_b, also where a weak drive lets the solver take long steps. So each step is cut into
# panels in which no matrix element above `reltol` turns far, and the large ones by at most PANEL_PHASE. Within a step the
# states also move as fast as the solver can follow, so the number of Gauss points in each panel goes with its order. The steps
# back in time follow y alone, and x may move much faster, so a long one is cut at the steps of x first (`_integrate_back!`).
#
# Noise to first order adds an integral over x(t) to J and a source to the equation of y(t), see first_order_noise.jl.
# The master equation gives the same integrals with the columns of densities, see master_gradient.jl.
# The bare basis has no matrix G and stores no states, see bare_gradient.jl.

const Start = Union{QuantumObject,AbstractVector}                          # kets, or densities for the master equation
evolution_gradient(loss, sys::System, drives, ψ0::Start, T::Real, node::Node=sys.root.node; kwargs...) =
    _direct_gradient(loss, sys, drives, ψ0, T, node; kwargs...)
evolution_gradient(loss::TimeEvolution.GateLoss, sys::System, drives, T::Real, node::Node=sys.root.node; kwargs...) =
    _direct_gradient(loss, sys, drives, T, node; kwargs...)
evolution_gradient(loss, ::System, drives, ::Union{Start,Node}...; kwargs...) =
    throw(ArgumentError("give the gate time T in ns after ψ0, or after the drives when the loss is a gate_loss"))
function _direct_gradient(args...; kwargs...)
    TimeEvolution._check_keywords("evolution_gradient", kwargs, EVOLUTION_KEYWORDS)
    return TimeEvolution._loss_gradient(nothing, args...; kwargs...)
end

function TimeEvolution._loss_gradient(run, loss, sys, drives, ψ0, T, node; basis::Symbol=:dressed, on=Array, shortest_feature=nothing,
                                      wrt=(), params=QuantumToolbox.NullParameters(), reltol=1e-6, abstol=reltol / 10,
                                      alg=QuantumToolbox.DP5(), tstops=Float64[], jumps=nothing, dephasing=nothing, noise=:first_order)
    loss isa TimeEvolution.GateLoss && _no_start()
    drives isa AbstractVector || _drives_form(drives)
    _check_node(sys, node)
    _check_basis(basis); _check_on(on); _check_noise(noise, basis)
    _check_drives(sys, drives); _warn_cut(run, drives, T)
    all(x -> 0 < x < 1, reltol) || throw(ArgumentError("reltol must be between 0 and 1, got $reltol. An error of 1e-6 is reltol=1e-6"))
    options = (; on, shortest_feature, params, reltol, abstol, alg, tstops, jumps, dephasing)
    basis === :bare && return _bare_gradient(run, loss, sys, drives, ψ0, T, node; wrt, options...)
    dcircuit = _circuit_derivatives(sys, wrt, first.(drives), node)
    gradient = noise === :master ? _master_gradient : _ket_gradient
    return gradient(run, loss, sys, drives, ψ0, T, node; dcircuit, options...)
end
# The function has one method so far. The one for a GateLoss must stay below this line, or `only` fails when the package loads.
const EVOLUTION_KEYWORDS = Base.kwarg_decl(only(methods(TimeEvolution._loss_gradient)))
TimeEvolution._evolution_keywords() = EVOLUTION_KEYWORDS
@noinline _no_start() = throw(ArgumentError("a gate_loss makes the start states itself, from its labels, so leave out ψ0"))
function _check_noise(noise, basis)
    noise in (:first_order, :master) || throw(ArgumentError("noise must be :first_order or :master, got $(repr(noise))"))
    noise === :master && basis === :bare &&
        _dressed_only("noise=:master", "The master equation has no gradient in the bare basis, and drive_liouvillian evolves densities there")
end

# Kets without noise, or with noise to first order
function _ket_gradient(run, loss, sys, drives, ψ0, T, node; dcircuit, on, shortest_feature, params, reltol, abstol, alg, tstops, jumps, dephasing)
    with_ports = run === nothing || !isempty(dcircuit)
    (; E, fs, ports, noise, problem, frame) =
        _forward_problem(sys, drives, ψ0, T, node; on, shortest_feature, params, reltol, abstol, tstops, jumps, dephasing)
    n = length(E)
    lab(ψ, t) = to_lab(frame, ψ, t; density=false)
    forward = _solve_forward(problem, alg; dense=true)

    ψT = lab(adapt(Array, forward.u[end]), T)
    value, cotangent = _checked_loss(loss(copy(ψT)), ψT)
    # the solver sees a y as large as the states, or its error control would miss a small one
    size_y = iszero(cotangent) && noise !== nothing ? _source_size(noise, forward.u, T) : norm(cotangent)
    scale = iszero(size_y) ? 1.0 : size_y / norm(ψT)
    slope(Pψ) = 2π * imag(dot(cotangent, Pψ))                               # 2π Im ⟨y|P|x⟩ at the time T
    dT = slope((E .- minimum(E)) .* ψT) + sum(fs[k](params, T) * slope(ports[k] * ψT) for k in eachindex(fs); init=0.0)
    noise === nothing || (dT += _noise_rate(noise, forward.u[end]))

    Ω = adapt(on, frame.ω); block = PointBlock(forward.u[end], forward.u[end]); integral = GradientIntegral(on, ports, Ω, block, with_ports)
    adjoint = noise === nothing ? problem.f : SciMLBase.ODEFunction{true}() do dy, y, p, t
        problem.f(dy, y, p, t); forward(noise.ψ, t)                         # not x, a lazy interpolation calls this too
        _subtract_noise!(dy, noise, noise.ψ, 1 / scale)
        return nothing
    end
    # calck keeps what step(t) needs to interpolate, which the solver otherwise drops when it saves nothing
    backward = SciMLBase.init(SciMLBase.remake(problem; f=adjoint, u0=adapt(on, lab(cotangent ./ scale, -T)), tspan=(T, 0.0)), alg;
                              save_everystep=false, dense=false, calck=true, _solver_options(forward.u[end])...)
    top = adapt(on, collect(_top_states(E))); reached = max.(_top_populations(block.states[1], top), _top_populations(forward.u[end], top))
    fastest = _fastest_term(on, ports, drives, Ω, alg, reltol); M² = similar(Ω, n, n)
    speed(y, x) = (mul!(M², abs.(y), abs.(x)'); M² .*= M²; fastest(M²))
    function add_block()
        reached .= max.(reached, _top_populations(block.states[1], top))
        noise === nothing || _add_noise!(noise, block.states[1], block.weights)     # before the phases, which it does not need
        _add_block!(integral, on, block, fs, params, scale)
    end
    _integrate_back!(add_block, block, backward, forward, forward.t, forward.u, speed, alg)

    dR, dg, added = noise === nothing ? (nothing, nothing, 0.0) : _rate_derivatives(noise)
    dR, dg = adapt(Array, (dR, dg)); top_population = maximum(reached)
    _warn_unreliable(run, top_population, added, n)

    integrals = _collected(integral, block, E, with_ports, dcircuit)
    return (; value=value + added, noise=added, integrals.parameters, T=dT, integrals.energies, integrals.ports, integrals.times,
            integrals.weights, integrals.drives, jumps=dR, dephasing=dg, top_population)
end

# The solve back in time, with the points of the integrals added after each step. The steps forward ended at `times` in `states`, and
# `forward(x, t)` writes the state at any time.
#
# The steps back follow the cotangent alone. When it stands still they grow long, whatever the tolerance, and the state may do much
# in one of them. So a step back that holds two or more ends of steps forward is cut at them. With one end in it a step back is
# shorter than the two steps forward around that end, and its error falls with the tolerance as elsewhere.
#
# `speed(y, x)` sets the panels. A term may be absent at one end of a piece and large at the other, so the larger speed of the two
# counts. Each end is worked out once, since the next piece begins there.
function _integrate_back!(add_block, block, backward, forward, times, states, speed, alg)
    rule = _gauss_rule(_points_per_panel(alg)); x, y = similar(states[end]), similar(backward.u)
    function add_piece(step, a, b, late, y, x)                             # from b back to a, where the states are y and x
        early = speed(y, x)
        for (t, w) in _gauss_points(a, b, _panels(max(early, late), b - a), rule)
            _add_point!(add_block, block, (forward, step), t, w)
        end
        return early
    end
    late = speed(backward.u, states[end])
    for step in backward
        b = step.tprev; inside = searchsortedlast(times, step.t)+1:searchsortedfirst(times, b)-1
        for k in reverse(length(inside) > 1 ? inside : 1:0)
            step(y, times[k]); late = add_piece(step, times[k], b, late, y, states[k]); b = times[k]
        end
        forward(x, step.t); late = add_piece(step, step.t, b, late, step.u, x)
    end
    add_block()
    backward.t == 0 || _stopped("backward", backward.t, backward.sol.retcode)
    _check_finite(backward.u, "backward", backward.t)
    return nothing
end

# What the integrals give of the result, on the host
function _collected(integral, block, E, with_ports, dcircuit)
    dE, dP = adapt(Array, integral.energies), with_ports ? [adapt(Array, dP) for dP in integral.port_sums] : nothing
    dE[argmin(E)] -= sum(dE)                                               # the energies count from the lowest one
    parameters = map(d -> dot(dE, d.energies) + sum(real.(dot.(dP, d.ports)); init=0.0), dcircuit)
    times, weights, drives = _in_order(block, integral.drives)
    return (; parameters, energies=dE, ports=dP, times, weights, drives)
end

# A gate loss sees the block of the final states on the dressed states of its labels, and the evolution starts from the same
# states. These are the columns of W, in either basis. The master equation starts from the matrices of a basis on them.
function TimeEvolution._loss_gradient(run, loss::TimeEvolution.GateLoss, sys, drives, T, node; basis::Symbol=:dressed,
                                      noise=:first_order, kwargs...)
    W, start = _gate_start(loss, sys, node, basis, noise)
    on_states = OwnStart() do ψ
        J, B = TimeEvolution._gate_cotangent(loss, _logical_block(W, ψ))
        return J, _from_block(W, B)
    end
    return TimeEvolution._loss_gradient(run, on_states, sys, drives, start, T, node; basis, noise, kwargs...)
end
struct OwnStart{F}; f::F; end                                              # f of the final states that began in the states of a gate loss
(g::OwnStart)(ψ) = g.f(ψ)
function _gate_start(loss, sys, node, basis, noise)
    _check_node(sys, node); _check_basis(basis); _check_noise(noise, basis)      # first, or the labels would get the blame
    N = _basis_dim(sys, node, basis, length(energies(sys, node)))
    W = _logical_states(sys, node, Frame(nothing, false, basis), loss.labels, N); d = size(W, 2)
    noise === :master && return W, [Qobj(W * B * W'; dims=N) for B in TimeEvolution._hermitian_basis(d)]
    return W, Qobj(W; type=Operator(), dims=((N,), (d,)))
end
_logical_block(W, ψ::AbstractMatrix) = W' * ψ
_logical_block(W, ρ::AbstractArray{<:Number,3}) = stack(W' * x * W for x in eachslice(ρ; dims=3))
_from_block(W, B::AbstractMatrix) = W * B
_from_block(W, B::AbstractArray{<:Number,3}) = stack(W * b * W' for b in eachslice(B; dims=3))
function TimeEvolution._numbered(loss::TimeEvolution.GateLoss, sys::System, node::Node)
    _check_node(sys, node)
    labels = _logical_indices(sys, node, loss.labels, length(energies(sys, node)))
    return TimeEvolution.GateLoss(loss.target, labels, loss.correction)
end

# The `value` of evolution_gradient from the solve forward in time alone, for the same loss
function TimeEvolution._loss_value(loss, sys::System, drives::AbstractVector, ψ0::Start, T::Real, node::Node=sys.root.node;
                                   alg=QuantumToolbox.DP5(), run=nothing, kwargs...)
    loss isa TimeEvolution.GateLoss && _no_start()
    return _forward_value(ψ -> first(_checked_loss(loss(copy(ψ)), ψ)), sys, drives, ψ0, T, node; alg, run, kwargs...)
end
function TimeEvolution._loss_value(loss::TimeEvolution.GateLoss, sys::System, drives::AbstractVector, T::Real,
                                   node::Node=sys.root.node; basis::Symbol=:dressed, on=Array, alg=QuantumToolbox.DP5(),
                                   run=nothing, noise=:first_order, kwargs...)
    W, start = _gate_start(loss, sys, node, basis, noise)
    value = OwnStart(ψ -> TimeEvolution._value(loss, _logical_block(W, ψ)))
    return _forward_value(value, sys, drives, start, T, node; basis, on, alg, run, noise, kwargs...)
end
function _forward_value(value, sys, drives, ψ0, T, node; basis=:dressed, on=Array, noise=:first_order, kwargs...)
    _check_node(sys, node)
    _check_basis(basis); _check_on(on); _check_noise(noise, basis)
    _check_drives(sys, drives)
    forward_value = basis === :bare ? _bare_value : noise === :master ? _master_value : _ket_value
    return forward_value(value, sys, drives, ψ0, T, node; on, kwargs...)
end
function _ket_value(value, sys, drives, ψ0, T, node; on, alg, run, kwargs...)
    (; E, noise, problem, frame) = _forward_problem(sys, drives, ψ0, T, node; on, kwargs...)
    forward = _solve_forward(problem, alg; dense=noise !== nothing)
    added = 0.0
    if noise !== nothing
        rule = _gauss_rule(_points_per_panel(alg)); block = PointBlock(forward.u[end])
        add_block() = _add_noise!(noise, block.states[1], block.weights)
        for (a, b) in zip(forward.t, Iterators.drop(forward.t, 1)), (t, w) in _gauss_points(a, b, 1, rule)
            _add_point!(add_block, block, (forward,), t, w)
        end
        add_block()
        added = last(_rate_derivatives(noise))
    end
    top = adapt(on, collect(_top_states(E)))
    reached = mapreduce(ψ -> _top_populations(ψ, top), (a, b) -> a .= max.(a, b), forward.u)
    _warn_unreliable(run, maximum(reached), added, length(E))
    return Float64(value(to_lab(frame, adapt(Array, forward.u[end]), T; density=false)) + added)
end

# What both need for the solve forward in time, after the checks of the node and of the form of the drives
function _forward_problem(sys, drives, ψ0, T, node; on, shortest_feature=nothing, params=QuantumToolbox.NullParameters(), reltol=1e-6,
                          abstol=reltol / 10, tstops=Float64[], jumps=nothing, dephasing=nothing)
    E = energies(sys, node); n = length(E)
    fs, ports = _coefficients_and_ports(sys, drives, node, n)
    _check_start(ψ0, n, T)
    noise = _first_order_noise(jumps, dephasing, ψ0, on)
    H, frame = drive_hamiltonian(sys, Pair[k => f for ((k, _), f) in zip(drives, fs)], node; frame=:interaction, on)
    problem = sesolveProblem(H, _start_on(on, ψ0), [0.0, T]; params, reltol, abstol, tstops=_solver_stops(drives, tstops, T), saveat=Float64[],
                             progress_bar=Val(false), callback=skipped_pulse_check(H; shortest_feature)).prob           # checks both solves
    return (; E, fs, ports, noise, problem, frame)
end

# The times at which both solves stop, those of the user and the edges and knots of the pulses. The solver pays for a step over one of them with
# short steps, and where the pulse is weak it notices nothing, although the derivative along the pulse has the same edges and knots.
#
# Each stop of the user stays the number that it is, since a drive may jump there. Two stops that nearly coincide cost up to 18 more steps, so
# a time of a pulse is left out when it is too close to one of them, to an end of the gate or to a time already kept. What is too close differs.
# The error of a step over a knot falls with the fourth power of the distance to the next stop. At a thousandth of a piece it is 1e-12 of the
# usual one. The error of a step over an edge can be as large as the distance itself, so there only rounding counts. The edges of all pulses go
# first, so a knot gives way to an edge and not the other way around. Then the pulse with the shortest pieces goes first.
#
# Where the value of a pulse jumps, a step that begins at the edge would begin with the last value of the pulse. So the next number is a stop
# as well, and the step between the two sees the jump alone.
function _solver_stops(drives, tstops, T)
    edges, knots = (filter(!isempty, trait.(last.(drives))) for trait in (TimeEvolution._edges, TimeEvolution._knots)); kept = Float64[]
    for (times, near) in [[(e, 1e-9 * min(last(e), T)) for e in edges]; [(k, 1e-3 * first(k)) for k in sort!(knots; by=first)]], t in times
        near < t < T - near && !any(s -> abs(s - t) <= near, kept) && !any(s -> abs(s - t) <= near, tstops) && push!(kept, t)
    end
    for (_, f) in drives
        t = TimeEvolution._jumps(f) ? nextfloat(Float64(last(TimeEvolution._edges(f)))) : continue
        t < T - 1e-9 * min(t, T) && !(t in kept) && !(t in tstops) && push!(kept, t)
    end
    return isempty(kept) ? tstops : sort!(append!(kept, tstops))
end

# The coefficients, which must be real, and the ports on the kept states. If one port is complex, all of them are
function _coefficients_and_ports(sys, drives, node, n)
    fs = [AnyDrive(RealCoefficient(f, i, string(k), _real_gradient)) for (i, (k, f)) in enumerate(drives)]
    ports = [_drive_port(sys, k, node, n) for (k, _) in drives]
    R = any(P -> eltype(P) <: Complex, ports) ? ComplexF64 : Float64
    return fs, Matrix{R}[P for P in ports]
end
_start_on(on, ψ0) = Qobj(adapt(on, Array{ComplexF64}(ψ0.data)); type=ψ0.type, dims=ψ0.dimensions)
function _solve_forward(problem, alg; dense)
    forward = SciMLBase.solve(problem, alg; save_everystep=true, dense, _solver_options(problem.u0)...)
    SciMLBase.successful_retcode(forward) || _stopped("forward", forward.t[end], forward.retcode)
    _check_finite(forward.u[end], "forward", forward.t[end])
    return forward
end

# The solver looks for NaN in the state after each step. A device would have to be waited for each time, so there it does not, and
# the state is looked at once, after the solve. An entry that is not finite stays so in every step that follows. The host needs
# this last look too, since the solver does not look after the last step.
_solver_options(u) = u isa Array ? (;) : (; unstable_check=Returns(false), internalnorm=_norm)
# The norm of the solver on a CuArray counts the entries on the card, which is one more wait in each step. This is the same number.
_norm(u::AbstractArray{<:Union{AbstractFloat,Complex{<:AbstractFloat}}}, t) = sqrt(sum(abs2, u) / length(u))
_norm(args...) = SOLVER_NORM(args...)                                      # among others for one number, and for dual numbers
@noinline _stopped(direction, t, retcode) = error("the solve $direction in time stopped at t = $t with $retcode" *
    (retcode == SciMLBase.ReturnCode.Unstable ? ". A drive may have returned NaN or Inf" : ""))
_check_finite(u, direction, t) = all(isfinite, u) || error(
    "the solve $direction in time ended at t = $t with a state that is not finite. A drive may have returned NaN or Inf")

# Every call warns, but the trial pulses of one `run` of optimize_pulse share a few warnings. A logger is silent about an id once its
# number is used up, whatever a later call asks for, so each run has ids of its own.
_warnings(run) = run === nothing ? nothing : 3
_evolution(run) = run === nothing ? "evolution_gradient: the evolution" : "optimize_pulse: a pulse that was tried"
function _warn_cut(run, drives, T)
    for (key, f) in drives
        edges = TimeEvolution._edges(f); isempty(edges) && continue
        last(edges) > T * (1 + 1e-9) && @warn "evolution_gradient: the pulse of the drive $key is $(last(edges)) ns long and the gate ends " *
            "at T = $T ns, so the pulse is cut there. Give the length of the pulse as T to have all of it" maxlog=_warnings(run) _id=(:cut, run)
    end
end
function _warn_unreliable(run, reached, added, n)
    maxlog = _warnings(run)
    reached > TOP_POPULATION && @warn "$(_evolution(run)) reaches population $(round(reached; sigdigits=2)) in the " *
        "highest quarter of the $n kept states, so the node may keep too few of them. Compare with more kept " *
        "states" maxlog _id=(:kept_states, run)
    added > FIRST_ORDER && @warn "evolution_gradient: the rates add $(round(added; sigdigits=2)) to the loss, too much for the first " *
        "order in them. Use noise=:master or drive_liouvillian" maxlog _id=(:rates, run)
    return nothing
end

# The points of the quadrature, collected so that each integral takes one product of matrices for many of them
struct PointBlock{S<:Tuple}
    states::S                             # those of each solution at the points, which are the last dimension
    times::Vector{Float64}
    weights::Vector{Float64}              # zero where a block has no new point
    all_times::Vector{Float64}            # of every point so far
    all_weights::Vector{Float64}
end
const BLOCK_POINTS = 16
const BLOCK_ENTRIES = 2^22                # in the states of one solution, 64 MB. Many large states take fewer points
function PointBlock(states...)
    K = clamp(BLOCK_ENTRIES ÷ length(first(states)), 1, BLOCK_POINTS)
    return PointBlock(map(ψ -> fill!(similar(ψ, size(ψ)..., K), 0), states), zeros(K), zeros(K), Float64[], Float64[])
end

# The point t with weight w, where `solutions` give the states. A full block goes to `add_block()`, which the caller also
# runs after the last point.
function _add_point!(add_block, block::PointBlock, solutions, t, w)
    K = length(block.times); k = length(block.all_times) % K + 1
    map((solution, ψ) -> solution(selectdim(ψ, ndims(ψ), k), t), solutions, block.states)
    block.times[k] = t; block.weights[k] = w
    push!(block.all_times, t); push!(block.all_weights, w)
    k == K && (add_block(); fill!(block.weights, 0))                       # the run after the last point adds no point twice
    return nothing
end

# Numbers for each point, to multiply the states of a block
_along(on, v) = adapt(on, reshape(v, 1, 1, :))

# The times, the weights and the derivatives along each drive, earliest first. `drives` holds these for whole blocks, where the
# states live.
function _in_order(block::PointBlock, drives)
    order = reverse(eachindex(block.all_times)); drives = [adapt(Array, d) for d in drives]
    return block.all_times[order], block.all_weights[order], Float64[d[j] for j in order, d in drives]
end

# The integrals over the points so far. With r = −ix a point has G = Σ_j y_j r_j† = [y | −iy] [Re r | Im r]ᵀ, and for real
# ports the real part of the left factor gives the real part of G. The right factor is always real, so all products are real.
struct GradientIntegral{T,A,RM,V}
    ports::Vector{A}                      # P_k, the entries of type T
    ω::V                                  # rad/ns, the frame of the states
    left::A                               # 2π w [y | −iy] for every point of a block, side by side
    right::RM
    product::A
    energies::V
    port_sums::Vector{A}                  # empty without the derivatives along the ports
    drives::Vector{V}                     # per drive, the weight of each point times ∂J/∂f_k(t)
end
function GradientIntegral(on, ports::Vector{<:AbstractMatrix{T}}, ω, block, with_ports) where {T}
    n = length(ω); columns = 2length(first(block.states)) ÷ n; none(T, d...) = fill!(similar(ω, T, d...), 0)
    left, right = none(T, n, columns), none(Float64, n, columns); A = typeof(left)
    return GradientIntegral{T,A,typeof(right),typeof(ω)}(A[adapt(on, P) for P in ports], ω, left, right, similar(left), none(Float64, n),
                                                         A[none(T, n, n) for _ in ports if with_ports], [none(Float64, 0) for _ in ports])
end

# The points of a block added to the integrals. This turns the states of the block into the lab frame.
function _add_block!(integral::GradientIntegral{T}, on, block, fs, params, scale) where {T}
    (; ports, ω, left, right, product, energies, port_sums, drives) = integral
    n, K = length(ω), length(block.times); blocks(A) = reshape(A, n, :, K)
    x, y = blocks.(block.states); L, R, m = blocks(left), blocks(right), size(x, 2)
    phase = cis.(-ω .* _along(on, block.times)); part = T <: Real ? real : identity
    x .*= phase; y .*= (2π * scale) .* _along(on, block.weights) .* phase
    L[:, 1:m, :] .= part.(y); L[:, m+1:2m, :] .= part.(-im .* y)
    R[:, 1:m, :] .= imag.(x); R[:, m+1:2m, :] .= .-real.(x)
    product .= left .* right
    energies .+= real.(vec(sum(product; dims=2)))
    for (k, (P, f, d)) in enumerate(zip(ports, fs, drives))
        mul!(_real_rows(product), _real_rows(P), right)
        product .= conj.(product) .* left
        append!(d, real.(vec(sum(blocks(product); dims=(1, 2)))))
        isempty(port_sums) && continue
        blocks(product) .= L .* _along(on, Float64.(_values(f, params, block.times)))   # an Int from one branch too
        mul!(_real_rows(port_sums[k]), _real_rows(product), transpose(right), true, true)
    end
    return nothing
end

const PANEL_PHASE = 1.0                                                    # rad, for the terms above LARGE_TERM
const LARGE_TERM = 0.01                                                    # of the root of the sum of the squares of all terms

# Gauss points per panel. A solver of order p takes steps h ∝ reltol^(1/(p+1)), and with q points the error of an integral
# goes as h^2q, so this q makes it fall at least as fast as reltol where the steps set the panels. On a still circuit the panels are
# shorter than the steps, and their error does not depend on reltol. A solver of unknown order gets 5 points.
_points_per_panel(alg) = (p = _solver_order(alg); p > 1 ? cld(p + 1, 2) : 5)

# The order of a solver, and 1 where it is not known, which the solvers of variable order also say
function _solver_order(alg)
    try
        return SciMLBase.alg_order(alg)
    catch e
        e isa ErrorException || rethrow()                                  # what SciMLBase throws without an order
        return 1
    end
end

# The q Gauss points on (-1/2, 1/2) and their weights
function _gauss_rule(q)
    s, V = eigen(SymTridiagonal(zeros(q), [k / sqrt(4k^2 - 1) for k in 1:q-1]))
    return collect(zip(s ./ 2, V[1, :] .^ 2))
end

# The points of a Gauss rule in the interval from a to b cut into equal panels, latest first, and their weights
function _gauss_points(a, b, panels, rule)
    h = (b - a) / panels
    return ((b - h * (j - 1 / 2 + s), h * w) for j in 1:panels for (s, w) in rule)
end

# The panels of a step of length h, each of them for PANEL_PHASE at the frequency `speed`
_panels(speed, h) = max(1, ceil(Int, speed * h / PANEL_PHASE))

# The frequency that sets the panels. Where a term turns by θ in a panel of q points its error is c_q θ^2q, and c_q falls fast
# with q. So the weaker terms may turn by q − 1 rad, which leaves an error of about 1e-5 of their own size. The derivative along
# a parameter of a pulse has the derivative of the pulse as a factor, which turns as fast as its highest `tone`. The product of
# both with a large term turns at the sum of the two and gets q − 1 rad too, or the large term would leak into that derivative.
_panel_speed((large, all), q, tone) = max(large, max(all, large + tone) * PANEL_PHASE / max(q - 1, 1))

# The function that gives the speed for the panels from the squares M² of `_term_speeds`, over all drives
function _fastest_term(on, ports, drives, Ω, alg, reltol)
    squares = adapt(on, [abs2(P[a, b]) for a in eachindex(Ω), b in eachindex(Ω), P in ports]); turns = abs.(Ω .- Ω')
    tones = _tones(drives); q = _points_per_panel(alg)
    return M² -> maximum(_panel_speed(terms, q, tone) for (terms, tone) in zip(_drive_speeds(M², squares, turns, minimum(reltol)), tones); init=0.0)
end

# The highest frequency in rad/ns in each drive, as far as the drive tells it
_tones(drives) = [2π * TimeEvolution._top_frequency(f) for (_, f) in drives]

# The highest frequency |ω_ab|, in rad/ns, among the large terms conj(y_a) P_ab x_b of ⟨y|P|x⟩, and among all terms above `reltol`.
# M² holds the squares of M_ab = Σ |y_a| |x_b|, summed over the columns of a stack. Only y and x of the same column meet in
# ⟨y|P|x⟩, so the populations of the whole stack would count terms that do not occur. The sizes are those before any two terms
# cancel. A weak term counts too, since a pulse at its frequency picks it out from under larger slow ones.
function _term_speeds(M²::Array, P², ω, reltol)
    total = dot(vec(M²), vec(P²)); large = all = 0.0
    for k in eachindex(M², P², ω)
        size² = M²[k] * P²[k]
        large = size² > LARGE_TERM^2 * total ? max(large, ω[k]) : large
        all = size² > reltol^2 * total ? max(all, ω[k]) : all
    end
    return large, all
end
# These two for every drive, where P² holds the matrix of each. A device gives them all in one read and forms no matrix.
_drive_speeds(M²::Array, P², ω, reltol) = [_term_speeds(M², P, ω, reltol) for P in eachslice(P²; dims=3)]
function _drive_speeds(M², P², ω, reltol)
    isempty(P²) && return Tuple{Float64,Float64}[]
    over(op, f, args...) = mapreduce(identity, op, Broadcast.instantiate(Broadcast.broadcasted(f, args...)); dims=(1, 2), init=0.0)
    total = over(+, *, M², P²)
    fastest(least) = over(max, (m, p, w, all) -> m * p > least * all ? w : zero(w), M², P², ω, total)
    speeds = Array(vcat(fastest(LARGE_TERM^2), fastest(reltol^2)))
    return [(speeds[1, 1, k], speeds[2, 1, k]) for k in axes(speeds, 3)]
end

# For each parameter of `wrt`, the derivatives of the energies and of the drives' ports
function _circuit_derivatives(sys, wrt, portkeys, node)
    names = wrt isa Symbol ? (wrt,) : Tuple(wrt)
    return isempty(names) ? (;) : _circuit_derivatives(sys, derivatives(sys; wrt=names), portkeys, node)
end
function _circuit_derivatives(sys, d::Derivatives, portkeys, node)
    d.sys === sys || throw(ArgumentError("wrt holds the derivatives of another system. Give those of sys, from derivatives(sys; wrt=names)"))
    along(x) = (; energies=energies(d, x, node), ports=[port(d, x, _keyvec(k), node) for k in portkeys])
    return NamedTuple(x => along(x) for x in d.wrt)
end

_real_gradient(x) = ". evolution_gradient takes coefficients that return real numbers"

function _drive_port(sys, key, node, n)
    P = _dressed_port(sys, key, node, n)
    _hermitian_port(sys, key, node, n, P) || _not_hermitian(key, "kept states", "Hamiltonian")
    return P
end

function _check_start(ψ0, n, T, basis=:dressed)
    ψ0 isa AbstractVector && throw(ArgumentError("a vector of start densities needs noise=:master. With noise=:first_order the start " *
                                                 "is a ket or a stack of kets from qt_ket"))
    isket(ψ0) || isoper(ψ0) || throw(ArgumentError("the start state must be a ket or a stack of kets from qt_ket, got a $(ψ0.type)"))
    size(ψ0.data, 1) == n || throw(DimensionMismatch("the start state has $(size(ψ0.data, 1)) rows and the node " *
        (basis === :dressed ? "keeps $n states. Build it with qt_ket in the dressed basis, without n" :
         "has $n product states. Build it with qt_ket and basis=:bare, or from columns of eigenvectors(sys, node)")))
    # A density has the size of n kets too. The tolerance is that of a solver. A density on the product states is another one on the kept
    # states, and when all are kept nothing would notice.
    X = size(ψ0.data, 2) == n ? Array(ψ0.data) : nothing; alike(a, b) = isapprox(a, b; rtol=1e-4)
    X === nothing || !alike(X, X') || alike(X' * X, I) || throw(ArgumentError("the start state is Hermitian and its columns are not " *
        "orthonormal, so it looks like a density and not like a stack of $n kets. " * (basis === :dressed ?
        "For a density ρ0 give [ρ0] with noise=:master" :
        "Build a density ρ0 from qt_ket in the dressed basis and give [ρ0] with noise=:master and basis=:dressed")))
    _check_length(T)
    return nothing
end
_check_length(T) = 0 < T < Inf || throw(ArgumentError("T must be positive and finite, got $T"))

# What the loss returned, checked against the final states ψ
function _checked_loss(result, ψ)
    result isa Tuple && length(result) == 2 ||
        throw(ArgumentError("the loss must return its value and its cotangent, as (J, dJ), got a $(typeof(result))"))
    J, y = result
    J isa Real || throw(ArgumentError("the value of the loss must be a real number, got $(repr(J))"))
    y isa AbstractArray && size(y) == size(ψ) ||
        throw(DimensionMismatch("the cotangent must be an array of the states' size $(size(ψ)), got $(y isa AbstractArray ? "size $(size(y))" : typeof(y))"))
    isfinite(J) && all(isfinite, y) || throw(ArgumentError("the loss or its cotangent is not finite"))
    return J, y
end

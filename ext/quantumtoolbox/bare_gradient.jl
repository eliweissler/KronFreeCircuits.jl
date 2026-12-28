# evolution_gradient in the bare basis, without noise. The public methods are in evolution_gradient.jl.
#
# The states live on the product basis of the node's children, where H is applied and never formed. The derivative of J along
# f_k(t) is 2π Im ⟨y(t)|O_k|x(t)⟩, taken here from the states themselves. The forward states are not stored. The solve
# backward carries x next to y, as one stack [x y] of 2m kets under the same H.

function _bare_gradient(loss, sys, drives, ψ0, T, node; alg, kwargs...)
    (; problem, H, fs, ω, children) = _bare_problem(sys, drives, ψ0, T, node; kwargs...)
    uT, reached = _bare_forward(problem, alg, children)
    ψT = TimeEvolution._rotate_back(ω, Array(uT), T, false)
    value, cotangent = _checked_loss(loss(copy(ψT)), ψT)
    # the solver sees a y as large as the states, or its error control would miss a small one
    scale = iszero(cotangent) ? 1.0 : norm(cotangent) / norm(ψT)

    N, m = size(uT, 1), size(uT, 2)
    ports = [KronFreeApply(P.H, P.scale, P.shift) for P in H.ops]          # 2π O_k, with buffers for m columns and not 2m
    u = similar(uT, N, 2m); x, y = view(u, :, 1:m), view(u, :, m+1:2m); Ax = similar(x)
    slope(A) = imag(dot(y, _apply!(A, Ax, x, true, false)))                # Im ⟨y|A|x⟩
    copyto!(u, Matrix{ComplexF64}(hcat(ψT, cotangent ./ scale)))
    dT = scale * (slope(H.H0) + sum(fs[k](problem.p, T) * slope(ports[k]) for k in eachindex(fs); init=0.0))

    u .*= cis.(H.Ω .* T)                                                   # back into the frame of the solve
    backward = SciMLBase.init(SciMLBase.remake(problem; u0=copy(u), tspan=(T, 0.0)), alg; save_everystep=false, dense=false, calck=true)
    factors = map(_squared_factors, ports); rule = _gauss_rule(_points_per_panel(alg))
    times, weights, along = Float64[], Float64[], Vector{Float64}[]
    for step in backward
        populations = [_child_populations(step.u, c) for c in children]
        speed = maximum(P² -> _product_speed(P², populations, children, m), factors; init=0.0)
        for (t, w) in _gauss_points(step.t, step.tprev, _panels(speed, step.tprev - step.t), rule)
            step(u, t); u .*= cis.(-H.Ω .* t)                              # both states at t, in the lab frame
            push!(times, t); push!(weights, w); push!(along, [w * scale * slope(P) for P in ports])
        end
    end
    backward.t == 0 || error("the solve backward in time stopped at t = $(backward.t) with $(backward.sol.retcode)")

    _warn_children(reached, children)
    drive_cotangents = [d[k] for d in reverse(along), k in eachindex(fs)]
    return (; value, noise=0.0, parameters=(;), T=dT, energies=nothing, ports=nothing, times=reverse(times), weights=reverse(weights),
            drives=drive_cotangents, jumps=nothing, dephasing=nothing, top_population=maximum(reached))
end

# The value alone, from the solve forward in time
function _bare_value(value, sys, drives, ψ0, T, node; alg, maxlog, kwargs...)
    (; problem, ω, children) = _bare_problem(sys, drives, ψ0, T, node; kwargs...)
    uT, reached = _bare_forward(problem, alg, children)
    _warn_children(reached, children; maxlog)
    return Float64(value(TimeEvolution._rotate_back(ω, Array(uT), T, false)))
end

# What both need for the solve forward in time, after the checks of the node and of the form of the drives
function _bare_problem(sys, drives, ψ0, T, node; on, shortest_feature=nothing, params=QuantumToolbox.NullParameters(), reltol=1e-6,
                       abstol=reltol / 10, tstops=Float64[], wrt=(), jumps=nothing, dephasing=nothing)
    (wrt isa Symbol || !isempty(wrt)) && _dressed_only("wrt", "The bare basis has no derivatives along circuit parameters")
    for (name, rates) in (("jumps", jumps), ("dephasing", dephasing))
        rates === nothing || _dressed_only(name, "Noise to first order is not built for the bare basis, and drive_liouvillian takes rates there")
    end
    dims = materialized(sys, node).dims; N = prod(dims)
    _check_start(ψ0, N, T, :bare)
    fs = [RealCoefficient(f, i, string(k), _real_gradient) for (i, (k, f)) in enumerate(drives)]
    H, frame = drive_hamiltonian(sys, Pair[k => f for ((k, _), f) in zip(drives, fs)], node; basis=:bare, frame=:interaction, on, batch=true)
    for ((k, _), P) in zip(drives, H.data.op.ops)
        ishermitian(P.H) || throw(ArgumentError("the port $k is not Hermitian, so it cannot drive a Hamiltonian"))
    end
    start = Qobj(adapt(on, Array{ComplexF64}(ψ0.data)); type=ψ0.type, dims=ψ0.dimensions)
    problem = sesolveProblem(H, start, [0.0, T]; params, reltol, abstol, tstops, saveat=Float64[], progress_bar=Val(false),
                             callback=skipped_pulse_check(H; shortest_feature)).prob           # checks both solves
    return (; problem, H=H.data.op, fs, frame.ω, children=_children(sys, node, dims))
end
@noinline _dressed_only(name, why) =
    throw(ArgumentError("$name works with basis=:dressed only. $why. Leave it out or take the dressed basis"))

# The final states, and the largest population in the highest states of each child during the solve
function _bare_forward(problem, alg, children)
    forward = SciMLBase.init(problem, alg; save_everystep=false, dense=false)
    top(u) = [maximum(sum(view(_child_populations(u, c), c.top, :); dims=1)) for c in children]
    reached = top(forward.u)
    for step in forward
        reached = max.(reached, top(step.u))
    end
    forward.t == problem.tspan[2] || error("the solve forward in time stopped at t = $(forward.t) with $(forward.sol.retcode)")
    return forward.u, reached
end

# ---- the children of the node, the axes of its product basis

function _children(sys, node, dims)
    return map(enumerate(_axis_frequencies(sys, node))) do (a, ω)
        ch = node.children[a]; basis = ch isa Pair
        # the points of a periodic grid cover the circle, so none of them stands for a state that is missing
        top = basis && ch.second isa KronFreeCircuits.PeriodicGrid ? (1:0) : _top_states(ω)
        cure = basis ? "Enlarge its basis" : ch isa Node ? "Raise its keep" : "Give it more states"
        (; left=prod(dims[1:a-1]), n=dims[a], turns=abs.(ω .- ω'), top, modes=join(KronFreeCircuits._child_modes(ch), ", "), cure)
    end
end

# The population of each state of one child, for each column of a block on the product basis, on the host
_child_populations(ψ, c) = Array(reshape(sum(abs2, reshape(ψ, c.left, c.n, :, size(ψ, 2)); dims=(1, 3)), c.n, size(ψ, 2)))

# The factors of a port as pairs of a child's number and the squared matrix elements there
_squared_factors(P) = [(a, abs2.(Array(KronFreeCircuits.dense(op)))) for t in KronFreeCircuits._axis_terms(P.H) for (a, op) in t.factors]

# The highest frequency of ⟨y|O|x⟩ in rad/ns, where a joint port adds those of its factors. The other children do not turn a
# matrix element of one child, so the populations summed over them bound its size. x has the first m columns and y the others.
function _product_speed(P², populations, children, m)
    return sum(P²; init=0.0) do (a, p²)
        x, y = view(populations[a], :, 1:m), view(populations[a], :, m+1:2m)
        _transition_speed(vec(sum(y; dims=2)), vec(sum(x; dims=2)), p², children[a].turns)
    end
end

function _warn_children(reached, children; maxlog=10)
    for (p, c) in zip(reached, children)
        p > TOP_POPULATION && @warn "evolution_gradient: the evolution reaches population $(round(p; sigdigits=2)) in the highest " *
            "quarter of the $(c.n) states of the child on modes $(c.modes), which may be too few. $(c.cure) and compare" maxlog
    end
    return nothing
end

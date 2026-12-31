# evolution_gradient in the bare basis, without noise. The public methods are in evolution_gradient.jl.
#
# The states live on the product basis of the node's children, where H is applied and never formed. The derivative of J along
# f_k(t) is 2π Im ⟨y(t)|O_k|x(t)⟩, taken here from the states themselves. The forward states are not stored. The solve
# backward carries x next to y, as one stack [x y] of 2m kets under the same H.

function _bare_gradient(run, loss, sys, drives, ψ0, T, node; on, alg, reltol, kwargs...)
    (; problem, H, fs, ω, children) = _bare_problem(sys, drives, ψ0, T, node; on, reltol, kwargs...)
    _warn_start(run, loss, ψ0, eigenvectors(sys, node))
    uT, reached = _bare_forward(problem, alg, children)
    ψT = TimeEvolution._rotate_back(ω, Array(uT), T, false)
    value, cotangent = _checked_loss(loss(copy(ψT)), ψT)
    # the solver sees a y as large as the states, or its error control would miss a small one
    scale = iszero(cotangent) ? 1.0 : norm(cotangent) / norm(ψT)

    N, m = size(uT, 1), size(uT, 2)
    ports = [KronFreeApply(P.H, P.scale, P.shift) for P in H.ops]          # 2π O_k, with buffers of their own for a block
    u = copyto!(similar(uT, N, 2m), Matrix{ComplexF64}(hcat(ψT, cotangent ./ scale)))
    x, y = view(u, :, 1:m), view(u, :, m+1:2m)
    slope(A) = imag(dot(y, _apply!(A, similar(x), x, true, false)))        # Im ⟨y|A|x⟩
    dT = scale * (slope(H.H0) + sum(fs[k](problem.p, T) * slope(ports[k]) for k in eachindex(fs); init=0.0))

    u .*= cis.(H.Ω .* T)                                                   # back into the frame of the solve
    backward = SciMLBase.init(SciMLBase.remake(problem; u0=copy(u), tspan=(T, 0.0)), alg; save_everystep=false, dense=false,
                              calck=true, _solver_options(u)...)
    factors = [_factors(P, on) for P in ports]; tones = _tones(drives); q = _points_per_panel(alg); rule = _gauss_rule(q)
    block = PointBlock(u); K = length(block.times); along = [similar(u, Float64, 0) for _ in ports]
    X = similar(u, N, m, K); AX = similar(X)
    function add_block()
        U = only(block.states); phase = cis.(-H.Ω .* _along(on, block.times))             # both states in the lab frame
        X .= phase .* view(U, :, 1:m, :)
        for (P, d) in zip(ports, along)
            _apply!(P, AX, X, true, false)
            AX .*= conj.(phase .* view(U, :, m+1:2m, :))
            append!(d, imag.(vec(sum(AX; dims=(1, 2)))))
        end
    end
    for step in backward
        size_u = abs.(step.u); size_x, size_y = view(size_u, :, 1:m), view(size_u, :, m+1:2m)
        speeds = _product_speeds(factors, size_y, size_x, children, minimum(reltol))
        speed = maximum(_panel_speed(terms, q, tone) for (terms, tone) in zip(speeds, tones); init=0.0)
        for (t, w) in _gauss_points(step.t, step.tprev, _panels(speed, step.tprev - step.t), rule)
            _add_point!(add_block, block, (step,), t, w)
        end
    end
    add_block()
    backward.t == 0 || _stopped("backward", backward.t, backward.sol.retcode)
    _check_finite(backward.u, "backward", backward.t)

    _warn_children(run, reached, children)
    times, weights, slopes = _in_order(block, along)
    return (; value, noise=0.0, parameters=(;), T=dT, energies=nothing, ports=nothing, times, weights,
            drives=scale .* weights .* slopes, jumps=nothing, dephasing=nothing, top_population=maximum(reached))
end

# The value alone, from the solve forward in time
function _bare_value(value, sys, drives, ψ0, T, node; alg, run, kwargs...)
    (; problem, ω, children) = _bare_problem(sys, drives, ψ0, T, node; kwargs...)
    _warn_start(run, value, ψ0, eigenvectors(sys, node))
    uT, reached = _bare_forward(problem, alg, children)
    _warn_children(run, reached, children)
    return Float64(value(TimeEvolution._rotate_back(ω, Array(uT), T, false)))
end

# What both need for the solve forward in time, after the checks of the node and of the form of the drives
function _bare_problem(sys, drives, ψ0, T, node; on, shortest_feature=nothing, params=QuantumToolbox.NullParameters(), reltol=1e-6,
                       abstol=reltol / 10, tstops=Float64[], wrt=(), jumps=nothing, dephasing=nothing)
    (wrt isa Union{Symbol,Derivatives} || !isempty(wrt)) && _dressed_only("wrt", "The bare basis has no derivatives along circuit parameters")
    for (name, rates) in (("jumps", jumps), ("dephasing", dephasing))
        rates === nothing || _dressed_only(name, "Noise to first order is not built for the bare basis, and drive_liouvillian takes rates there")
    end
    dims = materialized(sys, node).dims; N = prod(dims)
    _check_start(ψ0, N, T, :bare)
    fs = [AnyDrive(RealCoefficient(f, i, string(k), _real_gradient)) for (i, (k, f)) in enumerate(drives)]
    H, frame = drive_hamiltonian(sys, Pair[k => f for ((k, _), f) in zip(drives, fs)], node; basis=:bare, frame=:interaction, on, batch=true)
    for ((k, _), P) in zip(drives, H.data.op.ops)
        ishermitian(P.H) || _not_hermitian(k, "product states", "Hamiltonian")
    end
    problem = sesolveProblem(H, _start_on(on, ψ0), [0.0, T]; params, reltol, abstol, tstops=_solver_stops(drives, tstops, T), saveat=Float64[],
                             progress_bar=Val(false), callback=skipped_pulse_check(H; shortest_feature)).prob           # checks both solves
    return (; problem, H=H.data.op, fs, frame.ω, children=_children(sys, node, dims, on))
end
@noinline _dressed_only(name, why) =
    throw(ArgumentError("$name works with basis=:dressed only. $why. Leave it out, or take the dressed basis and build a start " *
                        "state or density of your own from qt_ket there"))

# With every state kept a ψ0 of the user from the dressed basis fits by its size. A column is right without a doubt when both bases read
# it as the same state, or when it is a column of V, the dressed states, and no product state.
function _warn_start(run, loss, ψ0, V)
    (loss isa OwnStart || size(V, 2) < size(V, 1)) && return nothing
    clear(ψ) = V * ψ ≈ ψ || count(!iszero, ψ) > 1 && any(==(ψ), eachcol(V))
    all(clear, eachcol(Array(ψ0.data))) || @warn "evolution_gradient: ψ0 is read as amplitudes on the $(size(V, 1)) product states. " *
        "The node keeps as many dressed states, so a state of the dressed basis fits too and gives a wrong loss. Ignore this if ψ0 comes " *
        "from qt_ket with basis=:bare or from columns of eigenvectors(sys, node). A gate_loss never " *
        "warns" maxlog=_warnings(run) _id=(:start_state, run)
    return nothing
end

# The final states, and the largest population in the highest states of each child during the solve
function _bare_forward(problem, alg, children)
    forward = SciMLBase.init(problem, alg; save_everystep=false, dense=false, _solver_options(problem.u0)...)
    reached = [_child_top_populations(forward.u, c) for c in children]
    for step in forward, (r, c) in zip(reached, children)
        r .= max.(r, _child_top_populations(step.u, c))
    end
    forward.t == problem.tspan[2] || _stopped("forward", forward.t, forward.sol.retcode)
    _check_finite(forward.u, "forward", forward.t)
    return forward.u, maximum.(reached)
end

# ---- the children of the node, the axes of its product basis

function _children(sys, node, dims, on)
    return map(enumerate(_axis_frequencies(sys, node))) do (a, ω)
        ch = node.children[a]; basis = ch isa Pair
        # the points of a periodic grid cover the circle, so none of them stands for a state that is missing
        top = basis && ch.second isa KronFreeCircuits.PeriodicGrid ? (1:0) : _top_states(ω)
        cure = basis ? "Enlarge its basis" : ch isa Node ? "Raise its keep" : "Give it more states"
        (; left=prod(dims[1:a-1]), n=dims[a], turns=abs.(ω .- ω'), top=adapt(on, collect(top)), modes=join(KronFreeCircuits._child_modes(ch), ", "), cure)
    end
end

# The population in the highest states of one child, for each column of a block on the product basis
function _child_top_populations(ψ, c)
    populations = reshape(sum(abs2, reshape(ψ, c.left, c.n, :, size(ψ, 2)); dims=(1, 3)), c.n, :)
    return sum(@inbounds(view(populations, c.top, :)); dims=1)             # a check of the indices would wait for a device
end

# The factors P of a port, each with the number of its child, |P| where the states live and |P|² on the host
function _factors(port, on)
    ops = [(a, abs.(Array(KronFreeCircuits.dense(op)))) for t in KronFreeCircuits._axis_terms(port.H) for (a, op) in t.factors]
    return [(; a, P=adapt(on, P), P²=abs2.(P)) for (a, P) in ops]
end

# For each port the two frequencies of `_term_speeds` for ⟨y|O|x⟩ from the sizes |y| and |x|, where a joint port adds those of its
# factors. The term of the elements i and j of one factor has the size |P_ij| M_ij with M_ij = Σ |y_i| (|Q| |x|)_j, summed over the
# other children and the columns. Q are the other factors, which move their children in the same term. All M come in one read.
function _product_speeds(ports, y, x, children, reltol)
    speeds = [(0.0, 0.0) for _ in ports]
    moved(port, a) = foldl((v, q) -> q.a == a ? v : _on_child(q.P, v, children[q.a]), port; init=x)
    Ms = [_by_child(y, children[a]) * _by_child(moved(port, a), children[a])' for port in ports for (; a) in port]
    isempty(Ms) && return speeds                                           # no port moves a child
    entries = Array(reduce(vcat, vec.(Ms))); used = 0
    for (k, port) in enumerate(ports), (; a, P²) in port
        M = reshape(entries[used .+ eachindex(P²)], size(P²)); used += length(P²)
        speeds[k] = speeds[k] .+ _term_speeds(M .* M, P², children[a].turns, reltol)
    end
    return speeds
end
# A block on the product basis with the states of one child as its rows, and a matrix applied to that child
_by_child(v, c) = reshape(permutedims(reshape(v, c.left, c.n, :), (2, 1, 3)), c.n, :)
_on_child(P, v, c) = reshape(permutedims(reshape(P * _by_child(v, c), c.n, c.left, :), (2, 1, 3)), size(v))

function _warn_children(run, reached, children)
    for (p, c) in zip(reached, children)
        p > TOP_POPULATION && @warn "$(_evolution(run)) reaches population $(round(p; sigdigits=2)) in the highest " *
            "quarter of the $(c.n) states of the child on modes $(c.modes), which may be too few. $(c.cure) and " *
            "compare" maxlog=_warnings(run) _id=(c.modes, run)
    end
    return nothing
end

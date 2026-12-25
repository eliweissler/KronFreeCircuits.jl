# The gradient of a loss of the final states by the adjoint method (docstring in src/quantumtoolbox.jl).
#
# With J a function of the final states x(T) and y(T) its cotangent, a change dH(t) of the Hamiltonian changes J by
#     dJ = ∫ Im ⟨y(t)| dH(t) |x(t)⟩ dt,     H = 2π [E − E₀ + Σ_k f_k(t) P_k],
# where y(t) solves the same Schrödinger equation backwards from y(T). The ports P_k are real here, so all that enters
# is the real matrix G_ab = Im(conj(y_a) x_b), summed over the states of a stack. The derivatives of J are the time
# integrals of 2π G_aa for the energy E_a, of 2π f_k G for P_k, and 2π Σ_ab P_ab G_ab for f_k(t) itself.
#
# G_ab turns at the frequency E_a − E_b, also where a weak drive lets the solver take long steps. So each step is cut into
# panels in which the matrix elements that matter turn by at most PANEL_PHASE, with four Gauss points in each.

function evolution_gradient(loss, sys::System, drives::AbstractVector, ψ0::QuantumObject, T::Real,
                            node::Node=sys.root.node; wrt=(), params=QuantumToolbox.NullParameters(), reltol=1e-6,
                            abstol=reltol / 10, alg=QuantumToolbox.DP5(), tstops=Float64[])
    _check_node(sys, node)
    _check_drives(drives)
    E = energies(sys, node); n = length(E)
    portkeys = [k for (k, _) in drives]
    fs = [RealCoefficient(f, i, string(k), _real_gradient) for (i, (k, f)) in enumerate(drives)]
    ports = Matrix{Float64}[_real_port_matrix(sys, k, node, n) for k in portkeys]
    _check_start(ψ0, n, T)
    dcircuit = _circuit_derivatives(sys, wrt, portkeys, node)

    H, frame = drive_hamiltonian(sys, Pair[k => f for (k, f) in zip(portkeys, fs)], node; frame=:interaction)
    lab(ψ, t) = to_lab(frame, ψ, t; density=false)
    problem = sesolveProblem(H, ψ0, [0.0, T]; params, reltol, abstol, tstops, saveat=Float64[], progress_bar=Val(false)).prob
    forward = SciMLBase.solve(problem, alg; save_everystep=true, dense=true)
    SciMLBase.successful_retcode(forward) || error("the solve forward in time stopped with $(forward.retcode)")

    ψT = lab(forward.u[end], T)
    value, cotangent = _checked_loss(loss(copy(ψT)), ψT)
    scale = iszero(cotangent) ? 1.0 : norm(cotangent) / norm(ψT)           # the solver sees a y as large as the states
    integral = GradientIntegral(n, length(drives))
    G = _overlap!(integral.G, cotangent, ψT)
    dT = 2π * (dot(E .- minimum(E), diag(G)) + sum(fs[k](params, T) * dot(ports[k], G) for k in eachindex(fs); init=0.0))

    # calck keeps what step(t) needs to interpolate, which the solver otherwise drops when it saves nothing
    backward = SciMLBase.init(SciMLBase.remake(problem; u0=lab(cotangent ./ scale, -T), tspan=(T, 0.0)), alg;
                              save_everystep=false, dense=false, calck=true)
    squares = [(abs2.(P), abs2.(P .* (frame.ω .- frame.ω'))) for P in ports]
    for step in backward
        speed = maximum(s -> _transition_speed(step.u, forward(step.t), s...), squares; init=0.0)
        panels = max(1, ceil(Int, speed * (step.tprev - step.t) / PANEL_PHASE))
        for (t, w) in _gauss_points(step.t, step.tprev, panels)
            x = lab(forward(t), t); y = scale .* lab(step(t), t)
            _add_point!(integral, x, y, t, w, ports, [f(params, t) for f in fs])
        end
    end
    backward.t == 0 || error("the solve backward in time stopped at t = $(backward.t) with $(backward.sol.retcode)")

    dE, dP = integral.energies, integral.ports
    dE[argmin(E)] -= sum(dE)                                               # the energies count from the lowest one
    parameters = map(d -> dot(dE, d.energies) + sum(dot.(dP, d.ports); init=0.0), dcircuit)
    times = reverse(integral.times); weights = reverse(integral.weights)
    drive_cotangents = reduce(vcat, reverse(transpose.(integral.drives)); init=zeros(0, length(fs)))
    return (; value, parameters, T=dT, energies=dE, ports=dP, times, weights, drives=drive_cotangents)
end
evolution_gradient(loss, sys::System, drives, ψ0::QuantumObject, T::Real, node::Node=sys.root.node; kwargs...) =
    _drives_form(drives)

# The integrals over the points visited so far, and the overlap matrix G of the last one
struct GradientIntegral
    G::Matrix{Float64}
    energies::Vector{Float64}
    ports::Vector{Matrix{Float64}}
    times::Vector{Float64}
    weights::Vector{Float64}
    drives::Vector{Vector{Float64}}       # per point, its weight times ∂J/∂f_k(t)
end
GradientIntegral(n, K) = GradientIntegral(zeros(n, n), zeros(n), [zeros(n, n) for _ in 1:K], Float64[], Float64[], Vector{Float64}[])

# G_ab = Σ_j Im(conj(y_aj) x_bj)
function _overlap!(G, y, x)
    mul!(G, real.(y), transpose(imag.(x)))
    return mul!(G, imag.(y), transpose(real.(x)), -1, 1)
end

function _add_point!(integral, x, y, t, w, ports, f)
    G = _overlap!(integral.G, y, x)
    integral.energies .+= 2π * w .* view(G, diagind(G))
    for k in eachindex(ports)
        integral.ports[k] .+= (2π * w * f[k]) .* G
    end
    push!(integral.times, t); push!(integral.weights, w)
    push!(integral.drives, [2π * w * dot(P, G) for P in ports])
    return nothing
end

const PANEL_PHASE = 1.5                                                    # rad
const GAUSS_POINTS = (-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526)
const GAUSS_WEIGHTS = (0.34785484513745385, 0.6521451548625461, 0.6521451548625461, 0.34785484513745385)

# The Gauss points of the interval from a to b cut into equal panels, latest first, and their weights
function _gauss_points(a, b, panels)
    h = (b - a) / panels
    return ((b - h * (j - 1 / 2 + ξ / 2), h * w / 2) for j in 1:panels for (ξ, w) in zip(GAUSS_POINTS, GAUSS_WEIGHTS))
end

# The root mean square frequency, in rad/ns, of the terms conj(y_a) P_ab x_b of ⟨y|P|x⟩, given P² and P²ω² entry by entry
function _transition_speed(y, x, P², P²ω²)
    py, px = vec(sum(abs2, y; dims=2)), vec(sum(abs2, x; dims=2))
    total = dot(py, P², px)
    return iszero(total) ? 0.0 : sqrt(dot(py, P²ω², px) / total)
end

# For each parameter of `wrt`, the derivatives of the energies and of the drives' ports
function _circuit_derivatives(sys, wrt, portkeys, node)
    names = wrt isa Symbol ? (wrt,) : Tuple(wrt)
    isempty(names) && return (;)
    d = derivatives(sys; wrt=names)
    along(x) = (; energies=energies(d, x, node), ports=[port(d, x, _keyvec(k), node) for k in portkeys])
    return NamedTuple(x => along(x) for x in d.wrt)
end

_real_gradient(x) = ". evolution_gradient takes coefficients that return real numbers"

function _real_port_matrix(sys, key, node, n)
    P = _dressed_port(sys, key, node, n)
    eltype(P) <: Real || throw(ArgumentError("the port $key is complex in the dressed basis, and evolution_gradient takes real ports only"))
    _hermitian_port(sys, key, node, n, P) || throw(ArgumentError("the port $key is not Hermitian on the kept states, so it cannot drive a Hamiltonian"))
    return P
end

function _check_start(ψ0, n, T)
    isket(ψ0) || isoper(ψ0) || throw(ArgumentError("the start state must be a ket or a stack of kets from qt_ket, got a $(ψ0.type)"))
    size(ψ0.data, 1) == n || throw(DimensionMismatch("the start state has $(size(ψ0.data, 1)) rows and the node keeps $n " *
                                                     "states. Build it with qt_ket in the dressed basis, without n"))
    0 < T < Inf || throw(ArgumentError("T must be positive and finite, got $T"))
    return nothing
end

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

# The gradient of a loss of the final densities of a master equation, noise=:master of evolution_gradient (docstring in
# src/timeevolution/quantumtoolbox.jl).
#
# Each Hermitian start matrix ρ_s obeys dρ/dt = L(t) ρ. A_s starts as the Hermitian part of the cotangent of J along ρ_s(T) and obeys
# dA/dt = −L'(t) A backwards, where L' is L with the drives reversed and the jumps transposed (`_reversed`). Then tr(A_s ρ_s) stands
# still for each s, and a change of L changes J by
#     dJ = Σ_s ∫ tr(A_s dL ρ_s) dt = 2 Σ_s ∫ Im tr(A_s dH ρ_s) dt + Σ_ij dR_ij Σ_s ∫ [(A_s)_ii (ρ_s)_jj − Re (ρ_s A_s)_jj] dt
#                                                                + 2 Σ_l dg_l Σ_s ∫ [(A_s)_ll (ρ_s)_ll − Re (ρ_s A_s)_ll] dt.
# The first part is the integral of evolution_gradient.jl with the columns of all A_s as y and those of all ρ_s as x, times two. The
# phases that the frame puts on the columns cancel, so the rows alone turn. All of this needs a Hermitian A_s, and so does the
# kernel, which takes the commutator from one product.
#
# The solver takes the error of a small entry in units of `abstol`, and nearly all entries are small. So every ρ_s and A_s goes to it with
# Frobenius norm one, and the two norms come back in the integrals. A multiple of 1 in A_s never moves and adds nothing, so it
# is taken off before that.
#
# Only the states at the steps of the solve forward are kept. On the way back each of these steps is done once more from its start
# state, which gives the state at any time in it. The points of the integrals are those of `_integrate_back!`.

function _master_gradient(run, loss, sys, drives, ρ0, T, node; dcircuit, on, alg, params, reltol, abstol, jumps, dephasing, kwargs...)
    (; E, fs, ports, generator, problem, ω, sizes) =
        _master_problem(sys, drives, ρ0, T, node; on, params, reltol, abstol, jumps, dephasing, kwargs...)
    n, m = length(E), length(sizes); with_ports = run === nothing || !isempty(dcircuit); members(x) = reshape(x, 1, 1, m)
    (; reached, states, times, lengths) = _master_forward(problem, alg, E, sizes, on; keep=true)
    uT = states[end]; host = Array(uT)
    ρT = _lab_densities(host, ω, T, sizes)
    value, cotangent = _checked_loss(loss(copy(ρT)), ρT)
    A = ComplexF64.(cotangent .+ conj.(permutedims(cotangent, (2, 1, 3)))) ./ 2
    foreach(_without_trace!, eachslice(A; dims=3))
    A .*= cis.((ω .- ω') .* T)                                             # into the frame of the solve
    # ∂J/∂T = Σ_s tr(A_s dρ_s/dt) in the lab frame, where H₀ adds 2 Im tr(A_s H₀ ρ_s) to what the generator gives
    dρ = similar(uT); problem.f(dρ, uT, params, T)
    dT = real(dot(A, reshape(reshape(Array(dρ), n, :) .- 2im .* ω .* reshape(host, n, :), n, n, m) .* members(sizes)))
    size_A = _norms(A); factors = sizes .* size_A                          # these go back into the integrals. Zero for a matrix of zeros

    forward = StepsAgain(problem, alg, states, times, lengths)
    reversed = KronFreeSciMLOperator(_reversed(generator), n^2, true; hermitian=false, constant=false)
    adjoint = SciMLBase.ODEFunction{true}() do dA, A, p, t
        SMO.update_coefficients!(reversed, A, p, t)
        mul!(dA, reversed, A, -1, false)
        return nothing
    end
    u = adapt(on, reshape(_unit(A, size_A), n^2, m))
    backward = SciMLBase.init(SciMLBase.remake(problem; f=adjoint, u0=u, tspan=(T, 0.0)), alg; calck=true, internalnorm=_stack_norm(size_A))

    Ω = adapt(on, ω); block = PointBlock(uT, u); integral = GradientIntegral(on, ports, Ω, block, with_ports)
    columns = adapt(on, reshape(repeat(factors; inner=n), 1, :))           # the factor of each column of the densities
    rates = jumps === dephasing === nothing ? nothing : RateSums(fill!(similar(Ω, n, n), 0), fill!(similar(Ω), 0), adapt(on, factors))
    function add_block()
        rates === nothing || _add_rates!(rates, on, block)                 # before the rows are turned
        _add_block!(integral, on, block, fs, params, 2 .* columns)
    end
    fastest = _fastest_term(on, ports, drives, Ω, alg, reltol); S = similar(uT, n, n); M² = similar(Ω, n, n)
    least = (minimum(abstol) * sum(factors))^2                             # a matrix of zeros stays one and has no noise
    speed(A, ρ) = fastest(_term_squares!(M², S, A, ρ, columns, least))
    _integrate_back!(add_block, block, backward, forward, times, states, speed, alg)
    _check_again(forward)

    _warn_unreliable(run, reached, 0.0, n)
    dR, dg = rates === nothing ? (nothing, nothing) : _rate_derivatives(rates)
    integrals = _collected(integral, block, E, with_ports, dcircuit)
    dP = with_ports ? [(P .+ P') ./ 2 for P in integrals.ports] : nothing  # a change of a port is Hermitian, so the rest says nothing
    return (; value, noise=nothing, integrals.parameters, T=dT, integrals.energies, ports=dP, integrals.times, integrals.weights,
            integrals.drives, jumps=dR, dephasing=dg, top_population=reached)
end

# The value alone, from the same solve forward in time
function _master_value(value, sys, drives, ρ0, T, node; on, alg, run, kwargs...)
    (; E, problem, ω, sizes) = _master_problem(sys, drives, ρ0, T, node; on, kwargs...)
    (; reached, states) = _master_forward(problem, alg, E, sizes, on; keep=false)
    _warn_unreliable(run, reached, 0.0, length(E))
    return Float64(value(_lab_densities(Array(states[end]), ω, T, sizes)))
end

# What both need for the solve forward in time, after the checks of the node and of the form of the drives. The state has one
# column of n² entries for each density.
function _master_problem(sys, drives, ρ0, T, node; on, shortest_feature=nothing, params=QuantumToolbox.NullParameters(), reltol=1e-6,
                         abstol=reltol / 10, tstops=Float64[], jumps=nothing, dephasing=nothing)
    E = energies(sys, node); n = length(E)
    start = _start_densities(ρ0, n); m = size(start, 3); _check_length(T)
    fs, ports = _coefficients_and_ports(sys, drives, node, n)
    L, frame = _dressed_liouvillian(sys, Pair[k => f for ((k, _), f) in zip(drives, fs)], node, nothing, jumps, dephasing, nothing, :interaction, on)
    sizes = _norms(start); u0 = adapt(on, reshape(_unit(start, sizes), n^2, m))
    problem = SciMLBase.ODEProblem{true,SciMLBase.FullSpecialize}(L.data, u0, (0.0, Float64(T)), params; reltol, abstol,
        tstops=_solver_stops(drives, tstops, T), _solver_options(u0)..., internalnorm=_stack_norm(sizes), save_everystep=false, dense=false,
        callback=skipped_pulse_check(L; shortest_feature))                 # checks both solves
    return (; E, fs, ports, generator=L.data.op, problem, frame.ω, sizes)
end

# The start matrices side by side as an n×n×m array on the host
function _start_densities(ρ0, n)
    ρ0 isa AbstractVector || throw(ArgumentError("noise=:master starts from a vector of densities, such as [ket2dm(ψ)] for a ket ψ, " *
                                                 "got a $(nameof(typeof(ρ0.type)))"))
    isempty(ρ0) && throw(ArgumentError("there are no start densities. noise=:master needs at least one, such as [ket2dm(ψ)]"))
    return stack(enumerate(ρ0)) do (s, ρ)
        ρ isa QuantumObject && isoper(ρ) || throw(ArgumentError("the start matrix $s must be an Operator Qobj, got a " *
            "$(ρ isa QuantumObject ? nameof(typeof(ρ.type)) : typeof(ρ)). Give ket2dm(ψ) for a ket ψ and Qobj(ρ; dims=$n) for a matrix ρ"))
        size(ρ.data) == (n, n) || throw(DimensionMismatch("the start matrix $s has the size $(size(ρ.data)) and the node keeps $n " *
            "states. Build it from qt_ket in the dressed basis, without n"))
        x = Array{ComplexF64}(ρ.data)
        all(isfinite, x) || throw(ArgumentError("the start matrix $s is not finite"))
        norm(x - x') <= 1e-10 * norm(x) || throw(ArgumentError("the start matrix $s is not Hermitian, and the master equation would evolve " *
            "it wrongly. Evolve (ρ + ρ')/2 and (ρ − ρ')/2i, which are, and combine them in the loss"))
        (x .+ x') ./ 2
    end
end
_norms(x) = map(norm, eachslice(x; dims=3))
_unit(x, sizes) = x ./ reshape(ifelse.(iszero.(sizes), 1.0, sizes), 1, 1, :)                  # each matrix at norm one, but zeros stay zeros

# Rounding leaves something of a multiple of 1. At norm one it would count as a matrix, so it becomes zero.
function _without_trace!(a)
    n = size(a, 1); before = norm(a); a[diagind(a)] .-= tr(a) / n
    norm(a) <= n * eps() * before && fill!(a, 0)
    return a
end

# The error of a step is that of the whole stack, per matrix that is not zero. A matrix of zeros stays one and has no error. The average
# over all entries, which the solver takes by itself, is n times smaller, since most entries are close to zero.
_stack_norm(sizes) = (m = max(1, count(!iszero, sizes)); (u, t) -> u isa Number ? abs(u) : norm(u) / sqrt(m))

# The densities from the frame of the solve in the lab frame, at their own size
_lab_densities(u, ω, T, sizes) = (n = length(ω); reshape(u, n, n, :) .* cis.((ω' .- ω) .* T) .* reshape(sizes, 1, 1, :))

# The solve forward in time. With `keep` all its steps are there afterwards, the times and the states at their ends and their lengths
function _master_forward(problem, alg, E, sizes, on; keep)
    forward = SciMLBase.init(problem, alg); n = length(E); T = problem.tspan[2]
    top = adapt(on, [(a - 1) * n + a for a in _top_states(E)])            # of the diagonal
    populations(u) = abs.(sum(real, @inbounds(view(u, top, :)); dims=1))   # a check of the indices would wait for a device
    reached = populations(forward.u); states = [copy(forward.u)]; times = [0.0]; lengths = Float64[]
    for step in forward
        reached .= max.(reached, populations(step.u))
        keep || continue
        push!(states, copy(step.u)); push!(times, step.t); push!(lengths, step.dt)
    end
    forward.t == T || _stopped("forward", forward.t, forward.sol.retcode)
    _check_finite(forward.u, "forward", forward.t)
    keep || (states[1] = forward.u)
    return (; reached=maximum(sizes .* vec(Array(reached))), states, times, lengths)
end

# ---- the generator back in time

# L with the coefficients negated and the jumps transposed. The damping is that of L, since the rates out of a state stay what they
# are, and a table made anew from the transposed jumps would have other ones. All that a call writes is its own.
function _reversed(L::DressedLiouvillian)
    L.interaction || throw(ArgumentError("the gradient needs the generator with frame=:interaction, since H₀ would have to change its sign too"))
    return DressedLiouvillian(L.Ω, true, L.ops, map(_negated, L.fs), L.hasc, L.damp, permutedims(L.rates), copy(L.ph), similar(L.ρr),
                              similar(L.Yc), similar(L.xr), similar(L.yr), similar(L.M), similar(L.pop), similar(L.gain), -L.c, L.t)
end
_reversed(::DressedCollapse) =
    throw(ArgumentError("the gradient takes noise as the tables jumps and dephasing, and not as c_ops"))
_negated(d::AnyDrive) = (f = d.f; AnyDrive((p, t) -> -f(p, t)))

# ---- the states of the solve forward between its steps

struct StepsAgain{I,S,V}
    solvers::NTuple{2,I}                  # two, since a step back may begin in one step forward and end in the one before
    done::Vector{Int}                     # the number of the step that each of them holds
    states::Vector{S}
    times::Vector{Float64}
    lengths::Vector{Float64}              # as the solver used them. The difference of two times can be another number in the last bit
    off::V                                # Σ over the steps done again of the square of the relative distance to where they ended before
end
function StepsAgain(problem, alg, states, times, lengths)
    # without the callback and the tstops, which would change nothing in a step whose length is given
    again = SciMLBase.ODEProblem{true,SciMLBase.FullSpecialize}(problem.f, states[1], problem.tspan, problem.p)
    solver() = SciMLBase.init(again, alg; adaptive=false, dt=lengths[1], save_everystep=false, dense=false, calck=true, _solver_options(states[1])...)
    return StepsAgain((solver(), solver()), fill(typemax(Int), 2), states, times, lengths, fill!(similar(states[1], Float64, 1, 1), 0))
end
function (s::StepsAgain)(out, t)
    k = clamp(searchsortedlast(s.times, t), 1, length(s.lengths)); i = something(findfirst(==(k), s.done), argmax(s.done)); solver = s.solvers[i]
    if k != s.done[i]                                                      # in place of the later step, which the solve back has passed
        SciMLBase.reinit!(solver, s.states[k]; t0=s.times[k], tf=s.times[end], reset_dt=false)
        SciMLBase.set_proposed_dt!(solver, s.lengths[k]); SciMLBase.step!(solver)
        before = s.states[k+1]
        s.off .+= _lazy_sum((a, b) -> abs2(a - b), solver.u, before; dims=(1, 2)) ./ max.(sum(abs2, before; dims=(1, 2)), floatmin())
        s.done[i] = k
    end
    return solver(out, t)
end
_lazy_sum(f, xs...; dims) = sum(Broadcast.instantiate(Broadcast.broadcasted(f, xs...)); dims, init=0.0)      # without an array for f
_check_again(s::StepsAgain) = only(Array(s.off)) <= 1e-24 || throw(ArgumentError(
    "a step of the solve forward in time ended elsewhere when it was done again, off by $(round(sqrt(only(Array(s.off))); sigdigits=2)). " *
    "Each drive must be a function of p and t alone, without random numbers or a memory of earlier calls. If it is, alg uses " *
    "the steps before, so take a solver such as DP5() or Vern7()"))

# ---- the points of the integrals and the sums over them

# The squares of the sizes of the terms of 2 Im Σ_s tr(A_s P ρ_s) = 2 tr(P S), where S = Σ_s (ρ_s A_s − A_s ρ_s)/2i is Hermitian. The
# entries of A_s ρ_s itself can be large and cancel in S, as for a loss that counts leakage from a state that hardly leaks. Next to
# them a weak fast term would seem too small to count and be missed. Entries of S below the tolerance of the solver are its noise
# and count as zero.
function _term_squares!(M², S, A, ρ, columns, least)
    n = size(S, 1); mul!(S, reshape(A, n, :), (columns .* reshape(ρ, n, :))')
    M² .= (x -> x > least ? x : zero(x)).(abs2.(S .- S') ./ 4)
    return M²
end

# The sums for the derivatives along the rates
struct RateSums{M,V}
    gained::M                             # Σ_s ∫ (A_s)_ii (ρ_s)_jj dt
    lost::V                               # Σ_s ∫ Re (ρ_s A_s)_jj dt
    factors::V                            # of each density
end
function _add_rates!(sums::RateSums, on, block)
    n = length(sums.lost); ρ, A = (reshape(x, n, n, :) for x in block.states)
    w = reshape(sums.factors .* adapt(on, block.weights)', 1, :)
    diagonal(x) = real.(view(reshape(x, n^2, :), 1:n+1:n^2, :))
    mul!(sums.gained, w .* diagonal(A), transpose(diagonal(ρ)), true, true)
    sums.lost .+= vec(_lazy_sum((a, r, w) -> w * real(conj(a) * r), A, ρ, reshape(w, 1, 1, :); dims=(2, 3)))
    return nothing
end
function _rate_derivatives(sums::RateSums)
    gained, lost = Array(sums.gained), Array(sums.lost)
    dR = gained .- lost'; dR[diagind(dR)] .= 0                             # the diagonal of jumps is ignored
    return dR, 2 .* (diag(gained) .- lost)
end

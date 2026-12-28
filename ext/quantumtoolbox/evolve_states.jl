# Many initial states under one operator, in one solve or on several threads (docstring in
# src/timeevolution/quantumtoolbox.jl).

function evolve_states(L::AbstractQuantumObject, states::AbstractVector{<:QuantumObject}, T::Real; shortest_feature=nothing,
                       threads=nothing, stack::Bool=threads === nothing && _on_device(L), reltol=1e-8, abstol=1e-10,
                       progress_bar=Val(false), callback=nothing, kwargs...)
    threads === nothing || threads isa Integer && threads >= 1 ||
        throw(ArgumentError("threads must be a positive integer, got $(repr(threads))"))
    stack && something(threads, 1) > 1 &&
        throw(ArgumentError("a stack is one solve, so threads = $threads needs stack = false"))
    states = _start_states(L, states)
    solver = issuper(L) ? mesolve : sesolve
    check = skipped_pulse_check(L; shortest_feature)
    final((A, check), X) = solver(A, X, [0.0, T]; reltol, abstol, progress_bar, kwargs...,
                                  callback=SciMLBase.CallbackSet(check, callback)).states[end]
    stack && length(states) > 1 && return _unstacked(final((L, check), _stacked(L, states)), states)
    ntasks = min(something(threads, Threads.nthreads()), length(states))
    ntasks == 1 && return [final((L, check), ψ) for ψ in states]
    results = Vector{Any}(undef, length(states))
    next = Threads.Atomic{Int}(1)
    copies = [deepcopy((L, check)) for _ in 1:ntasks]                           # all made before any task runs
    Threads.@sync for A in copies
        Threads.@spawn while (k = Threads.atomic_add!(next, 1)) <= length(states)
            results[k] = final(A, states[k])
        end
    end
    return identity.(results)
end

# The states checked, as densities for a master equation, and on the device of `L`
function _start_states(L, states)
    isempty(states) && throw(ArgumentError("there are no states"))
    allequal(ψ.dimensions.to for ψ in states) || throw(ArgumentError("the states must all have the same dimensions"))
    if !issuper(L)
        all(isket, states) || throw(ArgumentError("a Hamiltonian takes kets. For densities use drive_liouvillian"))
        return [_moved(L, ψ) for ψ in states]
    end
    ours = L.data isa KronFreeSciMLOperator
    return map(states) do ψ
        isket(ψ) || isoper(ψ) || throw(ArgumentError("a master equation takes kets and densities, got a $(ψ.type)"))
        ρ = ket2dm(ψ)
        ours && norm(ρ.data - ρ.data') > 1e-10 * norm(ρ.data) &&
            throw(ArgumentError("a start density is not Hermitian, and the master equation would evolve it wrongly"))
        _moved(L, ρ)
    end
end

# The states as the columns of one matrix, a state of the solver, and back
function _stacked(L, states)
    L.data isa KronFreeSciMLOperator && !L.data.batch &&
        throw(ArgumentError("a bare Hamiltonian must be built with batch=true to evolve a stack of states"))
    m = QuantumToolbox.Space(length(states))
    columns = issuper(L) ? QuantumToolbox.LiouvilleSpace(QuantumToolbox.Dimensions(m, QuantumToolbox.Space(1))) : m
    return Qobj(reduce(hcat, [vec(ψ.data) for ψ in states]); type=L.type, dims=QuantumToolbox.Dimensions(L.dimensions.to, columns))
end
_unstacked(X, states) =
    [Qobj(reshape(X.data[:, k], size(ψ)); type=ψ.type, dims=ψ.dimensions) for (k, ψ) in enumerate(states)]

_on_device(L) = L.data isa KronFreeSciMLOperator && !_on_host(_op_storage(L.data.op))
function _moved(L, ψ)
    _on_device(L) && _on_host(ψ.data) || return ψ
    x = copyto!(similar(_op_storage(L.data.op), ComplexF64, size(ψ)), Array{ComplexF64}(ψ.data))
    return Qobj(x; type=ψ.type, dims=ψ.dimensions)
end

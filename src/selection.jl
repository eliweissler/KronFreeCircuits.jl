# The data a node stores and a selection rule inspects, real for a real node (and a real-character port of it) and
# complex otherwise.
const NodeMatrix = Union{Matrix{Float64},Matrix{ComplexF64}}

# `A` as a `NodeMatrix`: `Matrix{Float64}` for a real element type, else `Matrix{ComplexF64}` (no copy when it already is one).
_node_matrix(A::AbstractMatrix{<:Real}) = convert(Matrix{Float64}, A)
_node_matrix(A::AbstractMatrix) = convert(Matrix{ComplexF64}, A)

# `A' * B` in the promoted element type of the two (BLAS has no mixed real–complex gemm).
function _overlap(A::AbstractMatrix, B::AbstractMatrix)
    T = promote_type(eltype(A), eltype(B))
    return convert(Matrix{T}, A)' * convert(Matrix{T}, B)
end

"""
    SelectionContext(energies, vectors, ports, previous[, reference])

What a selection rule may inspect after a node is diagonalized. It holds the computed `energies`,
the eigenvector columns `vectors`, the port matrices in the eigenbasis keyed by `(mode, port)`,
`previous`, the node's previous `MaterializedNode` (or `nothing`), and `reference`, the previous
kept vectors expressed in the current product basis (or `nothing`).
`materialize` passes as `reference` the previous kept vectors transported through the children's
physical overlaps, so that `reference' * vectors` are physical overlaps even when the children were
re-diagonalized.
The four-argument form takes `previous.vectors` (raw coefficients) as the reference, which is the
physical overlap only when the children's bases are unchanged.
`vectors` and the ports are stored real (`Matrix{Float64}`) or complex (`Matrix{ComplexF64}`), as the node stores them.
Other matrix types (a `Matrix{ComplexF32}`, an `Adjoint`) are converted to the one of their element type's kind, and
matrices already of a stored type are not copied.
`reference` may be of either element type, and overlaps promote.
"""
struct SelectionContext
    energies::Vector{Float64}
    vectors::NodeMatrix
    ports::Dict{Tuple{Symbol,Port},NodeMatrix}
    previous::Any
    reference::Union{Nothing,AbstractMatrix}

    SelectionContext(energies::AbstractVector{<:Real}, vectors::AbstractMatrix, ports::AbstractDict, previous,
                     reference::Union{Nothing,AbstractMatrix}) =
        new(convert(Vector{Float64}, energies), _node_matrix(vectors),
            Dict{Tuple{Symbol,Port},NodeMatrix}(k => _node_matrix(P) for (k, P) in ports), previous, reference)
end
SelectionContext(energies, vectors, ports, previous) =
    SelectionContext(energies, vectors, ports, previous, previous === nothing ? nothing : previous.vectors)

struct Indices <: SelectionRule
    list::Vector{Int}
end
"""
    indices(list)

Keep the computed eigenstates at the given indices, in the given order.
"""
indices(v::AbstractVector{<:Integer}) = Indices(collect(Int, v))

struct Connected <: SelectionRule
    core::Vector{Int}
    port::Tuple{Symbol,Port}
    thresh::Float64
end
"""
    connected(core, (mode, port), thresh)
    connected(; core, port, thresh)

Keep `core` plus every state reachable from it through matrix elements of `port` on `mode`
with modulus above `thresh`, iterated to closure, sorted.
In the keyword form `port` is either `(mode::Symbol, p::Port)` or `(kind::Symbol, mode::Symbol)`
with `kind` one of `:n, :n2, :phi, :phi2, :expiphi, :cosphi, :sinphi, :exp2pin`, at the default `k` of `port`.
"""
connected(core::AbstractVector{<:Integer}, port::Tuple{Symbol,Port}, thresh::Real) =
    Connected(unique(Int.(core)), port, Float64(thresh))
connected(; core::AbstractVector{<:Integer}, port::Tuple{Symbol,Union{Symbol,Port}}, thresh::Real) =
    connected(core, _mode_port(port), thresh)

_mode_port(p::Tuple{Symbol,Port}) = p
_mode_port((kind, mode)::Tuple{Symbol,Symbol}) = (mode, port_of_kind(kind))

struct Follow <: SelectionRule
    reference::Union{Nothing,NodeMatrix}
    minoverlap::Float64
end
"""
    follow(reference=nothing; minoverlap=0.5)

Adiabatic following. The rule keeps one current eigenstate per reference column, in reference order.
The reference is the node's previous kept eigenvectors when a previous materialization exists,
transported into the current product basis through the children's physical overlaps (see
[`SelectionContext`](@ref)). The explicit `reference` matrix (columns in the node's product basis)
is used only when there is none.
Assignment is global greedy by overlap. All (reference, current) pairs are taken in order of
decreasing `|⟨ref|cur⟩|`, a pair being assigned when both states are still free.
A warning lists the reference states whose assigned overlap is below `minoverlap`.
A node with this rule defaults to the `:follow` phase convention.
"""
follow(reference::Union{Nothing,AbstractMatrix}=nothing; minoverlap::Real=0.5) =
    Follow(reference === nothing ? nothing : copy(_node_matrix(reference)), Float64(minoverlap))

struct Within <: SelectionRule
    window::Float64
    max::Int
    function Within(window::Real, max::Integer)
        window >= 0 && isfinite(window) || throw(ArgumentError("within: window must be nonnegative and finite, got $window"))
        max >= 0 || throw(ArgumentError("within: max must be nonnegative, got $max"))
        return new(Float64(window), Int(max))
    end
end
"""
    within(window; max=0)

Keep the computed eigenstates whose energy lies within `window` of the lowest computed energy, `E_i - E_1 <= window`,
in ascending order, at most `max` of them when `max > 0`.
An energy window spends a node's kept states where its spectrum is dense and saves them where it is sparse, and it makes
the kept count of different nodes comparable (the same window everywhere). The count is then set by the physics, not by
the user, and `compute` only has to be large enough to close the window.
When the highest computed state still lies inside the window (and no `max` has been reached) the window is not closed.
The rule then warns that `compute` should be raised, and keeps every computed state.
"""
within(window::Real; max::Integer=0) = Within(window, max)

ports_needed(rule::Connected) = Tuple{Symbol,Port}[rule.port]

"""
    select(rule::SelectionRule, ctx::SelectionContext) -> Vector{Int}

The indices of the kept states among the computed eigenpairs, in the order they are kept. A custom
[`SelectionRule`](@ref KronFreeCircuits.SelectionRule) adds a method.
"""
function select end
# `lowest(k)` keeps every computed state when fewer than `k` were computed (a node below a windowed child can be smaller
# than planned).
select(rule::Lowest, ctx::SelectionContext) =
    collect(1:(rule.k == 0 ? length(ctx.energies) : min(rule.k, length(ctx.energies))))

select(rule::Indices, ::SelectionContext) = copy(rule.list)

function select(rule::Within, ctx::SelectionContext)
    E = ctx.energies
    isempty(E) && throw(ArgumentError("within selection: no computed states"))
    n = count(e -> e - E[1] <= rule.window, E)                  # energies ascending: the window is a prefix
    capped = rule.max > 0 && n >= rule.max
    capped && (n = rule.max)
    n == length(E) && !capped &&
        @warn "within: every computed state lies inside the window ($(rule.window) above the lowest); the window is not closed, raise compute" window = rule.window computed = n
    return collect(1:n)
end

function select(rule::Connected, ctx::SelectionContext)
    haskey(ctx.ports, rule.port) ||
        throw(ArgumentError("connected selection needs port $(rule.port), which the context lacks"))
    P = ctx.ports[rule.port]
    n = size(P, 1)
    bad = filter(i -> !(1 <= i <= n), rule.core)
    isempty(bad) || throw(ArgumentError("connected selection with core $(rule.core): core states $bad lie outside 1:$n"))
    inlist = fill(false, n)
    list = unique(rule.core)
    inlist[list] .= true
    i = 1
    while i <= length(list)
        s = list[i]
        for j in 1:size(P, 2)
            if !inlist[j] && abs(P[s, j]) > rule.thresh
                inlist[j] = true
                push!(list, j)
            end
        end
        i += 1
    end
    return sort(list)
end

function select(rule::Follow, ctx::SelectionContext)
    R = if ctx.reference !== nothing
        ctx.reference
    elseif rule.reference !== nothing
        rule.reference
    else
        throw(ArgumentError("follow selection needs a reference or a previous solution"))
    end
    size(R, 1) == size(ctx.vectors, 1) ||
        throw(ArgumentError("follow selection: reference vectors have $(size(R, 1)) rows, current vectors $(size(ctx.vectors, 1))"))
    nref, ncur = size(R, 2), size(ctx.vectors, 2)
    nref <= ncur ||
        throw(ArgumentError("follow selection has $nref reference columns but only $ncur computed states"))
    O = abs.(_overlap(R, ctx.vectors))
    # Global greedy assignment: take (reference, current) pairs in order of decreasing overlap.
    order = sortperm(vec(O); rev=true)
    idx = zeros(Int, nref)
    taken = falses(ncur)
    nassigned = 0
    for lin in order
        r, c = Tuple(CartesianIndices(O)[lin])
        (idx[r] != 0 || taken[c]) && continue
        idx[r] = c
        taken[c] = true
        nassigned += 1
        nassigned == nref && break
    end
    weak = [r for r in 1:nref if O[r, idx[r]] < rule.minoverlap]
    isempty(weak) ||
        @warn "follow: overlap below minoverlap = $(rule.minoverlap) for reference states $weak"
    return idx
end

"""
    validate_selection(idx, compute, rule)

Check that `idx` is nonempty, has no duplicates, and lies in `1:compute`, and return `idx`.
"""
function validate_selection(idx, compute::Int, rule)
    name = string(typeof(rule))
    isempty(idx) && throw(ArgumentError("$name selected no states"))
    allunique(idx) || throw(ArgumentError("$name selected duplicate states: $idx"))
    bad = filter(i -> !(1 <= i <= compute), idx)
    isempty(bad) || throw(ArgumentError("$name selected states $bad outside 1:$compute"))
    return idx
end

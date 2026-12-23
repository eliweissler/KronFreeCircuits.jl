# The tree: selection rules, nodes, the routing of terms to nodes, and the ports each node must form for its ancestors.

"""
    SelectionRule

A rule choosing which computed eigenstates a node keeps. The built-in rules are `lowest`, `indices`, `within`, `connected` and `follow`.
A custom rule subtypes `SelectionRule` and implements `KronFreeCircuits.select(rule, ctx::SelectionContext)`,
returning the kept indices among the computed eigenpairs (in the order they are to be kept).
If it inspects ports it also implements `KronFreeCircuits.ports_needed(rule)`, returning the
`(mode, port)` pairs it needs in `ctx.ports`.
"""
abstract type SelectionRule end

struct Lowest <: SelectionRule
    k::Int
end
"""
    lowest(k)

Keep the `k` lowest computed eigenstates, or all computed when fewer than `k` were. `k == 0` keeps all computed.
"""
lowest(k::Int) = Lowest(k)

"""
    KronFreeCircuits.ports_needed(rule::SelectionRule) -> Vector{Tuple{Symbol,Port}}

The `(mode, port)` pairs a selection rule reads from `ctx.ports` in `select(rule, ctx)`. Each is built on every computed
eigenvector of the node before selection. The default is none, and `connected` returns its port. A custom rule that inspects
ports adds a method.
"""
ports_needed(::SelectionRule) = Tuple{Symbol,Port}[]

"""
    Node(children; solver=Auto(), compute=0, keep=lowest(0), phase, ports=[], arithmetic=:auto, retain=:auto, name=nothing)

A hierarchical unit. Each child is a `mode => basis` pair, another `Node`, or a [`GivenSystem`](@ref) (a
pre-diagonalized subsystem). A node's product basis has one axis per child. See
[Trees and truncation](../manual/trees.md).

- `solver` is `Auto()` (the default), `Dense()`, `Lanczos()`, `LOBPCG()`, `ShiftInvert()` (a leaf on the CPU) or
  `ChebyshevFilter()`. [`Auto`](@ref) says what it resolves to.
- `compute` is how many of the lowest eigenpairs the solver returns. `0` means all, valid only with `Dense`, or with
  `Auto()` on a node that resolves to `Dense`. `Dense` builds the full matrix whatever `compute` is.
- `keep` is the [`SelectionRule`](@ref) choosing the kept states among the computed ones.
- `phase` is the global-phase convention of the kept eigenvectors, `:positive_sector` or `:follow`.
  `:positive_sector` makes one amplitude of each state real and positive, at a leaf the largest entry with all
  coordinates nonnegative, and at a branch the state's exact amplitude at the joint peak of its dominant product
  component, so the children's conventions do not leak in. `:follow` needs the previous materialization
  (`previous`), and the first point of a sweep, with none, uses `:positive_sector`. The default is `:follow` when
  `keep` is a `follow` rule and `:positive_sector` otherwise, and an explicit `phase` always wins.
- `ports` lists extra `(mode, port)` operators to form in this node's kept eigenbasis, beyond those its ancestors
  need (which are inferred).
- `arithmetic=:auto` (the default) runs the node in real arithmetic when its structure guarantees a real Hamiltonian
  at every θ, else complex. `:complex` forces complex arithmetic here and so in every ancestor. `:real` asserts the
  node test, and `materialize` throws an `ArgumentError` naming the first term whose conjugate image is missing when
  it fails. See [Real arithmetic](../manual/real_arithmetic.md) and [`arithmetic`](@ref).
- `retain` sets whether the node keeps the eigenvectors of the states its solver computed but `keep` did not select
  (the `retained` field of `MaterializedNode`). `:always` retains them, `:never` stores only the computed energies,
  and `:auto` (the default) retains them except at a `Dense` node above 1000 product states. A `Dense` node that
  retains computes its full eigendecomposition, which can rotate an exactly degenerate pair of kept states
  differently from the partial one. A `Dense` node that does not retain is re-diagonalized by [`derivatives`](@ref).
- `name` is a label (a string or a symbol) that printing the tree shows. It changes nothing else.

Displaying a node prints its tree, one line per node with its modes, bases and settings, and displaying a `System`
adds each node's number of product states and kept states.
"""
mutable struct Node
    children::Vector{Any}
    solver::Solver
    compute::Int
    keep::SelectionRule
    phase::Symbol
    ports::Vector{Tuple{Symbol,Port}}
    arithmetic::Symbol
    retain::Symbol
    name::Union{Nothing,String}

    function Node(children::AbstractVector; solver::Solver=Auto(), compute::Int=0,
                  keep::SelectionRule=lowest(0), phase::Union{Nothing,Symbol}=nothing,
                  ports=Tuple{Symbol,Port}[], arithmetic::Symbol=:auto, retain::Symbol=:auto,
                  name::Union{Nothing,AbstractString,Symbol}=nothing)
        isempty(children) && throw(ArgumentError("a Node needs at least one child"))
        for ch in children
            ok = ch isa Node || ch isa GivenSystem || (ch isa Pair && ch.first isa Symbol && ch.second isa Basis)
            ok || throw(ArgumentError("each child must be a `mode => basis` pair, a Node or a GivenSystem, got $(repr(ch))"))
        end
        phase === nothing && (phase = keep isa Follow ? :follow : :positive_sector)
        phase in (:positive_sector, :follow) ||
            throw(ArgumentError("phase must be :positive_sector or :follow, got :$phase"))
        compute >= 0 || throw(ArgumentError("compute must be nonnegative"))
        arithmetic in (:auto, :complex, :real) ||
            throw(ArgumentError("arithmetic must be :auto, :complex or :real, got :$arithmetic"))
        retain in (:auto, :always, :never) ||
            throw(ArgumentError("retain must be :auto, :always or :never, got :$retain"))
        # Auto() is checked at materialization, once it has resolved (see `_resolve_node_solver`).
        compute == 0 && !(solver isa Dense || solver isa Auto) &&
            throw(ArgumentError("compute == 0 (all eigenpairs) requires the Dense solver"))
        node = new(Any[ch for ch in children], solver, compute, keep, phase,
                   Tuple{Symbol,Port}[(m, p) for (m, p) in ports], arithmetic, retain,
                   name === nothing ? nothing : String(name))
        ms = modes(node)
        for (i, m) in enumerate(ms)
            m in view(ms, 1:i-1) && throw(ArgumentError("mode :$m appears more than once in the tree"))
        end
        return node
    end
end

isleaf(node::Node) = all(ch -> ch isa Pair, node.children)

_child_modes(ch::Pair) = Symbol[ch.first]
_child_modes(ch::Node) = modes(ch)

"""
    modes(node::Node) -> Vector{Symbol}

All modes beneath `node`, in axis order.
"""
modes(node::Node) = reduce(vcat, (_child_modes(ch) for ch in node.children); init=Symbol[])

"""
    axis_of(node, mode) -> Int

Index of the child of `node` whose subtree contains `mode`.
"""
function axis_of(node::Node, mode::Symbol)
    for (i, ch) in enumerate(node.children)
        mode in _child_modes(ch) && return i
    end
    throw(ArgumentError("mode :$mode is not in this node"))
end

_subnodes(node::Node) = (ch for ch in node.children if ch isa Node)

function _all_nodes(root::Node)
    out = Node[]
    stack = Node[root]
    while !isempty(stack)
        n = pop!(stack)
        push!(out, n)
        append!(stack, reverse!(collect(_subnodes(n))))
    end
    return out
end

"""
    route(root, terms) -> IdDict{Node,Vector{Term}}

Assign each term to the lowest node containing all its modes (factor-free terms go to the root).
"""
function route(root::Node, terms::Vector{Term})
    treemodes = Set(modes(root))
    seen = Set{Symbol}()
    routed = IdDict{Node,Vector{Term}}(n => Term[] for n in _all_nodes(root))
    for t in terms
        for m in modes(t)
            m in treemodes ||
                throw(ArgumentError("mode :$m appears in a term but is not in the tree"))
            push!(seen, m)
        end
        node = root
        while true
            ms = modes(t)
            next = nothing
            for ch in _subnodes(node)
                if all(in(modes(ch)), ms)
                    next = ch
                    break
                end
            end
            (next === nothing || isempty(ms)) && break
            node = next
        end
        push!(routed[node], t)
    end
    for m in modes(root)
        m in seen || throw(ArgumentError("mode :$m is in the tree but in no term"))
    end
    return routed
end

# The key's entries grouped by the child of `node` they fall in: `(axis, sorted key)`, in increasing axis order.
function _axis_groups(node::Node, K::_FactorKey)
    groups = Dict{Int,_FactorKey}()
    for (m, p) in K
        push!(get!(groups, axis_of(node, m), Tuple{Symbol,Port}[]), (m, p))
    end
    return [(a, _sortkey!(groups[a])) for a in sort!(collect(keys(groups)))]
end
_axis_groups(node::Node, t::Term) = _axis_groups(node, _factor_key(t))

# The sorted key of `t`'s factors that lie inside `node`.
# For an ancestor's term these all fall in one child of that ancestor, so they are one group:
# a single port if there is one factor, a joint port if there are two or more.
_inside_key(node::Node, t::Term, inside=Set(modes(node))) = filter(((m, p),) -> m in inside, _factor_key(t))

"""
    required_ports(root, routed) -> IdDict{Node,Vector{Tuple{Symbol,Port}}}

The `(mode, port)` operators each node must expose to its ancestors.
They are deduplicated and come in this order.
First, a factor of a term routed to a strict ancestor, when it is the term's only factor inside the node
(two or more factors inside the node make a joint port, see [`required_joint_ports`](@ref)).
Next, each strict ancestor's `ports_needed(keep)` and `ports` on modes inside the node, outermost ancestor
first (an ancestor forms those ports from its children's, so every node on the path down to the
mode's leaf exposes them). Last, the node's own `ports_needed(keep)` and `ports`.
"""
function required_ports(root::Node, routed::IdDict)
    out = IdDict{Node,Vector{Tuple{Symbol,Port}}}()
    function visit(node::Node, ancestors::Vector{Node})
        req = Tuple{Symbol,Port}[]
        if !isempty(ancestors)
            inside = Set(modes(node))
            for a in ancestors, t in get(routed, a, Term[])
                K = _inside_key(node, t, inside)
                length(K) == 1 && push!(req, only(K))
            end
            for a in ancestors, (m, p) in Iterators.flatten((ports_needed(a.keep), a.ports))
                m in inside && push!(req, (m, p))
            end
        end
        append!(req, ports_needed(node.keep))
        append!(req, node.ports)
        out[node] = unique!(req)
        for ch in _subnodes(node)
            visit(ch, vcat(ancestors, node))
        end
    end
    visit(root, Node[])
    return out
end

"""
    required_joint_ports(root, routed) -> IdDict{Node,Vector{_FactorKey}}

The joint ports each node must expose to its ancestors. These are the sorted keys of the factors inside the node
of terms routed to strict ancestors, when a term has two or more such factors.
They are deduplicated and in order of first appearance. A node with no joint request maps to an empty vector.
"""
function required_joint_ports(root::Node, routed::IdDict)
    out = IdDict{Node,Vector{_FactorKey}}()
    function visit(node::Node, ancestors::Vector{Node})
        req = _FactorKey[]
        if !isempty(ancestors)
            inside = Set(modes(node))
            for a in ancestors, t in get(routed, a, Term[])
                K = _inside_key(node, t, inside)
                length(K) >= 2 && push!(req, K)
            end
        end
        out[node] = unique!(req)
        for ch in _subnodes(node)
            visit(ch, vcat(ancestors, node))
        end
    end
    visit(root, Node[])
    return out
end

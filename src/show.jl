# Printing a tree. `show` of a `Node` draws its tree, one line per node with its name, a leaf's modes and bases, its
# `keep`, and its `compute` and solver when they differ from the defaults. `show` of a `System` draws the same tree with
# each node's number of product states and of kept states.

# A number as a multiple of π when it is one, else as is.
function _show_number(x::Real)
    k = x / π
    if k != 0 && isapprox(k, round(k); atol=1e-12)
        n = Int(round(k))
        return n == 1 ? "π" : n == -1 ? "-π" : "$(n)π"
    end
    return string(x)
end

_show_basis(b::ChargeBasis) = "ChargeBasis($(b.ncut))"
_show_basis(b::PhaseGrid) = "PhaseGrid($(_show_number(b.a)), $(_show_number(b.b)), $(b.N)" *
                            (b.order == 8 ? "" : "; order=$(b.order)") * ")"
function _show_basis(b::PeriodicGrid)
    opts = String[]
    b.order == 8 || push!(opts, "order=$(b.order)")
    b.sectors == 1 || push!(opts, "sectors=$(b.sectors)")
    return "PeriodicGrid($(b.N)" * (isempty(opts) ? "" : "; " * join(opts, ", ")) * ")"
end
_show_basis(b::FockBasis) = "FockBasis($(b.N); phi_zpf=$(round(b.phi_zpf; sigdigits=4)))"       # rounded for reading
_show_basis(b::Basis) = repr(b)

_show_rule(r::Lowest) = "lowest($(r.k))"
_show_rule(r::Indices) = "indices($(r.list))"
_show_rule(r::Within) = "within($(r.window)" * (r.max == 0 ? "" : "; max=$(r.max)") * ")"
_show_rule(r::Connected) = "connected($(r.core), ($(r.port[1]), $(_portname(r.port[2]))), $(r.thresh))"
_show_rule(r::Follow) = r.reference === nothing && r.minoverlap == 0.5 ? "follow()" :
                        "follow(" * (r.reference === nothing ? "" : "reference") *
                        (r.minoverlap == 0.5 ? "" : "; minoverlap=$(r.minoverlap)") * ")"
_show_rule(r::SelectionRule) = repr(r)

# One node's line, without the tree's branches: its name, a leaf's modes and bases, its `keep`, and its
# `compute` and solver when set.
function _node_line(node::Node)
    parts = String[node.name !== nothing ? node.name : isleaf(node) ? "leaf" : "node"]
    isleaf(node) && push!(parts, join(("$(m) $(_show_basis(b))" for (m, b) in node.children), ", "))
    node.compute == 0 || push!(parts, "compute=$(node.compute)")
    push!(parts, "keep=$(_show_rule(node.keep))")
    node.solver isa Auto || push!(parts, "solver=$(nameof(typeof(node.solver)))()")
    return join(parts, "  ")
end
_node_line(g::GivenSystem) = "given $(g.mode)  $(length(g.energies)) levels"

# The node's line followed by its child nodes' lines, each prefixed by the branches above it. `extra(node)` appends to
# a node's line (the dimensions, for a system).
function _show_tree(io::IO, node, extra, prefix::String="")
    print(io, _node_line(node), extra(node))
    node isa Node || return nothing
    subs = [ch for ch in node.children if !(ch isa Pair)]
    for (i, ch) in enumerate(subs)
        last = i == length(subs)
        print(io, "\n", prefix, last ? "└─ " : "├─ ")
        _show_tree(io, ch, extra, prefix * (last ? "   " : "│  "))
    end
    return nothing
end

Base.show(io::IO, ::MIME"text/plain", node::Node) = _show_tree(io, node, _ -> "")
Base.show(io::IO, node::Node) =
    print(io, "Node(", node.name === nothing ? "" : repr(node.name) * "; ", "modes ", join(modes(node), ", "), ")")

function Base.show(io::IO, ::MIME"text/plain", sys::System)
    root = sys.root.node
    println(io, "System with $(length(sys.root.kept)) kept states on modes ", join(modes(root), ", "))
    function dims(n)
        mn = materialized(sys, n)
        return "  $(prod(mn.dims)) states, $(length(mn.kept)) kept"
    end
    _show_tree(io, root, dims)
end
Base.show(io::IO, sys::System) =
    print(io, "System($(length(sys.root.kept)) kept states; modes ", join(modes(sys.root.node), ", "), ")")

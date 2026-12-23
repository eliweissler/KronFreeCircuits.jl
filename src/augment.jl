# The children of a node as seen by its straddling terms: shared by basis augmentation (below) and by the
# experimental mean field (experimental/meanfield.jl).

# Every child of `parent` must be a node: a bare `mode => basis` child has no kept states to take an expectation in.
function _check_node_children(parent::Node)
    for ch in parent.children
        ch isa Node && continue
        m = ch isa Pair ? ch.first : ch.mode
        throw(ArgumentError("augmentation and mean field need every child of the parent to be a Node, but the child on mode :$m is not; " *
                            "wrap the mode in a Node"))
    end
end

function _child_index(parent::Node, child::Node)
    _check_node_children(parent)
    i = findfirst(ch -> ch === child, parent.children)
    i === nothing && throw(ArgumentError("`child` (on modes $(modes(child))) is not a child of `parent`"))
    return i
end

"""
    straddling_terms(parent, terms) -> Vector{Term}

The terms that `route` places at `parent` when it is the root of its own tree, in their order in `terms`.
These are the terms that straddle two or more of its children.
A term with a factor on a mode outside `parent` is not among them.
"""
function straddling_terms(parent::Node, terms::Vector{Term})
    _check_node_children(parent)
    return _terms_at(parent, terms)
end

# The terms that mean field reduces for `parent`, in order: those that straddle its children, and those that reach
# outside it (a factor on a mode outside `parent` and one inside).
function _reduced_terms(parent::Node, terms::Vector{Term})
    straddling = Base.IdSet{Term}(straddling_terms(parent, terms))
    inside = Set(modes(parent))
    reaches(t) = any(in(inside), modes(t)) && !all(in(inside), modes(t))
    return Term[t for t in terms if t in straddling || reaches(t)]
end

# The sorted key of the factors of `t` on the modes in `inside`.
_key_in(t::Term, inside) = filter(((m, p),) -> m in inside, _factor_key(t))

"""
    child_keys(parent, terms, child) -> Vector{_FactorKey}

The factor keys that the straddling terms of `parent` need inside `child`, each distinct key once, sorted, in order of first appearance.
A term that reaches outside `parent` contributes its key inside `child` too.
"""
function child_keys(parent::Node, terms::Vector{Term}, child::Node)
    _child_index(parent, child)
    inside = Set(modes(child))
    keys = _FactorKey[]
    for t in _reduced_terms(parent, terms)
        K = _key_in(t, inside)
        isempty(K) || K in keys || push!(keys, K)
    end
    return keys
end

# The keys of `child_keys` split into the ports (one factor) and the joint ports (more) that `_solve_node` forms.
function _split_keys(keys::Vector{_FactorKey})
    ports = Tuple{Symbol,Port}[only(K) for K in keys if length(K) == 1]
    joint = _FactorKey[K for K in keys if length(K) > 1]
    return ports, joint
end

"""
    bare_child(parent, terms, θ, child) -> MaterializedNode

The bare solve of `child`, the node as the root of its own tree, on its own terms only, with every node complex.
It forms the ports and joint ports of `child_keys(parent, terms, child)`, so that its kept states can serve as a table.
A branch child's own children are solved here once, and every `mean_field_child` of it reuses them.
"""
function bare_child(parent::Node, terms::Vector{Term}, θ::NamedTuple, child::Node)
    return _solve_subtree(child, terms, θ; keys=child_keys(parent, terms, child), complex=true)
end

# Basis augmentation: several sources of vectors on a child's own space are merged into one orthonormal basis.

"""
    BasisSource(label, vectors, energies; cap = nothing, window = nothing)

One source of vectors on a child's own product space, for example the lowest mean-field states of the child in one self-consistent solution.
The columns of `vectors` are unit vectors, lowest state first, and `energies` holds one energy per column.
At most `cap` columns are offered, and only the columns whose energy is within `window` of the first energy are offered.
The arrays are copied and converted to `ComplexF64` and `Float64`.
"""
struct BasisSource
    label::String
    vectors::Matrix{ComplexF64}
    energies::Vector{Float64}
    cap::Union{Nothing,Int}
    window::Union{Nothing,Float64}
end

function BasisSource(label::AbstractString, vectors::AbstractMatrix, energies::AbstractVector{<:Real};
                     cap::Union{Nothing,Integer} = nothing, window::Union{Nothing,Real} = nothing)
    size(vectors, 2) == length(energies) ||
        throw(ArgumentError("source \"$label\" has $(size(vectors, 2)) columns but $(length(energies)) energies"))
    cap === nothing || cap >= 0 || throw(ArgumentError("source \"$label\": `cap` must be at least 0, got $cap"))
    window === nothing || window >= 0 || throw(ArgumentError("source \"$label\": `window` must be at least 0, got $window"))
    return BasisSource(String(label), Matrix{ComplexF64}(vectors), Vector{Float64}(energies),
                       cap === nothing ? nothing : Int(cap), window === nothing ? nothing : Float64(window))
end

"""
    UnionReport(labels, taken, dropped)

What `union_basis` did with each source, in the order the sources were given.
`taken[i]` vectors of source `i` were accepted, and `dropped[i]` were offered and rejected as dependent on the vectors already accepted.
A column that was never reached because the merge stopped at `m` is neither taken nor dropped.
"""
struct UnionReport
    labels::Vector{String}
    taken::Vector{Int}
    dropped::Vector{Int}
end

function Base.show(io::IO, ::MIME"text/plain", r::UnionReport)
    print(io, "UnionReport")
    for i in eachindex(r.labels)
        print(io, "\n  ", r.labels[i], ": taken ", r.taken[i], ", dropped ", r.dropped[i])
    end
end
Base.show(io::IO, r::UnionReport) = show(io, MIME"text/plain"(), r)

# The number of columns of `s` that are offered: limited by `cap`, and by `window` (the scan stops at the first column outside).
function _offered(s::BasisSource)
    n = size(s.vectors, 2)
    s.cap === nothing || (n = min(n, s.cap))
    if s.window !== nothing && n > 0
        k = 1
        while k < n && s.energies[k + 1] - s.energies[1] <= s.window
            k += 1
        end
        n = k
    end
    return n
end

"""
    union_basis(sources; m, drop = 1e-6, allow_fewer = false) -> (U, report)

Merge `sources`, a vector of `BasisSource`, into one orthonormal basis `U` of `m` columns.
The merge is level by level. It takes the first offered column of each source in the order given, then the second of each, and so on, until `m` vectors are accepted.
A candidate is orthogonalized against the accepted vectors by classical Gram–Schmidt applied twice, and accepted, then normalized, when the norm of the remainder is above `drop`.
A source that is capped or windowed stops offering at its limit, so an uncapped source fills the remainder.
`report` is a `UnionReport` counting, for each source, the vectors accepted and the vectors offered and rejected.
Ending with fewer than `m` vectors is an `ArgumentError` that prints the report, unless `allow_fewer = true`, which returns the vectors found.
"""
function union_basis(sources::Vector{BasisSource}; m::Integer, drop::Real = 1e-6, allow_fewer::Bool = false)
    isempty(sources) && throw(ArgumentError("`union_basis` needs at least one source"))
    m >= 1 || throw(ArgumentError("`m` must be at least 1, got $m"))
    drop >= 0 || throw(ArgumentError("`drop` must be at least 0, got $drop"))
    labels = [s.label for s in sources]
    nrow = size(sources[1].vectors, 1)
    for s in sources
        size(s.vectors, 1) == nrow ||
            throw(ArgumentError("source \"$(s.label)\" has vectors of length $(size(s.vectors, 1)), " *
                                "but source \"$(sources[1].label)\" has vectors of length $nrow"))
        size(s.vectors, 2) == length(s.energies) ||
            throw(ArgumentError("source \"$(s.label)\" has $(size(s.vectors, 2)) columns but $(length(s.energies)) energies"))
        for j in axes(s.vectors, 2)
            abs(norm(view(s.vectors, :, j)) - 1) <= 1e-8 ||
                throw(ArgumentError("column $j of source \"$(s.label)\" is not a unit vector (norm $(norm(view(s.vectors, :, j))))"))
        end
    end
    offered = [_offered(s) for s in sources]
    taken = zeros(Int, length(sources))
    dropped = zeros(Int, length(sources))
    U = Matrix{ComplexF64}(undef, nrow, 0)
    count = 0
    level = 1
    while count < m && any(offered .>= level)
        for (i, s) in enumerate(sources)
            level <= offered[i] || continue
            v = Vector{ComplexF64}(s.vectors[:, level])
            for _ in 1:2
                v -= U * (U' * v)
            end
            nv = norm(v)
            if nv > drop
                U = hcat(U, v / nv)
                taken[i] += 1
                count += 1
                count == m && break
            else
                dropped[i] += 1
            end
        end
        level += 1
    end
    report = UnionReport(labels, taken, dropped)
    if count < m && !allow_fewer
        throw(ArgumentError("`union_basis` found only $count of the $m requested independent vectors; the rest of the offered vectors were dropped as dependent or not offered:\n" *
                            sprint(show, report) * "\npass `allow_fewer = true` to return the $count vectors found"))
    end
    return U, report
end

"""
    AugmentedChild

A child presented to its parent through a basis of its own choosing, the union basis `U`, instead of its ordinary solve.
`node` is the child, and `basis` is `U` on the child's own product space, one orthonormal column per vector.
`terms` are the child's bare terms, those `route` places at the child itself, with no mean-field terms.
`θ` is the parameter point given to `augment`, at which `solved` was formed.
`materialize` refuses the child at a `θ` that differs from it in a parameter that `terms` depend on.
`solved` holds the child's bare operator projected on `basis` and diagonalized. Its vectors are `basis * W`, lowest energy first, all `size(basis, 2)` of them.
`solved` forms the ports and joint ports that its parent's terms need inside the child, as `child_keys` lists them.
`report` is the `UnionReport` of the merge that built `basis`.
Pass it to `materialize` with `augmented` to use it in place of the child's ordinary solve.
"""
struct AugmentedChild
    node::Node
    solved::MaterializedNode
    basis::Matrix{ComplexF64}
    terms::Vector{Term}
    θ::NamedTuple
    report::UnionReport
end

"""
    augment(parent, terms, θ, child, bare, U, report) -> AugmentedChild

The child `child` of `parent` presented through the orthonormal basis `U` on its own product space. Pass the result
to [`materialize`](@ref) in `augmented`. See [Experimental](../experimental.md).

`bare` is the child's bare solve (`bare_child`), whose children span the product space and are not solved again. It
must be the solve on which the columns of `U` are expressed, which for vectors from `mean_field_solutions` is the
same object that was passed to it as `bare`. Another solve of the child can have other kept vectors in its children,
and `U` would then be read on another product basis without any error.

The child's bare operator `H`, on its own terms only and in complex arithmetic, is projected to `U' * H * U` and
diagonalized densely. Every column is kept, so the child presents `size(U, 2)` states, and its `compute` and `keep`
settings do not apply. The kept vectors are `U * W` with `W` the eigenvectors of the projection, with the child's
phase convention and the ports and joint ports of `child_keys(parent, terms, child)`. `report` is stored with the
result, as are a copy of `U` and `θ`.

The result is used as built, at these `terms` and `θ`. `materialize` refuses it at a `θ` that differs in a parameter
the child's bare terms depend on. It does not check the terms themselves, nor the parameters of the terms inside a
branch child, so rebuild the child when they change. A union basis that is not made of eigenvectors of the child
can trigger the parent's "heavy hybridization" phase message, an `@info` and not an error.

An `ArgumentError` is thrown when `bare` is not a solve of `child`, when `U` does not have one row per state of the
product space or has no column, and when `U' * U` differs from the identity by more than `1e-8`.
"""
function augment(parent::Node, terms::Vector{Term}, θ::NamedTuple, child::Node, bare::MaterializedNode,
                 U::AbstractMatrix, report::UnionReport)
    bare.node === child || throw(ArgumentError("`bare` is not a solution of `child` (on modes $(modes(child)))"))
    keys = child_keys(parent, terms, child)
    n = prod(bare.dims)
    size(U, 1) == n ||
        throw(ArgumentError("the union basis of the child on modes $(modes(child)) has $(size(U, 1)) rows, " *
                            "but the child's product space has dimension $n"))
    size(U, 2) >= 1 || throw(ArgumentError("the union basis of the child on modes $(modes(child)) has no column"))
    basis = Matrix{ComplexF64}(U)                                      # a new array, also when `U` is one already
    dev = maximum(abs, basis' * basis - I)
    dev <= 1e-8 ||
        throw(ArgumentError("the union basis of the child on modes $(modes(child)) is not orthonormal: " *
                            "U' * U differs from the identity by up to $dev (largest deviation), above 1e-8"))
    bare_terms = _terms_at(child, terms)
    H = _node_operator(child, Dense(), bare.children, bare_terms, θ, 0.0; real=false)
    Hp = basis' * (H * basis)
    E, W = eigen(Hermitian((Hp + Hp') / 2))
    ports, joint_ports = _split_keys(keys)
    solved = _assemble_node(child, bare.children, Vector{Float64}(E), Matrix{ComplexF64}(basis * W);
                            ports, joint_ports, real=false)
    return AugmentedChild(child, solved, basis, bare_terms, θ, report)
end

# The parent of every node under `root` except the root, after checking `augmented` against the tree: each entry an
# `AugmentedChild` whose node is in the tree and is not the root, no node given twice, no augmented node inside another,
# no `previous`, neither an augmented node nor an ancestor of one with `arithmetic = :real`, and each built at the call's
# `θ` in every parameter its stored terms depend on.
function _check_augmented(root::Node, augmented::AbstractVector, previous, θ::NamedTuple)
    previous === nothing ||
        throw(ArgumentError("`augmented` cannot be combined with `previous`: an augmented child has no previous solution to follow"))
    parents = IdDict{Node,Node}()
    for node in _all_nodes(root), ch in _subnodes(node)
        parents[ch] = node
    end
    seen = Base.IdSet{Node}()
    for a in augmented
        a isa AugmentedChild ||
            throw(ArgumentError("`augmented` must hold `AugmentedChild` entries (from `augment`), got a $(typeof(a))"))
        n = a.node
        n === root && throw(ArgumentError("the root (on modes $(modes(root))) cannot be augmented: an augmented node needs a parent"))
        haskey(parents, n) || throw(ArgumentError("the augmented node on modes $(modes(n)) is not a node of this tree"))
        n in seen && throw(ArgumentError("the node on modes $(modes(n)) is augmented twice"))
        push!(seen, n)
        _check_augmented_θ(a, θ)
        n.arithmetic === :real &&
            throw(ArgumentError("the augmented node on modes $(modes(n)) has arithmetic = :real, but an augmented node " *
                                "runs in complex arithmetic"))
        p = n
        while haskey(parents, p)
            p = parents[p]
            p.arithmetic === :real &&
                throw(ArgumentError("the node on modes $(modes(p)) has arithmetic = :real, but it is an ancestor of the " *
                                    "augmented node on modes $(modes(n)), which runs in complex arithmetic"))
        end
    end
    for a in augmented, b in augmented
        p = a.node
        while haskey(parents, p)
            p = parents[p]
            p === b.node &&
                throw(ArgumentError("the augmented node on modes $(modes(a.node)) is inside the augmented node on modes " *
                                    "$(modes(b.node)), which is not solved, so the inner one would not be used"))
        end
    end
    return parents
end

# `a` must have been built at `θ` in every parameter that `terms` depend on (a parameter absent from either side differs).
function _check_augmented_θ(a::AugmentedChild, θ::NamedTuple, terms=a.terms)
    for t in terms, p in t.coeff.deps
        haskey(a.θ, p) && haskey(θ, p) && a.θ[p] == θ[p] && continue
        built = haskey(a.θ, p) ? repr(a.θ[p]) : "(absent)"
        now = haskey(θ, p) ? repr(θ[p]) : "(absent)"
        throw(ArgumentError("the augmented child on modes $(modes(a.node)) was built at $p = $built, but is used at " *
                            "$p = $now, and a term inside it depends on $p; rebuild the augmented child (and its bare " *
                            "solve) at the new θ"))
    end
    return nothing
end

"""
    augmented(sys) -> Vector{AugmentedChild}

The augmented children that `sys` was built with (see `materialize`), in the order given, as a new vector.
It is empty for a system built without them.
"""
augmented(sys::System) = AugmentedChild[a for a in sys.augmented]

# The augmented children of a tree by node, each with the ports and joint ports the tree needs of it
# (`_augmented_node`); every augmented node and every ancestor of one is marked complex in `realnodes`.
function _augmented_nodes!(realnodes::IdDict, parents::IdDict{Node,Node}, augmented::AbstractVector, needed, needed_joint)
    out = IdDict{Node,MaterializedNode}()
    for a in augmented
        out[a.node] = _augmented_node(a, needed[a.node], needed_joint[a.node])
        n = a.node
        realnodes[n] = false
        while haskey(parents, n)
            n = parents[n]
            realnodes[n] = false
        end
    end
    return out
end

# The solved node of `a` with the ports and joint ports `ports` and `joint_ports` that the tree needs of it: `a.solved`
# itself when it has them all, else a copy with the missing ones formed from its kept vectors (`a` is not modified).
function _augmented_node(a::AugmentedChild, ports::Vector{Tuple{Symbol,Port}}, joint_ports::Vector{_FactorKey})
    s = a.solved
    missing_ports = [k for k in ports if !haskey(s.ports, k)]
    missing_joint = [K for K in joint_ports if !haskey(s.joint_ports, K)]
    isempty(missing_ports) && isempty(missing_joint) && return s
    leaves = _mode_leaves(s.node)
    P = copy(s.ports)
    J = copy(s.joint_ports)
    for (mode, p) in missing_ports
        P[(mode, p)] = _node_port(s.node, leaves, s.children, s.dims, s.vectors, mode, p)
    end
    for K in missing_joint
        J[K] = _joint_port(s.node, leaves, s.children, s.dims, s.vectors, K)
    end
    return typeof(s)(s.node, s.dims, s.energies, s.vectors, s.kept, P, J, s.children, s.peak_component, s.peak_amplitudes,
                     s.retained)
end

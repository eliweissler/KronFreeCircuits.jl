# Materialization: evaluate each node's Hamiltonian at θ, diagonalize, fix phases, select
# the kept states and form the ports its ancestors need, children first.

"""
    Retained{T}

What a node's solve computed beyond its kept vectors (the `retained` field of `MaterializedNode`).
`energies` are every computed eigenvalue, in the solver's ascending order, and the node's `kept` indexes them.
`unkept` are the increasing indices among them that were not kept.
`vectors` are the unkept eigenvectors, one column per entry of `unkept`, as the solver returned them (no phase fixed), or `nothing` when the node does not retain them (its `retain` option, see [`Node`](@ref)).
`complete` is true when `vectors` are stored and the kept and unkept states together are the whole spectrum of the node's product space.
`followed` is true when the kept vectors' phases were fixed by following a previous solution (`phase = :follow` with `previous`).
"""
struct Retained{T<:Union{Float64,ComplexF64}}
    energies::Vector{Float64}
    unkept::Vector{Int}
    vectors::Union{Nothing,Matrix{T}}
    complete::Bool
    followed::Bool
end

# Whether `node`, solved by the resolved `solver` on a product space of dimension `N`, retains its unkept vectors.
const _RETAIN_DENSE_MAX = 1000
# `retain` overrides the node's own setting (`nothing`: the node's): the internal solves whose results are never
# differentiated (inside the mean-field loop, `bo_surface`) pass `:never`.
function _retains(node::Node, solver::Solver, N::Int, retain::Union{Nothing,Symbol}=nothing)
    r = retain === nothing ? node.retain : retain
    return r === :always || (r === :auto && !(solver isa Dense && N > _RETAIN_DENSE_MAX))
end

# The `Retained` of a node that stores only its kept states: their `energies`, no unkept state, complete when the kept
# `vectors` span the product space of dimensions `dims`.
_kept_only(::Type{T}, energies, vectors::AbstractMatrix, dims, followed::Bool) where {T} =
    Retained{T}(collect(Float64, energies), Int[], Matrix{T}(undef, size(vectors, 1), 0), size(vectors, 2) == prod(dims),
                followed)

"""
    MaterializedNode{T}

A diagonalized node, stored in its arithmetic, with `T = Float64` for a node classified real (see [`classify`](@ref)),
else `ComplexF64`.
`dims` are the axis sizes of the node's product basis (a basis child's dimension, or a node
child's number of kept states). `vectors` is `prod(dims) × length(kept)` in that basis, with
`energies` the kept eigenvalues (absolute, GHz) and `kept` their indices among the computed
eigenpairs.  `ports[(mode, port)]` is the port operator in the kept eigenbasis.
`joint_ports[key]` is the joint port of a sorted factor list `key` spanning several of the node's modes. It is the operator
`V† (⊗ₐ Oₐ) V` in the kept eigenbasis, formed in the product basis before the projection, in its natural type by its
key's character. Every key has two or more factors.
Each costs `kept²` of memory, plus two product-basis scratch blocks while it is formed.
`children` holds, in axis order, the child's `Basis` or `MaterializedNode`.
Ports have their natural type. On a real node a real-character port is a
`Matrix{Float64}` and an imaginary, paired or general one a `Matrix{ComplexF64}`. On a complex node every port is a
`Matrix{ComplexF64}`.
A [`GivenSystem`](@ref) child is materialized as a `MaterializedNode{Float64}` whose `node` is the given
system, with identity `vectors` and `peak_amplitudes`, all states kept, its operators as the ports
`(mode, Port(kind, 0))` in their natural type (real data as a `Matrix{Float64}`, otherwise complex), and `children = Any[g]`.
A real parent consumes it directly, and a complex parent converts its ports.

`peak_component[j]` is the linear index, in the node's product basis, of kept state `j`'s peak
point. At a leaf (all children bases) it is the positive-sector argmax used by `:positive_sector`, at a
branch the dominant coefficient `argmax |c|` (restricted to the positive sector on basis-child
axes), whose physical point is resolved recursively through the children's `peak_component` (a
basis child's index is its own point).
`peak_amplitudes[p, j]` is the exact full-space amplitude of kept state `j` at the peak point of
kept state `p`. A leaf's is `vectors[peak_component, :]`.

`retained` (a [`Retained`](@ref)) holds every computed energy and, when the node retains them, the eigenvectors its solver computed but did not keep.
A node built by hand without it, a given system and an augmented child store their kept states only.
"""
struct MaterializedNode{T<:Union{Float64,ComplexF64}}
    node::Union{Node,GivenSystem}
    dims::Vector{Int}
    energies::Vector{Float64}
    vectors::Matrix{T}
    kept::Vector{Int}
    ports::Dict{Tuple{Symbol,Port},NodeMatrix}
    joint_ports::Dict{_FactorKey,NodeMatrix}
    children::Vector{Any}
    peak_component::Vector{Int}
    peak_amplitudes::Matrix{T}
    retained::Retained{T}
end

# Without `retained`: the kept states only (`_kept_only`).
MaterializedNode{T}(node, dims, energies, vectors, kept, ports, joint_ports, children, peak_component,
                    peak_amplitudes) where {T} =
    MaterializedNode{T}(node, dims, energies, vectors, kept, ports, joint_ports, children, peak_component,
                        peak_amplitudes, _kept_only(T, energies, vectors, dims, false))

# From any matrices: `vectors` and `peak_amplitudes` in their promoted element type, the ports as stored, no joint ports
# unless given.
# For nodes built by hand; `materialize` gives the element type of a node's classification explicitly (`_check_eltype`).
function MaterializedNode(node, dims, energies, vectors::AbstractMatrix, kept, ports::AbstractDict, children,
                          peak_component, peak_amplitudes::AbstractMatrix; joint_ports=Dict{_FactorKey,NodeMatrix}())
    T = promote_type(eltype(vectors), eltype(peak_amplitudes))
    return MaterializedNode{T}(node, dims, energies, vectors, kept, ports, joint_ports, children, peak_component,
                               peak_amplitudes)
end

"""
    System

A materialized tree, holding the root `MaterializedNode`, the `spec` it was built from (`nothing` when
built from a term list), the `terms` it was built from, the parameters `θ` it was evaluated at,
the scalar `constant` added at the root, and the [`AugmentedChild`](@ref)ren it was built with, in the order given
(read them with [`augmented`](@ref), empty when none were given).
"""
struct System
    root::MaterializedNode
    spec::Union{Nothing,Spec}
    terms::Vector{Term}
    θ::NamedTuple
    constant::Coefficient
    augmented::Vector{Any}      # of `AugmentedChild`, which `augment.jl` defines after this file
end

System(root::MaterializedNode, spec, terms::Vector{Term}, θ::NamedTuple, constant::Coefficient) =
    System(root, spec, terms, θ, constant, Any[])

const _EDGE_TOL = 1e-6
const _HYBRID_RATIO = 0.5

"""
    materialize(root, spec, θ; previous=nothing, extra_terms=Term[], augmented=AugmentedChild[]) -> System
    materialize(root, terms, θ; constant=Coefficient(0), previous=nothing, modetypes=Dict(), augmented=AugmentedChild[]) -> System

Diagonalize every node of the tree under `root` at parameters `θ`, children first.
The first form expands `spec` with [`circuit_terms`](@ref) and [`constant_term`](@ref), appends
`extra_terms` (terms not in the circuit spec, such as couplings to a [`GivenSystem`](@ref)), and
delegates to the second, which takes a user-built (filtered, transformed) term list and a scalar
`constant`.
The second checks every `PeriodicGrid` against the harmonics `k` of every `expiphi(k)` factor on its
mode in the term list (the spec's cosines and `extra_terms` alike). Each `k` must be an integer and
divide the grid size (`check_sectors`).

The constant is added at the root only, so the `energies` of every child node exclude it.
`previous`, a `System` of the same tree, supplies each node's previous solution (same tree
position) to the `:follow` phase convention, to selection rules, and to `LOBPCG` nodes as their
initial block.
That block is the previous kept vectors (their raw coefficients in the node's product basis),
padded on the right with random columns to `compute` or truncated to it. A node whose `dims`
changed starts cold.
Only the kept vectors seed it, so when `compute > keep` the remaining columns start random and the
block is only partially warm.
A node that retains (its `retain` option, see [`Node`](@ref)) also stores the vectors its solver computed but did not keep, and every node stores all its computed energies (the `retained` field of `MaterializedNode`). A retaining `Dense` node computes its full decomposition and stores the whole spectrum.
The `follow` rule and the `:follow` phase compare physical overlaps. The previous kept vectors are
first transported into the current product basis through the overlaps of the previous and current
child kept states, computed recursively (the identity on basis axes).
This needs, at every such node and below it, the same product dims and equal bases on basis axes.
Otherwise an `ArgumentError` is thrown (overlaps across different primitive bases are not
implemented, and equal dimensions alone do not establish the same basis).
A parameter missing from `θ`, or one whose value is not of a `Real` type (all system parameters are real, so pass a
complex amplitude as two real parameters), raises an `ArgumentError` naming it.

Each `mode => basis` leaf child is checked against the mode's type. A compact mode (`:c`) needs
a `ChargeBasis` or `PeriodicGrid`, an extended (`:e`) or harmonic (`:h`) mode a `PhaseGrid` or `FockBasis`.
The spec form takes the types from the spec, the term-list form from `modetypes` (mode => type),
skipping modes absent from it (an empty dictionary skips the check).

Every node is classified once, from the term list and the tree, as real or complex arithmetic (its `arithmetic`
option, see [`Node`](@ref)). A node with `arithmetic = :real` whose structure does not guarantee a real Hamiltonian
throws an `ArgumentError`.

A term routed to a branch node with two or more factors inside the same child is applied through that child's joint
port (`joint_ports` of `MaterializedNode`), the operator `V† (⊗ₐ Oₐ) V` of those factors, formed in the child's
product basis before its projection onto the kept states, never a product of separately projected single ports.
A term with two or more factors on one mode throws an `ArgumentError`.

`augmented`, a vector of [`AugmentedChild`](@ref) (from [`augment`](@ref)), presents some nodes of the tree through a basis of their own. Such a node is not solved, and its `solved` is used as that child, with any port or joint port the tree needs that it lacks formed from its kept vectors.
The terms are routed as usual, so the terms inside an augmented node are not used, and its ancestors' operators are built exactly as on a solved child.
An augmented child is used as built, at the terms and `θ` that `augment` was given. It is the caller's job to rebuild it when they change.
A `θ` that differs from the augmented child's in a parameter its stored (bare) terms depend on is an `ArgumentError`. The terms themselves are not checked, nor the parameters of the terms inside a branch child.
An augmented node, and every ancestor of it, runs in complex arithmetic.
The `System` records the augmented children, which [`augmented`](@ref) returns.
An augmented node that is not in the tree or is its root, a node given twice, an augmented node inside another one, `augmented` together with `previous`, and an augmented node or an ancestor of one with `arithmetic = :real` each throw an `ArgumentError`.
"""
materialize(root::Node, terms::Vector{Term}, θ::NamedTuple; constant::Coefficient=Coefficient(0),
            previous::Union{Nothing,System}=nothing, modetypes::Dict{Symbol,Symbol}=Dict{Symbol,Symbol}(),
            augmented::AbstractVector=AugmentedChild[]) =
    _materialize_terms(root, terms, θ, constant, previous, modetypes; augmented)

function materialize(root::Node, spec::Spec, θ::NamedTuple; previous::Union{Nothing,System}=nothing,
                     extra_terms::Vector{Term}=Term[], augmented::AbstractVector=AugmentedChild[],
                     _retain::Union{Nothing,Symbol}=nothing)
    _retain in (nothing, :auto, :always, :never) ||
        throw(ArgumentError("`_retain` must be nothing, :auto, :always or :never, got $(repr(_retain))"))
    modetypes = Dict{Symbol,Symbol}(m.name => m.type for m in spec.modes)
    _check_bases(root, modetypes)
    sys = _materialize_terms(root, vcat(circuit_terms(spec), extra_terms), θ, constant_term(spec), previous, modetypes;
                             augmented, retain=_retain)
    return System(sys.root, spec, sys.terms, sys.θ, sys.constant, sys.augmented)
end

# The term-list form: the spec form delegates here with the spec's terms and constant.
# The `augmented` children (`AugmentedChild`) reach `_materialize` as their solved nodes by node, and they and their
# ancestors are marked complex after `classify` (`_augmented_nodes!`).
function _materialize_terms(root::Node, terms::Vector{Term}, θ::NamedTuple, constant::Coefficient, previous,
                            modetypes::Dict{Symbol,Symbol}; augmented::AbstractVector=AugmentedChild[],
                            retain::Union{Nothing,Symbol}=nothing)
    parents = isempty(augmented) ? nothing : _check_augmented(root, augmented, previous, θ)
    routed, realnodes, needed, needed_joint = _plan(root, terms, θ, constant, modetypes)
    aug = parents === nothing ? nothing : _augmented_nodes!(realnodes, parents, augmented, needed, needed_joint)
    c = constant(θ)
    prev = previous === nothing ? nothing : previous.root
    mroot = _materialize(root, θ, routed, needed, needed_joint, c, prev, realnodes; augmented=aug, retain)
    return System(mroot, nothing, terms, θ, constant, collect(Any, augmented))
end

# Everything `_materialize` needs for the tree under `root` solved on `terms`, after the checks (real parameters, bases
# against `modetypes`, periodic harmonics of the terms and of `keys`, duplicate modes): the routed terms, each node's
# arithmetic (`classify` on `constant`, or complex for every node when `complex`), and the ports and joint ports each node
# forms.
# `keys` are factor keys inside `root` that a caller outside the tree needs (`_add_keys!`).
function _plan(root::Node, terms::Vector{Term}, θ::NamedTuple, constant::Coefficient, modetypes::Dict{Symbol,Symbol};
               keys::Vector{_FactorKey}=_FactorKey[], complex::Bool=false)
    _check_real_parameters(θ)
    _check_bases(root, modetypes)
    _check_periodic_harmonics(root, Iterators.flatten((((f.mode, f.port) for t in terms for f in t.factors),
                                                       (f for K in keys for f in K))))
    routed = route(root, terms)
    _check_duplicate_modes(routed)
    realnodes = complex ? IdDict{Node,Bool}(n => false for n in _all_nodes(root)) : classify(root, routed, constant, θ)
    needed = required_ports(root, routed)
    needed_joint = required_joint_ports(root, routed)
    _add_keys!(needed, needed_joint, root, keys)
    return routed, realnodes, needed, needed_joint
end

# Add to the ports and joint ports of the tree under `root` those that the factor keys `keys` (inside `root`) need, as a
# term of a strict ancestor of `root` with those factors would (`required_ports`, `required_joint_ports`): at each node,
# a key's factors inside it make a port when there is one, a joint port when there are two or more.
function _add_keys!(needed::IdDict, needed_joint::IdDict, root::Node, keys::Vector{_FactorKey})
    inside = Set(modes(root))
    for K in keys
        ms = [m for (m, _) in K]
        !isempty(K) && all(in(inside), ms) && allunique(ms) ||
            throw(ArgumentError("a requested key must have one or more factors on distinct modes of the node on modes " *
                                "$(modes(root)); got $(_key_string(K))"))
        for node in _all_nodes(root)
            here = Set(modes(node))
            Kn = _sortkey!(filter(((m, _),) -> m in here, K))
            length(Kn) == 1 && only(Kn) ∉ needed[node] && push!(needed[node], only(Kn))
            length(Kn) >= 2 && Kn ∉ needed_joint[node] && push!(needed_joint[node], Kn)
        end
    end
    return nothing
end

# Every `PeriodicGrid` child against the harmonics `k` of every `expiphi(k)` factor `(mode, port)` on its mode, over
# the whole term list (the spec's cosines and any extra terms alike): each `k` must be an integer and divide
# the grid size (`check_sectors`).
function _check_periodic_harmonics(root::Node, factors)
    for (mode, b) in _tree_bases(root)
        b isa PeriodicGrid || continue
        harmonics = Int[]
        for (m, p) in factors
            m === mode && p.kind === :expiphi || continue
            k = p.k
            abs(k - round(k)) <= 1e-12 ||
                throw(ArgumentError("mode :$mode: a term has the factor expiphi($k), but a PeriodicGrid needs an " *
                                    "integer harmonic k (the grid is 2π-periodic)"))
            push!(harmonics, round(Int, k))
        end
        check_sectors(b, unique!(harmonics), mode)
    end
    return nothing
end

# Every `mode => basis` child in the tree.
function _tree_bases(root::Node)
    bases = Dict{Symbol,Basis}()
    for node in _all_nodes(root), ch in node.children
        ch isa Pair && (bases[ch.first] = ch.second)
    end
    return bases
end

const _MODE_TYPE_NAMES = Dict(:c => "compact", :e => "extended", :h => "harmonic")

# Every `mode => basis` child against the mode's type (modes absent from `modetypes` are skipped).
function _check_bases(root::Node, modetypes::Dict{Symbol,Symbol})
    isempty(modetypes) && return nothing
    for node in _all_nodes(root), ch in node.children
        ch isa Pair || continue
        m, b = ch.first, ch.second
        t = get(modetypes, m, nothing)
        t === nothing && continue
        ok = t === :c ? (b isa ChargeBasis || b isa PeriodicGrid) : t in (:e, :h) && (b isa PhaseGrid || b isa FockBasis)
        ok && continue
        want = t === :c ? "a ChargeBasis or PeriodicGrid" : t in (:e, :h) ? "a PhaseGrid or FockBasis" : "a known mode type (c, e or h)"
        throw(ArgumentError("mode :$m has type :$t ($(get(_MODE_TYPE_NAMES, t, "unknown"))), which needs " *
                            "$want, but is given $(repr(b))"))
    end
    return nothing
end

# A term with two or more factors on one mode would need a port of that mode's product of operators, which nothing
# forms; several factors on distinct modes inside one child are applied through the child's joint port.
function _check_duplicate_modes(routed)
    for (node, ts) in routed, t in ts
        ms = [f.mode for f in t.factors]
        for m in unique(ms)
            count(==(m), ms) > 1 &&
                throw(ArgumentError("a term on modes $(modes(t)) has several factors on mode :$m"))
        end
    end
    return nothing
end

_childdim(b::Basis) = dimension(b)
_childdim(mn::MaterializedNode) = length(mn.kept)

_childmask(b::Basis) = Vector{Bool}(positive_mask(b))
_childmask(mn::MaterializedNode) = fill(true, length(mn.kept))

# The peak-amplitude matrix a branch contracts with on a child's axis: a node child's stored
# `peak_amplitudes`, or for a basis child the identity (its peak point is the basis index itself).
_childamps(b::Basis) = Diagonal(ones(dimension(b)))
_childamps(mn::MaterializedNode) = mn.peak_amplitudes

_childop(b::Basis, ::Symbol, p::Port) = localop(b, p)
function _childop(mn::MaterializedNode, mode::Symbol, p::Port)
    mn.node isa GivenSystem && return _givenop(mn, mode, p)
    haskey(mn.ports, (mode, p)) ||
        throw(ArgumentError("child node lacks port $(_portname(p)) on mode :$mode"))
    return DenseOp(mn.ports[(mode, p)])
end

# A given child's operator of kind `p.kind` (its operators are exponent-free: `p.k == 0`).
function _givenop(mn::MaterializedNode, mode::Symbol, p::Port)
    p.k == 0 || throw(ArgumentError("given system :$mode: port $(_portname(p)) has a nonzero exponent k = $(p.k); " *
                                    "given operators are looked up by kind alone and need k == 0"))
    haskey(mn.ports, (mode, p)) ||
        throw(ArgumentError("given system :$mode provides no operator of kind :$(p.kind); available: " *
                            join((":$(q.kind)" for (_, q) in sort!(collect(keys(mn.ports)); by=string)), ", ")))
    return DenseOp(mn.ports[(mode, p)])
end

# A given child as a node: identity eigenvectors and peak amplitudes, all states kept, its energies
# on the parent's axis (through `_node_operator`) and its operators as exponent-free ports.
# Its vectors and peak amplitudes are real by construction, so it is stored in `Float64`, and its ports in their natural
# type (`character(g, port)`): real data as a `Matrix{Float64}`, imaginary or general data complex as stored.
function _materialize_given(g::GivenSystem)
    k = dimension(g)
    natural(kind, M) = character(g, Port(kind, 0)).kind === :real ? Matrix{Float64}(real(M)) : M
    ports = Dict{Tuple{Symbol,Port},NodeMatrix}((g.mode, Port(kind, 0)) => natural(kind, M) for (kind, M) in g.operators)
    return MaterializedNode{Float64}(g, [k], g.energies, Matrix{Float64}(I, k, k), collect(1:k), ports,
                                     Dict{_FactorKey,NodeMatrix}(), Any[g], collect(1:k), Matrix{Float64}(I, k, k))
end

# The previous solution of child `i`, or `nothing`.
function _prev_child(prev, i::Int)
    prev === nothing && return nothing
    ch = prev.children[i]
    return ch isa MaterializedNode ? ch : nothing
end

# Whether a previous and a current basis-axis child span the same basis: `==` on the immutable basis
# structs (range, points, order, cutoff, `phi_zpf`); for the axis of a given system's own
# materialization (its `children = Any[g]`), the same mode and dimension, since its labels are the user's.
_same_basis(a::Basis, b::Basis) = a == b
_same_basis(a::GivenSystem, b::GivenSystem) = a.mode == b.mode && length(a.energies) == length(b.energies)

# Check that `prev` and the current `children` (with product dims `dims`) can be compared through
# physical overlaps: the same dims, a node on the same axes, and the same basis (`_same_basis`) on the
# basis axes.
function _check_transportable(prev::MaterializedNode, children, dims)
    prev.dims == dims ||
        throw(ArgumentError("physical overlap with the previous solution: its product dims $(prev.dims) differ " *
                            "from the current $dims; transport across changed retained dimensions is not supported"))
    for (a, (p, c)) in enumerate(zip(prev.children, children))
        if (p isa Basis && c isa Basis) || (p isa GivenSystem && c isa GivenSystem)
            _same_basis(p, c) || throw(ArgumentError("physical overlap with the previous solution: axis $a has basis $(repr(p)) " *
                                          "previously and $(repr(c)) now; physical overlaps across different primitive " *
                                          "bases are not implemented"))
        elseif !(p isa MaterializedNode && c isa MaterializedNode)
            throw(ArgumentError("physical overlap with the previous solution: axis $a holds a $(nameof(typeof(p))) " *
                                "previously and a $(nameof(typeof(c))) now"))
        end
    end
    return nothing
end

"""
    _transport_previous(prev::MaterializedNode, children, dims) -> Matrix

The previous kept vectors expressed in the current product basis, `R̃ = (⊗_a S_a') prev.vectors`
with `S_a = _child_overlap(prev.children[a], children[a])` on node axes and the identity on basis
axes, so that `R̃' * V` are physical overlaps `⟨previous kept i | current j⟩`. This is exact, since the children's
discarded states do not enter an overlap with a current state.
`R̃` has the promoted element type of `prev.vectors` and the overlaps (real only when all of them are).
Requires the checks of `_check_transportable`. `prev.vectors` is never written.
"""
function _transport_previous(prev::MaterializedNode, children, dims)
    _check_transportable(prev, children, dims)
    nodeaxes = [a for a in eachindex(children) if children[a] isa MaterializedNode]
    isempty(nodeaxes) && return copy(prev.vectors)
    S = Dict(a => _child_overlap(prev.children[a], children[a]) for a in nodeaxes)
    T = promote_type(eltype(prev.vectors), (eltype(M) for M in values(S))...)
    X = Matrix{T}(prev.vectors)                    # a copy
    # apply_axis! forbids aliasing: alternate between two distinct work arrays, one application per axis.
    W = similar(X)
    shape = (dims..., size(X, 2))
    for a in nodeaxes
        apply_axis!(reshape(W, shape), DenseOp(Matrix{T}(S[a]')), reshape(X, shape), a)
        X, W = W, X
    end
    return X
end

"""
    _child_overlap(prev::MaterializedNode, cur::MaterializedNode) -> Matrix

The physical overlaps `⟨prev kept i | cur kept j⟩`, at a leaf `prev.vectors' * cur.vectors`, at a
branch `_transport_previous(prev, cur.children, cur.dims)' * cur.vectors`, in the promoted element type.
Throws an `ArgumentError` when the dims or a basis child differ anywhere below.
"""
_child_overlap(prev::MaterializedNode, cur::MaterializedNode) =
    _overlap(_transport_previous(prev, cur.children, cur.dims), cur.vectors)

# Kronecker product of per-axis vectors, axis 1 fastest.
_kronaxes(vs) = foldl((acc, v) -> kron(v, acc), vs; init=[true])

# `(⊗ₐ Oₐ) V` for the columns of V, with each Oₐ acting on its own axis a of the product basis of dimensions `dims` (one
# operator per axis), in the shape of `V`.
# The operators are applied in increasing axis order, alternating two work blocks (apply_axis! forbids aliasing).
function _apply_ops(V::AbstractMatrix, dims::Vector{Int}, ops::AbstractVector{<:Tuple{Int,LocalOp}})
    axes_ = [a for (a, _) in ops]
    allunique(axes_) || throw(ArgumentError("a joint port takes one operator per axis; got axes $axes_"))
    X = reshape(V, dims..., size(V, 2))
    Y = similar(X)
    Z = length(ops) > 1 ? similar(X) : Y
    for (n, (a, op)) in enumerate(ops[sortperm(axes_)])
        dest = isodd(n) ? Y : Z                    # V -> Y -> Z -> Y ...; V itself is never written
        apply_axis!(dest, op, X, a)
        X = dest
    end
    return reshape(X, size(V))
end

# ⟨v_i| ⊗ₐ Oₐ |v_j⟩ for the columns of V (`_apply_ops`, then one contraction with V').
# On real `V` it takes only real operators (the components the method below passes).
_port_matrix(V::NodeMatrix, dims::Vector{Int}, ops::AbstractVector{<:Tuple{Int,LocalOp}}) = V' * _apply_ops(V, dims, ops)
_port_matrix(V::NodeMatrix, dims::Vector{Int}, axis::Int, op::LocalOp) = _port_matrix(V, dims, [(axis, op)])

# The port with operator `op` and conjugation character `ch` (spec Section 20f).
# On a complex node the character is not needed, and a real dense operator (a real child's port) is converted first,
# since BLAS has no mixed real–complex gemm.
# On a real node the port is formed from the components `R = realpart(op)`, `I = imagpart(op)` in real arithmetic, in
# its natural type: a real port is `Vᵀ R V` (`Matrix{Float64}`), an imaginary one `i Vᵀ I V`, and a paired or general one
# `Vᵀ R V + i Vᵀ I V` (`Matrix{ComplexF64}`, whose real and imaginary parts are the separately computed components).
_port_matrix(V::Matrix{ComplexF64}, dims::Vector{Int}, axis::Int, op::LocalOp, ::PortCharacter) =
    _port_matrix(V, dims, axis, op isa DenseOp ? DenseOp(convert(Matrix{ComplexF64}, op.M)) : op)
function _port_matrix(V::Matrix{Float64}, dims::Vector{Int}, axis::Int, op::LocalOp, ch::PortCharacter)
    ch.kind === :real && return _port_matrix(V, dims, axis, realpart(op))
    Im = _port_matrix(V, dims, axis, imagpart(op))
    ch.kind === :imaginary && return complex.(zero(Im), Im)
    return complex.(_port_matrix(V, dims, axis, realpart(op)), Im)
end

# The port `p` of `mode` on the columns of `V`, a node's vectors over its materialized `children`; its character is
# the port's in the leaf of its mode, which a real node child's ports carry (spec Section 20f).
function _node_port(node::Node, leaves, children, dims::Vector{Int}, V::NodeMatrix, mode::Symbol, p::Port)
    a = axis_of(node, mode)
    return _port_matrix(V, dims, a, _childop(children[a], mode, p), _factor_character(leaves, Factor(mode, p)))
end

# A node child's joint port on the sorted key `K`, which spans two or more of its modes.
function _jointop(mn::MaterializedNode, K::_FactorKey)
    haskey(mn.joint_ports, K) ||
        error("internal error: child node on modes $(_child_modes(mn.node)) lacks the joint port $(_key_string(K))")
    return DenseOp(mn.joint_ports[K])
end

# The children's operators for the factor key `K` of `node`, one per axis group of `K` (`_axis_groups`): a single
# factor's port (a basis child's local operator, or a node child's port), or a node child's joint port for two or more
# factors in one child; each with its axis and its group's sub-key.
_axis_ops(node::Node, children, K::_FactorKey) =
    Tuple{Int,LocalOp,_FactorKey}[(a, length(Ka) == 1 ? _childop(children[a], Ka[1]...) : _jointop(children[a], Ka), Ka)
                                  for (a, Ka) in _axis_groups(node, K)]

# The joint port `V† (⊗ₐ Oₐ) V` on the columns of `V`, a node's vectors over its materialized `children`, of the sorted
# key `K` spanning several of its modes: each child's operator for its group of `K` (`_axis_ops`) applied in the
# product basis, then one contraction (`_port_matrix`).
# On a complex node a real dense operator (a real child's port) is converted first, as for a single port.
# On a real node it is formed from components in real arithmetic, in its natural type by the key's character
# (`_key_character`): `R = Re(⊗ₐ Oₐ)` and `I = Im(⊗ₐ Oₐ) = Re(−i ⊗ₐ Oₐ)` are each a sum of products of the operators'
# real and imaginary components (`_real_expansion` with `s = 1`, on each group's own character); a real port is `R`
# (`Matrix{Float64}`), an imaginary one `i I` and a paired or general one `R + i I` (`Matrix{ComplexF64}`).
function _joint_port(node::Node, leaves, children, dims::Vector{Int}, V::Matrix{ComplexF64}, K::_FactorKey)
    ops = Tuple{Int,LocalOp}[(a, op isa DenseOp ? DenseOp(convert(Matrix{ComplexF64}, op.M)) : op)
                             for (a, op, _) in _axis_ops(node, children, K)]
    return _port_matrix(V, dims, ops)
end
_joint_port(node::Node, leaves, children, dims::Vector{Int}, V::Matrix{Float64}, K::_FactorKey) =
    _real_sandwich(leaves, dims, V, V, K, _axis_ops(node, children, K))

# `W† (⊗ₐ Oₐ) V` on real `W` and `V` over a real node's product basis of dimensions `dims`, for the sorted key `K` with
# the operators `ops` (`(axis, op, sub-key)`, as `_axis_ops` returns them), in its natural type by the key's character:
# `R = Re(⊗ₐ Oₐ)` and `I = Im(⊗ₐ Oₐ) = Re(−i ⊗ₐ Oₐ)` are each a sum of products of the operators' real and imaginary
# components (`_real_expansion` with `s = 1`, on each group's own character), and the result is `W†RV` (`Matrix{Float64}`)
# for a real key, `i W†IV` for an imaginary one and `W†RV + i W†IV` for a paired or general one (`Matrix{ComplexF64}`).
function _real_sandwich(leaves, dims::Vector{Int}, W::Matrix{Float64}, V::Matrix{Float64}, K::_FactorKey,
                        ops::AbstractVector{<:Tuple{Int,LocalOp,_FactorKey}})
    ch = _key_character(leaves, K)
    fs = Tuple{Int,LocalOp,Symbol,Int}[(a, op, _key_character(leaves, Ka).kind, 1) for (a, op, Ka) in ops]
    function component(c)
        X = zeros(size(W, 2), size(V, 2))
        for r in _real_expansion(c, fs)
            X .+= r.coeff .* (W' * _apply_ops(V, dims, r.factors))
        end
        return X
    end
    ch.kind === :real && return component(1.0)
    Im = component(-im)
    ch.kind === :imaginary && return complex.(zero(Im), Im)
    return complex.(component(1.0), Im)
end

# Per column of V, the 2-norm of its entries on the first and last `w` points of axis `axis`.
function _edge_support(V::AbstractMatrix, dims::Vector{Int}, axis::Int, w::Int)
    N = dims[axis]
    X = reshape(V, prod(dims[1:axis-1]), N, prod(dims[axis+1:end]), size(V, 2))
    edge = [i for i in 1:N if i <= w || i > N - w]
    return [sqrt(sum(abs2, view(X, :, edge, :, j))) for j in axes(V, 2)]
end

# The array storage a solver's block lives on.
storage(::Solver) = Array
storage(s::LOBPCG) = s.on
storage(s::Lanczos) = s.on
storage(::ShiftInvert) = Array
storage(s::ChebyshevFilter) = s.on
storage(a::Auto) = a.on

# How many of the lowest eigenpairs the node's solver returns.
# A node cannot compute more pairs than it has states: a child kept by an energy window (`within`) may keep fewer than it
# computed, so the product dimension is only known here.
_compute_count(node::Node, dims) = node.compute == 0 ? prod(dims) : min(node.compute, prod(dims))

"""
    resolve(solver, info) -> Solver

The solver that diagonalizes a node, given its `solver` field and `info = (; isleaf, dims, m)`,
which holds whether all its children are bases, its product dimensions, and the number of eigenpairs requested.
Every solver resolves to itself. [`Auto`](@ref) resolves by the node's shape (see its docstring).
`materialize` resolves each node once, before building its operator, and builds the operator's
storage and scratch from the resolved solver.
"""
resolve(s::Solver, info) = s
function resolve(a::Auto, info)
    N = prod(info.dims)
    N <= a.dense_cutoff && return Dense()
    # A request for 0 < m pairs that the block solvers cannot serve (they need N ≥ 3m + 5) resolves to Dense; `compute == 0`
    # (all pairs, m == N) keeps its own error below, so that a large node asking for everything stays explicit.
    get(info, :compute, info.m) != 0 && N < 3 * info.m + 5 && return Dense()
    # A single-mode leaf is banded, so its shifted factorization costs milliseconds, and ShiftInvert on the host beats
    # every device solver measured there. It runs on the host whatever `on` is, and the parent copies its result over.
    info.isleaf && length(info.dims) == 1 && return ShiftInvert()
    info.isleaf && return ChebyshevFilter(on=a.on)
    return LOBPCG(preconditioner=:ritz, seed=:product, on=a.on)
end

# The resolved solver of `node` over its materialized `children` (bases or `MaterializedNode`s);
# `materialize` and `operator` both go through here, so they build the same operator.
function _resolve_node_solver(node::Node, children)
    dims = Int[_childdim(c) for c in children]
    s = resolve(node.solver, (; isleaf=all(c -> c isa Basis, children), dims, m=_compute_count(node, dims), compute=node.compute))
    if node.compute == 0 && !(s isa Dense)
        how = s === node.solver ? "got $(nameof(typeof(s)))" :
              "$(repr(node.solver)) resolved to $(nameof(typeof(s))) for this node of dimension $(prod(dims))"
        throw(ArgumentError("compute == 0 (all eigenpairs) requires the Dense solver; $how (modes $(modes(node))); " *
                            "set compute to the number of eigenpairs needed, or pass solver=Dense() to keep all of them"))
    end
    return s
end

# (2)-(3) The node's operator at θ: its routed `terms` on the children's local operators, one per axis (`_axis_ops`: a
# basis child's, a node child's port, or a node child's joint port for two or more factors inside it), each node child's
# kept energies on its axis, and `constant`.
# With `real` (a node classified real) it is built from real data only: `Float64` terms from
# `_real_node_terms` and `real(constant)`; otherwise it is `ComplexF64`, whatever the types of its data (a real child's
# ports and energies are converted).
# Scratch is reserved for the resolved `solver`'s full block (LOBPCG: the computed pairs and its guard
# columns; ChebyshevFilter: the computed pairs and its extra columns), on the solver's storage.
function _node_operator(node::Node, solver::Solver, children, terms::Vector{Term}, θ::NamedTuple, constant; real::Bool)
    dims = Int[_childdim(c) for c in children]
    if real
        axisterms = AxisTerm[t for t in _real_node_terms(node, children, terms, θ)]
        constant = Base.real(constant)
    else
        constant = ComplexF64(constant)
        axisterms = AxisTerm[]
        for t in terms
            fs = Tuple{Int,LocalOp}[(a, op) for (a, op, _) in _axis_ops(node, children, _factor_key(t))]
            push!(axisterms, AxisTerm(t.coeff(θ), fs))
        end
    end
    for (a, c) in enumerate(children)
        c isa MaterializedNode && push!(axisterms, AxisTerm(1.0, Tuple{Int,LocalOp}[(a, DiagonalOp(c.energies))]))
    end
    m = _compute_count(node, dims)
    capacity = solver isa LOBPCG ? m + solver.guard :
               solver isa ChebyshevFilter ? min(m + solver.extra, prod(dims)) : 1
    H = KronFreeOperator(dims, axisterms; constant=constant, block_capacity=capacity, on=storage(solver))
    all(c -> c isa Basis, children) &&
        (H.lowerbound[] = () -> _leaf_lower_bound(node, children, terms, θ, Base.real(constant), dims))
    return H
end

# A lower bound on the lowest eigenvalue of a leaf's Hamiltonian H = K + V, with K the charge terms (every port `n` or
# `n²`) and V the rest and the constant: λ₁(H) ≥ λ_min(K) + λ_min(V) (Weyl). K is the charge polynomial
# q(n) = nᵀCn + bᵀn on the leaf's modes, and λ_min(K) ≥ min over real n of q = −bᵀC⁻¹b/4 when each basis's `n²` is at
# least the square of its `n` (equal in a charge basis, a compression of n² in a Fock basis, and the more accurate
# stencil on a phase grid), so that K ≥ q(N) for the commuting charges N. λ_min(V) is bounded by the Gershgorin bound
# of its assembled matrix, its classical minimum where V is diagonal (a phase grid) and −E_J for one cosine in a charge
# basis. `nothing` when K is not such a polynomial (a complex coefficient, or C not positive definite on the axes b
# touches). The automatic shift of `ShiftInvert` starts below it, and falls back to its descent where it is not a bound.
function _leaf_lower_bound(node::Node, children, terms::Vector{Term}, θ::NamedTuple, constant::Real, dims::Vector{Int})
    d = length(dims)
    C = zeros(d, d); b = zeros(d)
    pot = AxisTerm[]
    for t in terms
        ops = _axis_ops(node, children, _factor_key(t))
        c = t.coeff(θ)
        if !isempty(t.factors) && all(f -> f.port.kind in (:n, :n2), t.factors)
            abs(imag(c)) <= 1e-12 * max(1, abs(c)) || return nothing
            c = Base.real(c)
            kinds = [only(Ka)[2].kind for (_, _, Ka) in ops]
            axes = [a for (a, _, _) in ops]
            if kinds == [:n2]
                C[axes[1], axes[1]] += c
            elseif kinds == [:n, :n]
                C[axes[1], axes[2]] += c / 2; C[axes[2], axes[1]] += c / 2
            elseif kinds == [:n]
                b[axes[1]] += c
            else
                return nothing
            end
        else
            push!(pot, AxisTerm(ComplexF64(c), Tuple{Int,LocalOp}[(a, op) for (a, op, _) in ops]))
        end
    end
    act = [a for a in 1:d if C[a, a] > 0]
    all(a -> iszero(b[a]) && all(iszero, C[a, :]), setdiff(1:d, act)) || return nothing
    F = cholesky(Symmetric(C[act, act]); check=false)
    issuccess(F) || return nothing
    qmin = -dot(b[act], F \ b[act]) / 4
    V = KronFreeOperator(dims, pot; constant=ComplexF64(constant))
    return qmin + _gershgorin_lower(sparse(V))
end

# The real terms of a real node: each routed term's expansion of `Re(c ⊗ O)` (`_real_expansion`) on its operators, one
# per axis (`_axis_ops`), with the real terms on equal keys summed, so a conjugate pair contributes its real terms once,
# doubled.
# A key lists, per axis, `(axis, canonical sub-key, component)`.
# A single factor's sub-key is `[(mode, canonical port)]` with the sign of `_canonical_port`: the mode is needed because a
# node child's axis carries several modes, whose ports on that axis are different operators.
# A joint port's sub-key is its own key with sign `+1`: conjugate joint ports are not merged, and each term's expansion
# is a real operator on its own.
# A summed term keeps the components of the first term on its key, its coefficient mapped onto them by that term's sign.
# A factor's character is its port's in the leaf of its mode, and a joint port's its key's (`_key_character`), which a
# real node child's ports carry (spec Section 20f).
function _real_node_terms(node::Node, children, terms::Vector{Term}, θ::NamedTuple)
    leaves = _mode_leaves(node)
    index = Dict{Vector{Tuple{Int,_FactorKey,Bool}},Int}()
    sums = Float64[]                       # summed coefficient on the canonical components
    firsts = Tuple{Int,Vector{Tuple{Int,LocalOp}}}[]   # the first term's sign and components
    for t in terms
        fs = Tuple{Int,LocalOp,Symbol,Int}[]
        canon = _FactorKey[]                # each axis's canonical sub-key
        for (a, op, Ka) in _axis_ops(node, children, _factor_key(t))
            if length(Ka) == 1
                ch = _factor_character(leaves, Factor(only(Ka)...))
                p, sgn = _canonical_port(ch)
                push!(fs, (a, op, ch.kind, sgn))
                push!(canon, Tuple{Symbol,Port}[(first(only(Ka)), p)])
            else
                push!(fs, (a, op, _key_character(leaves, Ka).kind, 1))
                push!(canon, Ka)
            end
        end
        for r in _real_expansion(t.coeff(θ), fs)
            key = Tuple{Int,_FactorKey,Bool}[(a, Kc, inS) for ((a, _, _, _), Kc, inS) in zip(fs, canon, r.S)]
            i = get!(index, key, length(sums) + 1)
            if i > length(sums)
                push!(sums, r.coeff * r.sign)
                push!(firsts, (r.sign, r.factors))
            else
                sums[i] += r.coeff * r.sign
            end
        end
    end
    return AxisTerm{Float64}[AxisTerm(s * sign, ops) for (s, (sign, ops)) in zip(sums, firsts) if !iszero(s)]
end

# The initial block of an LOBPCG node: `nothing` without a previous solution of the same `dims`,
# else a copy of its kept vectors (raw coefficients, in kept order) truncated to `m` columns or
# padded on the right with `randn` columns (never zeros, which the solver rejects) of element type `T`.
# Real previous vectors are converted for a complex operator; complex ones are dropped (a cold start) for a real
# operator (spec Section 20f; only when `arithmetic` or the term list changed between the calls).
# Truncation follows the kept order, not energy order (a previous kept with a reordered `indices`
# rule contributes its first columns); the solver's guard columns recover any lower states.
_initial_block(prev, dims, m::Int) =
    _initial_block(prev, dims, m, prev === nothing ? Nothing : eltype(prev.vectors))
function _initial_block(prev, dims, m::Int, ::Type{T}) where {T}
    (prev === nothing || prev.dims != dims) && return nothing
    T <: Real && !(eltype(prev.vectors) <: Real) && return nothing
    k = min(size(prev.vectors, 2), m)
    X = Matrix{T}(undef, size(prev.vectors, 1), m)
    X[:, 1:k] .= view(prev.vectors, :, 1:k)
    randn!(view(X, :, k+1:m))
    return X
end

# Diagonalize: only LOBPCG takes an initial block, built from the previous solution.
_solve(s::Solver, H, m, prev, dims) = solve(s, H, m)
_solve(s::LOBPCG, H, m, prev, dims) = solve(s, H, m; X0=_initial_block(prev, dims, m, eltype(H)))

# `_solve` plus the solver's work, for `node_timings`: `(E, V, stats)` with `stats` a named tuple
# `(; iterations, n_matvec, warm)` for LOBPCG (the same call as `solve`, keeping its result) and `nothing` otherwise.
_solve_stats(s::Solver, H, m, prev, dims) = (_solve(s, H, m, prev, dims)..., nothing)
function _solve_stats(s::LOBPCG, H, m, prev, dims)
    X0 = _initial_block(prev, dims, m, eltype(H))
    E, V, res = lobpcg_solve(s, H, m; X0)
    return E, V, (; iterations=size(res.residual_history, 2) - 1, n_matvec=res.n_matvec, warm=X0 !== nothing)
end
# Lanczos: `iterations` counts KrylovKit's restarts, `n_matvec` its operator applications (single vectors).
function _solve_stats(s::Lanczos, H, m, prev, dims)
    E, V, info = lanczos_solve(s, H, m)
    return E, V, (; iterations=info.numiter, n_matvec=info.numops, warm=false)
end

# Per-node records of `node_timings`: `nothing` outside it (no cost), else the vector the nodes are pushed to.
const _NODE_LOG = Base.ScopedValues.ScopedValue{Union{Nothing,Vector{Any}}}(nothing)

"""
    node_timings(f) -> (result, records)

Run `f()` (typically a `materialize` call) and return its result with one record per node solved inside it, in
the order solved (children before their parent, so the root is last).
Each record is a named tuple with
`modes` (the node's modes), `dims` (its product-basis axis sizes), `dim` (their product), `compute` (eigenpairs
asked for), `kept`, `solver` (the resolved solver's type name), `real` (real arithmetic),
`operator_seconds` (building the node's operator from its children's ports and its terms),
`solve_seconds` (the eigensolve), `assemble_seconds` (selection, phase fixing, and forming the ports and joint
ports its ancestors need), and `iterations`, `n_matvec` and `warm` (a warm-started initial block) for a `LOBPCG`
node, `nothing` otherwise.
Given systems and basis children are not solved and have no record.
Times are wall clock (`time_ns`). A device solve returns host arrays, so its time includes the device work.
"""
function node_timings(f)
    log = Any[]
    result = Base.ScopedValues.with(f, _NODE_LOG => log)
    return result, log
end

# The recursion: each child materialized first (a node child on its routed terms, its ports and joint ports, no
# constant, and its previous solution at the same tree position), then this node on them (`_solve_node`).
# A node child found in `augmented` (node => solved node, from `_augmented_nodes!`) is taken from there, not solved.
function _materialize(node::Node, θ::NamedTuple, routed, needed, needed_joint, constant, prev, realnodes;
                      augmented::Union{Nothing,IdDict{Node,MaterializedNode}}=nothing,
                      retain::Union{Nothing,Symbol}=nothing)
    children = Any[]
    for (i, ch) in enumerate(node.children)
        if ch isa GivenSystem
            push!(children, _materialize_given(ch))
        elseif !(ch isa Node)
            push!(children, ch.second)
        elseif augmented !== nothing && haskey(augmented, ch)
            push!(children, augmented[ch])
        else
            push!(children, _materialize(ch, θ, routed, needed, needed_joint, 0.0, _prev_child(prev, i), realnodes;
                                         augmented, retain))
        end
    end
    return _solve_node(node, children, routed[node], θ; constant, ports=needed[node], joint_ports=needed_joint[node],
                       real=realnodes[node], prev, retain)
end

# The previous kept vectors in the current product basis (`_transport_previous`), so that the follow rule and the
# :follow phase compare physical overlaps when the children were re-diagonalized (this also checks that the basis
# children, here and below, are unchanged); `nothing` without a previous solution or when the node uses none.
# Only the :follow phase convention and the follow rule (whose previous vectors take precedence over an explicit
# reference) consume `prev` here; elsewhere a changed child kept count must not make `previous` unusable for the whole
# tree.
function _previous_reference(node::Node, prev, children, dims::Vector{Int})
    uses_prev = node.phase === :follow || node.keep isa Follow
    prev === nothing || !uses_prev || prev.dims == dims ||
        throw(ArgumentError("previous solution at this tree position has dims $(prev.dims), expected $dims"))
    return prev === nothing || !uses_prev ? nothing : _transport_previous(prev, children, dims)
end

# One node on `children` that are already materialized (bases, given systems' or nodes' `MaterializedNode`s, which are
# neither re-solved nor modified): its operator on `terms`, the terms acting at this node (which are never routed down)
# plus `constant`, in real arithmetic when `real`; diagonalization (warm-started from `prev` on LOBPCG); the ports its
# selection rule inspects, on all computed vectors; the selection; then `_assemble_node` on the kept vectors, forming
# `ports` and `joint_ports`.
# `prev` is the node's previous solution (same tree position) or `nothing`, as in `materialize`.
function _solve_node(node::Node, children::Vector{Any}, terms::Vector{Term}, θ::NamedTuple; constant::Number=0.0,
                     ports::Vector{Tuple{Symbol,Port}}=Tuple{Symbol,Port}[], joint_ports::Vector{_FactorKey}=_FactorKey[],
                     real::Bool=false, prev=nothing, retain::Union{Nothing,Symbol}=nothing)
    dims = Int[_childdim(c) for c in children]
    # The LOBPCG initial block stays raw; the selection and the phase compare transported vectors.
    reference = _previous_reference(node, prev, children, dims)

    # (2)-(3) The node's operator, built for the resolved solver (Auto() picks one by the node's shape).
    # A node classified real (whose child nodes are then all real) runs in real arithmetic; its operator takes the
    # children's ports by their components (spec Section 20f, "The real operator").
    t0 = time_ns()
    solver = _resolve_node_solver(node, children)
    H = _node_operator(node, solver, children, terms, θ, constant; real)
    t1 = time_ns()

    # (4) Diagonalize.
    _dense_too_large(solver, prod(dims)) &&
        @warn("Dense node on modes $(modes(node)) has product dimension $(prod(dims)) > $_DENSE_WARN_DIM; " *
              (all(c -> c isa Basis, children) ?
                   "this is a leaf: ChebyshevFilter() (or Auto()) or the certified ShiftInvert() is advised; see the Solvers page of the documentation" :
                   "this is a branch: LOBPCG (or Auto()) is advised"), _id=(:kronfree_dense_large, objectid(node)), maxlog=1)
    # A retaining Dense node computes its whole spectrum, and its selection sees the lowest `m` pairs as before.
    m = _compute_count(node, dims)
    N = prod(dims)
    retain = _retains(node, solver, N, retain)
    Eall, Vall, stats = retain && solver isa Dense && m < N ? (solve(Dense(), H, 0)..., nothing) :
                                                              _solve_stats(solver, H, m, prev, dims)
    t2 = time_ns()
    size(Vall, 2) >= m && length(Eall) >= m ||
        throw(ArgumentError("the solver $(typeof(solver)) of the node on modes $(modes(node)) returned " *
                            "$(min(size(Vall, 2), length(Eall))) eigenpairs, fewer than the $m it was asked to compute"))
    E, V = size(Vall, 2) == m ? (Eall, Vall) : (Eall[1:m], Vall[:, 1:m])

    # (5)-(7) Ports the selection rule inspects, on all computed vectors; select; slice.
    # Selection rules see only moduli (port elements, overlaps), so phases are fixed on the kept
    # vectors only (fixing them on every computed vector would cost a pass over all of them and
    # warn for high states with no weight on the mask), and `_assemble_node` rotates the selection ports to match.
    selports = Dict{Tuple{Symbol,Port},NodeMatrix}()
    leaves = _mode_leaves(node)
    for (mode, p) in ports_needed(node.keep)
        selports[(mode, p)] = _node_port(node, leaves, children, dims, V, mode, p)
    end
    idx = validate_selection(select(node.keep, SelectionContext(E, V, selports, prev, reference)), size(V, 2), node.keep)
    formed = Dict{Tuple{Symbol,Port},NodeMatrix}(k => P[idx, idx] for (k, P) in selports)
    unkept = setdiff(1:length(Eall), idx)                     # increasing
    retained = (; energies=Eall, unkept, vectors=retain ? Vall[:, unkept] : nothing,
                complete=retain && length(Eall) == N)
    mn = _assemble_node(node, children, E[idx], view(V, :, idx); ports, joint_ports, real, reference,
                        kept=collect(Int, idx), formed, retained)
    log = _NODE_LOG[]
    if log !== nothing
        t3 = time_ns()
        push!(log, (; modes=modes(node), dims, dim=N, compute=m, kept=length(idx), solver=nameof(typeof(solver)), real,
                    operator_seconds=(t1 - t0) / 1e9, solve_seconds=(t2 - t1) / 1e9, assemble_seconds=(t3 - t2) / 1e9,
                    iterations=stats === nothing ? nothing : stats.iterations,
                    n_matvec=stats === nothing ? nothing : stats.n_matvec,
                    warm=stats === nothing ? nothing : stats.warm))
    end
    return mn
end

# A `MaterializedNode` for the kept `vectors` (columns on the node's product basis over its materialized `children`,
# with one energy per column) whether solved for or given: phase fixing, peak amplitudes, the ports `ports` and joint
# ports `joint_ports`, the PhaseGrid edge warning and the element-type check of a node classified `real`.
# `vectors` are copied, never written, and must have the element type of the node's arithmetic.
# `reference` (the transported previous kept vectors, by default from `prev`) drives the :follow phase; `kept` are the
# columns' indices among the computed eigenpairs (default: every given column); `formed` are ports already formed on
# the unphased columns (the selection ports of `_solve_node`), rotated to the fixed phases.
# `retained` is `(; energies, unkept, vectors, complete)` of `Retained` (the vectors in any element type, or `nothing`),
# or `nothing` to store the kept states only (`_kept_only`).
function _assemble_node(node::Node, children::Vector{Any}, energies::Vector{Float64}, vectors::AbstractMatrix;
                        ports::Vector{Tuple{Symbol,Port}}=Tuple{Symbol,Port}[], joint_ports::Vector{_FactorKey}=_FactorKey[],
                        real::Bool=false, prev=nothing,
                        reference=_previous_reference(node, prev, children, Int[_childdim(c) for c in children]),
                        kept::Vector{Int}=collect(1:size(vectors, 2)),
                        formed::AbstractDict=Dict{Tuple{Symbol,Port},NodeMatrix}(), retained=nothing)
    dims = Int[_childdim(c) for c in children]
    size(vectors, 1) == prod(dims) && size(vectors, 2) == length(energies) == length(kept) ||
        throw(ArgumentError("node on modes $(modes(node)): $(size(vectors, 1)) × $(size(vectors, 2)) vectors, " *
                            "$(length(energies)) energies and $(length(kept)) kept indices for a product dimension $(prod(dims))"))
    V = Matrix(vectors)
    isleaf = all(c -> c isa Basis, children)
    leaves = _mode_leaves(node)

    # :follow makes each physical overlap with the previous kept vector real and positive; with no previous
    # solution, :positive_sector is used instead.  :positive_sector makes, at a leaf, the largest
    # entry on the positive sector real and positive; at a branch, the exact full-space amplitude at
    # the joint peak of the dominant product component (`branch_peak_phase`), the argmax restricted
    # to the positive sector on basis-child axes only (node-child masks are all true).
    # Peaks are taken on the unphased vectors, as fix_phases! and branch_peak_phase do.
    # On real vectors every phase is a sign (`_unphase`), so a real node never acquires complex vectors: at a real
    # branch the joint-peak amplitude is real (its children's peak amplitudes are), and its sign is used.
    mask = _kronaxes(_childmask(c) for c in children)
    amps = isleaf ? AbstractMatrix[] : AbstractMatrix[_childamps(c) for c in children]
    V0 = copy(V)
    sector = findall(mask)
    peaks = [_sector_peak(view(V0, :, j), sector) for j in axes(V0, 2)]
    peak = Int[first(pk) for pk in peaks]
    followed = node.phase === :follow && reference !== nothing
    if followed
        size(reference) == size(V) ||
            throw(ArgumentError("phase :follow: the previous solution keeps $(size(reference, 2)) states, this one $(size(V, 2))"))
        fix_phases!(V, :follow, mask, reference)
    elseif isleaf
        fix_phases!(V, :positive_sector, mask, nothing)
    else
        for j in axes(V, 2)
            C = reshape(view(V0, :, j), dims...)
            last(peaks[j]) && @warn "Branch node on modes $(modes(node)): kept state $j has no weight on the " *
                                    "phase mask; using its largest entry" maxlog=10
            α = _joint_peak_amplitude(C, amps, peak[j])          # = branch_peak_phase(C, amps; mask=mask)
            d = _peak_denominator(C, amps, peak[j])
            if !isfinite(d) || d < 1e-12 * norm(C)
                @warn "Branch node on modes $(modes(node)): kept state $j: its dominant product component's own " *
                      "peak amplitude vanishes ($d), so its phase is fixed by an amplitude of $(abs(α))" maxlog=10
            elseif abs(α) / d < _HYBRID_RATIO
                @info "Branch node on modes $(modes(node)): kept state $j has joint-peak amplitude $(abs(α)), " *
                      "ratio $(abs(α) / d) < $_HYBRID_RATIO to its dominant product component's (heavy " *
                      "hybridization), so its phase is fixed by a small amplitude. In a sweep, " *
                      "phase=:follow with previous= keeps each state's phase consistent from point to point" maxlog=10
            end
            view(V, :, j) .*= _unphase(eltype(V), α)
        end
    end
    ph = [dot(view(V0, :, j), view(V, :, j)) for j in axes(V, 2)]    # V[:, j] = ph[j] V0[:, j]
    nodeports = Dict{Tuple{Symbol,Port},NodeMatrix}(k => conj.(ph) .* P .* transpose(ph) for (k, P) in formed)

    # Exact full-space amplitudes of the kept states at each kept state's peak point.
    if isleaf
        peak_amps = V[peak, :]
    else
        peak_amps = Matrix{eltype(V)}(undef, length(peak), length(peak))
        cis = CartesianIndices(Tuple(dims))
        for (p, comp) in enumerate(peak)
            ci = cis[comp]
            peak_amps[p, :] = _contract_rows(V, [view(amps[a], ci[a], :) for a in eachindex(dims)])
        end
    end

    # (8) The remaining required ports, then the joint ports, on the phase-fixed kept vectors.
    for (mode, p) in ports
        haskey(nodeports, (mode, p)) && continue
        nodeports[(mode, p)] = _node_port(node, leaves, children, dims, V, mode, p)
    end
    nodejoint = Dict{_FactorKey,NodeMatrix}()
    for K in joint_ports
        nodejoint[K] = _joint_port(node, leaves, children, dims, V, K)
    end

    # (9) Grid edge support of the kept states.
    for (a, c) in enumerate(children)
        c isa PhaseGrid || continue
        s = _edge_support(V, dims, a, c.order ÷ 2)
        bad = findall(>(_EDGE_TOL), s)
        isempty(bad) || @warn "PhaseGrid on mode :$(node.children[a].first) is too small: kept states $bad have edge support up to $(maximum(s)) > $_EDGE_TOL; enlarge the grid" maxlog=10
    end

    T = _check_eltype(node, real, V, peak_amps, nodeports, nodejoint, leaves)
    ret = retained === nothing ? _kept_only(T, energies, V, dims, followed) :
          Retained{T}(collect(Float64, retained.energies), collect(Int, retained.unkept),
                      retained.vectors === nothing ? nothing : convert(Matrix{T}, retained.vectors), retained.complete,
                      followed)
    return MaterializedNode{T}(node, dims, copy(energies), V, kept, nodeports, nodejoint, children, peak, peak_amps, ret)
end

# `node` as the root of its own tree, solved on the terms of `terms` whose modes all lie inside it (a term with no
# factors, a constant, belongs to the whole tree's root and is left out), routed with `route(node, ·)`, with no
# constant and no previous solution.
# `keys` are factor keys inside `node` that a caller outside it needs: a one-factor key becomes a port of `node`, a
# longer one a joint port, and the nodes below form whatever those need (`_add_keys!`).
# With `complex` every node of the subtree runs in complex arithmetic, else each as `classify` decides; `modetypes` as
# in `materialize`.
function _solve_subtree(node::Node, terms::Vector{Term}, θ::NamedTuple; keys::Vector{_FactorKey}=_FactorKey[],
                        complex::Bool=false, modetypes::Dict{Symbol,Symbol}=Dict{Symbol,Symbol}())
    routed, realnodes, needed, needed_joint = _plan(node, _terms_inside(node, terms), θ, Coefficient(0), modetypes;
                                                    keys, complex)
    return _materialize(node, θ, routed, needed, needed_joint, 0.0, nothing, realnodes)
end

# The terms of `terms` with one or more factors, all on modes inside `node`.
function _terms_inside(node::Node, terms::Vector{Term})
    inside = Set(modes(node))
    return Term[t for t in terms if !isempty(t.factors) && all(in(inside), modes(t))]
end

# The terms of `terms` that `route` places at `node` itself when `node` is the root of its own tree (`_solve_subtree`).
_terms_at(node::Node, terms::Vector{Term}) = route(node, _terms_inside(node, terms))[node]

# The element type a node is stored in, its classification's (`Float64` when `real`, else `ComplexF64`), asserted
# against the data (vectors, peak amplitudes, every port and every joint port: `Float64` for a real-character port or
# joint port (`_key_character`) of a real node, `ComplexF64` otherwise), so that a type leak cannot change a node's
# arithmetic silently in either direction.
function _check_eltype(node::Node, real::Bool, V, peak_amps, ports=Dict(), joint_ports=Dict(), leaves=nothing)
    T = real ? Float64 : ComplexF64
    port_ok((key, P)) = eltype(P) === (real && _factor_character(leaves, Factor(key...)).kind === :real ? Float64 : ComplexF64)
    joint_ok((K, P)) = eltype(P) === (real && _key_character(leaves, K).kind === :real ? Float64 : ComplexF64)
    eltype(V) === T && eltype(peak_amps) === T && all(port_ok, ports) && all(joint_ok, joint_ports) ||
        error("internal error: the node on modes $(modes(node)) is classified $(real ? "real" : "complex"), but its " *
              "vectors are $(eltype(V)), its peak amplitudes $(eltype(peak_amps)), its port types " *
              "$(unique(eltype.(values(ports)))) and its joint port types $(unique(eltype.(values(joint_ports))))")
    return T
end

"""
    materialized(sys, node) -> MaterializedNode

The materialization of `node` (a node or a [`GivenSystem`](@ref) of the tree `sys` was built from).
"""
function materialized(sys::System, node::Union{Node,GivenSystem})
    stack = MaterializedNode[sys.root]
    while !isempty(stack)
        mn = pop!(stack)
        mn.node === node && return mn
        append!(stack, (c for c in mn.children if c isa MaterializedNode))
    end
    throw(ArgumentError("node is not part of this system's tree"))
end

"""
    operator(sys, node=root) -> KronFreeOperator

The Hamiltonian of `node` in its product basis at `sys.θ`, rebuilt from the materialized children
exactly as `materialize` built it (the root's includes the constant, and its scratch and storage follow
the node's solver, as resolved by `materialize`). It is real exactly when the node was materialized in real arithmetic.
An ancestor of an augmented node gets the operator it was diagonalized with, on the augmented child's states.
An augmented node itself throws an `ArgumentError`. Its stored states diagonalize its bare operator projected on its
union basis, not an operator on its product basis, and [`augmented`](@ref) gives the `AugmentedChild` with that basis
and the bare terms.
A node inside an augmented node is the one of the bare solve given to [`augment`](@ref), and its operator is rebuilt
at `sys.terms` and `sys.θ`, which are the ones of that solve only when the caller kept them the same.
"""
function operator(sys::System, node::Node=sys.root.node)::KronFreeOperator
    any(a -> a.node === node, sys.augmented) &&
        throw(ArgumentError("the node on modes $(modes(node)) is augmented: its stored states diagonalize its bare " *
                            "operator projected on its union basis, not an operator on its product basis; " *
                            "`augmented(sys)` gives the `AugmentedChild` with that basis and the bare terms"))
    mn = materialized(sys, node)
    routed = route(sys.root.node, sys.terms)
    c = node === sys.root.node ? sys.constant(sys.θ) : 0.0
    return _node_operator(node, _resolve_node_solver(node, mn.children), mn.children, routed[node], sys.θ, c;
                          real=mn isa MaterializedNode{Float64})
end

"""
    arithmetic(sys, node=root) -> Symbol

The arithmetic `node` was materialized in, `:real` when it is stored as a `MaterializedNode{Float64}` (real
eigenvectors), else `:complex`.
"""
arithmetic(sys::System, node::Node=sys.root.node) = materialized(sys, node) isa MaterializedNode{Float64} ? :real : :complex

"Kept energies of `node` (the root by default), absolute, GHz."
energies(sys::System, node::Node=sys.root.node) = materialized(sys, node).energies

"Kept eigenvectors of `node` in its product basis, one column per kept state, as stored (`Matrix{Float64}` for a node in real arithmetic)."
eigenvectors(sys::System, node::Node=sys.root.node) = materialized(sys, node).vectors

"""
    port(sys, mode, p, node=root) -> Matrix{Float64} or Matrix{ComplexF64}

The port `p` of `mode` in the kept eigenbasis of `node`, as stored. It is a `Matrix{Float64}` for a real-character port of a
node in real arithmetic, else a `Matrix{ComplexF64}` (see `MaterializedNode`).
"""
function port(sys::System, mode::Symbol, p::Port, node::Node=sys.root.node)
    mn = materialized(sys, node)
    haskey(mn.ports, (mode, p)) && return mn.ports[(mode, p)]
    avail = join(("(:$m, $(_portname(q)))" for (m, q) in sort!(collect(keys(mn.ports)); by=string)), ", ")
    throw(ArgumentError("port $(_portname(p)) on mode :$mode was not formed for this node; available: " *
                        (isempty(avail) ? "none" : avail)))
end

"""
    port(sys, key::AbstractVector{Tuple{Symbol,Port}}, node=root) -> Matrix{Float64} or Matrix{ComplexF64}

The joint port of the factors `key`, `[(mode, port), ...]` on distinct modes of `node`, in its kept eigenbasis, as
stored, `V† (⊗ₐ Oₐ) V` formed before the projection (see `MaterializedNode`).
A key of one factor is the single port `port(sys, mode, p, node)`. A longer one is looked up in any order of its
factors, and throws an `ArgumentError` when that joint port was not formed for `node` (only the joint ports that terms
routed to its ancestors apply are formed).
"""
function port(sys::System, key::AbstractVector{Tuple{Symbol,Port}}, node::Node=sys.root.node)
    length(key) == 1 && return port(sys, only(key)..., node)
    mn = materialized(sys, node)
    K = _sortkey!(collect(Tuple{Symbol,Port}, key))
    haskey(mn.joint_ports, K) && return mn.joint_ports[K]
    avail = join((_key_string(J) for J in sort!(collect(keys(mn.joint_ports)); by=string)), "; ")
    throw(ArgumentError("joint port $(_key_string(K)) was not formed for this node; available: " *
                        (isempty(avail) ? "none" : avail)))
end

"""
    port(sys, kind::Symbol, mode::Symbol, node=root; k=0.0) -> Matrix

The spec-form spelling `port(sys, :n, :phi_2)`. `kind` is one of `:n, :n2, :phi, :phi2,
:expiphi, :exp2pin`, and `k` the exponent coefficient of the exponential ports.
"""
port(sys::System, kind::Symbol, mode::Symbol, node::Node=sys.root.node; k::Real=0.0) =
    port(sys, mode, port_of_kind(kind, k), node)

"""
    charge_port(sys, mode) -> Matrix{Float64} or Matrix{ComplexF64}

The physical charge `n` of `mode` in the kept eigenbasis of the leaf that holds it, `V′ n V`, computed on demand from
that leaf's kept vectors, in the port's natural type (as [`port`](@ref)). It is real for a real-character `n` (a `ChargeBasis`
mode of a leaf in real arithmetic), complex for a grid's imaginary `n` or on a complex node.
It equals `port(sys, mode, nport(), leaf)` when that port was formed.
"""
function charge_port(sys::System, mode::Symbol)
    leaf = _leaf_holding(sys.root, mode)
    leaf === nothing && throw(ArgumentError("mode :$mode is not a basis child of any node of this system"))
    a = axis_of(leaf.node, mode)
    b = leaf.children[a]
    V, dims = leaf.vectors, leaf.dims
    return _port_matrix(V, dims, a, localop(b, nport()), character(b, nport()))
end

# The materialized node with a `mode => basis` child, or `nothing`.
function _leaf_holding(root::MaterializedNode, mode::Symbol)
    stack = MaterializedNode[root]
    while !isempty(stack)
        mn = pop!(stack)
        mn.node isa Node && any(ch -> ch isa Pair && ch.first === mode, mn.node.children) && return mn
        append!(stack, (c for c in mn.children if c isa MaterializedNode))
    end
    return nothing
end

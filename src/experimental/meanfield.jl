# Mean-field terms: for a term that straddles the children of a node, one child keeps its own factors and every other
# group of factors is replaced by its expectation value in a state of the child that owns it.

"""
    Expectations

One child's expectation value of each of its factor keys (sorted lists of `(mode, port)` pairs).
Two factors of one term that sit in the same child form one key, whose value is the child's joint expectation, not a product of single ones.
"""
const Expectations = Dict{_FactorKey,ComplexF64}


# A key's operator on the kept states of `solved`: its stored port or joint port, else computed from the kept vectors.
function _key_matrix(solved::MaterializedNode, leaves, K::_FactorKey)
    length(K) == 1 && haskey(solved.ports, only(K)) && return solved.ports[only(K)]
    haskey(solved.joint_ports, K) && return solved.joint_ports[K]
    return _joint_port(solved.node, leaves, solved.children, solved.dims, solved.vectors, K)
end

"""
    expectations(solved, keys; state=1, weights=nothing) -> Expectations

The expectation value of each key in the `state`-th kept state of the solved child `solved`.
With `weights` it is the average over the kept states instead.
`state` and `weights` are alternatives, and `weights` must be nonnegative, sum to one within `1e-12` and have one entry per kept state.
A one-factor key reads the port of `solved` and a longer one its joint port, computed from the kept vectors when `solved` did not form it.
"""
function expectations(solved::MaterializedNode, keys::Vector{_FactorKey}; state::Int=1,
                      weights::Union{Nothing,AbstractVector{<:Real}}=nothing)
    solved.node isa Node || throw(ArgumentError("`solved` must be a materialized Node"))
    nkept = size(solved.vectors, 2)
    if weights === nothing
        1 <= state <= nkept || throw(ArgumentError("state $state is not a kept state: the node keeps $nkept states"))
        w = [i == state ? 1.0 : 0.0 for i in 1:nkept]
    else
        state == 1 || throw(ArgumentError("give either `state` or `weights`, not both"))
        length(weights) == nkept ||
            throw(ArgumentError("`weights` has $(length(weights)) entries, but the node keeps $nkept states"))
        all(>=(0), weights) || throw(ArgumentError("`weights` must be nonnegative"))
        abs(sum(weights) - 1) <= 1e-12 || throw(ArgumentError("`weights` must sum to one, but they sum to $(sum(weights))"))
        w = Float64.(weights)
    end
    leaves = _mode_leaves(solved.node)
    out = Expectations()
    for K in keys
        P = _key_matrix(solved, leaves, _sortkey!(copy(K)))
        out[K] = sum(w[i] * P[i, i] for i in 1:nkept)
    end
    return out
end

# The expectation value of one port at the fixed phase `φ0`.
function _pinned(p::Port, φ0::Float64)
    p.kind === :expiphi && return cis(p.k * φ0)
    p.kind === :cosphi && return ComplexF64(cos(p.k * φ0))
    p.kind === :sinphi && return ComplexF64(sin(p.k * φ0))
    p.kind === :phi && return ComplexF64(φ0)
    p.kind === :phi2 && return ComplexF64(φ0^2)
    p.kind === :exp2pin && return 1.0 + 0.0im
    return 0.0 + 0.0im                                    # :n, :n2
end

"""
    pinned_expectations(keys, displacement) -> Expectations

A starting table for a child that sits at the phases `displacement`, a `mode => φ⁰` dictionary in which an absent mode has `φ⁰ = 0`.
A key's value is the product over its factors of `exp(i k φ⁰)` for `expiphi(k)`, `cos(k φ⁰)` and `sin(k φ⁰)` for `cosphi(k)` and `sinphi(k)`, `φ⁰` for `phi`, `φ⁰^2` for `phi2`, `0` for `n` and `n2`, and `1` for `exp2pin`.
"""
function pinned_expectations(keys::Vector{_FactorKey}, displacement::AbstractDict{Symbol,<:Real})
    return Expectations(K => prod(_pinned(p, Float64(get(displacement, m, 0.0))) for (m, p) in K; init=1.0 + 0.0im) for K in keys)
end

"""
    delocalized_expectations(keys) -> Expectations

A starting table for a fully delocalized child, in which every key has expectation value zero.
"""
delocalized_expectations(keys::Vector{_FactorKey}) = Expectations(K => 0.0 + 0.0im for K in keys)

# The table entry for `key`, or an `ArgumentError` naming what is missing.
function _lookup(table::Expectations, key::_FactorKey, what)
    haskey(table, key) || throw(ArgumentError("the expectation table of $what lacks the key $(_key_string(key))"))
    return table[key]
end

"""
    mean_field_terms(parent, terms, θ, child, others; outside=nothing) -> Vector{Term}

The extra terms for `child`, each straddling term of `parent` reduced to the factors on `child`'s modes.
Its coefficient at `θ` is multiplied by the expectation value, from `others`, of each other child's group of its factors (one key per child).
`others` maps each other child that a term touches to its table.
Terms with the same factors are merged by adding their coefficients, and a merged term whose coefficient is zero is kept.
A straddling term that does not touch `child` contributes nothing.
The returned terms have constant coefficients.

A term with a factor on a mode outside `parent` is absent when `outside` is `nothing`.
When `outside` is given it must hold the expectation value of each such term's outside factors (as one key), which is one more factor of the coefficient.
"""
function mean_field_terms(parent::Node, terms::Vector{Term}, θ::NamedTuple, child::Node,
                          others::AbstractDict{Node,Expectations}; outside::Union{Nothing,Expectations}=nothing)
    _child_index(parent, child)
    inside_parent = Set(modes(parent))
    own = Set(modes(child))
    out = Term[]
    index = Dict{_FactorKey,Int}()
    for t in _reduced_terms(parent, terms)
        outer = Factor[f for f in t.factors if f.mode ∉ inside_parent]
        isempty(outer) || outside !== nothing || continue
        mine = Factor[f for f in t.factors if f.mode in own]
        isempty(mine) && continue
        z = ComplexF64(t.coeff(θ))
        isempty(outer) || (z *= _lookup(outside, _sortkey!(Tuple{Symbol,Port}[(f.mode, f.port) for f in outer]), "the outside factors"))
        for other in parent.children
            other === child && continue
            key = _key_in(t, Set(modes(other)))
            isempty(key) && continue
            haskey(others, other) || throw(ArgumentError("`others` has no table for the child on modes $(modes(other))"))
            z *= _lookup(others[other], key, "the child on modes $(modes(other))")
        end
        k = _factor_key(Term(t.coeff, mine))
        if haskey(index, k)
            i = index[k]
            out[i] = Term(Coefficient(out[i].coeff((;)) + z), out[i].factors)
        else
            index[k] = length(out) + 1
            push!(out, Term(Coefficient(z), mine))
        end
    end
    return out
end

"""
    MeanFieldChild

One child of a node solved with its bare terms plus the mean-field terms of its siblings.
`node` is the child and `solved` holds the kept states of its mean-field operator, with the ports and joint ports of `child_keys`.
The energies of `solved` are mean-field energies, eigenvalues of the bare operator plus the mean-field terms, not energies of the child's own operator.
`terms` are the mean-field terms that were added, with constant coefficients.
`bare_energy` is the expectation value of the child's bare operator in the state that `expectations` were taken in (or their weighted average).
`expectations` holds the value of every key of `child_keys` in that state.
"""
struct MeanFieldChild
    node::Node
    solved::MaterializedNode
    terms::Vector{Term}
    bare_energy::Float64
    expectations::Expectations
end

# The real part of a sum `z` that should be real, or an error when its imaginary part is not negligible: `what` is the
# sum, and `terms` the terms that are then not Hermitian.
function _real_sum(z::Number, what, terms)
    abs(imag(z)) <= 1e-8 * max(1.0, abs(real(z))) ||
        error("$what has imaginary part $(imag(z)) (real part $(real(z))): $terms are not Hermitian")
    return real(z)
end


"""
    mean_field_child(parent, terms, θ, child, bare, others; state=1, weights=nothing, outside=nothing) -> MeanFieldChild

One mean-field solve of `child`. It solves its own node on its bare terms plus `mean_field_terms(parent, terms, θ, child, others; outside)`, in complex arithmetic.
The children of `child` are taken from `bare` (from `bare_child`) and are not solved again.
The expectations and the bare energy are taken in the `state`-th kept state, or averaged with `weights`, as in `expectations`.
"""
function mean_field_child(parent::Node, terms::Vector{Term}, θ::NamedTuple, child::Node, bare::MaterializedNode,
                          others::AbstractDict{Node,Expectations}; state::Int=1,
                          weights::Union{Nothing,AbstractVector{<:Real}}=nothing,
                          outside::Union{Nothing,Expectations}=nothing)
    bare.node === child || throw(ArgumentError("`bare` is not a solution of `child`"))
    keys = child_keys(parent, terms, child)
    mf = mean_field_terms(parent, terms, θ, child, others; outside)
    ports, joint_ports = _split_keys(keys)
    solved = _solve_node(child, bare.children, vcat(_terms_at(child, terms), mf), θ; ports, joint_ports, real=false,
                         retain=:never)                       # re-solved every iteration, never differentiated
    table = expectations(solved, keys; state, weights)
    E = weights === nothing ? solved.energies[state] : sum(weights[i] * solved.energies[i] for i in eachindex(weights))
    shift = sum((t.coeff((;)) * table[_factor_key(t)] for t in mf); init=0.0 + 0.0im)
    s = _real_sum(shift, "the expectation of the mean-field terms of the child on modes $(modes(child))",
                  "the mean-field terms (the tables in `others` are inconsistent)")
    return MeanFieldChild(child, solved, mf, E - s, table)
end

"""
    product_energy(parent, terms, θ, bare_energies, tables; constant=0.0) -> Float64

The expectation value of the operator of `parent` in the product of its children's states, with no double counting.
It is `constant` plus the bare energy of each child plus, for each straddling term, its coefficient at `θ` times each touched child's expectation of its key.
`bare_energies` and `tables` must have an entry for every child of `parent`, and each table every key the straddling terms need.
A term with a factor outside `parent` is not part of its operator and is not counted.
"""
function product_energy(parent::Node, terms::Vector{Term}, θ::NamedTuple, bare_energies::AbstractDict{Node,Float64},
                        tables::AbstractDict{Node,Expectations}; constant::Number=0.0)
    _check_node_children(parent)
    for ch in parent.children
        haskey(bare_energies, ch) || throw(ArgumentError("`bare_energies` has no entry for the child on modes $(modes(ch))"))
        haskey(tables, ch) || throw(ArgumentError("`tables` has no table for the child on modes $(modes(ch))"))
    end
    z = 0.0 + 0.0im
    for t in straddling_terms(parent, terms)
        w = ComplexF64(t.coeff(θ))
        for ch in parent.children
            key = _key_in(t, Set(modes(ch)))
            isempty(key) || (w *= _lookup(tables[ch], key, "the child on modes $(modes(ch))"))
        end
        z += w
    end
    coupling = _real_sum(z, "the straddling terms' expectation at the node on modes $(modes(parent))",
                         "the straddling terms with these tables")
    return Float64(real(constant)) + sum(bare_energies[ch] for ch in parent.children) + coupling
end

"""
    MeanFieldSolution

A self-consistent mean-field solution of the children of a node, each child solved in the mean field of the others.
`energy` is the product energy of the last iteration, and `children` holds every child's `MeanFieldChild`.
Each child's `solved` and `terms` are those of one more solve made after the last iteration, in the mean field of the final expectation values.
Its `expectations` and `bare_energy` are the ones `energy` was computed from (see `self_consistent`).
`start` is where the run began, either `nothing` (delocalized), a displacement `Dict`, or `:warm` when the run was started from another solution, to which it keeps no reference.
`converged` is `false` when the run stopped at its iteration limit, and `iterations` is the number of iterations run, without the final solve.
"""
struct MeanFieldSolution
    energy::Float64
    children::IdDict{Node,MeanFieldChild}
    iterations::Int
    converged::Bool
    start
end

"""
    default_starts(parent; displacements=(0.0, π, -π), max_starts=81) -> Vector{Any}

The starts of the self-consistent loop. The delocalized start `nothing` comes first, then every combination of `displacements` over the modes under `parent`.
Each combination is a `Dict{Symbol,Float64}`, in the order of `modes(parent)` with the first mode varying slowest.
More than `max_starts` combinations is an `ArgumentError`.
"""
function default_starts(parent::Node; displacements=(0.0, π, -π), max_starts::Int=81)
    ms = modes(parent)
    n = length(displacements)^length(ms)
    n > max_starts && throw(ArgumentError("default_starts would make $n displaced starts " *
                                          "($(length(displacements)) displacements over $(length(ms)) modes), " *
                                          "more than max_starts = $max_starts; pass `starts` or raise `max_starts`"))
    starts = Any[nothing]
    for c in Iterators.product(fill(displacements, length(ms))...)          # the first factor varies fastest
        push!(starts, Dict{Symbol,Float64}(m => Float64(c[end+1-i]) for (i, m) in enumerate(ms)))
    end
    return starts
end

# The starting table of every child of `parent` for the start `start`.
function _initial_tables(parent::Node, terms::Vector{Term}, start)
    if start isa AbstractDict
        under = modes(parent)
        for m in keys(start)
            m in under || throw(ArgumentError("the start displaces mode :$m, which is not under `parent` (its modes are $under)"))
        end
    end
    start isa MeanFieldSolution || return IdDict{Node,Expectations}(
        ch => (start === nothing ? delocalized_expectations(child_keys(parent, terms, ch)) :
                                   pinned_expectations(child_keys(parent, terms, ch), start)) for ch in parent.children)
    for ch in parent.children
        haskey(start.children, ch) ||
            throw(ArgumentError("the starting solution has no child on modes $(modes(ch)): it is not a solution of `parent`"))
    end
    return IdDict{Node,Expectations}(ch => copy(start.children[ch].expectations) for ch in parent.children)
end

# `bare` must map every child of `parent` to a solve of that child.
function _check_bare(parent::Node, bare::AbstractDict)
    for ch in parent.children
        haskey(bare, ch) || throw(ArgumentError("`bare` has no solve of the child on modes $(modes(ch))"))
        b = bare[ch]
        b isa MaterializedNode && b.node === ch ||
            throw(ArgumentError("the value of `bare` for the child on modes $(modes(ch)) is not a solve of that child"))
    end
end

# The largest absolute difference of any table entry of any child between two sets of tables.
_table_change(a, b) = maximum(abs(a[ch][k] - b[ch][k]) for ch in keys(a) for k in keys(a[ch]); init=0.0)

"""
    self_consistent(parent, terms, θ, bare; start=nothing, tol=1e-11, maxiter=300, mixing=0.5, constant=0.0,
                    state=1, weights=nothing, outside=nothing) -> MeanFieldSolution

The self-consistent mean-field loop over the children of `parent`, with `bare` mapping each child to its `bare_child`.
Each iteration solves every child with `mean_field_child` from the tables of the previous iteration, then computes
the product energy from the new tables and bare energies. See [Experimental](../experimental.md).

- `start` is `nothing` (delocalized), a `Dict{Symbol,Float64}` of displacements (see `pinned_expectations`), or a
  `MeanFieldSolution` whose tables it continues from, recorded as `:warm` in the result. A displacement that names a
  mode not under `parent` is an `ArgumentError`, and a mode it leaves out has displacement zero.
- `tol` stops the loop when `|E - E_prev| < tol * max(1, |E|)` and no table entry changed by `sqrt(tol)` or more. The
  test assumes energies of order one in the spec's unit (GHz), so scale `tol` with another unit.
- `maxiter` bounds the iterations, and a run that reaches it is returned with `converged = false`.
- `mixing` damps the loop after the energy has risen twice, each time by more than an absolute `1e-12`. Every later
  iteration then takes `mixing` times the new tables and bare energies plus `1 - mixing` times the previous ones.
- `constant` is added to the product energy, and `state`, `weights` and `outside` are passed to `mean_field_child`.

When the loop ends, converged or not, every child is solved once more with `mean_field_child` from the final tables,
a solve not counted in `iterations`. The solution holds the energy of the last iteration and, for each child, a
`MeanFieldChild` whose `solved` and `terms` are those of that final solve. Its `expectations` and `bare_energy` are the
ones the energy was computed from (under mixing, the mixed values), so `product_energy` of them reproduces `energy`.
"""
function self_consistent(parent::Node, terms::Vector{Term}, θ::NamedTuple, bare::AbstractDict{Node,<:MaterializedNode};
                         start=nothing, tol::Real=1e-11, maxiter::Int=300, mixing::Real=0.5, constant::Number=0.0,
                         state::Int=1, weights::Union{Nothing,AbstractVector{<:Real}}=nothing,
                         outside::Union{Nothing,Expectations}=nothing)
    _check_node_children(parent)
    maxiter >= 1 || throw(ArgumentError("maxiter must be at least 1, got $maxiter"))
    0 < mixing <= 1 || throw(ArgumentError("mixing must lie in (0, 1], got $mixing"))
    for ch in parent.children
        haskey(bare, ch) || throw(ArgumentError("`bare` has no solve of the child on modes $(modes(ch))"))
    end
    solve_all(tables) = IdDict{Node,MeanFieldChild}(
        ch => mean_field_child(parent, terms, θ, ch, bare[ch], tables; state, weights, outside) for ch in parent.children)
    tables = _initial_tables(parent, terms, start)
    bare_energies = IdDict{Node,Float64}()
    E_prev, rises, mixing_on = NaN, 0, false                                 # every comparison with NaN is false
    for it in 1:maxiter
        solved = solve_all(tables)
        new_tables = IdDict{Node,Expectations}(ch => c.expectations for (ch, c) in solved)
        new_bare = IdDict{Node,Float64}(ch => c.bare_energy for (ch, c) in solved)
        if mixing_on
            new_tables = IdDict{Node,Expectations}(ch => Expectations(k => mixing * v + (1 - mixing) * tables[ch][k] for (k, v) in t)
                                                   for (ch, t) in new_tables)
            new_bare = IdDict{Node,Float64}(ch => mixing * e + (1 - mixing) * bare_energies[ch] for (ch, e) in new_bare)
        end
        E = product_energy(parent, terms, θ, new_bare, new_tables; constant)
        E > E_prev + 1e-12 && (rises += 1)
        converged = abs(E - E_prev) < tol * max(1, abs(E)) && _table_change(new_tables, tables) < sqrt(tol)
        tables, bare_energies, E_prev = new_tables, new_bare, E
        rises >= 2 && (mixing_on = true)                                     # from the next iteration on
        if converged || it == maxiter
            # one more solve of every child, in the mean field of the final tables (not counted as an iteration)
            children = IdDict{Node,MeanFieldChild}(ch => MeanFieldChild(ch, c.solved, c.terms, bare_energies[ch], tables[ch])
                                                   for (ch, c) in solve_all(tables))
            return MeanFieldSolution(E, children, it, converged, start isa MeanFieldSolution ? :warm : start)
        end
    end
end

"""
    mean_field_solutions(parent, terms, θ; starts=default_starts(parent), distinct=1e-3, bare=nothing, kwargs...) -> Vector{MeanFieldSolution}
    mean_field_solutions(parent, spec::Spec, θ; kwargs...) -> Vector{MeanFieldSolution}

Run `self_consistent` from every start in `starts`, with the bare solve of each child formed once and shared, and return the distinct solutions, lowest energy first.
A solution is kept when, against every solution already kept, some table entry of some child differs by more than `distinct`.
Ties in energy keep the order of `starts`, and runs that did not converge take part like any other.
`bare`, when given, is a dictionary (an `IdDict` keyed by node) holding the bare solve (`bare_child(parent, terms, θ, child)`) of every child of `parent`, used instead of solving them here.
A missing child, or a value that is not a solve of its child, is an `ArgumentError`.
The solutions' states are coordinates on the children of these bare solves (for a branch child, on the kept states of its own children).
A caller who goes on to `augment` should therefore form `bare` once, pass it here, and give `augment` the same bare solves.
Solving a child again can give its children other kept vectors (a randomly started solver, or another phase choice), and the solutions' states would then be read on another product basis.
The remaining keywords are passed to `self_consistent`.
The second form takes the terms from `circuit_terms(spec)` and `constant` from `constant_term(spec)` at `θ`.
"""
function mean_field_solutions(parent::Node, terms::Vector{Term}, θ::NamedTuple; starts=default_starts(parent),
                              distinct::Real=1e-3, bare::Union{Nothing,AbstractDict}=nothing, kwargs...)
    isempty(starts) && throw(ArgumentError("`starts` is empty: give at least one start"))
    _check_node_children(parent)
    if bare === nothing
        bare = IdDict{Node,MaterializedNode}(ch => bare_child(parent, terms, θ, ch) for ch in parent.children)
    else
        _check_bare(parent, bare)
    end
    runs = MeanFieldSolution[self_consistent(parent, terms, θ, bare; start, kwargs...) for start in starts]
    sort!(runs; by=s -> s.energy, alg=MergeSort)                             # stable: ties keep the order of `starts`
    tables(s) = IdDict{Node,Expectations}(ch => c.expectations for (ch, c) in s.children)
    kept = MeanFieldSolution[]
    for s in runs
        all(k -> _table_change(tables(s), tables(k)) > distinct, kept) && push!(kept, s)
    end
    return kept
end

function mean_field_solutions(parent::Node, spec::Spec, θ::NamedTuple; kwargs...)
    c = constant_term(spec)(θ)
    abs(imag(c)) <= 1e-12 || throw(ArgumentError("the constant of the spec at θ has imaginary part $(imag(c))"))
    return mean_field_solutions(parent, circuit_terms(spec), θ; constant=real(c), kwargs...)
end

# Basis augmentation from mean-field solutions (see augment.jl).

"""
    mean_field_augment(parent, spec, θ; m, window = 0.5, max_solutions = 4, bare = false, cap = nothing,
                       starts = default_starts(parent), allow_fewer = false, kwargs...)
        -> (; children, solutions, used, energy, unconverged)

The augmented children of every child of `parent`, built from its mean-field solutions, a convenience over the pieces
that adds no behavior of its own. See [Experimental](../experimental.md).

It forms the `bare_child` of every child of `parent` once and runs
`mean_field_solutions(parent, spec, θ; starts, bare, kwargs...)` with them, so that the solutions' states, the union
basis and `augment` share one product basis per child. Every keyword not named here goes to `mean_field_solutions`.
It uses the solutions whose energy is within `window` of the lowest (inclusive), in order, at most `max_solutions` of
them. `window` is an energy in the spec's unit, and its default assumes GHz.
For each child, in order, it forms one `BasisSource` per used solution, labeled `"solution <index>"`, holding at most
the first `m` of the child's kept mean-field states with their energies, limited by `cap`. With `bare = true` a last
source, labeled `"bare"`, holds the bare child's kept states with no limit. It merges the sources with
`union_basis(sources; m, allow_fewer)` and presents the child through the result with `augment`.

`children` holds the `AugmentedChild` of each child of `parent`, in order, `solutions` every solution found, `used` the
indices in `solutions` of the solutions used, and `energy` the lowest product energy, `solutions[1].energy`.
`unconverged` counts the used solutions that did not converge, which are used like the others, with no warning.

A used solution in which a child kept fewer than `min(m, cap)` mean-field states (`m` when `cap` is `nothing`) is an
`ArgumentError`, raised before any union, as are `m < 1`, `window < 0`, `max_solutions < 1` and `cap < 1`.
"""
function mean_field_augment(parent::Node, spec::Spec, θ::NamedTuple; m::Int, window::Real = 0.5, max_solutions::Int = 4,
                            bare::Bool = false, cap::Union{Nothing,Int} = nothing, starts = default_starts(parent),
                            allow_fewer::Bool = false, kwargs...)
    m >= 1 || throw(ArgumentError("`m` must be at least 1, got $m"))
    window >= 0 || throw(ArgumentError("`window` must be at least 0, got $window"))
    max_solutions >= 1 || throw(ArgumentError("`max_solutions` must be at least 1, got $max_solutions"))
    cap === nothing || cap >= 1 || throw(ArgumentError("`cap` must be at least 1 or `nothing`, got $cap"))
    terms = circuit_terms(spec)
    _check_node_children(parent)
    # the bare solves are formed once: the solutions' states are coordinates on their children, and `augment` and the
    # "bare" source take the same objects
    bares = IdDict{Node,MaterializedNode}(ch => bare_child(parent, terms, θ, ch) for ch in parent.children)
    solutions = mean_field_solutions(parent, spec, θ; starts, bare=bares, kwargs...)
    used = first(Int[i for i in eachindex(solutions) if solutions[i].energy - solutions[1].energy <= window], max_solutions)
    unconverged = count(i -> !solutions[i].converged, used)
    need = cap === nothing ? m : min(m, cap)
    for i in used, ch in parent.children
        kept = size(solutions[i].children[ch].solved.vectors, 2)
        kept >= need || throw(ArgumentError("the child on modes $(modes(ch)) kept $kept mean-field states in solution $i, " *
                                            "but the union needs $need of them; raise the node's `compute`/`keep`"))
    end
    children = AugmentedChild[]
    for ch in parent.children
        b = bares[ch]
        sources = BasisSource[]
        for i in used
            s = solutions[i].children[ch].solved
            k = min(m, size(s.vectors, 2))
            push!(sources, BasisSource("solution $i", s.vectors[:, 1:k], s.energies[1:k]; cap))
        end
        bare && push!(sources, BasisSource("bare", b.vectors, b.energies))
        U, report = union_basis(sources; m, allow_fewer)
        push!(children, augment(parent, terms, θ, ch, b, U, report))
    end
    return (; children, solutions, used, energy = solutions[1].energy, unconverged)
end

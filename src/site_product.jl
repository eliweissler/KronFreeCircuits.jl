# An operator on the children of a node that depends on time, as a short chain of matrices.
#
#   H(t) = e^{iΩt} (D + Σ_j c_j(t) a_j ⊗_k F_jk) e^{−iΩt},   Ω = Σ_k ω_k
#
# D is diagonal, each term has matrices F on a few children, and c is 1 or the value of a drive. The children that some term
# touches are cut into groups of neighbors, and each group is a site. A site has a table of matrices W[k, k′] on the group,
# and H(t) = D + W_1 W_2 ⋯ W_n, multiplied out over the bonds k. A bond between two sites counts what the terms have open there.
# One value stands for the terms that begin later, one for each distinct left part of the terms that go on, and one for those that are
# done. The phases of Ω and the values of the drives are in the tables, so the state meets the sites and D and nothing else.
#
# The bond lies between the children that are done and those that are not. Before a site the state is X[p, (k, a), q], after it
# Y[p, (a′, k′), q], and the site is one matrix on one axis, which `_contract_axis!` applies.

# A larger site saves a call to the library and costs arithmetic that grows with its size. On an RTX A4500 in single precision
# this limit was on average 8 percent slower than the best grouping of 29 cases, and 50 and 200 were 16 and 12 percent slower.
# It was chosen on the same cases and says little about other cards.
const _FUSED_SIZE = 100

# The groups from left to right. A child joins the group before it if it is the next neighbor and the group then has at most `limit`
# states.
function _neighbor_groups(dims, touched, limit::Int)
    groups = UnitRange{Int}[]
    for a in touched
        if !isempty(groups) && last(groups[end]) == a - 1 && prod(dims[groups[end]]) * dims[a] <= limit
            groups[end] = first(groups[end]):a
        else
            push!(groups, a:a)
        end
    end
    return groups
end

struct _Site
    p::Int                      # the states of all children up to the group before
    gap::Int                    # those of the children between that group and this one, which no term touches
    size::Int                   # those of this group
    bond::Int                   # the length of the bond after the site
    entries::UnitRange{Int}     # its matrix W[(a′, k′), (k, a)] in the tables
end

struct _SiteProduct{V<:AbstractVector,P<:AbstractVector,R<:AbstractVector,C<:AbstractVector}
    sites::Vector{_Site}
    D::V
    parts::P                    # each entry of the tables without its phase, as (what is static, the factor of drive 1, that of drive 2, …)
    turns::R                    # ω[a′] − ω[a] for each entry
    tables::C                   # the entries at the time of the application that runs
    scratch::Vector{C}          # the state after the sites 1, 3, … and after the sites 2, 4, …
end

# `terms` are (a, j, [(child, F), …]) with j = 0 for a term without a drive. `ω` has the frequencies of each child and D the
# diagonal, whose precision is that of the whole. All of it is stored as `on`.
function _SiteProduct(on, dims, terms, ω, D::AbstractVector; limit::Int=_FUSED_SIZE)
    all(((_, _, Fs),) -> !isempty(Fs) && allunique(first.(Fs)), terms) || throw(ArgumentError("a term needs a factor, and one for each child at most"))
    all(size(F) == (dims[a], dims[a]) for (_, _, Fs) in terms for (a, F) in Fs) && length.(ω) == dims && prod(dims) == length(D) ||
        throw(DimensionMismatch("the factors, the frequencies or the diagonal do not fit children of $dims states"))
    T = complex(eltype(D)); K = 1 + maximum(t -> t[2], terms; init=0)
    groups = _neighbor_groups(dims, sort!(unique!([a for (_, _, Fs) in terms for (a, _) in Fs])), limit); n = length(groups)
    # the factors of each term on the groups that it touches, the first child of a group fastest
    on_group(Fs, g) = foldl((M, a) -> kron(get(Fs, a, I(dims[a])), M), g; init=ones(T, 1, 1))
    fused = [[(i, on_group(Dict(Fs), g)) for (i, g) in enumerate(groups) if any(f -> f[1] in g, Fs)] for (_, _, Fs) in terms]
    # what a term has open after site i, its factors so far, or nothing once it is done
    open(Fs, i) = Fs[end][1] <= i ? nothing : filter(f -> f[1] <= i, Fs)
    bonds = [unique(open(Fs, i) for Fs in fused) for i in 0:n]
    sites, tables, turns, p = _Site[], Matrix{T}[], real(T)[], 1
    for (i, g) in enumerate(groups)
        d = prod(dims[g]); before, after = bonds[i], bonds[i+1]; W = zeros(T, K, d, length(after), length(before), d)
        for ((a, j, _), Fs) in zip(terms, fused)
            here = findfirst(f -> f[1] == i, Fs); F = here === nothing ? I(d) : Fs[here][2]
            entry = view(W, :, :, findfirst(isequal(open(Fs, i)), after), findfirst(isequal(open(Fs, i - 1)), before), :)
            if Fs[end][1] == i
                entry[1+j, :, :] .+= a .* F         # the coefficient and the drive go with the last factor of a term
            else
                entry[1, :, :] .= F                 # the same for all terms with these two bonds
            end
        end
        Ω = foldl((Ω, a) -> vec(Ω .+ transpose(ω[a])), g; init=[0.0])
        push!(tables, reshape(W, K, :))
        append!(turns, Ω[a′] - Ω[a] for a′ in 1:d, _ in after, _ in before, a in 1:d)
        push!(sites, _Site(p, prod(dims[1:first(g)-1]) ÷ p, d, length(after), length(turns)-length(W)÷K+1:length(turns)))
        p = prod(dims[1:last(g)])
    end
    parts = adapt(on, collect(vec(reinterpret(reshape, NTuple{K,T}, reduce(hcat, tables; init=zeros(T, K, 0))))))
    return _SiteProduct(sites, adapt(on, D), parts, adapt(on, turns), similar(parts, T), [similar(parts, T, 0) for _ in 1:2])
end

# The tables at time t, for the values c of the drives. One broadcast, in every application, so no table is ever that of another time.
function _set_tables!(S::_SiteProduct, parts::AbstractVector{NTuple{K,T}}, t, c) where {K,T}
    length(c) == K - 1 || throw(DimensionMismatch("$(length(c)) values for $(K - 1) drives"))
    values = ntuple(j -> j == 1 ? one(T) : T(c[j-1]), Val(K))
    S.tables .= _table_entry.(parts, S.turns, Ref(values), real(T)(t))
    return S.tables
end
# `ntuple` and not `map`, which goes through an array for tuples of 32 entries and more. A device kernel cannot do that.
@inline _table_entry(parts::NTuple{K}, turn, values, t) where {K} = cis(turn * t) * sum(ntuple(j -> parts[j] * values[j], Val(K)))

# Y = α H(t) X + β Y for a state with the children as its first axes and anything behind them. The diagonal part goes into Y
# first. Each site but the last writes to scratch, and the last one adds to Y. An application writes to the tables and the scratch,
# so two at the same time need two copies.
function _apply_sites!(Y::AbstractArray, S::_SiteProduct, X::AbstractArray, t::Real, c, α::Number, β::Number)
    N, T = length(S.D), eltype(S.tables)
    length(Y) == length(X) && length(X) % N == 0 ||
        throw(DimensionMismatch("an operator on $N states, applied to $(size(X)) with the output $(size(Y))"))
    Base.mightalias(Y, X) && throw(ArgumentError("_apply_sites!: Y must not alias X"))
    # the library takes arrays without gaps and of one element type
    Y isa DenseArray{T} || return Y .= _apply_sites!((similar(S.tables, size(Y)) .= Y), S, X, t, c, α, β)
    X isa DenseArray{T} || (X = similar(S.tables, size(X)) .= X)
    _set_tables!(S, S.parts, t, c)
    x, y = reshape(X, N, :), reshape(Y, N, :)
    if iszero(β)
        y .= α .* S.D .* x
    else
        y .= α .* S.D .* x .+ β .* y
    end
    from = vec(X)                                       # vectors throughout, so that the types in the loop are known
    for (i, s) in enumerate(S.sites)
        W = reshape(view(S.tables, s.entries), s.size * s.bond, :); done = i == length(S.sites)
        to = done ? vec(Y) : _scratch!(S, i, length(Y))
        _contract_axis!(to, W, from, s.p, done ? T(α) : one(T), T(done); lead=size(W, 2) ÷ s.size, s.gap)
        from = to
    end
    return Y
end

# Scratch for the state after site i, of n entries for each value of the bond. Its array has room for the widest bond that it
# serves, and grows when a larger state comes.
function _scratch!(S::_SiteProduct, i, n)
    j = isodd(i) ? 1 : 2
    room = n * maximum(s.bond for s in S.sites[j:2:end-1])
    length(S.scratch[j]) < room && (S.scratch[j] = similar(S.scratch[j], room))
    return view(S.scratch[j], 1:n*S.sites[i].bond)
end

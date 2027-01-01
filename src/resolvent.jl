# The resolvent `(s − H)⁻¹` of one node, applied away from chosen kept states, as the sum over the node's other known
# states and, where the known states are not all, a linear solve on their complement.

"""
    Resolvent{T}

How `(s − H)⁻¹` is applied at one node, away from chosen kept states.
`energies` and `vectors` are the node's kept energies and vectors, as stored (phase-fixed).
`other_energies` and `other_vectors` are the other known eigenpairs of the node's eigenproblem, either the retained unkept ones or those of a re-diagonalization.
`other_indices` are their positions in the node's ascending spectrum (indices among its computed pairs).
`complement` is `nothing` when the kept and other states together span the whole space of the node's eigenproblem. Otherwise it is the `_Complement`, the linear solve on the orthogonal complement of the known states.
`degenerate_tol` (GHz) is the detuning at or below which two states are exactly degenerate.
"""
struct Resolvent{T<:Union{Float64,ComplexF64}}
    energies::Vector{Float64}
    vectors::Matrix{T}
    other_energies::Vector{Float64}
    other_vectors::Matrix{T}
    other_indices::Vector{Int}
    complement::Any
    degenerate_tol::Float64
end

"""
    _Complement

The linear solve of an iterative node on the orthogonal complement of its known states (see [`_complement_solve`](@ref)).
`H` is the node's forward operator on its solver's storage, `D` its real diagonal there, `basis` the known states (kept, then retained unkept) on that storage.
`tol` and `maxiter` are the solver's limits, `log` is `nothing` or a vector that receives one record `(; modes, columns, iterations, residual, from_start, at_floor, floor_residual)` per solve (see [`_apply_resolvent`](@ref)), and `modes` are the node's modes.
"""
struct _Complement
    H::KronFreeOperator
    D::AbstractVector
    basis::AbstractMatrix
    tol::Float64
    maxiter::Int
    log::Any
    modes::Vector{Symbol}
end

"""
    _resolvent(mn, H=nothing; degenerate_tol=1e-9, projected=false, lintol=1e-10, linmaxiter=5000, log=nothing,
               truncate=false) -> Resolvent

The resolvent of the node `mn`.
With `projected` (the kept states are declared the whole space, as at an augmented node), when `mn` holds its complete spectrum, or when it keeps every state of its space, the other states are the retained unkept ones (if any) and nothing else is needed.
Otherwise a `Dense` node is re-diagonalized from its forward operator `H` (with one `@info` per node), and the other states are the eigenpairs at the positions not in `mn.kept`, projected off the stored kept vectors (so that a selection boundary that cuts an exactly degenerate pair does not count the pair twice).
Any other node (an iterative one) gets a linear solve on the orthogonal complement of its known states, on its forward operator `H` (on its solver's storage), with the tolerance `lintol` and the iteration limit `linmaxiter`. Each solve is recorded in `log`.
Its known states are the kept and the retained unkept ones. A node that did not retain its unkept vectors (`retain = :never`) has its kept states alone, which must then be its lowest computed ones (else an `ArgumentError`).
`truncate` leaves the complement out (the sum over the known states alone). This is wrong and exists for one test.
"""
function _resolvent(mn::MaterializedNode{T}, H::Union{Nothing,KronFreeOperator}=nothing; degenerate_tol::Real=1e-9,
                    projected::Bool=false, lintol::Real=1e-10, linmaxiter::Int=5000, log=nothing,
                    truncate::Bool=false) where {T}
    r = mn.retained
    N = prod(mn.dims)
    k = size(mn.vectors, 2)
    # the retained unkept states, if any: their energies, vectors and positions in the spectrum
    idx = r.vectors === nothing ? Int[] : r.unkept
    Vo = r.vectors === nothing ? Matrix{T}(undef, size(mn.vectors, 1), 0) : r.vectors
    Eo = r.energies[idx]
    resolvent(E, V, indices, complement=nothing) =
        Resolvent{T}(copy(mn.energies), mn.vectors, E, V, collect(indices), complement, Float64(degenerate_tol))
    (projected || r.complete || k == N) && return resolvent(Eo, Vo, idx)
    if _resolve_node_solver(mn.node, mn.children) isa Dense
        H === nothing &&
            throw(ArgumentError("the node on modes $(modes(mn.node)) did not retain its computed pairs; " *
                                "its forward operator is needed to re-diagonalize it"))
        @info "Node on modes $(modes(mn.node)) (dimension $N) did not retain its computed pairs; it is re-diagonalized " *
              "for its derivatives; set retain = :always on it to avoid this" _id=(:kronfree_rediagonalized, objectid(mn.node)) maxlog=1
        F = eigen(Hermitian(Matrix(H)))
        other = setdiff(1:N, mn.kept)
        U = _other_vectors(convert(Matrix{T}, F.vectors), F.values, mn.vectors, mn.kept, other, degenerate_tol)
        return resolvent(F.values[other], U, other)
    end
    r.vectors === nothing && mn.kept != 1:k &&
        throw(ArgumentError("the node on modes $(modes(mn.node)) did not retain its unkept computed vectors " *
                            "(retain = :never) and keeps states $(mn.kept), not its $k lowest: the complement of its " *
                            "kept states is not an invariant subspace above them; set retain = :auto or :always on it"))
    truncate && return resolvent(Eo, Vo, idx)
    H === nothing &&
        throw(ArgumentError("the node on modes $(modes(mn.node)) does not hold its complete spectrum; its forward " *
                            "operator is needed for the linear solve on the complement of its computed states"))
    Hk = with_block_capacity(H, k)
    basis = adapt(H.on, hcat(mn.vectors, Vo))
    c = _Complement(Hk, _full_diagonal(Hk), basis, Float64(lintol), linmaxiter, log, collect(Symbol, modes(mn.node)))
    return resolvent(Eo, Vo, idx, c)
end

# The re-diagonalization's vectors at the positions `other`, made orthogonal to the stored kept vectors `K` (at the
# positions `kept`): where the selection boundary cuts an exactly degenerate cluster (energies within `tol` of each
# other), the re-diagonalization's partners of a kept state need not be orthogonal to it and would count part of it
# twice; within each such cluster the partners are replaced by an orthonormal basis of the cluster's span with the
# stored kept vectors projected out. Elsewhere the vectors are the re-diagonalization's.
function _other_vectors(U::Matrix{T}, values::Vector{Float64}, K::AbstractMatrix, kept::Vector{Int}, other::Vector{Int},
                        tol::Real) where {T}
    Vo = U[:, other]
    col = Dict(l => c for (c, l) in enumerate(other))
    for k in kept
        cluster = findall(e -> abs(e - values[k]) <= tol, values)
        partners = [l for l in cluster if haskey(col, l)]
        isempty(partners) && continue
        P = U[:, cluster]
        P .-= K * (K' * P)
        Uc = svd(P).U[:, 1:length(partners)]           # the cluster's span less the kept states, orthonormal
        Vo[:, [col[l] for l in partners]] .= Uc
    end
    return Vo
end

# The norm of each column, and Re⟨A_j, B_j⟩ per column, on the host.
_hostnorms(A::AbstractMatrix) = vec(Array(_colnorms(A)))
_colredot(A::AbstractMatrix, B::AbstractMatrix) = vec(Array(real.(sum(conj.(A) .* B; dims=1))))

# The same for the stopping test of every iteration, on a host block without a copy of it. The sums differ from those above in the last
# bits, so they are for comparisons alone and never enter a result. A view or a device array takes the lines above.
const _HostBlock = Union{Matrix{Float64},Matrix{ComplexF64}}
_stopnorms(A) = _hostnorms(A)
_stopnorms(A::_HostBlock) = sqrt.(_stopredot(A, A))
_stopredot(A, B) = _colredot(A, B)
_stopredot(A::T, B::T) where {T<:_HostBlock} = map(eachcol(A), eachcol(B)) do a, b
    s = 0.0
    @inbounds @simd for i in eachindex(a, b)
        s += real(conj(a[i]) * b[i])
    end
    s
end

# The round-off cap of the complement solve, in units of `eps ‖R_j‖`: the floors measured on the weak-coupling cases were
# 2 to 180 eps ‖R_j‖ (5e-16 to 4e-14), so 1000 eps leaves a factor of 5 over the largest.
const _FLOOR_CAP = 1000
# Successive true-residual checks without an improvement by a factor of 2 before a column is accepted at the floor.
const _FLOOR_PATIENCE = 5

# The column width of one group of the complement solve: about 20 columns keeps the products with the known states
# matrix-matrix on the host, and on a device a group also needs enough entries to amortize its kernel launches.
const _GROUP_WIDTH = 20
const _DEVICE_GROUP_ENTRIES = 500_000
_group_width(on, N::Int) = on === Array ? _GROUP_WIDTH : max(_GROUP_WIDTH, cld(_DEVICE_GROUP_ENTRIES, N))

# One group's stacked operator, blkdiag_j A_j on vec(X) for the N × w block X, applied to the whole block at once (one
# application of H, matrix-matrix products with the known states). Projected, A_j = Q (H − s_j) Q. Deflated,
# A_j = H − s_j + Φ G_j Φ' with G_j = diag(τ_j − (E_l − s_j)), which moves known state l to τ_lj instead of projecting
# it out, one pair of products with Φ per application instead of two. `κ` records ⟨x_j, A_j x_j⟩ of the last
# application per column, CG's curvature along its search direction (the positivity check).
mutable struct _GroupOp{T,HT,BT,ST,GT,CT} <: AbstractMatrix{T}
    H::HT
    S::ST                     # 1 × w shifts on the storage
    basis::BT
    G::GT                     # known × w (deflated), or `nothing` (projected)
    C::CT                     # known × w scratch
    N::Int
    w::Int
    κ::Vector{Float64}
end
Base.size(A::_GroupOp) = (A.N * A.w, A.N * A.w)
Base.getindex(::_GroupOp, ::Int, ::Int) = error("_GroupOp is applied by `mul!`, not indexed")
LinearAlgebra.ishermitian(::_GroupOp) = true
LinearAlgebra.issymmetric(::_GroupOp{T}) where {T} = T <: Real
_project!(Y, Φ, C) = (mul!(C, Φ', Y); mul!(Y, Φ, C, -1, 1); Y)                 # Y − Φ (Φ' Y), in place
function _apply_group!(Y::AbstractMatrix, A::_GroupOp, X::AbstractMatrix)
    mul!(Y, A.H, X)
    Y .-= X .* A.S
    if A.G === nothing
        _project!(Y, A.basis, A.C)
    else
        mul!(A.C, A.basis', X)
        A.C .*= A.G
        mul!(Y, A.basis, A.C, 1, 1)
    end
    return Y
end
function LinearAlgebra.mul!(y::AbstractVector, A::_GroupOp, x::AbstractVector)
    X, Y = reshape(x, A.N, A.w), reshape(y, A.N, A.w)
    _apply_group!(Y, A, X)
    A.κ = _stopredot(X, Y)
    return y
end

# Its Jacobi preconditioner, `W .* X` per column, projected (`basis` given) or plain (deflated), applied by `ldiv!` as
# Krylov.jl's M with ldiv = true.
struct _GroupJacobi{WT,BT,CT}
    W::WT
    basis::BT
    C::CT
    N::Int
    w::Int
end
Base.eltype(P::_GroupJacobi) = eltype(P.W)
function LinearAlgebra.ldiv!(y::AbstractVector, P::_GroupJacobi, x::AbstractVector)
    Y = reshape(y, P.N, P.w)
    Y .= P.W .* reshape(x, P.N, P.w)
    P.basis === nothing || _project!(Y, P.basis, P.C)
    return y
end
LinearAlgebra.ldiv!(P::_GroupJacobi, x::AbstractVector) = ldiv!(x, P, copy(x))

# Whether to deflate the known states by a shift rather than project them out: when one product with them costs more
# than twice one application of H (a leaf with hundreds of known states and a cheap banded operator), measured once on
# the block `X` (one group's columns).
function _deflate_known(H::KronFreeOperator, basis::AbstractMatrix, X::AbstractMatrix)
    Y = similar(X); C = similar(X, size(basis, 2), size(X, 2))
    sync = H.on === Array ? identity : _ -> Array(view(Y, 1:1, 1:1))
    mul!(Y, H, X); _project!(Y, basis, C); sync(Y)                              # compiled
    ta = minimum(@elapsed((mul!(Y, H, X); sync(Y))) for _ in 1:2)
    tp = minimum(@elapsed((_project!(Y, basis, C); sync(Y))) for _ in 1:2)
    return tp > 2ta
end

# For debugging. While `_CAPTURE[]` holds a vector, every `_complement_solve` call pushes a copy of its inputs to it, so
# that one solve can be replayed alone (bench/autodiff_c66/isolate_solve.jl, bench/coupled_zero_pi/isolate_solve.jl).
const _CAPTURE = Ref{Union{Nothing,Vector{Any}}}(nothing)
_capture!(H, D, basis, B, shifts, tol, maxiter, eta, scale) = _CAPTURE[] === nothing ||
    push!(_CAPTURE[], (; H, D, basis=copy(basis), B=copy(B), shifts=copy(shifts), tol, maxiter, eta,
                       scale=scale === nothing ? nothing : copy(scale)))

"""
    _complement_solve(H, D, basis, B, shifts; tol, maxiter, eta=0.01, scale=norms of B, deflate=:auto)
        -> (X, iterations, residuals, from_start, at_floor, floor_residuals)

`X[:, j]` solves `Q (H − shifts[j]) Q x = Q B[:, j]` with `x ⟂` the columns of `basis`, `Q = 1 − basis basis'`, by
LinearSolve's conjugate gradient (`KrylovJL_CG`), preconditioned by the Jacobi diagonal `1 / hypot(D − shifts[j], eta)`.
`basis` (orthonormal columns) and `B` live on `H`'s storage, `D` is `H`'s real diagonal there, and `X` is returned on that storage.
`B` is best given already on the complement (its known-state components subtracted by the caller, as `_apply_resolvent` does). It is projected again here.
`scale[j]` is the norm of the whole right-hand side of column `j` before its known-state components were subtracted (`‖R_j‖`). It defaults to the column norms of `B`.

Groups. The columns, each normalized to `‖Q B_j‖ = 1`, are sorted by shift and split into groups of about
$(_GROUP_WIDTH) (on a device, wide enough to hold $(_DEVICE_GROUP_ENTRIES) entries), and each group is one CG on its
stacked system `blkdiag_j A_j vec(X) = vec(Q B)`. The operator and the preconditioner act on the group's block at once,
so every iteration applies `H` once and multiplies by the known states as matrices. A group stops as soon as all its
columns have, so an easy group does not iterate as long as the hardest one. `iterations` is the largest count over
the groups.
Deflation. With `deflate = true` the known states are moved to `τ_lj = 1 / ⟨Φ_l|M_j|Φ_l⟩` (where they sit at 1 once
preconditioned) by `A_j = H − s_j + Φ G_j Φ'` instead of being projected out, and the solution is projected once at
the end. For eigenvectors with residual `r` the projected solution differs by `O(r²)`, and the final check below is on
the projected system. `:auto` deflates when one product with the known states costs more than twice one application
of `H` (`_deflate_known`).

Stopping rule. The target of column `j` is its own scale, a recurrence residual at most `tol ‖Q B_j‖`.
A column that cannot reach it because of round-off is accepted at the round-off floor. The residual of the projection
cannot go below about `eps ‖R_j‖`, which exceeds `tol ‖Q B_j‖` when `Q B_j` is a small part of `R_j` (a parameter
internal to a weakly coupled child).
Once a column's recurrence residual is at or below the round-off cap `$(_FLOOR_CAP) eps ‖R_j‖` without meeting its
target, its true residual (recomputed with a fresh application of `H`) is checked at every iteration. When it has not
improved by a factor of 2 over $(_FLOOR_PATIENCE) successive checks and is at most the cap, the column is listed in
`at_floor`.
The positivity check reads the curvature `⟨p_j, A_j p_j⟩` of every column at every iteration. It is not applied to a
column whose recurrence residual is at or below the cap (round-off can make it non-positive there). Such a column is
counted at the floor, and its true residual must be at most the cap.
A column with `‖Q B_j‖` at most the cap (zero included) is converged from the start with `x_j = 0` exactly, listed in `from_start`.
After the solves every true residual is recomputed. A column that met its target must have one at most `10 tol ‖Q B_j‖`,
or, failing that, at most the cap (it is then moved to `at_floor`). A column at the floor must have one at most the cap.
`residuals[j]` is the true residual relative to `‖Q B_j‖` for a column that met its target (`0` for the others),
`floor_residuals[j]` the true residual relative to `‖R_j‖` for a column at the floor (`0` for the others).
Throws an error containing "did not converge" when a column misses both (at `maxiter`, or in the final check),
and one containing "not positive on the complement" when `H − shifts[j]` is not positive on a column above the cap.
"""
function _complement_solve(H::KronFreeOperator, D::AbstractVector, basis::AbstractMatrix, B::AbstractMatrix,
                           shifts::Vector{Float64}; tol::Real, maxiter::Int, eta::Real=0.01,
                           scale::Union{Nothing,AbstractVector{<:Real}}=nothing, deflate::Union{Bool,Symbol}=:auto)
    _capture!(H, D, basis, B, shifts, tol, maxiter, eta, scale)
    N, n = size(B)
    length(shifts) == n || throw(DimensionMismatch("$n columns and $(length(shifts)) shifts"))
    scale = scale === nothing ? _hostnorms(B) : collect(Float64, scale)
    length(scale) == n || throw(DimensionMismatch("$n columns and $(length(scale)) scales"))
    row(v) = _to_storage(B, reshape(v, 1, :))
    cap = _FLOOR_CAP * eps(Float64) .* scale     # the round-off cap of each column
    QB = _project!(copy(B), basis, similar(B, size(basis, 2), n))
    b = _hostnorms(QB)
    from_start = findall(b .<= cap)
    act = [j for j in 1:n if b[j] > cap[j]]
    met = falses(n)                              # met its target by the recurrence
    atfloor = falses(n)                          # stopped at the round-off floor (or converged from the start)
    atfloor[from_start] .= true
    X = fill!(similar(B), 0)
    iterations = 0
    if !isempty(act)
        w = _group_width(H.on, N)
        defl = deflate === :auto ? _deflate_known(H, basis, QB[:, act[1:min(w, end)]]) : deflate
        E = nothing
        if defl                                  # the known states' energies, their Rayleigh quotients
            HΦ = H * basis
            E = _colredot(basis, HΦ)
        end
        order = act[sortperm(shifts[act])]
        for g in Iterators.partition(order, cld(length(order), cld(length(order), w)))
            g = collect(g)
            Xg, it = _complement_group(H, D, basis, QB[:, g] ./ row(b[g]), shifts[g], E, view(met, g), view(atfloor, g),
                                       cap[g] ./ b[g], tol, maxiter, eta, g)
            X[:, g] .= Xg .* row(b[g])
            iterations = max(iterations, it)
        end
        defl && _project!(X, basis, similar(B, size(basis, 2), n))
    end
    # ‖Q (H − s) X − Q B‖ per column, with a fresh application of H
    S = row(shifts)
    T = H * X
    T .-= X .* S
    _project!(T, basis, similar(B, size(basis, 2), n))
    T .-= QB
    tr = _hostnorms(T)
    goal = tol .* b
    # The residual tests below are written so that a NaN residual fails them.
    atfloor .|= .!met .& (tr .<= cap)                              # at maxiter, but at the round-off floor
    j = findfirst(.!(met .| atfloor))
    j === nothing ||
        error("the linear solve on the complement did not converge at column $j: true residual $(tr[j] / b[j]) " *
              "relative to its complement part ($(tr[j] / scale[j]) relative to the right-hand side) after " *
              "$iterations iterations (tolerance $tol, at most $maxiter iterations)")
    met0 = copy(met)                                               # met the target by the recurrence
    for j in 1:n
        j in from_start && continue
        if met[j] && !(tr[j] <= 10 * goal[j])
            met[j] = false
            atfloor[j] = true                                      # the recurrence went below the true floor
        end
        atfloor[j] && !(tr[j] <= cap[j]) &&
            error("the linear solve on the complement did not converge at column $j: " *
                  (met0[j] ? "it met its tolerance $tol by the recurrence, but its true residual is " *
                             "$(tr[j] / b[j]) relative to its complement part, above 10 × $tol, and " :
                             "it stopped at the round-off floor, but its final true residual is ") *
                  "$(tr[j] / scale[j]) relative to the right-hand side, above the round-off cap $(_FLOOR_CAP) eps " *
                  "(after $iterations iterations)")
    end
    residuals = [met[j] ? tr[j] / b[j] : 0.0 for j in 1:n]
    at_floor = [j for j in 1:n if atfloor[j] && !(j in from_start)]
    floor_residuals = [j in at_floor ? tr[j] / scale[j] : 0.0 for j in 1:n]
    return X, iterations, residuals, from_start, at_floor, floor_residuals
end

# One group of `_complement_solve`: the normalized right-hand sides `Bn` (unit columns on the complement) with their
# `shifts`, solved by LinearSolve's KrylovJL_CG on the stacked system, stopped by a callback when every column has met
# `tol` or stopped at its normalized round-off cap `capn`. `E` are the known states' energies when deflating, else
# `nothing`. `met` and `atfloor` are the group's views of the solve's flags, `cols` its column numbers (messages).
# Returns the normalized solution block (unprojected when deflating) and the iteration count.
function _complement_group(H, D, basis, Bn, shifts, E, met, atfloor, capn, tol, maxiter, eta, cols)
    N, w = size(Bn)
    S = _to_storage(Bn, reshape(shifts, 1, :))
    Minv = 1 ./ hypot.(D .- S, eta)
    C = similar(Bn, size(basis, 2), w)
    if E === nothing
        G = nothing
        P = _GroupJacobi(Minv, basis, similar(C), N, w)
    else
        τ = 1 ./ Array(real.(abs2.(basis)' * Minv))                  # known × w, ⟨Φ_l|M_j|Φ_l⟩⁻¹
        G = _to_storage(Bn, [τ[l, j] - (E[l] - shifts[j]) for l in eachindex(E), j in 1:w])
        P = _GroupJacobi(1 ./ hypot.(D .- S .+ real.(abs2.(basis) * G), eta), nothing, similar(C), N, w)
    end
    A = _GroupOp{eltype(Bn),typeof(H),typeof(basis),typeof(S),typeof(G),typeof(C)}(H, S, basis, G, C, N, w, Float64[])
    anchor = fill(Inf, w)                        # the true residual at the last improvement by a factor of 2
    stalled = zeros(Int, w)                      # checks since then
    Tw = similar(Bn); Xq = similar(Bn); Cw = similar(C)
    function true_residuals(x)                   # of the projected system, normalized, with a fresh application of H
        Xq .= reshape(x, N, w)
        E === nothing || _project!(Xq, basis, Cw)
        mul!(Tw, H, Xq)
        Tw .-= Xq .* S
        _project!(Tw, basis, Cw)
        Tw .-= Bn
        return _stopnorms(Tw)
    end
    iters = Ref(0)
    function stop(ws)
        iters[] += 1
        rn = _stopnorms(reshape(ws.r, N, w))
        for j in 1:w
            (met[j] || atfloor[j] || isempty(A.κ) || A.κ[j] > 0) && continue
            rn[j] <= capn[j] && (atfloor[j] = true; continue)     # round-off, not a missing state: checked after
            error("the linear solve on the complement is not positive on the complement at column $(cols[j]) " *
                  "(⟨p, (H − s) p⟩ = $(A.κ[j]) after $(iters[]) iterations, residual $(rn[j]) relative to " *
                  "its complement part): a state below or degenerate with the kept state was not computed (or was " *
                  "not retained); raise `compute` (or retain the node's computed states)")
        end
        met .|= .!atfloor .& (rn .<= tol)
        near = .!(met .| atfloor) .& (rn .<= capn)
        if any(near)
            tr = true_residuals(ws.x)
            for j in findall(near)
                if tr[j] < anchor[j] / 2
                    anchor[j], stalled[j] = tr[j], 0
                else
                    stalled[j] += 1
                end
                stalled[j] >= _FLOOR_PATIENCE && tr[j] <= capn[j] && (atfloor[j] = true)
            end
        end
        return all(met .| atfloor)
    end
    # The callback ends the solve, which LinearSolve reports as not converged: its messages are silenced, and the
    # flags and the final true residuals of `_complement_solve` decide.
    sol = LinearSolve.solve(LinearSolve.LinearProblem(A, vec(Bn)), LinearSolve.KrylovJL_CG(; callback=stop);
                            Pl=P, reltol=0.0, abstol=0.0, maxiters=maxiter, verbose=false)
    return reshape(sol.u, N, w), iters[]
end

# The columns of `R` that are not finite.
_nonfinite_columns(R::AbstractMatrix) = Int[j for j in axes(R, 2) if !all(isfinite, view(R, :, j))]

# Divides the overlaps `c[l]` by the detunings `s − E[l]` in place. States in `skip` are left out (set to zero), and so
# are states within `tol` of `s`. Returns those of the latter whose overlap is above `zero_overlap`, the clashes.
function _divide_by_detuning!(c::AbstractVector, E::Vector{Float64}, s::Float64, tol::Float64, zero_overlap::Float64,
                              skip=())
    clashes = Int[]
    for l in eachindex(E)
        δ = s - E[l]
        if l in skip
            c[l] = 0
        elseif abs(δ) <= tol
            abs(c[l]) <= zero_overlap || push!(clashes, l)
            c[l] = 0
        else
            c[l] /= δ
        end
    end
    return clashes
end

"""
    _apply_resolvent(res, R, shifts, exclude; only_clashes=false) -> (W, clashes)

`W[:, j] = Σ_l ψ_l ⟨ψ_l|R[:, j]⟩ / (shifts[j] − E_l)`, over every state `l` of the node's space except the kept states (column indices of `res.vectors`) listed in `exclude[j]`.
At a node with a `complement`, the part on the orthogonal complement of the known states is the solution of `Q (H − shifts[j]) Q x = −Q R[:, j]` (see [`_complement_solve`](@ref)).
Its right-hand side is formed on the host as `R[:, j]` minus its components on every known state (kept and other), from the overlaps the sum above already uses. This is one cancellation, not a projection of a nearly parallel vector, since for a parameter internal to a child `R[:, j]` lies almost inside the span of the known states.
The right-hand side is moved to the operator's storage for the solve and the result back to the host. The solve is recorded in the complement's `log` as `(; modes, columns, iterations, residual, from_start, at_floor, floor_residual)`, where `residual` and `floor_residual` are the largest entries of the `residuals` and `floor_residuals` that `_complement_solve` returns.
A state `l` with `|shifts[j] − E_l| ≤ res.degenerate_tol` is left out of the sum when its overlap is zero, `|⟨ψ_l|R[:, j]⟩| ≤ 1e-10 ‖R[:, j]‖`, and is otherwise a clash of column `j`. Every other term is included whatever its detuning.
`clashes[j]` lists the clashing states of column `j`, a kept state by its column index and the other states (if any clash) by a single `0`.
Column `j` is defined exactly when `clashes[j]` is empty and `R[:, j]` is finite. An undefined column of `W` is `NaN`.
A column of `R` that is not finite (a child's derivative is undefined) is left out of the sum and of the solve, has no clash, and is `NaN` in `W`.
With `only_clashes` the sum and the solve are left out and `W` is `nothing`.
"""
function _apply_resolvent(res::Resolvent, R::AbstractMatrix, shifts::Vector{Float64}, exclude::Vector{Vector{Int}};
                          only_clashes::Bool=false)
    n = size(R, 2)
    length(shifts) == length(exclude) == n ||
        throw(DimensionMismatch("$n columns, $(length(shifts)) shifts and $(length(exclude)) exclusion lists"))
    nonfinite = _nonfinite_columns(R)
    if !isempty(nonfinite)
        R = copy(R)
        R[:, nonfinite] .= 0
    end
    Ck = res.vectors' * R                       # ⟨ψ_l|R[:, j]⟩, kept states
    Co = res.other_vectors' * R                 # the other states
    c = res.complement
    # the part of R on the complement of the known states, with one cancellation
    Rc = c === nothing || only_clashes ? nothing : R - res.vectors * Ck - res.other_vectors * Co
    tol = res.degenerate_tol
    Rnorm = [norm(view(R, :, j)) for j in 1:n]
    clashes = Vector{Int}[_divide_by_detuning!(view(Ck, :, j), res.energies, shifts[j], tol, 1e-10 * Rnorm[j], exclude[j])
                          for j in 1:n]
    for j in 1:n                                # 0 stands for the other states, whichever of them clash
        other = _divide_by_detuning!(view(Co, :, j), res.other_energies, shifts[j], tol, 1e-10 * Rnorm[j])
        isempty(other) || push!(clashes[j], 0)
    end
    only_clashes && return nothing, clashes
    W = res.vectors * Ck + res.other_vectors * Co
    if c !== nothing
        B = adapt(c.H.on, convert(Matrix{eltype(c.basis)}, -Rc))
        X, iterations, residuals, from_start, at_floor, floor_residuals = try
            _complement_solve(c.H, c.D, c.basis, B, shifts; tol=c.tol, maxiter=c.maxiter, scale=Rnorm)
        catch e
            e isa ErrorException ? error("node on modes $(c.modes): " * e.msg) : rethrow()
        end
        W .+= Array(X)
        c.log === nothing ||
            push!(c.log, (; modes=c.modes, columns=n, iterations, residual=maximum(residuals; init=0.0), from_start,
                          at_floor, floor_residual=maximum(floor_residuals; init=0.0)))
    end
    for j in 1:n
        (isempty(clashes[j]) && !(j in nonfinite)) || (W[:, j] .= NaN)
    end
    return W, clashes
end

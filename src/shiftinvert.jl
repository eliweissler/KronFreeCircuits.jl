# ShiftInvert leaf solver: LinearSolve's `EigenvalueProblem` with the `KrylovKitEigen` backend (KrylovKit Lanczos) on
# (H − σI)⁻¹, with H − σI factored once (CHOLMOD Cholesky, or UMFPACK LU) from the assembled sparse matrix, in real
# arithmetic when the operator is real (`eltype(H) <: Real`). Around that call it places the shift, polishes the pairs
# by one step of block inverse iteration, checks the true residuals against the package operator, and certifies the
# count of the lowest states by Sylvester inertia.

# ShiftInvert, notes for developers.
# - Shift. On a leaf built by `materialize`, E_min is the leaf's Gershgorin lower bound (the minimum of the charge
#   polynomial plus the classical minimum of the potential), about one zero-point energy below the ground state. On an
#   operator built directly it is the Ritz value of one unrestarted 30-step Lanczos run, which never lies below the
#   lowest eigenvalue but can lie far above it on a stiff leaf. A failed Cholesky is retried at E_min − shift_margin·4^r
#   for r = 1, 2, … down to the Gershgorin lower bound of H minus shift_margin, where it always succeeds (a debug
#   message names the shift that worked). Only a numerical breakdown of every Cholesky falls back to LU. With the
#   automatic shift that LU fallback is still certified. The default shift_margin was taken from the zero-pi fixtures.
# - Polishing. A Lanczos pair stops with Krylov residual r just under inner_tol, and H v − E v = −(E − σ)(H − σ) r, so
#   components of r on high-lying states reach the true residual magnified by up to |E − σ|·‖H‖. One step of block
#   inverse iteration with the same factorization, then Rayleigh–Ritz with H, damps them to the roundoff floor.
# - Acceptance. A backward-stable solve, Dense included, leaves residuals of a few eps·‖H‖, hence the floor
#   10 eps·‖H‖, which ChebyshevFilter shares. A debug message reports a pair accepted at the floor.
# - Certificate. The cut τ lies in the first gap above the m-th energy wider than 2 tol, so a degenerate level is never
#   cut, and the inertia of an LDLᵀ factorization of H − τI must count as many eigenvalues below τ as were computed.
#   It costs one more Lanczos pair and one LDLᵀ factorization, two if the first breaks down. Single-vector Lanczos
#   resolves one copy of an exactly degenerate level per Krylov space, so it can return a 4-fold level as two copies
#   with passing residuals, which the certificate catches.
"""
    ShiftInvert(; tol=1e-8, shift=:auto, shift_margin=5.0, inner_tol=1e-13, krylovdim=0, maxiter=100,
                certify=:auto, maxnnz=10^8)

Leaf solver on the CPU. It runs KrylovKit's Lanczos, through LinearSolve.jl's `EigenvalueProblem` with the
`KrylovKitEigen` backend, on `(H − σI)⁻¹`, with `H − σI` factored once from the sparse matrix `sparse(H; maxnnz)`.
Arithmetic is real when `eltype(H) <: Real` and complex otherwise. It then polishes the pairs, checks every true
residual and certifies the count of the lowest states. See [Solvers](../manual/solvers.md).

- `tol` is the acceptance threshold on each true residual norm `‖H v − E v‖` of a unit vector, in the Hamiltonian's
  energy units. A pair above it raises an error naming the worst residual. When `tol` lies below what double
  precision can deliver, the threshold is the roundoff floor `10 eps·‖H‖` instead, with `‖H‖` the larger of
  `gershgorin_bound(H)` and the lowest energy's magnitude. `‖H‖` grows like `1/h²` on a phase grid and like `ncut²`
  in a charge basis.
- `shift=:auto` puts `σ` a distance `shift_margin` below a lower estimate of the lowest eigenvalue, so `H − σI` is
  positive definite and is factored by sparse Cholesky. A failed Cholesky is retried further down, and LU with a
  warning is the last resort. A number is used as `σ` itself, factored by Cholesky when `H − σI` is positive definite
  and by LU otherwise, and the `m` eigenvalues nearest `σ` are returned.
- `shift_margin` is that distance, in the Hamiltonian's energy units. The default suits GHz and must be set for other
  energy scales.
- `inner_tol`, `krylovdim` and `maxiter` are KrylovKit's tolerance on the inverted operator (not the acceptance
  criterion), Krylov dimension (`0` lets the solver choose `2m + 10`) and restart bound.
- `certify` checks completeness by counting the eigenvalues below a cut above the `m`-th energy with an `LDLᵀ`
  inertia, and raises on a mismatch. `:auto` (the default) certifies whenever the lowest `m` are sought, that is
  whenever `σ` lies below the spectrum, and not for an explicit interior shift. `true` certifies always, so an
  interior shift then raises unless the states nearest `σ` are the lowest. `certify=false` runs no check, and a
  degenerate level may be undercounted without an error.
- `maxnnz` is the nonzero cap of `sparse(H)`. A larger operator is refused before assembly.

Lanczos can return too few copies of an exactly degenerate level. The certificate then raises, as it does when a
degenerate level straddles the `m`-th energy and leaves no gap to cut in. `Dense()` or `ChebyshevFilter()` is the
solver for such a leaf.
"""
struct ShiftInvert <: Solver
    tol::Float64
    shift::Union{Symbol,Float64}
    shift_margin::Float64
    inner_tol::Float64
    krylovdim::Int
    maxiter::Int
    certify::Union{Bool,Symbol}
    maxnnz::Int
    function ShiftInvert(tol::Real, shift::Union{Symbol,Real}, shift_margin::Real, inner_tol::Real, krylovdim::Integer,
                         maxiter::Integer, certify::Union{Bool,Symbol}, maxnnz::Integer)
        tol > 0 && isfinite(tol) || throw(ArgumentError("ShiftInvert: tol must be positive and finite, got $tol"))
        shift === :auto || (shift isa Real && isfinite(shift)) ||
            throw(ArgumentError("ShiftInvert: shift must be :auto or a finite number, got $(repr(shift))"))
        shift_margin > 0 && isfinite(shift_margin) ||
            throw(ArgumentError("ShiftInvert: shift_margin must be positive and finite, got $shift_margin"))
        inner_tol > 0 && isfinite(inner_tol) ||
            throw(ArgumentError("ShiftInvert: inner_tol must be positive and finite, got $inner_tol"))
        krylovdim >= 0 || throw(ArgumentError("ShiftInvert: krylovdim must be nonnegative, got $krylovdim"))
        maxiter >= 1 || throw(ArgumentError("ShiftInvert: maxiter must be at least 1, got $maxiter"))
        certify isa Bool || certify === :auto ||
            throw(ArgumentError("ShiftInvert: certify must be :auto, true or false, got $(repr(certify))"))
        maxnnz >= 1 || throw(ArgumentError("ShiftInvert: maxnnz must be positive, got $maxnnz"))
        return new(tol, shift isa Real ? Float64(shift) : shift, shift_margin, inner_tol, krylovdim, maxiter,
                   certify, maxnnz)
    end
end
ShiftInvert(; tol=1e-8, shift=:auto, shift_margin=5.0, inner_tol=1e-13, krylovdim=0, maxiter=100,
            certify=:auto, maxnnz=10^8) =
    ShiftInvert(tol, shift, shift_margin, inner_tol, krylovdim, maxiter, certify, maxnnz)

# The Krylov dimension of the one Lanczos run that estimates the lowest eigenvalue for the automatic shift.
const _EMIN_KRYLOVDIM = 30

# A Hermitian operator applied by `f`, as the matrix LinearSolve's KrylovKit backend iterates on: (H − σI)⁻¹ through
# its factorization, or H itself. The factorization is shared with the polish and the certificate, so LinearSolve's own
# shift path (which would factor H − σI a second time, with no control over Cholesky against LU) is not used. H is
# wrapped too: KrylovKit draws its start vector as `similar(A, T, n)`, a `SparseVector` for a sparse `A`, and every
# Krylov vector then stays sparse (filled), 40 times slower on a 4000-point grid.
struct _HermitianOp{T,FT} <: AbstractMatrix{T}
    f::FT
    n::Int
    # typed arguments, as the default `(f, n)` is ambiguous with ITensors 0.9.0's `(::Type{<:AbstractArray})(alias, A)`
    _HermitianOp{T,FT}(f::FT, n::Int) where {T,FT} = new{T,FT}(f, n)
end
_HermitianOp(f, n::Int, ::Type{T}) where {T} = _HermitianOp{T,typeof(f)}(f, n)
Base.size(A::_HermitianOp) = (A.n, A.n)
Base.:*(A::_HermitianOp, x::Vector) = A.f(x)                  # Vector: SciMLBase defines * on AbstractMatrix × its solutions
Base.getindex(::_HermitianOp, ::Int, ::Int) = error("_HermitianOp is applied by `*`, not indexed")
LinearAlgebra.ishermitian(::_HermitianOp) = true              # KrylovKit asks, and would otherwise index it
LinearAlgebra.issymmetric(::_HermitianOp{T}) where {T} = T <: Real
Base.show(io::IO, ::MIME"text/plain", A::_HermitianOp) = print(io, "Hermitian operator of size ", A.n)

# `howmany` eigenpairs of the Hermitian `A` at the end `target` of its spectrum, by LinearSolve's KrylovKit backend.
# Returns the values, the vectors as columns, and how many of them converged (KrylovKit's count, the first ones in
# `target` order, which is the order LinearSolve returns them in).
function _krylov_eigen(A::AbstractMatrix, howmany::Int, target; tol::Real, krylovdim::Int, maxiter::Int)
    prob = LinearSolve.EigenvalueProblem(A; num_eigenpairs=howmany, eigentarget=target)
    sol = LinearSolve.solve(prob, LinearSolve.KrylovKitEigen(; ishermitian=true, tol=tol, krylovdim=krylovdim,
                                                             maxiter=maxiter, verbosity=0))
    return sol.u, sol.vectors, min(sol.stats.converged, length(sol.u))
end

# A Ritz value of the lowest eigenvalue of `A`, an upper bound on it, from one Lanczos run of `_EMIN_KRYLOVDIM` steps
# with no restart. On a stiff leaf (‖H‖ like 1/h² on a grid, ncut² in a charge basis) restarted Lanczos needs hundreds
# of runs to converge the lowest end, costing far more than the shift-invert solve itself, while `_auto_factor` only
# needs a point to start its descent from: the Ritz value never lies below λ₁, and the Cholesky ladder finds a shift
# below λ₁ in a few cheap tries.
function _lowest_estimate(A::AbstractMatrix)
    n = size(A, 1)
    vals, _, _ = _krylov_eigen(_HermitianOp(x -> A * x, n, eltype(A)), 1,
                               LinearSolve.EigenvalueTarget.SmallestRealPart; tol=0.0,
                               krylovdim=min(n, _EMIN_KRYLOVDIM), maxiter=1)
    return real(first(vals))
end

# Cholesky of A − σI, falling back to LU when it is not positive definite (`nothing` instead with
# `fallback=false`); LU directly with `interior`. Returns the factorization
# and whether it is a Cholesky.
function _factor_shifted(A::SparseMatrixCSC, σ::Real, interior::Bool; fallback::Bool=true)
    if !interior
        try
            return cholesky(Hermitian(A); shift=-σ), true
        catch err
            err isa PosDefException || rethrow()
        end
        fallback || return nothing, false
    end
    try
        return lu(A - σ * I), false
    catch err
        err isa SingularException || rethrow()
        throw(ArgumentError("ShiftInvert: H − σI is singular at the shift σ = $σ (σ is an eigenvalue of H, to working " *
                            "precision); move the shift off the eigenvalue, or use shift = :auto"))
    end
end

# The Gershgorin lower bound min_i (Re A_ii − Σ_{j≠i} |A_ij|) of a Hermitian sparse matrix: at most its
# lowest eigenvalue, so A − σI is positive definite for every σ below it.
function _gershgorin_lower(A::SparseMatrixCSC)
    n = size(A, 1)
    g = Vector(real.(diag(A)))                     # dense, with zeros for absent diagonal entries
    rows, vals = rowvals(A), nonzeros(A)
    for j in 1:n, k in nzrange(A, j)
        rows[k] == j || (g[j] -= abs(vals[k]))     # column j of a Hermitian A holds the moduli of row j
    end
    return minimum(g)
end

# The automatic shift's factorization: Cholesky of A − σI at σ = Emin − margin·4^r for r = 0, 1, 2, … (Cholesky
# succeeds exactly when σ lies below λ₁, and the estimate Emin can overshoot λ₁ by orders of magnitude on a stiff
# leaf), down to the Gershgorin shift g − margin, below which A − σI is positive definite. LU at σ = Emin − margin
# only if every Cholesky fails, which needs a numerical breakdown. Returns `(F, σ, ischol)`.
function _auto_factor(A::SparseMatrixCSC, Emin::Real, margin::Real)
    g = _gershgorin_lower(A) - margin
    σs = Float64[]
    while (σ = Emin - margin * 4.0^length(σs)) > g
        push!(σs, σ)
    end
    push!(σs, g)
    # A step can land just below λ₁, where H − σI is ill-conditioned yet still Cholesky-factorable; the
    # true-residual check catches a Lanczos failure there.
    for (i, σ) in enumerate(σs)
        F, ischol = _factor_shifted(A, σ, false; fallback=false)
        if ischol
            i > 1 && @debug "ShiftInvert: H − σI was not positive definite at σ = $(σs[1]) (E_min = $Emin); " *
                            "retried Cholesky down to σ = $σ ($(i - 1) failed)"
            return F, σ, true
        end
    end
    F, _ = _factor_shifted(A, σs[1], false)
    return F, σs[1], false
end

# The number of eigenvalues of A below τ: the negative entries of D in the LDLᵀ factorization of
# A − τI (Sylvester's law of inertia), or `nothing` when the factorization breaks down.
# CHOLMOD's LDLᵀ is simplicial with no pivoting: D is diagonal (1×1 pivots only, no 2×2 blocks to
# resolve), and a tiny pivot can break it down even on a well-conditioned indefinite matrix, so
# callers retry at another cut.
function _inertia(A::SparseMatrixCSC, τ::Real)
    F = ldlt(Hermitian(A); shift=-τ, check=false)
    return issuccess(F) ? count(d -> real(d) < 0, diag(sparse(F.LD))) : nothing
end

# The inertia count at the first cut of `τs` whose factorization succeeds (callers pass a second cut
# elsewhere in the same gap to retry once). Returns `(count, τ)`.
function _count_below(A::SparseMatrixCSC, τs)
    for τ in τs
        c = _inertia(A, τ)
        c === nothing || return c, τ
    end
    error("ShiftInvert: the inertia certificate could not be computed: the LDLᵀ factorization (no pivoting) " *
          "of H − τI broke down at every cut τ ∈ $(collect(τs))")
end

# The completeness certificate on the sorted computed energies `E` (at least m + 1 of them): the cut τ lies in the
# first gap above E_m wider than 2·tol (computed energies closer than that may be one level), after the j-th
# computed energy, and the inertia of H − τI must count exactly j eigenvalues below τ. A larger count means Lanczos
# missed states, usually copies of an exactly degenerate level (single-vector Lanczos resolves one copy per level),
# and raises.
function _certify(s::ShiftInvert, A::SparseMatrixCSC, σ::Real, E::AbstractVector, m::Int)
    n, k = size(A, 1), length(E)
    k == n && return nothing                                 # every eigenpair computed: complete
    i = findfirst(i -> E[i+1] - E[i] > 2s.tol, m:k-1)
    i === nothing && error("ShiftInvert: completeness certificate failed: no gap wider than 2·tol = $(2s.tol) lies " *
                           "above E_$m among the $k computed energies (a degenerate level at E_$m); " *
                           "ask for a different number of states, or use certify = false or Dense()")
    j = m + i - 1
    gap = E[j+1] - E[j]
    below, τ = _count_below(A, (E[j] + gap / 2, E[j] + 3gap / 4))   # halfway into the gap, then a quarter further
    below == j && return nothing
    error("ShiftInvert: completeness certificate failed: the inertia of H − τI counts $below eigenvalues below " *
          "τ = $τ, but $j were computed" *
          (below > j ? " (Lanczos on (H − σI)⁻¹ at σ = $σ missed states, usually copies of an exactly degenerate " *
                       "level, of which single-vector Lanczos resolves one; use Dense() or ChebyshevFilter() here)" : ""))
end

# One step of block inverse iteration with the factorization `F` of H − σI, then Rayleigh–Ritz with `A`: the Ritz
# pairs of span(F \ V). Lanczos stops a pair of the inverse with its Krylov residual r = F⁻¹v − θv just under
# inner_tol, and H v − E v = −(E − σ)(H − σ) r: the components of r on states far above the wanted ones (E_k up to
# ‖H‖, which grows like 1/h² on a grid and like ncut² in a charge basis) reach the true residual magnified by
# |E − σ|·|E_k − σ|, up to 1e-5 on 8000-state leaves. The step damps each by (E − σ)/(E_k − σ), down to the roundoff
# floor, and leaves the span of the wanted states unchanged.
function _polish(A::SparseMatrixCSC, F, V::AbstractMatrix)
    Q = Matrix(qr(F \ V).Q)
    G = eigen(Hermitian(Q' * (A * Q)))
    return G.values, Q * G.vectors
end

# Acceptance: the true residual of every returned pair, with the package operator, at most max(tol, `floor`), the
# rule shared with ChebyshevFilter (`_residual_floor`).
function _check_residuals(s::ShiftInvert, H::KronFreeOperator, E::AbstractVector, V::AbstractMatrix, floor::Real)
    worst, jw = _worst_true_residual(H, E, V)
    bound = floor > s.tol ? "the roundoff floor 10 eps‖H‖ = $floor (above tol = $(s.tol))" : "tol = $(s.tol)"
    worst <= max(s.tol, floor) ||
        error("ShiftInvert: the true residual ‖H v − E v‖ = $worst of pair $jw exceeds $bound " *
              "(inner_tol = $(s.inner_tol) on the inverted operator); tighten inner_tol")
    worst > s.tol && @debug "ShiftInvert: the true residual $worst of pair $jw exceeds tol = $(s.tol) and is accepted " *
                            "at the roundoff floor 10 eps‖H‖ = $floor"
    return nothing
end

function solve(s::ShiftInvert, H::KronFreeOperator, m::Int)
    H.on === Array || throw(ArgumentError("ShiftInvert is a CPU solver, but the operator is stored on $(H.on); " *
                                          "use LOBPCG for device storage"))
    n = size(H, 1)
    m >= 1 || throw(ArgumentError("ShiftInvert requires m >= 1, got $m"))
    m <= n || throw(ArgumentError("ShiftInvert: m = $m exceeds the operator dimension $n"))

    A = sparse(H; maxnnz=s.maxnnz)
    # One exactly Hermitian matrix for the estimate and every factorization: the assembled matrix is
    # Hermitian only up to the summation order of duplicate entries.
    A = (A + A') / 2
    @debug(eltype(H) <: Real ? "ShiftInvert: real arithmetic (the operator is real)" :
                               "ShiftInvert: complex arithmetic (the operator is complex)")

    if s.shift === :auto
        # A leaf built by `materialize` carries a lower bound (`_leaf_lower_bound`, its classical potential minimum
        # plus the charge polynomial's), so σ = bound − margin factors at the first try. Otherwise one Lanczos run
        # gives an upper estimate and `_auto_factor` descends from it.
        Emin = _spectral_lower_bound(H)
        Emin === nothing && (Emin = _lowest_estimate(A))
        F, σ, ischol = _auto_factor(A, Emin, s.shift_margin)
    else
        # Cholesky first (σ below the spectrum), LU when H − σI is indefinite (an interior shift).
        σ = s.shift
        F, ischol = _factor_shifted(A, σ, false)
    end
    if s.shift === :auto && !ischol
        @warn "ShiftInvert: H − σI is not positive definite at the automatic shift σ = $σ (E_min = $Emin " *
              "is off by more than shift_margin = $(s.shift_margin)); factored by LU, so states below σ may be missed. " *
              "Increase shift_margin (the certificate, on by default, raises on a miss)"
    end

    # `certify = :auto` certifies whenever the lowest m are sought: σ below the spectrum (Cholesky), or the
    # automatic shift (also on its LU fallback, where a miss must raise). An explicit interior shift returns
    # the states nearest it and is not certified unless certify = true.
    cert = s.certify === :auto ? (ischol || s.shift === :auto) : s.certify
    # A certificate needs the (m+1)-th energy to place its cut between E_m and E_{m+1}.
    howmany = cert ? min(m + 1, n) : m
    vals, vecs, nconv = _krylov_eigen(_HermitianOp(x -> F \ x, n, eltype(A)), howmany,
                                      LinearSolve.EigenvalueTarget.LargestMagnitude;
                                      tol=s.inner_tol, krylovdim=min(n, max(2howmany + 10, s.krylovdim)),
                                      maxiter=s.maxiter)
    nconv >= howmany || error("ShiftInvert: only $nconv of $howmany eigenpairs of the inverted operator converged " *
                              "(inner_tol = $(s.inner_tol), maxiter = $(s.maxiter))")
    Eall = σ .+ inv.(real.(vals[1:howmany]))
    p = sortperm(Eall)
    Eall, Vall = Eall[p], vecs[:, p[1:howmany]]
    cert && _certify(s, A, σ, Eall, m)
    Eall, Vall = _polish(A, F, Vall)

    E = Vector{real(eltype(H))}(Eall[1:m])
    V = Matrix{eltype(H)}(Vall[:, 1:m])
    try
        _check_residuals(s, H, E, V, _residual_floor(gershgorin_bound(H), E[1]))
    catch err
        # An explicit shift within √eps of an eigenvalue factors (LU succeeds) but the inverse's huge
        # eigenvalue there swamps the others: name the shift rather than inner_tol.
        (err isa ErrorException && s.shift !== :auto) || rethrow()
        d = minimum(e -> abs(e - σ), Eall)
        d <= sqrt(eps(Float64)) * max(1, abs(σ)) || rethrow()
        error(err.msg * ". The shift σ = $σ lies within $d of a computed eigenvalue, so H − σI is nearly singular " *
              "and the inverse resolves only that pair: move the shift away from the eigenvalue, or use shift = :auto")
    end
    orth = norm(V' * V - I)
    orth <= sqrt(eps(real(eltype(H)))) ||
        error("ShiftInvert: the returned vectors are not orthonormal (‖V'V − I‖ = $orth)")
    return E, V
end

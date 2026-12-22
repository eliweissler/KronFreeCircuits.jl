abstract type Solver end

"Full dense diagonalization."
struct Dense <: Solver end

"""
    Lanczos(; tol=1e-10, krylovdim=0, maxiter=1000, verbosity=0, on=Array)

Iterative solver. `krylovdim == 0` lets the solver choose.
`maxiter` bounds the restarts (grid Hamiltonians are stiff and can need several hundred) and `verbosity` is passed to KrylovKit (0 is silent).
`on` is the array storage the operator and the Krylov vectors live on (`Array`, or a device array type such as
`CuArray` with `using CUDA, cuTENSOR`). The eigenpairs are returned as host arrays either way.
A single-vector Krylov space does not resolve repeated eigenvalues (KrylovKit documents this). Use `LOBPCG` or `Dense` where exact degeneracies are expected.
"""
struct Lanczos <: Solver
    tol::Float64
    krylovdim::Int
    maxiter::Int
    verbosity::Int
    on::Any
end
Lanczos(tol, krylovdim, maxiter, verbosity) = Lanczos(tol, krylovdim, maxiter, verbosity, Array)
Lanczos(; tol=1e-10, krylovdim=0, maxiter=1000, verbosity=0, on=Array) = Lanczos(tol, krylovdim, maxiter, verbosity, on)

# LOBPCG, notes for developers.
# - The wrapper uses only the public interface of LOBPCGEigensolver.jl. Unconverged pairs are never returned
#   silently and never retried. The default eta was taken from the audit fixture (GHz).
# - `:ritz` divides column j of the residual by hypot(D − θ_j, eta), θ_j the column's latest Ritz value.
# - Guards are extra states that converge with the block and are then discarded, and the lowest m pairs of the sorted
#   block are returned. They make exact excited-state seeds and sector-confined seeds recoverable in practice. On a
#   stiff grid leaf they can set the iteration count and warn even on a warm start, which guard = 0 avoids for warm
#   leaf sweeps. A guard stopping rule is an open item.
# - With `seed = :product` a warm start's guard columns are the next `guard` product states by energy (random with
#   `:random`), and the product seed is perturbed like X0. Warm-start columns are perturbed by a fixed pseudo-random
#   vector of norm sqrt(eps) times the column's norm, so exact eigenvector seeds do not present a zero residual.
# - With guards a warm start saves applies of H (n_matvec) more than iterations, since once the seeded columns lock
#   each remaining iteration applies H to a few active columns.
# - A failed warm start is retried once from a random block with a warning, and a failure on the perturbed product
#   seed the same way, logged at debug level only.
"""
    LOBPCG(; tol=1e-8, maxiter=1000, preconditioner=:ritz, eta=0.01, guard=4, seed=:product, on=Array, callback=nothing)

Block iterative solver, a wrapper of the JuliaMolSim LOBPCG eigensolver (LOBPCGEigensolver.jl). The operator
dimension must satisfy `N ≥ 3m + 5`, and smaller problems call for `Dense()`. See [Solvers](../manual/solvers.md).

- `tol` is the convergence threshold on each residual norm `‖H v − λ v‖` of a unit vector, in the Hamiltonian's
  energy units. Pairs not converged within `maxiter` iterations raise an error naming the unconverged count and the
  largest residual.
- `preconditioner` is `:ritz` (adaptive per-Ritz Jacobi, `1 / hypot(D − θ_j, eta)` with `D` the diagonal of `H`),
  `:jacobi` (fixed shifted Jacobi, `1 / (D − σ)` with `σ = minimum(D) − 1`) or `:none`.
- `eta` is the regularization of `:ritz`, in the Hamiltonian's energy units. The default suits GHz and must be set
  for other energy scales.
- `guard` is the number of extra columns appended to the block, which converge with the rest and are then dropped.
  They make a missed lower state unlikely but are no guarantee, and `guard=0` drops that protection. The guard
  shrinks so the block fits `N ≥ 3(m + guard) + 5`, and a guard still unconverged at `maxiter` gives a warning.
- `seed=:product` starts the block from [`product_seed`](@ref KronFreeCircuits.product_seed), the lowest product
  states of the separable part, and `:random` from a random block. A previous solution's vectors (`X0`, from the
  `previous` of [`materialize`](@ref)) win for the first `m` columns.
- `on` is the array storage the block lives on (`Array`, or a device array type).
- `callback` is `nothing` or a function called with the solver's per-iteration `info` named tuple. Its return value
  is ignored, and an exception it throws propagates unchanged.

A warm-start block on which the eigensolver fails is replaced once by a random block, with a warning.
"""
struct LOBPCG <: Solver
    tol::Float64
    maxiter::Int
    preconditioner::Symbol
    eta::Float64
    guard::Int
    seed::Symbol
    on::Any
    callback::Any
    function LOBPCG(tol::Real, maxiter::Integer, preconditioner::Symbol, eta::Real, guard::Integer, seed::Symbol, on, callback)
        tol > 0 && isfinite(tol) || throw(ArgumentError("LOBPCG: tol must be positive and finite, got $tol"))
        maxiter >= 1 || throw(ArgumentError("LOBPCG: maxiter must be at least 1, got $maxiter"))
        preconditioner in (:ritz, :jacobi, :none) ||
            throw(ArgumentError("LOBPCG: preconditioner must be :ritz, :jacobi or :none, got :$preconditioner"))
        eta > 0 && isfinite(eta) || throw(ArgumentError("LOBPCG: eta must be positive and finite, got $eta"))
        guard >= 0 || throw(ArgumentError("LOBPCG: guard must be nonnegative, got $guard"))
        seed in (:product, :random) || throw(ArgumentError("LOBPCG: seed must be :product or :random, got $(repr(seed))"))
        return new(tol, maxiter, preconditioner, eta, guard, seed, on, callback)
    end
end
LOBPCG(; tol=1e-8, maxiter=1000, preconditioner=:ritz, eta=0.01, guard=4, seed=:product, on=Array, callback=nothing) =
    LOBPCG(tol, maxiter, preconditioner, eta, guard, seed, on, callback)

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

# The largest `degree` a ChebyshevFilter accepts.
const _MAX_DEGREE = 10_000

# The default number of Krylov cycles (the `krylov` option). A second cycle pays when the product seed places the
# first filter poorly (three-mode Fock leaf, 4 filter steps after one cycle against none after two).
const _KRYLOV_CYCLES = 2

# ChebyshevFilter, notes for developers. The algorithm is src/chebyshev.jl and its checks src/chebyshev_checks.jl,
# whose comments give the degree cap, the cut and the seed admixture in full.
# - Iteration. The unlocked columns of a block of nb = m + extra columns (capped at the dimension) are filtered by the
#   degree-d Chebyshev polynomial of the first kind on [λ_cut, λ_max] mapped to [−1, 1], then orthonormalized, then
#   Rayleigh–Ritz. λ_cut is the largest Ritz value θ_nb of the block (initially of the seed), so every block direction
#   is amplified, the lowest m the most, and the extra columns set the rate. Residuals fall by about cosh(d acosh|x|)
#   per iteration, x the image of the m-th lowest Ritz value on the interval mapped to [−1, 1].
# - Locking and stopping. Columns lock in order from the bottom once their Rayleigh–Ritz residual is below tol/2, below
#   twice the floor 10 eps·‖H‖, or stalled below 100 times the floor (less than halved by a filter that promised a
#   factor of about 10). Block vectors carry rounding of a few eps along the top of the spectrum, which grows with the
#   grid, hence the last two rules. The solve stops when the lowest m + g are locked, g = min(extra − 1, 4) guards, and
#   no unlocked Ritz value lies below the m-th locked energy. Nothing locks before the first filter (unless nb = N),
#   since a seed spanning an invariant subspace has zero residuals however far it lies from the lowest states. The
#   lowest m locked pairs are accepted at tol with a fresh residual.
# - Polishing. Pairs above the threshold get up to three rounds of a short filter with its cut far above the block,
#   which removes that rounding, then Rayleigh–Ritz. The second and third rounds first repeat the last filter of the
#   solve on the wanted columns, for what a column locked on a stalled residual still lacks.
# - Degree. The applied degree is lowered so the filter amplifies the lowest Ritz value at most 1/√eps over λ_cut,
#   past which the upper columns fall below the resolution of the Gram-based orthogonalization. A weak filter (λ_max
#   far above λ_cut, as in a large charge basis) allows a high degree. The maxiter error says when the last filter's
#   d acosh|x| was below 2.
# - Guards. The top column sets λ_cut and sits at the cut, where the filter does not converge it, so it is no guard,
#   hence extra ≥ 2. A guard is waived only while the last filter's log-gain at its Ritz value is below 0.1 times the
#   log-gain at the m-th lowest Ritz value, so a deep ground state cannot waive the guards of the states above it. A
#   guard near-degenerate with the top column gains about nothing and would never lock, and under a filter weak
#   everywhere every guard is waited for. When guards are what remains unconverged at maxiter, the error advises
#   raising extra or maxiter.
# - Rescaling. Every rescale_every steps the pair (T_{k−1}, T_k) is divided column-wise by the norm of T_k. The
#   recurrence is linear, so only column scales change.
# - ortho. SVQB (Stathopoulos and Wu 2002) uses the eigendecomposition of the unit-diagonal Gram matrix, drops
#   directions below 1e-12 times the largest eigenvalue and refills them with random vectors. CholeskyQR2 (Fukaya et
#   al. 2014) is cheaper and orthonormal to working precision while the block's condition number stays below about
#   1/√eps. A pass whose factorization fails, or whose factor has a diagonal ratio above 0.1/√eps, goes to SVQB.
# - Completeness. A lower state outside the seed span is found only if the filter lifts its admixture of about
#   1e-2/√N to O(1) before the m wanted and the guard columns lock, so it is missed below an overlap of about
#   1e-2 G^(−k), G ≈ 1/√eps the capped gain and k the iterations to lock. The defaults were tested against
#   invariant-seed traps, weak filters, crossing sweeps, degenerate blocks and deep references without a wrong
#   result, which is evidence, not proof.
# - Krylov cycles. With `seed=:product`, nb ≥ 32 and an operator at least 4 times the Krylov dimension, up to `krylov`
#   cycles run before the filter iterations. A cycle takes a start block of 16 to 32 random combinations of the
#   current Ritz vectors, builds an orthonormal basis of the block Krylov space of p(H) about 1.5 times the unlocked
#   columns wide, and replaces the unlocked columns by Rayleigh–Ritz with H. It counts as one iteration and locks by
#   the same rule. Its Krylov space holds at most as many copies of a degenerate level as its start block has
#   columns, which three checks cover. A cycle with a wanted Ritz value above the one it would replace is rejected,
#   and filter iterations take over. A converged energy above the product seed's Ritz value of the same index, an
#   upper bound, restarts with filter iterations alone. A level with as many copies as the start block, or more,
#   within 10 max(tol, floor) among the lowest m is tested by projecting the start block of a solve without cycles
#   against the converged columns and filtering it once, and the solve restarts if one of its Ritz values lies below
#   the m-th energy. A restart continues the iteration count against maxiter. Product states that span an invariant
#   subspace start with filter iterations and run cycles only after three have not finished. The start blocks come
#   from a fixed generator. The cycles hold two more blocks of about 1.5 nb columns, released when they end.
# - Performance. A leaf stored as fused global bands (no dense factor, at most 64 flat-index offsets) applies each
#   recurrence step C = (2/e)(H B − c B) − A in one pass, one kernel on a device and a host loop of at most 4 threads,
#   since the step is memory-bound. Other operators apply H and update the recurrence in two passes.
"""
    ChebyshevFilter(; tol=1e-8, degree=2000, extra=40, maxiter=50, rescale_every=20, ortho=:cholqr,
                    bound=:gershgorin, seed=:product, on=Array, callback=nothing, krylov=2)

Block leaf solver using Chebyshev-filtered subspace iteration (Zhou–Saad ChFSI) on the package operator, on the host
or a device. Each iteration filters a block of `m + extra` columns with a Chebyshev polynomial that damps the upper
part of the spectrum, then orthonormalizes it and performs Rayleigh–Ritz. By default a few block Krylov cycles start
the solve. Results are host arrays. See [Solvers](../manual/solvers.md).

- `tol` is the acceptance threshold on each true residual norm `‖H v − E v‖` of a unit vector, in the Hamiltonian's
  energy units. When it lies below the roundoff floor `10 eps·‖H‖`, the floor is the threshold instead, as for
  [`ShiftInvert`](@ref).
- `degree ∈ 1:10000` is the largest polynomial degree per iteration. Each iteration lowers it as far as the block's
  conditioning requires, so the default filters as hard as the block allows.
- `extra ≥ 2` sets the columns beyond `m`. They set the convergence rate and absorb near-degenerate states, and up to
  four of them are guards that must converge before the iteration stops. A small `extra` can take many more
  iterations.
- `maxiter` bounds the iterations. Running out raises an error naming the converged count and the applied degree.
- `rescale_every` sets how often the recurrence is rescaled against overflow.
- `ortho` is `:cholqr` (CholeskyQR2, the default) or `:svqb`, each with two passes. A `:cholqr` pass that fails hands
  its block to SVQB.
- `bound` is the upper end `λ_max` of the filtered interval. `:gershgorin` uses
  [`gershgorin_bound`](@ref KronFreeCircuits.gershgorin_bound), a rigorous bound, and a finite number is used as given.
  A number below the largest eigenvalue is detected and raises an error naming the bound.
- `seed=:product` starts from [`product_seed`](@ref KronFreeCircuits.product_seed), the lowest product states of the
  separable part, plus a fixed random admixture of relative size `1e-2` per column, and `:random` starts from a random
  block. An operator with an axis above 2000 states has no product seed and starts from a random block.
- `on` is the array storage the block lives on (`Array`, or a device array type).
- `callback` is `nothing` or a function called once per iteration, after locking, with the named tuple
  `(; iteration, λ, residuals, n_locked, λ_cut, λ_max, degree)` of host copies. `λ_cut` and `degree` are those of the
  last filter, or `NaN` and `0` before the first, and the residuals at iteration 0 are `Inf` when a Krylov cycle comes
  first. Its return value is ignored.
- `krylov` is the largest number of block Krylov cycles that start a solve from the `:product` seed, each counted as
  one iteration. `krylov=0` runs the filter iterations alone. A node with `solver=Auto()` uses the default, so give a
  leaf `solver=ChebyshevFilter(krylov=0)` to turn them off there. A small block or operator, and `seed=:random`, run
  no cycles. A solve that starts again after a failed check keeps counting its iterations against `maxiter`.

The random parts come from a fixed generator, so a default solve is repeatable and leaves the global one alone.

!!! warning
    There is no completeness certificate. A lower state outside the seed's span is found only through the random
    admixture and the guard columns, and a solve can miss it with passing residuals. This is likelier with a weak
    filter (a low `degree`, or a spectral bound far above the block), a loose `tol` or a small `extra`. Keep
    `tol ≤ 1e-6` and the default or a larger `extra`, and use `ShiftInvert()` (certified) or `Dense()` when
    completeness matters.

# References

- Y. Zhou, Y. Saad, M. L. Tiago and J. R. Chelikowsky, "Self-consistent-field calculations using
  Chebyshev-filtered subspace iteration", J. Comput. Phys. 219, 172–184 (2006),
  [doi:10.1016/j.jcp.2006.03.017](https://doi.org/10.1016/j.jcp.2006.03.017). The filtered subspace iteration.
- Y. Zhou and Y. Saad, "A Chebyshev–Davidson algorithm for large symmetric eigenproblems", SIAM J. Matrix
  Anal. Appl. 29, 954–971 (2007), [doi:10.1137/050630404](https://doi.org/10.1137/050630404). The scaled
  three-term recurrence on the interval mapped to `[−1, 1]`.
- A. Stathopoulos and K. Wu, "A block orthogonalization procedure with constant synchronization
  requirements", SIAM J. Sci. Comput. 23, 2165–2182 (2002),
  [doi:10.1137/S1064827500370883](https://doi.org/10.1137/S1064827500370883). SVQB and Cholesky-QR.
- T. Fukaya, Y. Nakatsukasa, Y. Yanagisawa and Y. Yamamoto, "CholeskyQR2: a simple and communication-avoiding
  algorithm for computing a tall-skinny QR factorization on a large-scale parallel system", ScalA 2014, 31–38,
  [doi:10.1109/ScalA.2014.11](https://doi.org/10.1109/ScalA.2014.11). Two Cholesky-QR passes.
- J. Winkelmann, P. Springer and E. Di Napoli, "ChASE: Chebyshev accelerated subspace iteration eigensolver
  for sequences of Hermitian eigenvalue problems", ACM Trans. Math. Softw. 45(2), 21 (2019),
  [doi:10.1145/3313828](https://doi.org/10.1145/3313828). A related ChFSI implementation with locking.
"""
struct ChebyshevFilter <: Solver
    tol::Float64
    degree::Int
    extra::Int
    maxiter::Int
    rescale_every::Int
    ortho::Symbol
    bound::Union{Symbol,Float64}
    seed::Symbol
    on::Any
    callback::Any
    krylov::Int
    function ChebyshevFilter(tol::Real, degree::Integer, extra::Integer, maxiter::Integer, rescale_every::Integer,
                             ortho::Symbol, bound::Union{Symbol,Real}, seed::Symbol, on, callback, krylov::Integer=_KRYLOV_CYCLES)
        _check_chebyshev_options(tol, degree, extra, maxiter, rescale_every, ortho, bound, seed, krylov)   # chebyshev_checks.jl
        return new(tol, degree, extra, maxiter, rescale_every, ortho, bound isa Real ? Float64(bound) : bound, seed, on, callback, krylov)
    end
end
ChebyshevFilter(; tol=1e-8, degree=2000, extra=40, maxiter=50, rescale_every=20, ortho=:cholqr, bound=:gershgorin,
                seed=:product, on=Array, callback=nothing, krylov=_KRYLOV_CYCLES) =
    ChebyshevFilter(tol, degree, extra, maxiter, rescale_every, ortho, bound, seed, on, callback, krylov)

# Auto, notes for developers. `dense_cutoff = 1000` is the most conservative crossover between Dense and the
# iterative solvers measured on a transmon leaf and on the other leaf shapes. A single-mode leaf takes ShiftInvert
# because its matrix is banded, so the shifted factorization is cheap, and it comes with an inertia certificate.
"""
    Auto(; dense_cutoff=1000, on=Array)

The default solver of every [`Node`](@ref). It picks a solver for the node at materialization, from the node's kind,
product dimension and storage.

- `Dense()` when the product dimension `N` is at most `dense_cutoff`, or when `0 < compute` and `N < 3 compute + 5`,
  where the block solvers are unreliable (a node whose children kept their states by an energy window can be small
  without notice).
- Otherwise, at a single-mode leaf (one basis child), `ShiftInvert()` on the host, whatever `on` is. The parent copies
  the kept result onto its own storage.
- Otherwise, at a coupled leaf (two or more basis children), `ChebyshevFilter(on=on)`, on the host or a device. Pass
  `ShiftInvert()` explicitly on the CPU when the inertia certificate matters, or on a fine phase grid where
  Chebyshev's residuals stall.
- Otherwise, at a branch, `LOBPCG(preconditioner=:ritz, seed=:product, on=on)`.

The resolved solvers take their default settings, and an explicit solver always wins. `compute == 0` (all
eigenpairs) is valid only for a node that resolves to `Dense`, and otherwise `materialize` raises an `ArgumentError`
naming the resolved solver. Any `Dense` that runs above 10 000 states warns, explicit or resolved (e.g.
`Auto(dense_cutoff=20000)` on a 15 000-state node). See [Solvers](../manual/solvers.md).
"""
struct Auto <: Solver
    dense_cutoff::Int
    on::Any
    function Auto(dense_cutoff::Integer, on)
        dense_cutoff >= 0 || throw(ArgumentError("Auto: dense_cutoff must be nonnegative, got $dense_cutoff"))
        return new(dense_cutoff, on)
    end
end
Auto(; dense_cutoff=1000, on=Array) = Auto(dense_cutoff, on)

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

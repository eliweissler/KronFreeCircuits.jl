abstract type Solver end

"Full dense diagonalization."
struct Dense <: Solver end

"""
    Lanczos(; tol=1e-10, krylovdim=0, maxiter=1000, verbosity=0, on=Array)

Iterative solver. `krylovdim == 0` lets the solver choose.
`maxiter` bounds the restarts (grid Hamiltonians are stiff, and a 9k-dimensional zero-pi leaf needs several hundred) and `verbosity` is passed to KrylovKit (0 is silent).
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

"""
    LOBPCG(; tol=1e-8, maxiter=1000, preconditioner=:ritz, eta=0.01, guard=4, seed=:product, on=Array, callback=nothing)

Block iterative solver. It wraps the JuliaMolSim LOBPCG eigensolver (LOBPCGEigensolver.jl) and
uses only its public interface.

- `tol` is the convergence threshold on each residual norm `‖H v − λ v‖` of a unit vector, in the
  Hamiltonian's energy units, and `maxiter` bounds the iterations. Pairs that have not converged
  within `maxiter` raise an error naming the unconverged count and the largest residual. They
  are never returned silently and never retried.
- `preconditioner` is `:ritz`, `:jacobi` or `:none`. `:ritz` is adaptive per-Ritz Jacobi, which divides
  column `j` of the residual by `hypot(D − θ_j, eta)`, with `D` the diagonal of `H` and `θ_j` the column's
  latest Ritz value. `:jacobi` is fixed shifted Jacobi, `1 / (D − σ)` with `σ = minimum(D) − 1`.
- `eta` is the regularization of `:ritz`, in the Hamiltonian's energy units. The default is taken
  from the audit fixture (GHz) and must be set for other energy scales.
- `guard` sets the extra columns appended to every block (cold or warm start, random with `seed=:random`, product states with `:product`).
  They are extra states. They converge with the rest of the block (a guard still unconverged when `maxiter` runs
  out gives a warning) and are then discarded, and the lowest `m` pairs of the
  sorted block are returned. Guards make exact excited-state seeds and sector-confined seeds
  recoverable in practice, but they are not a completeness guarantee. The guard shrinks so that the
  block fits `N ≥ 3(m + guard) + 5`. On a stiff grid leaf the guard columns can set the
  iteration count and emit the guard warning even on a warm start. `guard=0` avoids this for warm leaf sweeps at the documented completeness cost.
  A guard stopping rule is an open item.
- `seed=:product` starts the whole block of `m + guard` columns from
  [`product_seed`](@ref KronFreeCircuits.product_seed) (the lowest product states of the separable part, no
  random columns), and `:random` starts from a random block. The product seed is perturbed like `X0` (below). A previous
  solution's vectors (`X0`) win over either for the first `m` columns. With `:product` a warm start's guard
  columns are the next `guard` product states by energy (random with `:random`). The cold retry after a failed
  warm start is always random.
- `on` is the array storage the block lives on (`Array`, or a device array type).
- `callback` is `nothing` or a function called with the solver's per-iteration `info` named tuple.
  Its return value is ignored, and an exception it throws propagates unchanged.

The operator dimension must satisfy `N ≥ 3m + 5`. Smaller problems call for `Dense()`.
With guards, a warm start reduces the work in `H` columns (`n_matvec`) rather than necessarily the
iteration count. The guard columns converge alongside the seeded columns, but once the
seeded columns lock, each remaining iteration applies `H` to only a few active columns.
Warm-start columns are perturbed by a vector of norm `sqrt(eps)` times the column's norm (a
fixed pseudo-random direction) so exact eigenvector seeds do not present an exactly zero residual. A warm-start block on which
the eigensolver still fails is replaced once by a random block, with a warning. A failure on the (perturbed) product-state seed is retried the same way, logged at debug level only.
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

"""
    ShiftInvert(; tol=1e-8, shift=:auto, shift_margin=5.0, inner_tol=1e-13, krylovdim=0, maxiter=100,
                certify=:auto, maxnnz=10^8)

Leaf solver on the CPU. It solves LinearSolve.jl's `EigenvalueProblem` with the `KrylovKitEigen` backend (KrylovKit
Lanczos) on `(H − σI)⁻¹`, with `H − σI` factored once from the assembled sparse matrix `sparse(H; maxnnz)`.
Arithmetic follows the operator's element type, real when `eltype(H) <: Real` and complex otherwise. Around the
Lanczos call it places the shift, polishes the pairs, checks every true residual and certifies the count of the
lowest states.

- `tol` is the acceptance threshold on each true residual norm `‖H v − E v‖` of a unit vector, in the
  Hamiltonian's energy units, computed with the package operator. A pair above it raises an error
  naming the worst residual, so pairs are never returned unvalidated. When `tol` lies below what double
  precision can deliver, the threshold is the roundoff floor `10 eps·‖H‖` instead, with `‖H‖` taken as the
  larger of `gershgorin_bound(H)` and the lowest energy's magnitude. A debug message reports a pair
  accepted there. `ChebyshevFilter` shares this rule. A backward-stable
  solve, `Dense` included, leaves residuals of a few `eps·‖H‖`, and `‖H‖` grows like `1/h²` on a phase
  grid and like `ncut²` in a charge basis (7e5 on a 4000-point fluxonium grid, 1.6e7 at `ChargeBasis(2000)`
  with `E_C = 1`).
- `shift=:auto` puts `σ = E_min − shift_margin` below `E_min`, so `H − σI` is positive definite and
  is factored by sparse Cholesky. On a leaf built by `materialize`, `E_min` is a lower bound on the
  lowest eigenvalue, the minimum of the charge polynomial plus the classical minimum of the
  potential (its Gershgorin bound), about one zero-point energy below the ground state. On an
  operator built directly it is the Ritz value of one unrestarted 30-step Lanczos run, which never
  lies below the lowest eigenvalue but can lie far above it on a stiff leaf. When the Cholesky fails
  it is retried at `E_min − shift_margin·4^r` for `r = 1, 2, …` down to the Gershgorin lower bound of
  `H` minus `shift_margin`, where it always succeeds (a debug message names the shift that worked).
  Only a numerical breakdown of every Cholesky makes the solve fall back to LU, with a warning.
  A number is used as `σ` itself. `H − σI` is factored by Cholesky when it is positive definite and
  by LU otherwise (an interior shift), and the `m` eigenvalues nearest `σ` are returned.
- `shift_margin` is the distance of the automatic shift below the estimate, in the Hamiltonian's
  energy units, and the base of the retry shifts above. The default is taken from the zero-pi
  fixtures (GHz) and must be set for other energy scales.
- `inner_tol`, `krylovdim` and `maxiter` are KrylovKit's tolerance on the inverted operator (not the
  acceptance criterion), Krylov dimension (`0` lets the solver choose `2m + 10`) and restart bound.
  The converged pairs are then polished by one step of block inverse iteration with the same
  factorization and Rayleigh–Ritz with `H`. A Lanczos pair stops with Krylov residual `r` just under
  `inner_tol`, and `H v − E v = −(E − σ)(H − σ) r`, so components of `r` on high-lying states reach the
  true residual magnified by up to `|E − σ|·‖H‖` (up to 1e-5 on 8000-state leaves, with the vectors
  accurate to 1e-11). The polishing step damps them to the roundoff floor, at about 3 % of the solve time.
- `certify` counts the eigenvalues below a cut `τ` in the first gap above the `m`-th computed energy
  (wider than `2·tol`, so a degenerate level is never cut) by the inertia of an `LDLᵀ` factorization of
  `H − τI`, and requires the count to equal the number of computed energies below `τ` (a completeness
  certificate). A mismatch raises. `:auto` (the default) certifies whenever the lowest `m` are sought. That is the
  case when `σ` lies below the spectrum (Cholesky), automatic or explicit, and with the automatic shift also on its
  LU fallback. An explicit interior shift returns the states nearest `σ` and is not certified. `true` certifies
  always (an interior shift then raises unless the states nearest `σ` are the lowest).
  Single-vector Lanczos resolves one copy of an exactly degenerate level per Krylov space, so it can
  return a 4-fold ground level as two copies, with passing residuals. The certificate detects the
  shortfall and raises, and `Dense()` or `ChebyshevFilter()` (a block method) is the solver for such a leaf. A
  degenerate level straddling `E_m` leaves no gap to cut in and also raises. The certificate costs one more
  Lanczos pair and one `LDLᵀ` factorization (two if the first breaks down), a few milliseconds on a single-mode
  leaf. `certify=false` runs no completeness check, so a degenerate level may be undercounted silently.
- `maxnnz` is the nonzero cap of `sparse(H)`. A larger operator is refused before assembly.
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

"""
    ChebyshevFilter(; tol=1e-8, degree=2000, extra=40, maxiter=50, rescale_every=20, ortho=:cholqr,
                    bound=:gershgorin, seed=:product, on=Array, callback=nothing, krylov=2)

Block leaf solver using Chebyshev-filtered subspace iteration (Zhou–Saad ChFSI) on
the package operator, on the host or a device. Each iteration applies to the unlocked columns of a
block of `nb = m + extra` columns (capped at the dimension) the degree-`degree` Chebyshev polynomial
of the first kind on the unwanted interval `[λ_cut, λ_max]` mapped to `[−1, 1]`, which damps that
interval and amplifies everything below it, then orthonormalizes and performs Rayleigh–Ritz.

- `tol` is the acceptance threshold on each true residual norm `‖H v − E v‖` of a unit vector, in the
  Hamiltonian's energy units, computed with the package operator. Columns lock (stop being filtered)
  in order from the bottom of the block once their Rayleigh–Ritz residual is below `tol / 2`. The
  iteration stops when the lowest `m + g` are locked (`g ≤ min(extra − 1, 4)` counted guard columns) and no
  unlocked Ritz value lies below the `m`-th locked energy. The returned pairs are the lowest `m` of all
  locked columns, accepted at `tol` with a fresh residual from a new application of the operator.
  Acceptance follows the rule of `ShiftInvert`, the alternative for the same node. When `tol` lies below
  the roundoff floor `10 eps·‖H‖`, the floor is the threshold instead. A block vector carries rounding of a few eps
  along the top of the spectrum, which alone gives residuals of several eps·‖H‖ and grows with the grid (about 1,
  4.5, 9 and 20 eps·‖H‖ at 1000 to 16000 points of the fluxonium grid). So columns also lock below twice the floor,
  or once their residual stalls below `100` times it (less than halved by a filter that promised a factor of about
  10). Before acceptance, pairs above the threshold are polished by up to three rounds. A round is a short
  filter with its cut far above the block, which removes that rounding, then Rayleigh–Ritz on the block. The second
  and third rounds first repeat the last filter of the solve on the wanted columns, for what a column locked on a
  stalled residual still lacks (0.5 eps·‖H‖ on the 16000-point grid, below LAPACK's 5).
  No column locks, and the iteration does not stop, before the first filter application (unless the
  block spans the whole space, `nb = N`). The seed's own Rayleigh–Ritz is never accepted, since a seed
  spanning an invariant subspace has zero residuals there however far it lies from the lowest states.
- `degree ∈ 1:10000` is the largest polynomial degree, i.e. block applies per iteration. An iteration lowers it
  so that the filter amplifies the lowest Ritz value of the block at most `1/√eps` over `λ_cut`
  (beyond that the upper columns of the block fall below the resolution of the Gram-based
  orthogonalization), so at the default `2000` every iteration filters as hard as the block allows. On a narrow
  spectrum the cap binds hard (the three-oscillator test runs at degree 14). On a grid leaf it binds near 80 (the
  zero-pi leaves). On a weak filter (`λ_max` far above `λ_cut`, as in a large charge basis) it allows a high degree,
  about 1600 on the 7999-state transmon leaf at `m = 6`, which converges in 6 iterations. The residuals fall by
  about `cosh(degree · acosh|x|)` per iteration, `x` the image of the `m`-th lowest Ritz value on the filter interval
  mapped to `[−1, 1]`, and a degree below the cap converges more slowly (that leaf took 50 iterations at degree 100,
  1.7 per iteration). The applied degree is reported to `callback` and in the `maxiter` error, which says so when
  the last filter's `degree · acosh|x|` was below 2 (under about 3.8 per iteration).
- `extra ≥ 2` sets the columns beyond `m`, which set the convergence rate and absorb near-degenerate states.
  At least two are needed so at least one column serves as a convergence guard, since the top column sets the filter cut.
  Up to four of them double as guards that must converge before the iteration stops, as in `LOBPCG`.
  Their number is `g = min(extra − 1, 4)`, one fewer than `extra` because the top column sets `λ_cut` and sits at the
  cut, where the filter does not converge it. Hence `extra ≥ 2`. With `extra = 1` there is no guard, and
  a lower state outside the seed span can be missed with passing residuals. A guard is waived only
  while the last filter's log-gain at its Ritz value (`degree · acosh|x|`, `x` its image on the filter
  interval mapped to `[−1, 1]`) is below `0.1` times the log-gain at the `m`-th lowest Ritz value, the
  highest wanted state (so a deep ground state cannot waive the guards protecting the states above it).
  A guard (near-)degenerate with the top column gains about nothing and would never lock, while under a filter
  that is weak everywhere (a spectral bound far above the block) every guard keeps a ratio near 1 and
  is waited for. Guards near the cut converge slowly, so a small `extra` can take many more
  iterations. When guards are what remains unconverged at `maxiter`, the error advises raising
  `extra` or `maxiter`.
- `maxiter` bounds the filter iterations. Running out raises an error naming the converged count.
- `rescale_every` sets how often the recurrence is rescaled. Every this many steps the pair `(T_{k−1}, T_k)` is divided column-wise
  by the norm of `T_k` (the recurrence is linear, so only column scales change), preventing overflow.
- `ortho` is `:cholqr` (the default) or `:svqb`, each with two passes. `:svqb` (Stathopoulos and Wu 2002) uses the
  eigendecomposition of the unit-diagonal Gram matrix, and directions with eigenvalue below `1e-12` times the largest are
  dropped and refilled with random vectors. `:cholqr` is CholeskyQR2 (Fukaya et al. 2014), a Cholesky factorization of the
  Gram matrix applied twice. It is cheaper than SVQB and orthonormal to working precision while the block's condition number
  stays below about `1/√eps`. A pass whose factorization fails, or whose factor has a diagonal ratio above `0.1/√eps`, hands
  that block to SVQB instead. On the coupled zero-pi leaf `:cholqr` took 2.63 s on an RTX A4500 against 2.82 s for `:svqb`,
  and 7.96 s against 8.1 s on 8 CPU threads, with the same accuracy.
- `bound` is the upper end `λ_max` of the filtered interval. `:gershgorin` uses
  [`gershgorin_bound`](@ref KronFreeCircuits.gershgorin_bound), a rigorous bound, and a finite number is used as given. A
  number below the true largest eigenvalue amplifies the top of the spectrum. This is detected (a
  Ritz value above the bound, or a non-finite block) and raises an error naming the bound.
- `seed=:product` starts from [`product_seed`](@ref KronFreeCircuits.product_seed) (the lowest product states of the
  separable part) plus a fixed random admixture of relative size `1e-2` per column, and `:random` starts from a
  random block. The product seed diagonalizes each axis densely, so on an operator with an axis above 2000 states
  (a single-mode leaf on a fine grid, where that axis is the whole problem) `:product` starts from a random block. The admixture matters when the product states span an exactly invariant subspace that
  misses a lower state (a coupling acting only among higher product states). The filter's gain per
  iteration is capped near `1/√eps`, so a component of size `1e-2` along that state dominates a
  column within the first iteration or two, where a `√eps` one (`LOBPCG`'s perturbation) would not.
- `on` is the array storage the block lives on (`Array`, or a device array type).
- `callback` is `nothing` or a function called once per iteration, after locking, with the named
  tuple `(; iteration, λ, residuals, n_locked, λ_cut, λ_max, degree)` of host copies. `λ_cut` and
  `degree` are those of the last filter, or `NaN` and `0` before the first. Its return value is ignored.
- `krylov` is the largest number of block Krylov cycles that start a solve from the `:product` seed (see the Krylov
  cycles section below). `krylov=0` turns the cycles off, and the solve then runs the filter iterations alone. A node
  with `solver=Auto()` uses the default, so give a leaf `solver=ChebyshevFilter(krylov=0)` to turn them off there.

`λ_cut` is the largest Ritz value `θ_nb` of the current block (initially of the seed's Rayleigh–Ritz).
Every block direction is amplified, the lowest `m` the most, so the extra columns set the rate.
Results are host arrays.

There is no completeness certificate. A lower state outside the seed's span is found only through the
random admixture (or the random seed) and the guard columns. It is missed when its overlap with the
initial block is so small (below about `1e-2 · G^(−k)`, with `G ≈ 1/√eps` the capped gain per iteration
and `k` the iterations the lowest `m + g` columns take to lock) that it has not surfaced in a column
by then, and the stop rule then accepts the lowest states found. `ShiftInvert()` (inertia certificate,
on by default with the automatic shift) is the certified path.

The defaults (`seed=:product, extra=40, degree=2000, tol=1e-8`) were tested against invariant-seed traps,
weak filters, crossing sweeps, degenerate blocks and deep references without a wrong result, but this is
tested, not proven. The stop is residual-based, so a state outside the product-seed span is found only if
the filter lifts its admixture of about `1e-2/√N` to `O(1)` before the `m` wanted and up to 4 guard
columns lock. This can fail silently with a weak filter (a low `degree`, or a spectral bound far above the
block) combined with a loose `tol`, or at a small `extra`. Use `tol ≤ 1e-6` and the default or a larger
`extra`, and `ShiftInvert()` (certified) or `Dense()` when completeness matters.

# Krylov cycles

With the default `seed=:product`, a block of at least 32 columns and an operator of at least 4 times the Krylov
dimension below, the solve starts
with up to two block Krylov cycles and finishes with the filter iterations described above. A cycle takes a start
block of 16 to 32 columns, random combinations of the current Ritz vectors, and builds an orthonormal basis of the
block Krylov space of the filtered operator `p(H)`, about `1.5` times the unlocked columns wide. Every new block is
the filtered image of the previous one, orthogonalized against the locked columns and all earlier blocks. Rayleigh–Ritz
with `H` on that basis then replaces the unlocked columns. A cycle counts as one iteration for `maxiter` and the
`callback`, and its columns lock by the same residual rule, with the same guards. The stall rule applies after filter
iterations only. The first cycle starts from the product states as they stand, with the random admixture added to its
start block, so the callback's residuals at iteration 0 are `Inf`. A cycle needs far fewer filter applications than
filter iterations on the whole block. On the A4500 the coupled zero-pi leaf at `m = 300` went from 111962 column
applies to about 40000 and from 2.95 s to 0.66 s.

A cycle restarts from fewer columns than the block holds, so under a weak filter its space can be worse than the
block it would replace. A cycle is therefore rejected when one of its wanted Ritz values lies above the one it would
replace. After a rejected first cycle the solve starts again with filter iterations alone, and after a rejected later
cycle it continues with filter iterations.

A Krylov space holds at most as many copies of a degenerate level as its start block has columns. The solve
therefore checks the converged energies in two steps. If one lies above the product seed's Ritz value of the same
index, an upper bound on that eigenvalue, the solve starts again with filter iterations alone, which keep every
column of the seed. If as many of them as the start block has columns (16 to 32) or more cluster within
`10 max(tol, floor)` starting among the lowest `m`, the level is tested for completeness. The start block of a solve
without cycles is projected against the converged columns and filtered once, and Rayleigh–Ritz on it gives upper
bounds on the eigenvalues outside the converged columns. The solve starts again only if one of them lies below the
`m`-th energy. A complete wide level therefore costs one more filter pass on the block and no second solve.

A solve that starts again counts on. The callback's iteration numbers continue, with the next number given to the
start block of the second attempt, `maxiter` bounds both attempts together, and the work blocks and the operator
copy are used again. A `seed=:random` solve, a small block, a small operator and a single-mode leaf above 2000
states (which has no product seed) run the filter iterations alone, as does `krylov=0`. A solve whose
product states span an invariant subspace (uncoupled modes, a single mode, a diagonal operator) starts with filter
iterations too, since the seed is the solution already and a filter iteration or two confirm it. Its cycles run only
when three filter iterations have not finished the solve (a state hidden from the seed). The start blocks of the
cycles come from a fixed random generator, so a default solve is repeatable and does not draw from the global one.
The cycles hold two more blocks of about `1.5 nb` columns on the solver's storage, released when the cycles end.

# Performance

A leaf operator stored as fused global bands (no dense factor, at most 64 flat-index offsets) applies each
recurrence step `C = (2/e)(H B − c B) − A` in one pass over the block, with one kernel on a device and a
threaded loop on the host. The host loop uses at most 4 threads, since the step is memory-bound and more threads
gain little (on the 8-core benchmark machine the coupled zero-pi leaf took 21.6, 12.2, 8.7 and 8.1 s on 1, 2, 4
and 8 threads). Other operators apply `H` and update the recurrence as two passes.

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
        _check_chebyshev_options(tol, degree, extra, maxiter, rescale_every, ortho, bound)
        seed in (:product, :random) || throw(ArgumentError("ChebyshevFilter: seed must be :product or :random, got $(repr(seed))"))
        krylov >= 0 || throw(ArgumentError("ChebyshevFilter: krylov must be at least 0, got $krylov"))
        return new(tol, degree, extra, maxiter, rescale_every, ortho, bound isa Real ? Float64(bound) : bound, seed, on, callback, krylov)
    end
end
ChebyshevFilter(; tol=1e-8, degree=2000, extra=40, maxiter=50, rescale_every=20, ortho=:cholqr, bound=:gershgorin,
                seed=:product, on=Array, callback=nothing, krylov=_KRYLOV_CYCLES) =
    ChebyshevFilter(tol, degree, extra, maxiter, rescale_every, ortho, bound, seed, on, callback, krylov)

# The option checks shared by `ChebyshevFilter` and `ChebyshevFilterEigen`.
function _check_chebyshev_options(tol, degree, extra, maxiter, rescale_every, ortho, bound)
    tol > 0 && isfinite(tol) || throw(ArgumentError("ChebyshevFilter: tol must be positive and finite, got $tol"))
    1 <= degree <= _MAX_DEGREE || throw(ArgumentError("ChebyshevFilter: degree must lie in 1:$_MAX_DEGREE, got $degree"))
    extra >= 2 || throw(ArgumentError("ChebyshevFilter: extra must be at least 2 so at least one column serves as a convergence " *
                                      "guard; the top column sets the filter cut and cannot be one, got $extra"))
    maxiter >= 1 || throw(ArgumentError("ChebyshevFilter: maxiter must be at least 1, got $maxiter"))
    rescale_every >= 1 || throw(ArgumentError("ChebyshevFilter: rescale_every must be at least 1, got $rescale_every"))
    ortho in (:svqb, :cholqr) || throw(ArgumentError("ChebyshevFilter: ortho must be :svqb or :cholqr, got $(repr(ortho))"))
    bound === :gershgorin || (bound isa Real && isfinite(bound)) ||
        throw(ArgumentError("ChebyshevFilter: bound must be :gershgorin or a finite number, got $(repr(bound))"))
    return nothing
end

"""
    Auto(; dense_cutoff=1000, on=Array)

The default solver of every [`Node`](@ref). It picks a solver for the node at materialization, from
the node's kind, product dimension and storage.

- `Dense()` when the product dimension `N` is at most `dense_cutoff`, or when `0 < compute` and `N < 3 compute + 5`,
  where the block solvers are unreliable (a node whose children kept their states by an energy window can be small
  without notice).
- Otherwise, at a single-mode leaf (one basis child), `ShiftInvert()` on the host, whatever `on` is. Its matrix is
  banded, so the shifted factorization takes milliseconds, and on fluxonium grids and transmon charge bases up to
  16 000 states it took 0.1 to 0.5 s with its inertia certificate, against 0.1 to 0.5 s for `ChebyshevFilter` on an
  A4500 GPU with no certificate. The parent copies the kept result onto its own storage.
- Otherwise, at a coupled leaf (two or more basis children), `ChebyshevFilter(on=on)`, on the host or a device. On the coupled
  zero-pi leaf (54 300 states, lowest 300) it took 8.1 s on 8 CPU threads against 22 s for `ShiftInvert()`. Pass
  `ShiftInvert()` explicitly on the CPU when the inertia certificate matters, or on a fine phase grid where
  Chebyshev's residuals stall (see [`ChebyshevFilter`](@ref)).
- Otherwise, at a branch, `LOBPCG(preconditioner=:ritz, seed=:product, on=on)`.

The resolved solvers take their default settings. For other settings, pass the solver explicitly
(an explicit solver always wins). `compute == 0` (all eigenpairs) is valid only for a node that
resolves to `Dense`, and otherwise `materialize` raises an `ArgumentError` naming the resolved solver.
`dense_cutoff = 1000` is the most conservative crossover measured on the benchmark machine. The iterative solvers win from about 700 to 1000 states on a transmon leaf and from 100 to 350 on the other shapes. The warning for a large `Dense` node (above
10 000 states) applies to any `Dense` that runs, explicit or resolved (e.g. `Auto(dense_cutoff=20000)`
on a 15 000-state node).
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

A hierarchical unit.
Each child is a `mode => basis` pair, another `Node`, or a [`GivenSystem`](@ref) (a pre-diagonalized
subsystem). A node's product basis has one axis per child.

- `solver` is `Auto()` (the default), `Dense()`, `Lanczos()`, `LOBPCG()`, `ShiftInvert()` (a leaf on the CPU) or `ChebyshevFilter()`.
  [`Auto`](@ref) resolves at materialization to `Dense()` up to 1000 product states (its `dense_cutoff`). Above that it picks
  `ShiftInvert()` on the host at a single-mode leaf, `ChebyshevFilter(on=on)` at a coupled leaf and `LOBPCG(preconditioner=:ritz, seed=:product, on=on)` at a branch. An `LOBPCG` node starts from the previous
  solution's kept vectors when `materialize` is given `previous` (see [`materialize`](@ref)).
- `compute` is how many of the lowest eigenpairs the solver returns. `0` means all (only valid with
  `Dense`, or with `Auto()` on a node that resolves to `Dense`). `Dense` builds the full matrix whatever `compute` is, and uses it only to return
  the lowest `compute` pairs.
- `keep` is the [`SelectionRule`](@ref) choosing the kept states among the computed ones.
- `phase` is the global-phase convention of the kept eigenvectors, `:positive_sector` or `:follow`.
  At a leaf (all children bases), `:positive_sector` makes the largest entry with all coordinates
  nonnegative real and positive. At a branch it makes each state's exact full-space amplitude at the joint
  peak of its dominant product component real and positive, computed from the children's stored peak amplitudes,
  so the children's phase conventions do not leak into it.
  It defaults to `:follow` when `keep` is a `follow` rule and to `:positive_sector` otherwise. An
  explicit `phase` always wins. `:follow` needs the previous materialization (`previous`). At the
  first point of a sweep, with none, `:positive_sector` is used.
- `ports` lists extra `(mode, port)` operators to form in this node's kept eigenbasis, beyond those
  its ancestors need (which are inferred).
- `arithmetic=:auto` (the default) runs the node in real arithmetic when its structure guarantees a
  real Hamiltonian at every θ (see the manual's "Real arithmetic" page), else complex.
  `:complex` forces complex arithmetic for this node and so for every ancestor.
  `:real` asserts the node test, and `materialize` throws an `ArgumentError` naming the first term whose
  conjugate image is missing when it fails.
  [`arithmetic`](@ref) reports the arithmetic a node was materialized in.
- `retain` sets whether the node keeps the eigenvectors of the states its solver computed but `keep` did not select (the `retained` field of `MaterializedNode`).
  `:always` retains them, `:never` stores only the computed energies, and `:auto` (the default) retains them except at a `Dense` node above 1000 product states.
  A `Dense` node that retains computes its full eigendecomposition whatever `compute` is, and still hands only the lowest `compute` pairs to `keep`.
  The full decomposition can rotate an exactly degenerate pair of kept states differently from the partial one.
  A `Dense` node that does not retain is re-diagonalized by the derivative pass of [`derivatives`](@ref).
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

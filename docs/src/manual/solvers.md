# Solvers

Each node has a solver.
The default, `Auto()`, picks one when the node is materialized, and an explicit solver always wins.
To write your own, see [Extending](@ref).

## Auto

`Auto(; dense_cutoff=1000, on=Array)` resolves to one of four solvers.

- `Dense()` for a node of at most `dense_cutoff` product states, or when `0 < compute` and the dimension is below `3 compute + 5`, where the block solvers are unreliable.
- `ShiftInvert()` for a larger single-mode leaf, always on the host. Its banded matrix factors in milliseconds, so it beats every device solver measured there.
- `ChebyshevFilter(on=on)` for a larger coupled leaf, on the host or a device.
- `LOBPCG(preconditioner=:ritz, seed=:product, on=on)` for a larger branch.

`compute = 0` (all eigenpairs) needs a node whose solver is, or resolves to, `Dense`.

The resolved solvers take their default settings, listed below.
For other settings, pass the solver explicitly.

| solver | default settings |
|:-------|:-----------------|
| `Dense()` | none |
| `ShiftInvert()` | `tol=1e-8`, `shift=:auto`, `shift_margin=5.0`, `inner_tol=1e-13`, `krylovdim=0`, `maxiter=100`, `certify=:auto`, `maxnnz=10^8` |
| `ChebyshevFilter()` | `tol=1e-8`, `degree=2000`, `extra=40`, `maxiter=50`, `rescale_every=20`, `ortho=:cholqr`, `bound=:gershgorin`, `seed=:product`, `krylov=2`, `on=Array` |
| `LOBPCG()` | `tol=1e-8`, `maxiter=1000`, `preconditioner=:ritz`, `eta=0.01`, `guard=4`, `seed=:product`, `on=Array` |
| `Lanczos()` | `tol=1e-10`, `krylovdim=0`, `maxiter=1000`, `on=Array` |

`tol` is a residual norm in the Hamiltonian's energy units.
`krylovdim=0` lets the solver choose the Krylov dimension.
`degree` is the largest Chebyshev degree, and the filter picks a lower one when that is enough.

## The solvers

**`Dense()`** diagonalizes the full product-space matrix.
It warns above about 10 000 states.

**`ShiftInvert()`** is the certified CPU leaf solver.
It solves LinearSolve.jl's `EigenvalueProblem` with the `KrylovKitEigen` backend on `(H − σI)⁻¹`, with a sparse Cholesky factorization and `σ` below the spectrum.
It works in the operator's element type, so a real node factors a real matrix (see [Real arithmetic](real_arithmetic.md)).
By default, an inertia count certifies that no state was missed, and it raises when Lanczos missed copies of a degenerate level.
Use `Dense()` or `ChebyshevFilter()` on a leaf with exactly degenerate levels.

**`ChebyshevFilter(; on=Array)`** is the default solver for a large coupled leaf, on the host or a GPU.
It uses Chebyshev-filtered subspace iteration, seeded from the separable part's lowest product states plus noise and guard columns.
On a large coupled leaf it starts with block Krylov cycles on the filtered operator, and `ChebyshevFilter(krylov=0)` turns them off.
It has no completeness certificate.
Keep `tol ≤ 1e-6` and the default `extra`, and use `ShiftInvert()` or `Dense()` when a missed state would matter.

**`LOBPCG()`** is a block solver.
It resolves degenerate clusters, takes a warm start, and runs on a GPU with `on=CuArray`.
Both its preconditioners use only the diagonal of `H`.
That works at a branch, whose diagonal holds the children's energies.
It works poorly on a phase-grid leaf, where the kinetic stencil puts the same large constant on every diagonal entry.
The `guard` extra columns make a missed lower state unlikely, but on a stiff grid leaf they can set the iteration count.
For warm leaf sweeps, `guard=0` avoids this at the cost of that safety.

**`Lanczos()`** is KrylovKit's single-vector Krylov solver on the host.
It needs no tuning, but it has no warm start and does not resolve exactly degenerate eigenvalues.

## Choosing

| node | solver |
|:-----|:-------|
| up to about 10 000 states, or all eigenpairs wanted | `Dense()` |
| a large single-mode leaf | `ShiftInvert()` |
| a large coupled leaf, on the CPU or a GPU | `ChebyshevFilter()` or `ChebyshevFilter(on=CuArray)` |
| a large leaf where a missed state would matter, or a very fine phase grid | `ShiftInvert()` |
| a branch (a leaf only with a warm start) | `LOBPCG()` |
| a few states, when neither leaf solver fits | `Lanczos()` |

To see what `Auto()` picked, wrap the solve in `KronFreeCircuits.node_timings`.
Here it is for a zero-pi qubit with a 15 531-state `(θ, φ)` leaf.

```@example solvers
using KronFreeCircuits
spec = load_spec("zero_pi.json")
θ = (E_J=10.0, E_L=0.04, E_CJ=20.0, E_CS=0.5, varphi_ext=2π * 0.23, n_g=0.1)
zpf = (2real(spec.E_C[3, 3](θ)) / real(spec.E_L[3, 3](θ)))^(1 / 4)          # zero-point width of ζ
leaf = Node([:theta => ChargeBasis(15), :phi => PhaseGrid(-10π, 10π, 501)]; compute=6, keep=lowest(6))
zeta = Node([:zeta => FockBasis(10; phi_zpf=zpf)]; keep=lowest(2))
sys, records = KronFreeCircuits.node_timings(() -> materialize(Node([leaf, zeta]; keep=lowest(6)), spec, θ))
[(r.modes, r.dim, r.solver) for r in records]
```

## GPUs

On a CUDA machine, `using CUDA, cuTENSOR` loads the package extension, and `LOBPCG(on=CuArray)` or `ChebyshevFilter(on=CuArray)` stores a node's operator and block on the device.
`Auto(on=CuArray)` does so only for a node it resolves to a device solver.
A node of at most `dense_cutoff` states still resolves to `Dense()` on the host, and a single-mode leaf to `ShiftInvert()` on the host.
Energies, eigenvectors and ports come back as host arrays, and ports are formed on the host after the solve.

# Solvers

Each node has a solver.
The default, `Auto()`, picks one when the node is materialized, and an explicit solver always wins.
To write your own, see [Extending](@ref).

## Auto

`Auto(; dense_cutoff=1000, on=Array)` resolves to one of four solvers.

- `Dense()` for a node of at most `dense_cutoff` product states, or one too small for the block solvers.
- `ShiftInvert()` for a larger single-mode leaf, always on the CPU.
- `ChebyshevFilter(on=on)` for a larger coupled leaf, on the CPU or a GPU.
- `LOBPCG(preconditioner=:ritz, seed=:product, on=on)` for a larger branch.

`compute = 0` (all eigenpairs) needs a node whose solver is, or resolves to, `Dense`.

The resolved solvers take their default settings, listed below.
For other settings, pass the solver explicitly.

| solver | default settings |
|:-------|:-----------------|
| `Dense()` | none |
| `ShiftInvert()` | `tol=1e-8`, `shift=:auto`, `shift_margin=5.0`, `inner_tol=1e-13`, `krylovdim=0`, `maxiter=100`, `certify=:auto`, `maxnnz=10^8` |
| `ChebyshevFilter()` | `tol=1e-8`, `degree=2000`, `extra=40`, `maxiter=50`, `rescale_every=20`, `ortho=:cholqr`, `bound=:gershgorin`, `seed=:product`, `krylov=2`, `on=Array`, `callback=nothing` |
| `LOBPCG()` | `tol=1e-8`, `maxiter=1000`, `preconditioner=:ritz`, `eta=0.01`, `guard=4`, `seed=:product`, `on=Array`, `callback=nothing` |
| `Lanczos()` | `tol=1e-10`, `krylovdim=0`, `maxiter=1000`, `verbosity=0`, `on=Array` |

`tol` is a residual norm in the Hamiltonian's energy units.
`krylovdim=0` lets the solver choose the Krylov dimension.
`degree` is the largest Chebyshev degree, and the filter picks a lower one when that is enough.

## The solvers

**`Dense()`** diagonalizes the full product-space matrix.
It warns above about 10 000 states.

**`ShiftInvert()`** is the CPU leaf solver with a completeness check.
By default it raises an error rather than miss a state, including on exactly degenerate levels (see [Limitations and pitfalls](@ref)).

**`ChebyshevFilter(; on=Array)`** is the default solver for a large coupled leaf, on the CPU or a GPU.
It has no completeness check, so it can miss a state with no error (see [Limitations and pitfalls](@ref)).

**`LOBPCG()`** is the block solver for branches.
It resolves degenerate clusters, takes a warm start, and runs on a GPU with `on=CuArray`.
Its `guard` columns protect against a missed lower state, and `guard=0` drops them, which can shorten a warm leaf sweep at the risk of a missed state.

**`Lanczos()`** is KrylovKit's single-vector Krylov solver, on the CPU or a GPU.
It needs no tuning, but it has no warm start and can miss copies of a degenerate level (see [Limitations and pitfalls](@ref)).

## Choosing

| node | solver |
|:-----|:-------|
| up to about 10 000 states, or all eigenpairs wanted | `Dense()` |
| a large single-mode leaf | `ShiftInvert()` |
| a large coupled leaf, on the CPU or a GPU | `ChebyshevFilter()` or `ChebyshevFilter(on=CuArray)` |
| a large leaf where a missed state would matter, or a very fine phase grid | `ShiftInvert()` |
| a large branch, or a leaf in a warm-started sweep | `LOBPCG()` |
| a few states, when neither leaf solver fits | `Lanczos()` |

`Auto()` switches at 1000 states, and `Dense()` stays usable up to about 10 000.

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

On a CUDA machine, `using CUDA, cuTENSOR` loads the package extension.
`ChebyshevFilter`, `LOBPCG` and `Lanczos` then take `on=CuArray`, which stores the node's operator and vectors on the GPU.
`Auto(on=CuArray)` does so only for a node it resolves to a GPU solver.
A node of at most `dense_cutoff` states still resolves to `Dense()` on the CPU, and a single-mode leaf to `ShiftInvert()` on the CPU.
Energies, eigenvectors and ports come back as CPU arrays, and ports are formed on the CPU after the solve.

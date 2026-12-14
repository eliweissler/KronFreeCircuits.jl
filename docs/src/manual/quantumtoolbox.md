# Time evolution with QuantumToolbox

!!! warning
    Both packages export `Lanczos` and `spectrum`.
    After `using KronFreeCircuits, QuantumToolbox`, qualify them, as in `KronFreeCircuits.Lanczos()`.

`using QuantumToolbox` loads an extension that turns a materialized `System` into QuantumToolbox objects for `sesolve`, in one of two bases.

- `basis=:dressed` uses the `n` lowest kept eigenstates of a node (all of them by default), as dense `Qobj`s on the host.
- `basis=:free` uses the node's product basis of its children's kept states. The `KronFreeOperator` applies the Hamiltonian matrix-free, on the host or, with `on=CuArray` (and `using CUDA, cuTENSOR`), on the GPU.

Time is in ns and Hamiltonians are in rad/ns, `H/ħ = 2π [H0 − E₀ + Σ_k f_k(t) O_k]`.
Here `E₀` is the node's lowest kept energy and each drive coefficient `f_k(p, t)` is in GHz.

`drive_hamiltonian(sys, [key => f, ...]; basis, frame)` builds `H(t)`.
Each `key` is a port `(mode, port)` or a joint port `[(mode, port), ...]`.
A matrix-free drive needs its port formed by the child that owns the mode.
A dressed drive uses the node's own port if it has one, and otherwise projects the children's ports onto the kept states.

`frame=:interaction` writes `H(t)` in the frame of the diagonal of `2π (H0 − E₀)` in the evolved basis.

- In the dressed basis this frame is exact, and only the rotated drives remain.
  Each step applies the phases to the state and multiplies by each port once, so the rotated matrix is never formed.
- In the matrix-free basis, which needs no eigenstates, the off-diagonal part of H0 stays and is rotated with the drives.

The returned `Frame` takes a solution back to the lab frame with `to_lab(frame, ψ, t)`.

`qt_ket(sys, labels)` stacks several initial states into one `Operator`, and `sesolve` evolves them together, which is cheaper than separate solves.
For the matrix-free basis, build `H` with `batch=true`.
That `H` takes blocks of any width but not a single ket.
`to_dressed(sys, ψ)` converts product-basis states or blocks to dressed amplitudes.
`qt_hamiltonian` and `qt_operator` give the static pieces (`qt_operator` without the 2π, for expectation values).

This drives the charge of transmon 1 of two coupled transmons at the lowest transition frequency, from three product states at once.

```@example qt
using KronFreeCircuits, QuantumToolbox

spec = load_spec("two_transmons.json")
leaf(i) = Node([Symbol("phi_$i") => ChargeBasis(15)]; keep=lowest(6), ports=[(Symbol("phi_$i"), nport())])
root = Node([leaf(1), leaf(2)]; solver=Dense(), keep=lowest(36), ports=[(:phi_1, nport())])
sys = materialize(root, spec, (E_J1=30.0, E_C1=1.2, n_g1=0.25, E_J2=25.0, E_C2=1.0, n_g2=0.0, g=0.3))

E = energies(sys)
f(p, t) = 0.05 * cos(2π * (E[2] - E[1]) * t)                       # GHz
H, frame = drive_hamiltonian(sys, [(:phi_1, nport()) => f]; basis=:free, frame=:interaction, batch=true)
ψ0 = qt_ket(sys, [(1, 1), (2, 1), (1, 2)]; basis=:free)              # three bare product states, one block
sol = sesolve(H, ψ0, range(0, 20; length=21); progress_bar=Val(false))
U = to_dressed(sys, to_lab(frame, sol.states[end], 20.0))            # dressed amplitudes at t = 20 ns, one column each
round.(abs2.(U[1:4, :]); digits=3)                                   # populations of the four lowest dressed states
```

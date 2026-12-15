# Time evolution with QuantumToolbox

!!! warning
    Both packages export `Lanczos` and `spectrum`.
    After `using KronFreeCircuits, QuantumToolbox`, qualify them, as in `KronFreeCircuits.Lanczos()`.

`using QuantumToolbox` loads an extension that turns a materialized `System` into QuantumToolbox objects for `sesolve`, in one of two bases.

- `basis=:dressed` uses the `n` lowest kept eigenstates of a node (all of them by default), as dense `Qobj`s on the host.
- `basis=:bare` uses the node's product basis of its children's kept states. The `KronFreeOperator` applies the Hamiltonian matrix-free, on the host or, with `on=CuArray` (and `using CUDA, cuTENSOR`), on the GPU.

Time is in ns and Hamiltonians are in rad/ns, `H/ħ = 2π [H0 − E₀ + Σ_k f_k(t) O_k]`.
Here `E₀` is the node's lowest kept energy and each drive coefficient `f_k(p, t)` is in GHz.

`drive_hamiltonian(sys, [key => f, ...]; basis, frame)` builds `H(t)`.
Each `key` is a port `(mode, port)` or a joint port `[(mode, port), ...]`.
A bare-basis drive needs its port formed by the child that owns the mode.
A dressed drive uses the node's own port if it has one, and otherwise projects the children's ports onto the kept states.

`frame=:interaction` writes `H(t)` in a rotating frame of the evolved basis.

- In the dressed basis the frame is the diagonal of `2π (H0 − E₀)`. It is exact, and only the rotated drives remain.
  Each step applies the phases to the state and multiplies by each port once, so the rotated matrix is never formed.
- In the bare basis, which needs no eigenstates, the frame is that of the individual subsystems.
  A product state rotates at the sum of its children's energies, and a raw basis axis at the diagonal of its own terms.
  The couplings, their diagonal included, stay in `H(t)` and are rotated with the drives.

The returned `Frame` takes a solution back to the lab frame with `to_lab(frame, ψ, t)`.

`qt_ket(sys, labels)` stacks several initial states into one `Operator`, and `sesolve` evolves them together, which is cheaper than separate solves.
For the bare basis, build `H` with `batch=true`.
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
H, frame = drive_hamiltonian(sys, [(:phi_1, nport()) => f]; basis=:bare, frame=:interaction, batch=true)
ψ0 = qt_ket(sys, [(1, 1), (2, 1), (1, 2)]; basis=:bare)              # three bare product states, one block
sol = sesolve(H, ψ0, range(0, 20; length=21); progress_bar=Val(false))
U = to_dressed(sys, to_lab(frame, sol.states[end], 20.0))            # dressed amplitudes at t = 20 ns, one column each
round.(abs2.(U[1:4, :]); digits=3)                                   # populations of the four lowest dressed states
```

## Evolving a child node

Every function here takes a node after its other arguments, so a subsystem evolves in its own bases.
The dressed basis is then the node's own kept eigenstates, and the bare basis is the product of its children's kept states.

Here three transmons form the tree `root(pair(1, 2), 3)`, and a drive on transmon 1 evolves the `pair` node alone, in both bases.

```@example qt
spec3 = load_spec("three_transmons.json")
leaf3(i) = Node([Symbol("phi_$i") => ChargeBasis(15)]; keep=lowest(6), ports=[(Symbol("phi_$i"), nport())])
pair = Node([leaf3(1), leaf3(2)]; solver=Dense(), keep=lowest(20), ports=[(:phi_1, nport())])
root3 = Node([pair, leaf3(3)]; solver=Dense(), keep=lowest(30))
sys3 = materialize(root3, spec3, (E_J1=30.0, E_C1=1.2, n_g1=0.25, E_J2=25.0, E_C2=1.0, n_g2=0.0,
                                  E_J3=20.0, E_C3=0.8, n_g3=0.1, g=0.3))

Ep = energies(sys3, pair)
fp(p, t) = 0.2 * cos(2π * (Ep[2] - Ep[1]) * t)                       # GHz, at the pair's lowest transition
drive = [(:phi_1, nport()) => fp]
Hd, frd = drive_hamiltonian(sys3, drive, pair; frame=:interaction)      # the pair's 20 dressed states
Hb, frb = drive_hamiltonian(sys3, drive, pair; basis=:bare)             # the pair's 36 product states
ψd = sesolve(Hd, qt_ket(sys3, (1, 1), pair), [0.0, 20.0]; progress_bar=Val(false)).states[end]
ψb = sesolve(Hb, qt_ket(sys3, (1, 1), pair; basis=:bare), [0.0, 20.0]; progress_bar=Val(false)).states[end]
pd = abs2.(to_lab(frd, ψd, 20.0).data[1:4])                            # dressed populations, from the dressed solve
pb = abs2.(to_dressed(sys3, ψb, pair).data[1:4])                        # and from the product-basis solve
round.([pd pb]; digits=3)
```

## Noisy evolution

`drive_liouvillian(sys, drives, node; jumps, dephasing, n)` builds the master equation on the `n` lowest dressed states of `node`, for `mesolve`.
The jumps go between dressed states, `jumps[i, j]` being the rate from state `j` to state `i` in 1/ns.
Each state `l` also dephases at the rate `dephasing[l]`.
This is the secular model, in which populations exchange through the jumps and every coherence decays on its own.
In this model each step costs one product per drive, and the `n²×n²` Liouvillian is never formed.

This builds the model as explicit collapse operators for QuantumToolbox's own `mesolve`, and then as `drive_liouvillian`.

```@example qt
using SparseArrays, LinearAlgebra

n = 10
P = port(sys3, :phi_1, nport(), pair)[1:n, 1:n]
jumps = [i < j ? 1e-3 * abs2(P[i, j]) : 0.0 for i in 1:n, j in 1:n]   # 1/ns, decay through the charge
dephasing = [0.0; fill(2e-4, n - 1)]                                   # 1/ns
c_ops = [Qobj(sqrt(jumps[i, j]) * sparse([i], [j], [1.0], n, n); dims=n) for j in 1:n for i in 1:n if jumps[i, j] > 0]
append!(c_ops, [Qobj(sqrt(2dephasing[l]) * sparse([l], [l], [1.0], n, n); dims=n) for l in 2:n])

ρ0 = ket2dm(qt_ket(sys3, (1, 1), pair; n))
H, _ = drive_hamiltonian(sys3, drive, pair; n)
ρ_native = mesolve(H, ρ0, [0.0, 20.0], c_ops; progress_bar=Val(false)).states[end]

L, frame = drive_liouvillian(sys3, drive, pair; jumps, dephasing, n)
ρ = to_lab(frame, mesolve(L, ρ0, [0.0, 20.0]; progress_bar=Val(false)).states[end], 20.0)
round.([real(diag(ρ_native.data))[1:4] real(diag(ρ.data))[1:4]]; digits=3)
```

The two agree to the solver's tolerance.
`drive_liouvillian` works in the interaction picture by default, and its density `Frame` rotates both sides of `ρ` in `to_lab`.
The commutator is formed from a single product, which needs a Hermitian `ρ`, so a channel is reconstructed from Hermitian inputs (four for a qubit).
With `on=CuArray` the operator and the state live on the GPU.

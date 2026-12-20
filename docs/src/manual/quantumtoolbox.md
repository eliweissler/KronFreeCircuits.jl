# Time evolution with QuantumToolbox

!!! warning
    Both packages export `Lanczos` and `spectrum`.
    After `using KronFreeCircuits, QuantumToolbox`, qualify them, as in `KronFreeCircuits.Lanczos()`.

`using QuantumToolbox` loads an extension that turns a materialized `System` into QuantumToolbox objects.
`drive_hamiltonian` gives a Hamiltonian for `sesolve`, and `drive_liouvillian` gives a master equation for `mesolve`.
Both work in either of two bases of a node of the tree.
[Time evolution of two transmons](@ref) runs each workflow once, from a π pulse to a noisy CZ gate, and this page gives the rules behind them.

## Bases and nodes

Every function here but `to_dressed` and `to_lab` takes the keyword `basis`, and `basis=:dressed` is the default.

- `basis=:dressed` uses the kept eigenstates of a node, as dense `Qobj`s.
  The keyword `n` takes the first `n` of them in kept order (all of them by default).
  Kept order is the order of [`energies`](@ref)`(sys, node)`, which the node's selection rule sets.
  A rule other than [`lowest`](@ref), such as [`indices`](@ref), can keep states out of energy order, and then the first `n` are not the `n` lowest.
- `basis=:bare` uses the node's product basis of its children's kept states, each child's in its own kept order.
  The `KronFreeOperator` applies every operator matrix free.
  The bare basis refuses `n`.

The dressed Hamiltonians live on the host.
With `on=CuArray` (and `using CUDA, cuTENSOR`) the bare objects and both kinds of Liouvillian live on the GPU, and the state must be given there too.
A Liouvillian given a state on the other device throws an `ArgumentError` that names both before anything runs.
The dressed states and observables are built on the host, so for a dressed Liouvillian on the GPU move them there by hand, as `Qobj(CuArray(ρ0.data); dims=n)`.
Any other value of `on` than `Array` or a device array type such as `CuArray` throws an `ArgumentError`.
The device type is given without element type or dimension, so `CuArray{Float64}` and `CuVector` are refused.
The objects write complex output, and a real output vector given to `mul!` throws an `ArgumentError` before anything runs.
A static real operator on the host (`qt_hamiltonian`, or `qt_operator` of a real port) applied to a real vector is the exception.

The node is the root (the default) or one of the root's direct children, passed after the other arguments.
A deeper node throws an `ArgumentError`, and the bare basis of a node is never deeper than its direct children.
A child can be a [`GivenSystem`](@ref) (see [Given subsystems](@ref)), and an axis can be a raw basis with no kept eigenstates of its own, a `mode => basis` child of the node itself (see [Nodes](@ref)).

Kept order is the index convention everywhere, for the labels of `qt_ket`, the rows of `to_dressed`, the indices of rate tables and the rows and columns of local collapse operators.
The bare basis runs with axis 1 fastest.
In QuantumToolbox's terms the product state `(i, j)` is `tensor(child 2 state j, child 1 state i)`, the reverse of `node.children`.
Written in the order of the children, `tensor` gives a state of the right length and the wrong content.
These objects all carry flat dims, so a state built by hand needs `Qobj(M; dims=N)`.

Time is in ns, Hamiltonians are in rad/ns and rates in 1/ns, with `H/ħ = 2π [H0 − E₀ + Σ_k f_k(t) O_k]`.
`E₀` is the lowest energy among all kept states of the node whatever `n` is, so both bases and every `n` share one energy zero.

The examples on this page use two coupled transmons with six kept states each.
The root keeps all 36 product states, so the two bases span the same space.
Like every page of this manual, the examples run in the package's `test/fixtures/generated`, where the specs are (see [Getting started](@ref)).
From elsewhere, `cd(joinpath(pkgdir(KronFreeCircuits), "test", "fixtures", "generated"))` first.

```@example qt
using KronFreeCircuits, QuantumToolbox, LinearAlgebra

spec = load_spec("two_transmons.json")
leaf(i) = Node([Symbol("phi_$i") => ChargeBasis(15)]; keep=lowest(6), ports=[(Symbol("phi_$i"), nport())])
t1, t2 = leaf(1), leaf(2)
root = Node([t1, t2]; solver=Dense(), keep=lowest(36), ports=[(:phi_1, nport())])
sys = materialize(root, spec, (E_J1=30.0, E_C1=1.2, n_g1=0.25, E_J2=25.0, E_C2=1.0, n_g2=0.0, g=0.3))

ψ = qt_ket(sys, (2, 3); basis=:bare)               # transmon 1 in its state 2, transmon 2 in its state 3
ψ.data == tensor(basis(6, 2), basis(6, 1)).data     # basis(6, k) counts from 0, child 2 comes first
```

`qt_hamiltonian` and `qt_operator` give the static pieces, `qt_operator` without the 2π.
A port key is `(mode, port)`, such as `(:phi_1, nport())` for the charge of mode `phi_1`.
A joint port `[(mode, port), ...]` is the product of the ports it lists (see [Ports](@ref)).
In both bases these static objects are observables for `e_ops` and `expect`.
In the bare basis `expect` applies them matrix free, and `mesolve` forms one dense N×N array per observable when the solve starts.
A driven Hamiltonian is not an observable. A driven bare `H` or a dressed interaction-frame `H`, given to `expect` or as an `e_op` of a solver, throws an `ArgumentError`.

## Frames and conversions

`drive_hamiltonian` and `drive_liouvillian` return the object and a `Frame`.
The keyword `frame` chooses between the lab frame and a rotating frame Ω, in which the solver evolves `ψ_I = e^{iΩt} ψ` or `ρ_I = e^{iΩt} ρ e^{−iΩt}`.
`drive_hamiltonian` defaults to `frame=:lab`, and `drive_liouvillian` to `frame=:interaction`.

- In the dressed basis Ω is the diagonal of `2π (H0 − E₀)`. The frame is exact, and only the rotated drives remain.
  Each step applies the phases to the state and multiplies by each port once, so the rotated matrix is never formed.
- In the bare basis Ω is the subsystem frame, the frame of the individual subsystems and not of the coupled Hamiltonian.
  A product state rotates at the sum of its children's energies, and a raw basis axis at the diagonal of its own terms.
  The couplings, their diagonal included, stay in the evolution and are rotated with the drives.

The lab frame needs tighter `reltol` and `abstol` than the interaction frame for the same accuracy, since the solver then follows the fast phases of H0.
The examples pass `reltol=1e-8, abstol=1e-10` to every solve.

!!! warning "Expectation values in the interaction frame"
    The solver holds the rotated state. `e_ops` are evaluated on it, so in an interaction frame an observable that does not commute with Ω comes out wrong with no error.
    A port is such an observable.
    `drive_liouvillian` is in the interaction frame unless told otherwise.
    There are two right routes.
    Solve with `frame=:lab`, or save the states and evaluate `expect` on `to_lab.(Ref(frame), sol.states, sol.times_states)`.
    Populations in the frame's own basis are the same in both frames.

`to_lab(frame, ψ, t)` takes a state at time `t` back to the lab frame, in the basis it was solved in.
It takes one state. For a whole solution broadcast it over `sol.states` and `sol.times_states`.
When `e_ops` are given, QuantumToolbox keeps only the final state unless `saveat=tlist` is passed.
`sol.times` then still holds every time, and a broadcast of the one state against it runs and is wrong.

`to_dressed(sys, ψ, node)` takes a product-basis state to the dressed basis, as the amplitudes `V† ψ` on the kept states.
A square N×N `Operator` may be a density or a block of N kets, and the keyword `density` says which.
`density=true` treats it as a density, `V† ρ V` in `to_dressed` and both sides rotated in `to_lab`.
`density=false` treats it as a block of kets.
Unset, `to_dressed` throws an `ArgumentError` for such an operator.
Unset, `to_lab` takes the frame's kind. A density frame rotates both sides, and a ket frame given a square matrix throws an `ArgumentError`.
A lab frame returns the state as it is, whatever the keyword.
On the host a Hermitian density stays Hermitian to the bit, since both sides take conjugate phases formed alike. On the device it stays Hermitian to rounding.

A frame belongs to the object it came with and to that object's basis, and its `show` names the basis.
So a bare state bound for the dressed basis goes through `to_lab` with the bare frame first and through `to_dressed` after.
The other order is accepted and wrong, since the bare frequencies are not those of the dressed states.
The first `to_lab` of a session that succeeds with a bare interaction frame logs a one-time reminder of this order.
No function goes from the dressed basis to the bare one. With every product state kept, `V * ψd` and `V * ρd * V'` with `V = eigenvectors(sys, node)` do it.

The phases count from `t = 0`.
A solve that starts at `t0 ≠ 0` in an interaction frame needs its start state in that frame, `to_lab(frame, ψ0, -t0)`.

This drives the charge of transmon 1 at the lowest transition frequency, from a superposition of transmon 1's two lowest states, in the bare basis and the interaction frame.
It compares the charge from `e_ops` on the rotating-frame states and the charge from the converted states with a lab-frame solve.
Last it takes the final state to the dressed basis in both orders and prints the largest difference of the amplitudes.

```@example qt
tol = (reltol=1e-8, abstol=1e-10)
E = energies(sys)
f(p, t) = 0.05 * cos(2π * (E[2] - E[1]) * t)                        # GHz, at the lowest transition
drive = [(:phi_1, nport()) => f]
n1 = qt_operator(sys, (:phi_1, nport()); basis=:bare)                # charge of transmon 1
ψ0 = (qt_ket(sys, (1, 1); basis=:bare) + qt_ket(sys, (2, 1); basis=:bare)) / √2
tlist = range(0, 10; length=11)

H, frame = drive_hamiltonian(sys, drive; basis=:bare, frame=:interaction)
sol = sesolve(H, ψ0, tlist; e_ops=[n1], saveat=tlist, tol..., progress_bar=Val(false))
ψlab = to_lab.(Ref(frame), sol.states, sol.times_states)            # lab frame, still the bare basis
n_rotated = real.(sol.expect[1, :])                                  # e_ops on the rotated states
n_converted = real.(expect.(Ref(n1), ψlab))

Hlab, _ = drive_hamiltonian(sys, drive; basis=:bare, frame=:lab)
n_lab = real.(sesolve(Hlab, ψ0, tlist; e_ops=[n1], tol..., progress_bar=Val(false)).expect[1, :])

a = to_dressed(sys, ψlab[end]).data                                  # to_lab first, then to_dressed
a_other = to_lab(frame, to_dressed(sys, sol.states[end]), 10.0).data # the other order
(rotated=maximum(abs, n_rotated - n_lab), converted=maximum(abs, n_converted - n_lab),
 other_order=maximum(abs, a_other - a))
```

The charge from `e_ops` on the rotating-frame states misses the lab value by the amount under `rotated`.
The converted states give the lab value to the solver's tolerance.
The other order of conversions gives the amplitudes under `other_order` wrong by an amount of the size of the amplitudes themselves.

## Schrödinger evolution

`drive_hamiltonian(sys, drives, node; basis, frame)` builds `H(t)` for `sesolve`.
`drives` is a `Vector` of pairs `key => f`.
Each `key` is a port or a joint port, and each `f(p, t)` is a function of the parameters and the time that returns the coefficient in GHz, as QuantumToolbox's coefficients do.
A constant or a function of `t` alone builds and then fails inside the solve with a `MethodError`.
Any other container of drives, such as a single pair, a tuple or a `Dict`, throws an `ArgumentError`, so wrap a single pair in `[ ]`.
An empty vector gives the static problem.
A bare-basis drive needs its port formed by the child that owns the mode.
A dressed drive uses the node's own port if it has one, and otherwise projects the children's ports onto the kept states.

In the dressed basis in the lab frame a real port keeps its term real.
A coefficient that returns a complex value with a nonzero imaginary part then throws an `ArgumentError` during the solve, and one with an imaginary part of exactly zero passes as its real part.
A complex dressed port, the interaction frame and the bare basis take complex coefficients.

`qt_ket(sys, labels)` stacks several initial states into one `Operator`, and `sesolve` evolves them together, which is cheaper than separate solves.
For the bare basis, build `H` with `batch=true`.
That `H` takes blocks of any width and a single ket as well. An `H` built with `batch=false` refuses a block.

This drives transmon 1 from three product states at once.

```@example qt
H, frame = drive_hamiltonian(sys, drive; basis=:bare, frame=:interaction, batch=true)
ψ0 = qt_ket(sys, [(1, 1), (2, 1), (1, 2)]; basis=:bare)              # three bare product states, one block
sol = sesolve(H, ψ0, range(0, 20; length=21); tol..., progress_bar=Val(false))
U = to_dressed(sys, to_lab(frame, sol.states[end], 20.0))            # dressed amplitudes at t = 20 ns, one column each
round.(abs2.(U[1:4, :]); digits=3)                                   # populations of the four lowest dressed states
```

### Evolving a child node

A child node evolves in its own bases.
The dressed basis is then the child's own kept eigenstates, and the bare basis is the product of its children's kept states.

Here three transmons form the tree `root(pair(1, 2), 3)`, and a drive on transmon 1 evolves the `pair` node alone, in both bases.
Both solves start from the same state, the product state `(1, 1)`, given to the dressed solve by `to_dressed`.

```@example qt
spec3 = load_spec("three_transmons.json")
leaf3(i) = Node([Symbol("phi_$i") => ChargeBasis(15)]; keep=lowest(6), ports=[(Symbol("phi_$i"), nport())])
pair = Node([leaf3(1), leaf3(2)]; solver=Dense(), keep=lowest(20), ports=[(:phi_1, nport())])
root3 = Node([pair, leaf3(3)]; solver=Dense(), keep=lowest(30))
sys3 = materialize(root3, spec3, (E_J1=30.0, E_C1=1.2, n_g1=0.25, E_J2=25.0, E_C2=1.0, n_g2=0.0,
                                  E_J3=20.0, E_C3=0.8, n_g3=0.1, g=0.3))

Ep = energies(sys3, pair)
fp(p, t) = 0.2 * cos(2π * (Ep[2] - Ep[1]) * t)                       # GHz, at the pair's lowest transition
pdrive = [(:phi_1, nport()) => fp]
Hd, frd = drive_hamiltonian(sys3, pdrive, pair; frame=:interaction)     # the pair's 20 dressed states
Hb, frb = drive_hamiltonian(sys3, pdrive, pair; basis=:bare)            # the pair's 36 product states
ψb0 = qt_ket(sys3, (1, 1), pair; basis=:bare)
ψd = sesolve(Hd, to_dressed(sys3, ψb0, pair), [0.0, 20.0]; tol..., progress_bar=Val(false)).states[end]
ψb = sesolve(Hb, ψb0, [0.0, 20.0]; tol..., progress_bar=Val(false)).states[end]
pd = abs2.(to_lab(frd, ψd, 20.0).data[1:4])                            # dressed populations, from the dressed solve
pb = abs2.(to_dressed(sys3, ψb, pair).data[1:4])                        # and from the product-basis solve
round.([pd pb]; digits=4)
```

The pair keeps 20 of its 36 product states, so the dressed solve is the truncated model and the bare solve runs in the full product space.
They agree to the printed digits here, since this drive barely reaches the states left out.
A stronger drive reaches them and moves the two solves apart.
`1 − tr(to_dressed(sys, ρ, node; density=true))` measures the weight a bare state has outside the kept states.

On such a node a label of `qt_ket` is meaningful only if its product state lies in the kept space.
Every other label returns the kept state of largest overlap, which may have almost none.
`dressed_index` warns and names the overlap when it is below 0.5, so heed the warning.
A label with no weight on the kept states throws an `ArgumentError`.
On this `pair` the label `(6, 6)` gives an overlap of the order of 1e-8, and several labels return the same state.
The `k`-th kept state of any node is `basis(n, k - 1)` in QuantumToolbox's terms.

## Noisy evolution

`drive_liouvillian(sys, drives, node; basis, c_ops, jumps, dephasing, n, frame)` builds the Lindblad equation
`dρ/dt = −i [H(t), ρ] + Σ_k (L_k ρ L_k† − ½ {L_k† L_k, ρ})` for `mesolve(L, ρ0, tlist)`.
`H(t)` is that of `drive_hamiltonian` for the same drives, given in the same forms.
The drive coefficients must return real numbers, and each drive port must be Hermitian.
A complex value with an imaginary part of exactly zero passes as its real part.
The Liouvillian, `n²×n²` or `N²×N²`, is never formed.

The collapse operators come in two forms, which may be given together and whose dissipators add.

- `c_ops` are general collapse operators with their rates inside, as in QuantumToolbox, in a vector, a tuple or a generator.
- `jumps` and `dephasing` are rate tables. `jumps[i, j]` is the rate from state `j` to state `i` and stands for `√jumps[i, j] |i⟩⟨j|`. `dephasing[l]` stands for `√(2 dephasing[l]) |l⟩⟨l|`.
  Rates must be real, finite and not negative. The diagonal of `jumps` is ignored, so a rate-equation generator can be passed as it is.

With the default kernels `c_ops` is sized for a handful to a few tens of operators.
The tables are for thousands of rank-one terms.
The script `bench/master_equation/rhs_timing.jl` times one call of a bare Liouvillian at N = 576, two subsystems of 24 states each and one drive.
The figures below are with the default kernels.
These figures are of one machine, an Intel Core i7-11700K with 8 threads and an NVIDIA RTX A4500.
On the host the tables (case `bare_tables`) added about 5 % to the call without noise (`bare_none`), of about 7 ms, close to the scatter of the timing over repeated runs.
On the GPU the difference, about 0.1 ms on 1.3 ms, was within the scatter of the measurement.
The same noise given as 96 local `c_ops`, one per rank-one entry of the tables (`bare_local_equiv`), took 83.1 times as long per call as the tables on the host and 78.5 times on the GPU.
With `kernels=:fast` the call without noise took 2.8 ms on the host and 0.33 ms on the GPU, and the 96 local `c_ops`, which it takes into the tables, cost 1.02 and 0.99 times the tables.

### General collapse operators in the dressed basis

In the dressed basis each collapse operator is an `n×n` matrix or `Operator` on the kept states, dense, complex and not necessarily Hermitian.
The tables are one `n×n` matrix and one vector for the kept states.
They describe the secular model, in which populations exchange through the jumps and every coherence decays on its own, and with tables alone a step costs one product per drive.

This gives the `pair` node a decay through the charge of transmon 1, as one operator, and a dephasing that grows with the level.
It compares the result with QuantumToolbox's own `mesolve` given the same operators in the lab frame.
It then takes the charge of transmon 1 at the end in three ways, from `e_ops` of a lab-frame solve, from the converted interaction-frame state, and from `e_ops` of the interaction-frame solve.

```@example qt
n = 10
P = port(sys3, :phi_1, nport(), pair)[1:n, 1:n]
C = sqrt(1e-3) * triu(P, 1)                                          # decay through the charge, rate inside
D = Diagonal(sqrt(2e-4) .* (0:n-1))                                  # dephasing that grows with the level
ρ0 = ket2dm(qt_ket(sys3, (1, 1), pair; n))

L, frame = drive_liouvillian(sys3, pdrive, pair; c_ops=[C, D], n)
ρ = to_lab(frame, mesolve(L, ρ0, [0.0, 20.0]; tol..., progress_bar=Val(false)).states[end], 20.0)

H, _ = drive_hamiltonian(sys3, pdrive, pair; n)                      # the lab frame
ρ_qt = mesolve(H, ρ0, [0.0, 20.0], [Qobj(C; dims=n), Qobj(Matrix(D); dims=n)]; tol..., progress_bar=Val(false)).states[end]

Pn = qt_operator(sys3, (:phi_1, nport()), pair; n)                   # charge of transmon 1, dressed
Llab, _ = drive_liouvillian(sys3, pdrive, pair; c_ops=[C, D], n, frame=:lab)
n_lab = real(mesolve(Llab, ρ0, [0.0, 20.0]; e_ops=[Pn], tol..., progress_bar=Val(false)).expect[1, end])
n_rotated = real(mesolve(L, ρ0, [0.0, 20.0]; e_ops=[Pn], tol..., progress_bar=Val(false)).expect[1, end])
(difference=maximum(abs, ρ.data - ρ_qt.data), charge_lab=n_lab, charge_converted=real(expect(Pn, ρ)),
 charge_rotated=n_rotated)
```

The two densities agree to the tolerance of the lab-frame solve.
The charge from the lab-frame `e_ops` and from the converted state agree, and the charge from `e_ops` in the interaction frame does not.

Give the collapse operators to `drive_liouvillian` and not to `mesolve`.
`mesolve(L, ρ0, tlist, c_ops)` with this `L` runs and adds QuantumToolbox's own `N²×N²` dissipator.
So does `mesolve(H, ρ0, tlist, c_ops)` with the interaction-frame `H` of `drive_hamiltonian`.
Both are in general wrong in the interaction frame with no error, since QuantumToolbox does not rotate the operators.
Use `drive_liouvillian` with `c_ops`, or QuantumToolbox's own route with a lab-frame dressed `H` as above.

### The bare basis

In the bare basis each element of `c_ops` takes one of three forms.

- `child => M` is a local operator, the matrix `M` in the kept eigenbasis of one child and the identity on the other axes.
  `M` may be any complex matrix. `child` is the `Node` or `GivenSystem` in `node.children` or its axis index.
  A child that is a raw basis has no kept eigenbasis and takes one of the next two forms.
- A `KronFreeOperator` on the node's product basis, such as one from [`port_operator`](@ref), Hermitian or not.
  The `hermitian` flag of an operator built by hand is spot-checked at build, not proven.
  Only an operator Hermitian to the rounding of double precision takes the two-apply path.
  One flagged Hermitian that is Hermitian only to about 1e-10, the tolerance with which `port_operator` flags its factors, or only to the rounding of the single precision it was built in, takes the general path, which is right for any operator.
  One further from Hermitian is refused, and so is an operator with an entry that is not finite.
  A local operator whose `M†M` is not finite is refused at build with either set of kernels.
- `(O, c)` with a number `c` stands for `c O`.

Collapse operators in single precision are promoted to double precision at build.

The bare interaction frame is the subsystem frame.
In it a local jump or projector only picks up a phase, which a Lindblad term does not see, so local noise needs no rotation of the full space.
A local operator is rotated on its own axis, and a `KronFreeOperator` is applied to the lab-frame density.

This gives transmon 1 a decay from its state 2 to its state 1, as a local operator, and transmon 2 a noise through its charge, as a `KronFreeOperator`.
Transmon 2 starts in a superposition of its two lowest states.
The dressed equivalent rotates the same operators into the dressed basis, `V' * kron(I, M) * V` with axis 1 last in `kron`.

```@example qt
γ = 0.05                                                             # 1/ns
M = zeros(6, 6); M[1, 2] = sqrt(γ)                                   # transmon 1 from its state 2 to its state 1
O2 = port_operator(sys, (:phi_2, nport()))                           # charge of transmon 2, matrix free
ψs = (qt_ket(sys, (2, 1); basis=:bare) + qt_ket(sys, (2, 2); basis=:bare)) / √2
ρ0 = ket2dm(ψs)

Lb, fb = drive_liouvillian(sys, drive; basis=:bare, c_ops=[t1 => M, (O2, 0.05)])
ρb = mesolve(Lb, ρ0, [0.0, 20.0]; tol..., progress_bar=Val(false)).states[end]
ρb_dressed = to_dressed(sys, to_lab(fb, ρb, 20.0); density=true)    # to_lab first, then to_dressed

V = eigenvectors(sys)
I6 = Matrix(I, 6, 6)
O2_dense = O2 * Matrix{ComplexF64}(I, 36, 36)
Ld, fd = drive_liouvillian(sys, drive; c_ops=[V' * kron(I6, M) * V, V' * (0.05 * O2_dense) * V])
ρd = mesolve(Ld, to_dressed(sys, ρ0; density=true), [0.0, 20.0]; tol..., progress_bar=Val(false)).states[end]
maximum(abs, ρb_dressed.data - to_lab(fd, ρd, 20.0).data)
```

The bare and the dressed solves agree to the solver's tolerance.

A collapse operator that is neither local nor a product of ports, such as the collective charge `n₁ + n₂`, is a `KronFreeOperator` built from its terms.
Each [`KronFreeCircuits.AxisTerm`](@ref) is a coefficient and the factors it puts on some axes, in the children's kept eigenbases, with the identity on the other axes.
The `KronFreeOperator` is their sum.
This gives the two transmons a collective dephasing through their summed charge and compares it with its dressed equivalent.

```@example qt
using KronFreeCircuits: KronFreeOperator, AxisTerm, DenseOp
n_1 = Matrix(port(sys, :phi_1, nport(), t1))                         # charge of transmon 1 on its kept states
n_2 = Matrix(port(sys, :phi_2, nport(), t2))
Nsum = KronFreeOperator([6, 6], [AxisTerm(1.0, [(1, DenseOp(n_1))]), AxisTerm(1.0, [(2, DenseOp(n_2))])])
Ls, fsum = drive_liouvillian(sys, drive; basis=:bare, c_ops=[(Nsum, 0.05)])
ρsum = to_dressed(sys, to_lab(fsum, mesolve(Ls, ρ0, [0.0, 20.0]; tol..., progress_bar=Val(false)).states[end], 20.0); density=true)

Nsum_dense = kron(I6, n_1) + kron(n_2, I6)                           # axis 1 last in kron
Lsd, fsd = drive_liouvillian(sys, drive; c_ops=[V' * (0.05 * Nsum_dense) * V])
ρsd = mesolve(Lsd, to_dressed(sys, ρ0; density=true), [0.0, 20.0]; tol..., progress_bar=Val(false)).states[end]
maximum(abs, ρsum.data - to_lab(fsd, ρsd, 20.0).data)
```

The two agree to the solver's tolerance.

### Per-subsystem tables

In the bare basis `jumps` and `dephasing` are given per child, as `child => R` and `child => g` pairs in a vector, a tuple or a `Dict`.
Each table is in that child's kept order and stands for the rank-one operators on that child's axis.
A raw basis axis takes no table.
In the subsystem frame the tables act on the rotating-frame density directly, in one pass over `ρ`.

Per-child tables describe noise local to each subsystem, and they are not the dressed tables, even without coupling.
A local jump carries the coherences of the other subsystems along, and local dephasing damps a coherence only through the axes on which its two states differ.
The dressed tables treat every eigenstate of the node on its own.
Without coupling the two models agree on populations only.
The dressed equivalent of a per-child table is a set of dressed `c_ops` `V' * kron(…) * V`, one per rank-one operator of the table.

This gives the decay of the last example as a table of transmon 1.
It compares the result with the dressed equivalent, and with a dressed table that has the same rate between the dressed states of each pair of levels.
The coherence between the two states of transmon 2 is printed last, in both models.

```@example qt
R = zeros(6, 6); R[1, 2] = γ                                         # rate from state 2 to state 1 of transmon 1
Lt, ft = drive_liouvillian(sys, drive; basis=:bare, jumps=[t1 => R])
ρt = mesolve(Lt, ρ0, [0.0, 20.0]; tol..., progress_bar=Val(false)).states[end]
ρt_dressed = to_dressed(sys, to_lab(ft, ρt, 20.0); density=true)

Lc, fc = drive_liouvillian(sys, drive; c_ops=[V' * kron(I6, M) * V])  # the dressed equivalent
ρc = to_lab(fc, mesolve(Lc, to_dressed(sys, ρ0; density=true), [0.0, 20.0]; tol..., progress_bar=Val(false)).states[end], 20.0)

Rd = zeros(36, 36)                                                   # a dressed table, a different noise model
for j in 1:6
    Rd[dressed_index(sys, root, (1, j)), dressed_index(sys, root, (2, j))] = γ
end
Ldt, fdt = drive_liouvillian(sys, drive; jumps=Rd)
ρdt = to_lab(fdt, mesolve(Ldt, to_dressed(sys, ρ0; density=true), [0.0, 20.0]; tol..., progress_bar=Val(false)).states[end], 20.0)

a, b = dressed_index(sys, root, (1, 1)), dressed_index(sys, root, (1, 2))
(tables_vs_equivalent=maximum(abs, ρt_dressed.data - ρc.data), dressed_tables=maximum(abs, ρdt.data - ρc.data),
 coherence_local=abs(ρc[a, b]), coherence_dressed_tables=abs(ρdt[a, b]))
```

The per-child table matches its dressed equivalent to the solver's tolerance.
The dressed table does not.
In the local model the decay of transmon 1 carries the coherence of transmon 2 down with it.
Each jump of the dressed table acts on its own and does not, so less of that coherence reaches the lower states.

The bare basis has two sets of kernels, chosen with `kernels`.
The default `:reference` is the one described above and stays the oracle for the other.
`kernels=:fast` gives the same equation to rounding.
It forms 2π times each coefficient.
Where drives share the product of a term of `H₀`, it adds their coefficients times their values at `t`, with the coefficient of a one-factor term they join, into one sum, and on the host it forms the term's other factor times the term's coefficient plus that sum on the diagonal, all before they meet the density.
These must stay finite, where `:reference` can stay finite for a density small enough.
A term of `H₀`, or the diagonal of `H₀`, whose coefficient times 2π is not finite is refused by `:fast` at build with an `ArgumentError`, and no drive shares a host product whose coefficient times the term's other factor is not finite.
So are the local operators of one child whose damping, rates or sum of `M†M` is not finite.
It reads each local operator by the exact zeros of its matrix in double precision.
A diagonal one, or one with a single nonzero entry off the diagonal, joins the per-child tables, and any other costs two products along its axis, with the `M†M` of all of them summed per axis at build and applied once.
It applies the Hamiltonian and the local operators factor by factor along their axes, with BLAS on the host and with a kernel of its own on the device, at every size of a factor.
The damping of the tables and the separable diagonal of `H₀` are applied in the pass that forms the output, and the jump rates in one more pass for each child that has any.
In an operator as given (a port, a term factor, a drive operator or a local `M`), imaginary parts no larger than `eps(Float64)^2` times the largest entry of that operator in magnitude are dropped, and the operator is stored real.
The sum `M†M` it forms is stored real only when its imaginary parts are exactly zero.
On the device a real factor is applied with real arithmetic, and on the host as a complex matrix with a zero imaginary part.
A drive whose port is one factor equal to a factor of a term of `H₀` on the same child may share that term's product, its share added to the coefficient of a one-factor term or to the second product of a two-factor term, where that costs no more.
A term shares the product of one of its factors, the first that a drive asks for.
Equal means equal entry by entry as stored, after the rule above, so a port and the same port with imaginary parts under the threshold are equal.
A part of the answer far smaller than the rest that passes through a complex factor of about 48 levels or more is right to rounding of its own size on the host and in the products `:fast` makes itself, and on the device only to rounding of the size of all terms in the reference path (cuTENSOR forms the product in the Gauss form at some shapes), which `:fast` also takes for a `KronFreeOperator` in `c_ops`.
An operator stored as global bands on raw axes, and a `KronFreeOperator` given in `c_ops`, it applies as `:reference` does.
The dressed basis refuses `kernels=:fast`.

### Hermitian densities

The density given to a `drive_liouvillian` object must be Hermitian, in both bases, and nothing warns when it is not.
Every object is right for a Hermitian input.
A bare object reads only the Hermitian part of its input and returns an exactly Hermitian output, so it projects an input that is not Hermitian.
A dressed object does not project. It uses such an input as given and the result is not specified, and in the lab frame or with tables its output is not Hermitian either.
To get a channel or a process matrix, evolve Hermitian inputs (four for a qubit) and combine the results. Do not evolve `|i⟩⟨j|`.

!!! warning "Two-time correlation functions"
    QuantumToolbox's two-time correlation functions and spectra evolve `A ρ`, which is not Hermitian.
    With `drive_liouvillian` objects they run without an error and return wrong numbers, in both bases.
    For two-time correlations use `drive_hamiltonian(sys, drives, node; basis=:dressed, frame=:lab)` with dense collapse operators and let QuantumToolbox build the full Liouvillian.
    That is fine to a few tens of levels. Tables must first be written out as dense collapse operators.

## One task at a time

An object of this package keeps its work buffers, its coefficients and its time inside, so that a call does not allocate them again, and it serves one task at a time.
Every call that applies or updates it takes a flag on entry and gives it back on exit, and a call that finds the flag taken throws an `ArgumentError` before it writes anything.
So two tasks that apply one object at the same moment end in that error and not in wrong numbers, and so does a coefficient function that applies the object it belongs to.
`copy(L)` gives a task its own object.
`sesolve_map` and `mesolve_map` copy the operator for every trajectory, so they run threaded as they are.
`mcsolve` copies the Hamiltonian for every trajectory and nothing else, so a threaded `mcsolve` runs as it is with dense observables and dense collapse operators.
An object of this package given to it as an observable or as a constant collapse operator is shared between the trajectories. As an observable it usually ends in the error, as a collapse operator it can, and a serial ensemble (`ensemblealg = EnsembleSerial()`) or a dense operator is the way out.
With a `prob_func` of your own QuantumToolbox copies the problem before it calls your function, under its default `safetycopy`, so that runs threaded too.
One object for every trajectory with `safetycopy = false` is not supported. The solve usually ends in the error, and otherwise in an error of QuantumToolbox's own shared callbacks.
The flag sees calls that overlap and not tasks that take turns.
One task that updates the time while another applies, each call alone, is not caught, though over a solve of many calls an overlap is all but certain.
A copy made with `serialize` while another call holds the flag keeps the flag taken and refuses every call, so serialize an object while no call runs on it.
With `basis=:dressed` the static Hamiltonian and the lab-frame driven one are ordinary `Qobj` and `QobjEvo` of host matrices, so they behave as any QuantumToolbox object does. This package does not refuse a state on the device for them, they hold no work buffers of this package, and they have no flag.

## What is not supported

- `mesolve` with a bare Hamiltonian from `drive_hamiltonian` and a density or `c_ops` throws a `DimensionMismatch` inside QuantumToolbox. Use `drive_liouvillian` for densities and noise. With a ket and no `c_ops` it runs, since QuantumToolbox hands it to `sesolve`.
- A bare Hamiltonian and every Liouvillian cannot be formed as a matrix, so `H(p, t)` and `L(p, t)` throw a `MethodError`. A dressed `H(p, t)` forms the matrix.
  To apply an object at a time, use `H(ψ, p, t)`, or `L(operator_to_vector(ρ), p, t)` for a Liouvillian.
  A freshly built object has its drives off until its first update.
- These operators have no inverse. `\` and `ldiv!` on them throw an error.
- Two tasks on one operator object, as above. `sesolve_map` and `mesolve_map` copy the whole operator per trajectory, which costs memory, and `sesolve_map` is not tested on the GPU.
- A driven Hamiltonian as an observable. Only the static `qt_operator` and `qt_hamiltonian` are.
- Two-time correlation functions and spectra with `drive_liouvillian` objects, as above.
- Tables in one basis applied in the other. The dressed basis refuses per-child tables, and the bare basis takes only per-child ones.

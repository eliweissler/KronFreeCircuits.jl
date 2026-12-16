# Time evolution with QuantumToolbox

!!! warning
    Both packages export `Lanczos` and `spectrum`.
    After `using KronFreeCircuits, QuantumToolbox`, qualify them, as in `KronFreeCircuits.Lanczos()`.

`using QuantumToolbox` loads an extension that turns a materialized `System` into QuantumToolbox objects.
`drive_hamiltonian` gives a Hamiltonian for `sesolve`, and `drive_liouvillian` gives a master equation for `mesolve`.
Both work in either of two bases of a node of the tree.

## Bases and nodes

- `basis=:dressed` uses the kept eigenstates of a node, as dense `Qobj`s on the host.
  The keyword `n` takes the first `n` of them in kept order (all of them by default).
  Kept order is the order of `energies(sys, node)`, which the node's selection rule sets and which need not ascend, so the first `n` are not always the `n` lowest.
- `basis=:bare` uses the node's product basis of its children's kept states, each child's in its own kept order.
  The `KronFreeOperator` applies every operator matrix free, on the host or, with `on=CuArray` (and `using CUDA, cuTENSOR`), on the GPU.
  The bare basis refuses `n`.

The node is the root (the default) or one of the root's direct children, passed after the other arguments.
A deeper node throws an `ArgumentError`, and the bare basis of a node is never deeper than its direct children.

Kept order is the index convention everywhere, for the labels of `qt_ket`, the rows of `to_dressed`, the indices of rate tables and the rows and columns of local collapse operators.
The bare basis runs with axis 1 fastest.
In QuantumToolbox's terms the product state `(i, j)` is `tensor(child 2 state j, child 1 state i)`, the reverse of `node.children`.
Written in the order of the children, `tensor` gives a state of the right length and the wrong content.
These objects all carry flat dims, so a state built by hand needs `Qobj(M; dims=N)`.

Time is in ns, Hamiltonians are in rad/ns and rates in 1/ns, with `H/ħ = 2π [H0 − E₀ + Σ_k f_k(t) O_k]`.
Each drive coefficient `f_k(p, t)` is in GHz.
`E₀` is the lowest energy among all kept states of the node whatever `n` is, so both bases and every `n` share one energy zero.

The examples on this page use two coupled transmons with six kept states each.
The root keeps all 36 product states, so the two bases span the same space.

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
In the bare basis both are observables for `e_ops` and `expect`.
`expect` applies them matrix free, and `mesolve` forms one dense N×N array per observable when the solve starts.

## Frames and conversions

`drive_hamiltonian` and `drive_liouvillian` return the object and a `Frame`.
The keyword `frame` chooses between the lab frame and a rotating frame Ω, in which the solver evolves `ψ_I = e^{iΩt} ψ` or `ρ_I = e^{iΩt} ρ e^{−iΩt}`.
`drive_hamiltonian` defaults to `frame=:lab`, and `drive_liouvillian` to `frame=:interaction`.

- In the dressed basis Ω is the diagonal of `2π (H0 − E₀)`. The frame is exact, and only the rotated drives remain.
  Each step applies the phases to the state and multiplies by each port once, so the rotated matrix is never formed.
- In the bare basis Ω is the subsystem frame, the frame of the individual subsystems and not of the coupled Hamiltonian.
  A product state rotates at the sum of its children's energies, and a raw basis axis at the diagonal of its own terms.
  The couplings, their diagonal included, stay in the evolution and are rotated with the drives.

!!! warning "Expectation values in the interaction frame"
    The solver holds the rotated state. `e_ops` are evaluated on it, so in an interaction frame an observable that does not commute with Ω comes out wrong with no error.
    A port is such an observable. In the tests the error was 0.2 to 0.8.
    `drive_liouvillian` is in the interaction frame unless told otherwise.
    There are two right routes.
    Solve with `frame=:lab`, or save the states and evaluate `expect` on `to_lab.(Ref(frame), sol.states, sol.times_states)`.
    Populations in the frame's own basis are the same in both frames.

`to_lab(frame, ψ, t)` takes a state at time `t` back to the lab frame, in the basis it was solved in.
It takes one state. For a whole solution broadcast it over `sol.states` and `sol.times_states`.
When `e_ops` are given, QuantumToolbox keeps only the final state unless `saveat=tlist` is passed.
`sol.times` then still holds every time, and a broadcast of the one state against it runs and is wrong.

`to_dressed(sys, ψ, node)` takes a product-basis state to the dressed basis, as the amplitudes `V† ψ` on the kept states.
A square N×N `Operator` may be a density or a block of N kets, so both conversions ask which.
`density=true` treats it as a density, `V† ρ V` in `to_dressed` and both sides rotated in `to_lab`.
`density=false` treats it as a block of kets.
Unset, `to_dressed` throws an `ArgumentError` for such an operator, and `to_lab` follows its frame, a ket frame throwing as well.

A frame belongs to the object it came with and to that object's basis, and its `show` names the basis.
So a bare state bound for the dressed basis goes through `to_lab` with the bare frame first and through `to_dressed` after.
The other order is accepted and wrong, since the bare frequencies are not those of the dressed states.
In the tests it was off by 0.21 and 0.30.
The first `to_lab` of a session with a bare interaction frame logs a one-time reminder of this order.

The phases count from `t = 0`.
A solve that starts at `t0 ≠ 0` in an interaction frame needs its start state in that frame, `to_lab(frame, ψ0, -t0)`.

This drives the charge of transmon 1 at the lowest transition frequency and follows the charge itself, from the bare basis in the interaction frame.
The charge from `e_ops` in the rotating frame is compared with a lab-frame solve, and so is the charge from the converted states.
The populations of the three lowest dressed states come last, with the deviation that the other order of conversions gives.

```@example qt
E = energies(sys)
f(p, t) = 0.05 * cos(2π * (E[2] - E[1]) * t)                        # GHz, at the lowest transition
drive = [(:phi_1, nport()) => f]
n1 = qt_operator(sys, (:phi_1, nport()); basis=:bare)                # charge of transmon 1
ψ0 = qt_ket(sys, (1, 1); basis=:bare)
tlist = range(0, 10; length=11)

H, frame = drive_hamiltonian(sys, drive; basis=:bare, frame=:interaction)
sol = sesolve(H, ψ0, tlist; e_ops=[n1], saveat=tlist, progress_bar=Val(false))
ψlab = to_lab.(Ref(frame), sol.states, sol.times_states)            # lab frame, still the bare basis
n_rotated = real.(sol.expect[1, :])                                  # e_ops on the rotated states
n_converted = real.(expect.(Ref(n1), ψlab))

Hlab, _ = drive_hamiltonian(sys, drive; basis=:bare, frame=:lab)
n_lab = real.(sesolve(Hlab, ψ0, tlist; e_ops=[n1], progress_bar=Val(false)).expect[1, :])

p = abs2.(to_dressed(sys, ψlab[end]).data)                           # to_lab first, then to_dressed
p_other = abs2.(to_lab(frame, to_dressed(sys, sol.states[end]), 10.0).data)
(rotated=maximum(abs, n_rotated - n_lab), converted=maximum(abs, n_converted - n_lab),
 populations=round.(p[1:3]; digits=4), other_order=maximum(abs, p_other - p))
```

The charge from `e_ops` in the rotating frame misses the lab value by the amount under `rotated`.
The converted states give the lab value to the solver's tolerance.

## Schrödinger evolution

`drive_hamiltonian(sys, [key => f, ...], node; basis, frame)` builds `H(t)` for `sesolve`.
Each `key` is a port `(mode, port)` or a joint port `[(mode, port), ...]`.
A bare-basis drive needs its port formed by the child that owns the mode.
A dressed drive uses the node's own port if it has one, and otherwise projects the children's ports onto the kept states.

In the dressed basis in the lab frame a real port keeps its term real.
A coefficient that returns a complex value with a nonzero imaginary part then throws an `ArgumentError` during the solve.
The interaction frame and the bare basis take complex coefficients.

`qt_ket(sys, labels)` stacks several initial states into one `Operator`, and `sesolve` evolves them together, which is cheaper than separate solves.
For the bare basis, build `H` with `batch=true`.
That `H` takes blocks of any width but not a single ket.

This drives transmon 1 from three product states at once.

```@example qt
H, frame = drive_hamiltonian(sys, drive; basis=:bare, frame=:interaction, batch=true)
ψ0 = qt_ket(sys, [(1, 1), (2, 1), (1, 2)]; basis=:bare)              # three bare product states, one block
sol = sesolve(H, ψ0, range(0, 20; length=21); progress_bar=Val(false))
U = to_dressed(sys, to_lab(frame, sol.states[end], 20.0))            # dressed amplitudes at t = 20 ns, one column each
round.(abs2.(U[1:4, :]); digits=3)                                   # populations of the four lowest dressed states
```

### Evolving a child node

A child node evolves in its own bases.
The dressed basis is then the child's own kept eigenstates, and the bare basis is the product of its children's kept states.

Here three transmons form the tree `root(pair(1, 2), 3)`, and a drive on transmon 1 evolves the `pair` node alone, in both bases.
The pair keeps 20 of its 36 product states, so the dressed solve is the truncated model and the bare solve runs in the full product space.
The two agree to the printed digits here, although they start from slightly different states, the dressed state of label `(1, 1)` and the product state itself.
A strong drive reaches the states left out and moves them apart.
In a test that kept 6 of 12 states a 0.4 GHz drive did so by 8e-2 in 20 ns.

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
ψd = sesolve(Hd, qt_ket(sys3, (1, 1), pair), [0.0, 20.0]; progress_bar=Val(false)).states[end]
ψb = sesolve(Hb, qt_ket(sys3, (1, 1), pair; basis=:bare), [0.0, 20.0]; progress_bar=Val(false)).states[end]
pd = abs2.(to_lab(frd, ψd, 20.0).data[1:4])                            # dressed populations, from the dressed solve
pb = abs2.(to_dressed(sys3, ψb, pair).data[1:4])                        # and from the product-basis solve
round.([pd pb]; digits=3)
```

## Noisy evolution

`drive_liouvillian(sys, drives, node; basis, c_ops, jumps, dephasing, n, frame)` builds the Lindblad equation
`dρ/dt = −i [H(t), ρ] + Σ_k (L_k ρ L_k† − ½ {L_k† L_k, ρ})` for `mesolve(L, ρ0, tlist)`.
`H(t)` is that of `drive_hamiltonian` for the same drives.
The drive coefficients must return real numbers, and each drive port must be Hermitian.
A complex value with an imaginary part of exactly zero passes as its real part.
The Liouvillian, `n²×n²` or `N²×N²`, is never formed.

The collapse operators come in two forms, which may be given together and whose dissipators add.

- `c_ops` are general collapse operators with their rates inside, as in QuantumToolbox, in a vector, a tuple or a generator.
- `jumps` and `dephasing` are rate tables. `jumps[i, j]` is the rate from state `j` to state `i` and stands for `√jumps[i, j] |i⟩⟨j|`. `dephasing[l]` stands for `√(2 dephasing[l]) |l⟩⟨l|`.
  Rates must be real, finite and not negative. The diagonal of `jumps` is ignored, so a rate-equation generator can be passed as it is.

`c_ops` is sized for a handful to a few tens of operators.
The tables are for thousands of rank-one terms.
At N = 576 the tables added about 21 % on the host and 14 % on the GPU to the cost of the commutator, while the same noise given as 138 local `c_ops` was 94 and 160 times slower.

### General collapse operators in the dressed basis

In the dressed basis each collapse operator is an `n×n` matrix or `Operator` on the kept states, dense, complex and not necessarily Hermitian.
The tables are one `n×n` matrix and one vector for the kept states.
They describe the secular model, in which populations exchange through the jumps and every coherence decays on its own, and with tables alone a step costs one product per drive.

This gives the `pair` node a decay through the charge of transmon 1, as one operator, and a dephasing that grows with the level.
It compares the result with QuantumToolbox's own `mesolve` given the same operators in the lab frame.

```@example qt
n = 10
P = port(sys3, :phi_1, nport(), pair)[1:n, 1:n]
C = sqrt(1e-3) * triu(P, 1)                                          # decay through the charge, rate inside
D = Diagonal(sqrt(2e-4) .* (0:n-1))                                  # dephasing that grows with the level
ρ0 = ket2dm(qt_ket(sys3, (1, 1), pair; n))

L, frame = drive_liouvillian(sys3, pdrive, pair; c_ops=[C, D], n)
ρ = to_lab(frame, mesolve(L, ρ0, [0.0, 20.0]; progress_bar=Val(false)).states[end], 20.0)

H, _ = drive_hamiltonian(sys3, pdrive, pair; n)                      # the lab frame
ρ_qt = mesolve(H, ρ0, [0.0, 20.0], [Qobj(C; dims=n), Qobj(Matrix(D); dims=n)]; progress_bar=Val(false)).states[end]
(difference=maximum(abs, ρ.data - ρ_qt.data), populations=round.(real(diag(ρ.data))[1:4]; digits=3))
```

The two agree to the solver's tolerance.
Give the collapse operators to `drive_liouvillian` and not to `mesolve`.
`mesolve(L, ρ0, tlist, c_ops)` with this `L` runs and adds QuantumToolbox's own `N²×N²` dissipator, which is wrong in the interaction frame since QuantumToolbox does not rotate the operators.

### The bare basis

In the bare basis each element of `c_ops` takes one of three forms.

- `child => M` is a local operator, the matrix `M` in the kept eigenbasis of one child and the identity on the other axes.
  `M` may be any complex matrix. `child` is the `Node` or `GivenSystem` in `node.children` or its axis index.
  A child that is a raw basis has no kept eigenbasis and takes one of the next two forms.
- A `KronFreeOperator` on the node's product basis, such as one from `port_operator`, Hermitian or not.
  The `hermitian` flag of an operator built by hand is spot-checked at build, not proven.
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
ρb = mesolve(Lb, ρ0, [0.0, 20.0]; progress_bar=Val(false)).states[end]
ρb_dressed = to_dressed(sys, to_lab(fb, ρb, 20.0); density=true)    # to_lab first, then to_dressed

V = eigenvectors(sys)
I6 = Matrix(I, 6, 6)
O2_dense = O2 * Matrix{ComplexF64}(I, 36, 36)
Ld, fd = drive_liouvillian(sys, drive; c_ops=[V' * kron(I6, M) * V, V' * (0.05 * O2_dense) * V])
ρd = mesolve(Ld, to_dressed(sys, ρ0; density=true), [0.0, 20.0]; progress_bar=Val(false)).states[end]
maximum(abs, ρb_dressed.data - to_lab(fd, ρd, 20.0).data)
```

The bare and the dressed solves agree to the solver's tolerance.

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
ρt = mesolve(Lt, ρ0, [0.0, 20.0]; progress_bar=Val(false)).states[end]
ρt_dressed = to_dressed(sys, to_lab(ft, ρt, 20.0); density=true)

Lc, fc = drive_liouvillian(sys, drive; c_ops=[V' * kron(I6, M) * V])  # the dressed equivalent
ρc = to_lab(fc, mesolve(Lc, to_dressed(sys, ρ0; density=true), [0.0, 20.0]; progress_bar=Val(false)).states[end], 20.0)

Rd = zeros(36, 36)                                                   # a dressed table, a different noise model
for j in 1:6
    Rd[dressed_index(sys, root, (1, j)), dressed_index(sys, root, (2, j))] = γ
end
Ldt, fdt = drive_liouvillian(sys, drive; jumps=Rd)
ρdt = to_lab(fdt, mesolve(Ldt, to_dressed(sys, ρ0; density=true), [0.0, 20.0]; progress_bar=Val(false)).states[end], 20.0)

a, b = dressed_index(sys, root, (1, 1)), dressed_index(sys, root, (1, 2))
(tables_vs_equivalent=maximum(abs, ρt_dressed.data - ρc.data), dressed_tables=maximum(abs, ρdt.data - ρc.data),
 coherence_local=abs(ρc[a, b]), coherence_dressed_tables=abs(ρdt[a, b]))
```

The per-child table matches its dressed equivalent to the solver's tolerance.
The dressed table does not.
In the local model the decay of transmon 1 carries the coherence of transmon 2 down with it.
Each jump of the dressed table acts on its own and does not, so less of that coherence reaches the lower states.

### Hermitian densities

Every `drive_liouvillian` object reads only the Hermitian part of its input and returns an exactly Hermitian output.
An input that is not Hermitian is projected without an error.
The commutator is formed from a single product, so a channel is reconstructed from Hermitian inputs (four for a qubit) and not from the operator basis `|i⟩⟨j|`.

!!! warning "Two-time correlation functions"
    QuantumToolbox's two-time correlation functions and spectra evolve `A ρ`, which is not Hermitian.
    With these objects they run and return wrong numbers without an error, off by 0.4 to 33 in relative terms in the tests.
    For two-time correlations use `drive_hamiltonian(sys, drives, node; basis=:dressed, frame=:lab)` with dense collapse operators and let QuantumToolbox build the full Liouvillian.
    That is fine to a few tens of levels. Tables must first be written out as dense collapse operators.

With `on=CuArray` the operator and the state live on the GPU, in either basis. Give `ρ0` there too.

## What is not supported

- `mesolve` with a bare Hamiltonian from `drive_hamiltonian` throws. Use `drive_liouvillian` for densities.
- A bare object cannot be formed as a matrix, so `H(p, t)` throws a `MethodError`.
  To apply an object at a time, use `H(ψ, p, t)`, or `L(operator_to_vector(ρ), p, t)` for a Liouvillian.
  A freshly built object has its drives off until its first update.
- `\` and `ldiv!` on these operators throw an `ArgumentError`.
- One operator object keeps its scratch inside and is not safe to apply from several threads at once.
  `sesolve_map` and `mesolve_map` copy the whole operator per trajectory, which costs memory, and they are not tested on the GPU.
- Only the static bare objects, `qt_operator` and `qt_hamiltonian`, are observables. The `H` of `drive_hamiltonian` is not.
- Two-time correlation functions and spectra with `drive_liouvillian` objects, as above.
- Tables in one basis applied in the other. The dressed basis refuses per-child tables, and the bare basis takes only per-child ones.

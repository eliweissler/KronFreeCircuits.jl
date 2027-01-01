# Time evolution with QuantumToolbox

!!! warning
    Both packages export `Lanczos` and `spectrum`.
    After `using KronFreeCircuits, QuantumToolbox`, write them as `KronFreeCircuits.Lanczos()` and `KronFreeCircuits.spectrum`.

With QuantumToolbox loaded, a solved `System` gives QuantumToolbox objects for time evolution.
The functions for this live in a module of their own, and `using KronFreeCircuits.TimeEvolution` brings them into scope.
`drive_hamiltonian` builds a driven Hamiltonian for `sesolve`, and `drive_liouvillian` builds a master equation for `mesolve`.
[Time evolution of two transmons](@ref) runs each workflow once, from a π pulse to a noisy CZ gate.
This page covers the conventions, and [Limitations and pitfalls](@ref "Time evolution") lists what can go wrong.

The examples here use two coupled transmons that keep six states each, and the root keeps all 36 product states.
Run them from the package's `test/fixtures/generated` (see [Getting started](@ref)).

```@example qt
using KronFreeCircuits, KronFreeCircuits.TimeEvolution, QuantumToolbox, LinearAlgebra

spec = load_spec("two_transmons.json")
leaf(i) = Node([Symbol("phi_$i") => ChargeBasis(15)]; keep=lowest(6), ports=[(Symbol("phi_$i"), nport())])
t1, t2 = leaf(1), leaf(2)
root = Node([t1, t2]; solver=Dense(), keep=lowest(36), ports=[(:phi_1, nport())])
sys = materialize(root, spec, (E_J1=30.0, E_C1=1.2, n_g1=0.25, E_J2=25.0, E_C2=1.0, n_g2=0.0, g=0.3))
```

## Bases and nodes

Time is in ns, drive amplitudes in GHz and rates in 1/ns.
The Hamiltonian is `H/ħ = 2π [H0 − E₀ + Σ_k f_k(t) O_k]`, with `E₀` the lowest kept energy of the node.

Every function takes `basis=:dressed`, the default, or `basis=:bare`.

- The dressed basis is the node's kept eigenstates, as dense matrices.
  The keyword `n` keeps only the first `n` of them.
- The bare basis is the product of the children's kept states.
  The Hamiltonian is applied matrix free and never formed, so this is the basis for nodes too large for dense matrices.

Use the dressed basis when the node's kept states fit as dense matrices and the noise is a rate between dressed states.
Use the bare basis when the node is too large for that, or when the noise is given per subsystem.

States are numbered in kept order, the order of [`energies`](@ref)`(sys, node)`, which is energy order only with [`lowest`](@ref).
Kept order indexes labels, table entries, local operators and [`to_dressed`](@ref).
A leaf's bare basis is its own basis.

In the bare basis the first child's index runs fastest.
In QuantumToolbox's terms the product state `(i, j)` is `tensor(child 2 state j, child 1 state i)`, the reverse of `node.children`, so build states with `qt_ket`.

```@example qt
ψ = qt_ket(sys, (2, 3); basis=:bare)               # transmon 1 in its state 2, transmon 2 in its state 3
ψ.data == tensor(basis(6, 2), basis(6, 1)).data     # basis(6, k) counts from 0, child 2 comes first
```

These objects carry flat dims, so wrap a state built by hand as `Qobj(M; dims=N)`.
Give a stack of kets for [`evolution_gradient`](@ref) without `dims`, as in `Qobj(V[:, [i, j]])` for the columns `i` and `j` of a matrix `V`.
`qt_hamiltonian` and `qt_operator` give static operators for `e_ops` and `expect`, and `qt_operator` leaves out the 2π.
A port key is `(mode, port)`, such as `(:phi_1, nport())` for the charge of mode `phi_1`, or a vector of keys for their product.

Everything acts on the root by default.
To evolve one of the root's direct children instead, pass it after the other arguments.
If that child drops product states, its dressed and bare solves are different models (see [Limitations and pitfalls](@ref "Time evolution")).

## Frames and conversions

Both builders take `frame=:lab` or `frame=:interaction`.
`drive_hamiltonian` defaults to the lab frame and `drive_liouvillian` to the interaction frame.

- In the dressed basis the interaction frame removes `H0` exactly, and only the drives remain.
- In the bare basis it rotates each subsystem at its own energies, and the coupling stays in the evolution.

The lab frame follows the fast phases of `H0`, so it needs tighter tolerances for the same accuracy.
The examples use `reltol=1e-8, abstol=1e-10` throughout.

In an interaction frame, `e_ops` give correct populations but wrong values for other observables, so solve with `frame=:lab` or convert the states first.

`to_lab(frame, ψ, t)` takes one state at time `t` back to the lab frame, in the basis it was solved in.
For a whole solution, broadcast it as `to_lab.(Ref(frame), sol.states, sol.times_states)`, and pass `saveat=tlist` if you also give `e_ops`.
`to_dressed(sys, ψ)` takes a bare state to the dressed basis, and `density=true` marks a density matrix.
Call `to_lab` before `to_dressed`, since the other order runs and gives wrong amplitudes.
A solve in an interaction frame that starts at `t0 ≠ 0` needs its initial state rotated as `to_lab(frame, ψ0, -t0)`.
To go from the dressed basis back to the bare one, with every product state kept, use `V * ψd` or `V * ρd * V'` with `V = eigenvectors(sys)`.

## Schrödinger evolution

`drive_hamiltonian(sys, drives)` returns the Hamiltonian and its frame.
`drives` is a vector of pairs `port => f`, even for a single drive, and `f(p, t)` returns the drive amplitude in GHz.
An empty vector gives the undriven problem.

To evolve several initial states in one solve, give `qt_ket` a vector of labels.
In the bare basis, build the Hamiltonian with `batch=true` for this.
[Many initial states](@ref) shows a function that also spreads them over threads.

This drives the charge of transmon 1 at the lowest transition frequency of the circuit, starting from a superposition of the two lowest states of transmon 1.
It reads the charge of transmon 1 from `e_ops` in the interaction frame, from the converted states, and from a lab-frame solve.
It then converts the final state to the dressed basis in both orders.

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

The charge from `e_ops` in the interaction frame is off by the amount under `rotated`.
The converted states match the lab-frame solve to the solver's tolerance.
Converting in the wrong order gives amplitudes off by about their own size.

### A flux pulse on a SQUID

A changing flux through a SQUID changes the energies in front of `cos(φ)` and `sin(φ)`.
The ports `cosphi()` and `sinphi()` are the drives for it, and each takes its own coefficient.

Here a second junction of energy `E_S` closes a loop with the junction of a transmon, and the loop holds the reduced flux `x`.
Its energy is `−E_S cos(φ − x)`, or `−E_S cos(x) cos(φ) − E_S sin(x) sin(φ)`.
The circuit is solved at `x0`, and the drives are the change from there.

```@example squid
using KronFreeCircuits, KronFreeCircuits.TimeEvolution, QuantumToolbox
T(c, p) = Term(Coefficient(c, [:E_S, :x0]), [Factor(:phi_1, p)])
junction = [T("-E_S*cos(x0)", cosphi()), T("-E_S*sin(x0)", sinphi())]
leaf = Node([:phi_1 => ChargeBasis(20)]; keep=lowest(8), ports=[(:phi_1, cosphi()), (:phi_1, sinphi())])
θ = (E_J=12.0, E_C=0.3, n_g=0.0, E_S=8.0, x0=0.5)
sys = materialize(leaf, load_spec("transmon.json"), θ; extra_terms=junction)

x(t) = θ.x0 + 0.8 * sin(π * t / 2)^2                                 # up and back in 2 ns
drives = [(:phi_1, cosphi()) => (p, t) -> -θ.E_S * (cos(x(t)) - cos(θ.x0)),
          (:phi_1, sinphi()) => (p, t) -> -θ.E_S * (sin(x(t)) - sin(θ.x0))]
H, _ = drive_hamiltonian(sys, drives)
ψ = sesolve(H, basis(8, 0), [0.0, 2.0]; reltol=1e-8, abstol=1e-10, progress_bar=Val(false)).states[end]
1 - abs2(ψ.data[1])                                                  # population that left the ground state, small since 2 ns is slow
```

The pulse here acts on one junction only.
The right split of a changing flux between the junctions depends on the capacitances of the loop, and any other split needs a drive on the charge in proportion to `dx/dt`.

### Enough kept states for a flux pulse

A flux pulse moves the potential, while the kept states belong to the circuit at rest.
When the pulse moves the phase far, it takes many of these states to describe the moved ones.
A node that keeps too few gives a wrong result without an error.

Here a flux pulse moves a fluxonium by about a radian and back, once with 8 kept states and once with 24.

```@example flux
using KronFreeCircuits, KronFreeCircuits.TimeEvolution, QuantumToolbox
E_L, T = 1.0, 6.0
δ(t) = 3.0 * sin(π * t / T)^2                                        # in rad
spec = load_spec("fluxonium.json")

function pulsed(keep)
    leaf = Node([:phi_1 => PhaseGrid(-8π, 8π, 401)]; keep=lowest(keep), ports=[(:phi_1, phiport())])
    sys = materialize(leaf, spec, (; E_J=4.0, E_C=1.0, E_L, varphi_ext=0.0))
    H, _ = drive_hamiltonian(sys, [(:phi_1, phiport()) => (p, t) -> E_L * δ(t)]; frame=:interaction)
    sol = sesolve(H, qt_ket(sys, 1), range(0, T, 201); reltol=1e-8, abstol=1e-10, progress_bar=Val(false))
    return (ground=abs2(sol.states[end].data[1]), top_population=top_population(sys, sol.states))
end
pulsed(8), pulsed(24)
```

[`top_population`](@ref) is the largest population that the saved states have in the highest quarter of the kept states.
With 8 states it is far from zero, and the final population of the ground state is wrong in the second digit.
Save states during the pulse as here, since at its end this population is often small again.
[`evolution_gradient`](@ref) keeps track of it on its own and warns above `1e-4`.

The first cure is to keep more states, both in the node and in the child that holds the driven mode.
The second is to let the basis follow the pulse.
For a junction in a loop with an inductor, `E_L (φ + φ_ext + δ(t))²/2 − E_J cos(φ)`, the phase `φ + κ δ(t)` turns the flux pulse into four drives.

| port | coefficient |
|---|---|
| `phiport()` | `E_L (1 − κ) δ(t)` |
| `cosphi()` | `−E_J (cos(κ δ(t)) − 1)` |
| `sinphi()` | `−E_J sin(κ δ(t))` |
| `nport()` | `κ δ′(t) / 2π` |

Here `δ` is in rad and its time derivative `δ′` in rad/ns.
The states at the start and the end are unchanged if `δ` is zero there.
Any number `κ` gives the same result once enough states are kept, so two values of `κ` also check the calculation.
Choose it so that `κ δ` cancels the motion of the minimum.
In a tunable coupler this reduced the states needed from 200 to 90, while for the fluxonium above it helps little.

## Noisy evolution

`drive_liouvillian(sys, drives; c_ops, jumps, dephasing)` builds the Lindblad equation
`dρ/dt = −i [H(t), ρ] + Σ_k (L_k ρ L_k† − ½ {L_k† L_k, ρ})` for `mesolve(L, ρ0, tlist)`, with `H(t)` from the same drives as `drive_hamiltonian`.
Here the drive amplitudes must be real and the drive ports Hermitian.
The Liouvillian is applied without being formed.

Noise comes in two forms, and both can be given together.

- `c_ops` are collapse operators with their rates inside, as in QuantumToolbox.
- `jumps` and `dephasing` are rate tables.
  `jumps[i, j]` is the rate from state `j` to state `i`, the operator `√jumps[i, j] |i⟩⟨j|`.
  `dephasing[l]` is the operator `√(2 dephasing[l]) |l⟩⟨l|`, so the coherence between states `k` and `l` decays at `dephasing[k] + dephasing[l]`.

Use the tables for many rank-one jumps, and `c_ops` for a few general operators.

Give collapse operators to `drive_liouvillian` and not to `mesolve`, which would not rotate them into the interaction frame.
For QuantumToolbox's own `mesolve` with collapse operators, use a lab-frame dressed `H` and wrap each operator.

```@example qt
H, _ = drive_hamiltonian(sys, drive)                                 # dressed basis, lab frame
C = sqrt(0.05) * triu(port(sys, :phi_1, nport()), 1)                 # a decay through the charge of transmon 1
ρ0 = ket2dm(qt_ket(sys, (2, 1)))                                     # transmon 1 excited
ρ = mesolve(H, ρ0, [0.0, 1.0], [Qobj(C; dims=36)]; tol..., progress_bar=Val(false)).states[end]
nothing # hide
```

The density must be Hermitian, and QuantumToolbox's two-time correlation functions do not work with these objects (see [Limitations and pitfalls](@ref "Time evolution")).

### Collapse operators in the dressed basis

Each collapse operator is an `n×n` matrix on the kept states.
The tables are an `n×n` matrix and a vector of `n` rates.
They give the secular model, in which populations move through the jumps and each coherence decays on its own.
[Time evolution of two transmons](@ref) uses both forms.

### The bare basis

Each element of `c_ops` takes one of three forms.

- `child => M` is a matrix in one child's kept eigenbasis, the identity on the other children.
  `child` is the child node or its index.
- A `KronFreeOperator` acts on the whole product basis, such as one from [`port_operator`](@ref).
- `(O, c)` stands for `c O`.

The tables are given per child, as `child => R` and `child => g` pairs in that child's kept order.

This gives transmon 1 a decay as a local operator, transmon 2 a charge noise as a `KronFreeOperator`, and transmon 2 a decay as a table.

```@example qt
γ = 0.05                                                             # 1/ns
M = zeros(6, 6); M[1, 2] = sqrt(γ)                                   # transmon 1 from its state 2 to its state 1
O2 = port_operator(sys, (:phi_2, nport()))                           # charge of transmon 2, matrix free
R = zeros(6, 6); R[1, 2] = γ                                         # transmon 2 from its state 2 to its state 1, as a rate
ρ0 = ket2dm((qt_ket(sys, (2, 1); basis=:bare) + qt_ket(sys, (2, 2); basis=:bare)) / √2)

Lb, fb = drive_liouvillian(sys, drive; basis=:bare, c_ops=[t1 => M, (O2, 0.05)], jumps=[t2 => R])
ρb = mesolve(Lb, ρ0, [0.0, 20.0]; tol..., progress_bar=Val(false)).states[end]
ρd = to_dressed(sys, to_lab(fb, ρb, 20.0); density=true)             # to_lab first, then to_dressed
round.(real.(diag(ρd.data))[1:4]; digits=3)                          # populations of the four lowest dressed states
```

The decay of transmon 1 has moved more than half the population into the two lowest dressed states by 20 ns.

A collapse operator that spans both children, such as the summed charge `n₁ + n₂`, is a `KronFreeOperator` built from [`KronFreeCircuits.AxisTerm`](@ref)s.

```@example qt
using KronFreeCircuits: KronFreeOperator, AxisTerm, DenseOp
n_1 = Matrix(port(sys, :phi_1, nport(), t1))                         # charge of transmon 1 on its kept states
n_2 = Matrix(port(sys, :phi_2, nport(), t2))
Nsum = KronFreeOperator([6, 6], [AxisTerm(1.0, [(1, DenseOp(n_1))]), AxisTerm(1.0, [(2, DenseOp(n_2))])])
Ls, fs = drive_liouvillian(sys, drive; basis=:bare, c_ops=[(Nsum, 0.05)])
nothing # hide
```

`kernels=:fast` applies the same equation with fused kernels that make fewer passes over the density, and it agrees with the default to rounding.
It gains most with local `c_ops`, which it applies with fewer products along their own axes.
The lowering operator of a resonator, or a loss shared by two of them, has nonzero entries on one or two diagonals only and costs a small part of a call.
Entries of rounding size off those diagonals count as nonzero and keep the slower products, so clear them first when you know the operator is a ladder.
The default is the simpler code that `:fast` is tested against, and the dressed basis does not take `:fast`.

### Per-subsystem tables

Per-child tables are local noise, a different model from dressed tables even without coupling (see [Limitations and pitfalls](@ref "Time evolution")).
Their dressed equivalent is one dressed `c_op` `V' * kron(…) * V` per entry of the table, with axis 1 last in `kron`.

## Short pulses and idle times

While every drive is zero the state may not move at all.
This is so in the interaction frame of the dressed basis, and in the lab frame for the ground state.
The solver then sees no error and makes its steps longer and longer, and it can step over the next pulse without noticing.
No tolerance prevents this.

Here a pulse of 2 ns comes after 15 ns of waiting.

```@example qt
late(p, t) = 15 < t < 17 ? 0.5 * sin(π * (t - 15) / 2)^2 * cos(2π * (E[2] - E[1]) * t) : 0.0
Hs, _ = drive_hamiltonian(sys, [(:phi_1, nport()) => late]; frame=:interaction)
ground(; kw...) = abs2(sesolve(Hs, qt_ket(sys, 1), [0.0, 30.0]; tol..., progress_bar=Val(false), kw...).states[end].data[1])
(plain=ground(), stops=ground(tstops=[15.0, 17.0]))
```

The plain solve leaves the ground state fully populated, as if there were no pulse.
[`skipped_pulse_check`](@ref) gives a callback that turns this into an error.

```@example qt
try
    ground(callback=skipped_pulse_check(Hs))
catch e
    println(e.msg)
end
```

After each step the check samples every drive and compares it with the smooth curve that the solver can follow within one step.
What is left over, times the size of the drive's port, is the angle by which the state could be off.
The check throws when this angle is above 1e-3 rad, or above `100 reltol` rad if that is more.

There are two cures.

- `shortest_feature` is the length in ns of the shortest pulse, gap or ramp in the drives.
  No step is then longer than a third of it.
- `tstops` takes the edges of the pulses, and the solver steps exactly on them.
  Give both edges of every pulse, since after the start alone the next step can still jump over the rest.

```@example qt
ground(callback=skipped_pulse_check(Hs; shortest_feature=2.0))
```

[`evolve_states`](@ref), [`logical_channel`](@ref) and [`evolution_gradient`](@ref) make this check on their own and take `shortest_feature` as a keyword.
A `sesolve` or `mesolve` of your own is checked only with the callback.

Two cases stay silent.

- Without `shortest_feature` the check samples the drives 20 000 times over the whole solve, so it can miss a pulse shorter than about a ten thousandth of it.
- With `shortest_feature` it trusts your number, so a pulse much shorter than that can be missed.

## Gate fidelity

[`average_gate_fidelity`](@ref) compares a gate with a target unitary, averaged over all pure input states, and counts leakage as an error.
The gate is a matrix, a list of Kraus operators, or a function that takes an input matrix to the output.

[`logical_channel`](@ref) makes that function from a master equation.
It evolves the logical states you name by their bare labels, and it returns only their block of the result.
For a circuit that is a single leaf, name them by their numbers instead, as in `[1, 2]` for the two lowest states.

Here two logical states sit for 1 ns while transmon 2 decays, and the target is to leave them alone.

```@example qt
Li, fi = drive_liouvillian(sys, []; basis=:bare, jumps=[t2 => R])    # no drive, transmon 2 decays as above
labels = [(1, 1), (1, 2)]                                            # transmon 2 in its state 1 or 2
idle = logical_channel(sys, Li, fi, labels, 1.0)

Ei = [E[dressed_index(sys, l)] for l in labels]
undo = Diagonal(cis.(2π * (Ei .- Ei[1]) * 1.0))                      # takes out the phase from the energy difference
target = Matrix(I, 2, 2)
(plain=average_gate_fidelity(idle, target), corrected=average_gate_fidelity(idle, target; correction=undo))
```

The `correction` is any unitary you choose, applied after the gate.
Without it, the phase between the two states counts as an error.
With it, only the decay is left.

A channel on `d` logical states needs `d²` start matrices, 16 for a two-qubit gate.
They evolve through [`evolve_states`](@ref), and `idle` can then be called as often as you like.
With a Hamiltonian in place of `Li`, `logical_channel` returns the matrix of the gate.

## Many initial states

[`evolve_states`](@ref) evolves many initial states under one drive and returns the final state of each.
It takes the `L` of `drive_liouvillian` with kets or densities, or the `H` of `drive_hamiltonian` with kets.
The noise is part of `L`, so collapse operators and rate tables both work.

The keywords `threads` and `stack` choose how the work is divided.

```julia
evolve_states(L, states, T)                  # the default for the device of L
evolve_states(L, states, T; threads=4)       # one solve per state, four at a time
evolve_states(L, states, T; stack=true)      # one solve for all states
```

- With `threads=n` every state gets a solve of its own, and `n` of them run at a time.
  This is the default on the CPU, where it is usually the faster choice.
  It uses as many threads as Julia was started with, so start Julia with `julia -t auto`.
- With `stack=true` all states evolve together as the columns of one matrix, which must fit in memory.
  This is the default on a GPU, where many small states take little longer than one.
  A bare `H` must be built with `batch=true` for it.

A stack is a single solve, so `stack=true` with more than one thread throws an error.
Both ways give the same states within the solver's tolerance.
[`logical_channel`](@ref) takes the same two keywords and passes them on.

The results are in the frame of the solve, so convert them with `to_lab`.
This evolves the two logical states from above, two at a time.

```@example qt
starts = [Qobj(eigenvectors(sys)[:, dressed_index(sys, l)]; dims=36) for l in labels]   # the two logical states
finals = to_lab.(Ref(fi), evolve_states(Li, starts, 1.0; threads=2), 1.0)
[round(real(expect(ket2dm(ψ), ρ)); digits=3) for (ψ, ρ) in zip(starts, finals)]   # what is left of each start state
```

The second state has lost about 5% in 1 ns to the decay of transmon 2.

## Gradients of a gate

[`evolution_gradient`](@ref) differentiates a loss of the final states with respect to the circuit parameters and the pulse.
It solves once forward and once backward in time, whatever the number of parameters.
It works in the dressed basis, where noise can be added to first order in its rates or in full, and for the pulse alone also in the bare basis.

This pulse swaps the two lowest states of transmon 1.
The loss is the average probability of missing the other state, and it returns its derivative along the amplitudes next to its value.

```@example qt
using ForwardDiff

Tp = 20.0
qubit = [(1, 1), (2, 1)]                                             # transmon 1 in its state 1 or 2
i1, i2 = [dressed_index(sys, l) for l in qubit]
pulse(p, t) = p[1] * sin(π * t / Tp)^2 * cos(2π * p[2] * t)          # p holds the amplitude and the frequency in GHz
p = [0.05, E[i2] - E[i1]]                                            # near a π pulse
swapped = zeros(36, 2); swapped[i2, 1] = swapped[i1, 2] = 1          # where each start state should go
missed(ψ) = (1 - sum(abs2, swapped .* ψ) / 2, -swapped .* ψ)

r = evolution_gradient(missed, sys, [(:phi_1, nport()) => pulse], qt_ket(sys, qubit), Tp; wrt=(:E_J1, :g), params=p)
(value=r.value, circuit=r.parameters)
```

The result also holds the derivative along the drive amplitude at each time in `r.times`.
Contracting it with the pulse gives the gradient of the pulse parameters, here with ForwardDiff.

```@example qt
ForwardDiff.gradient(q -> sum(r.drives[:, 1] .* pulse.(Ref(q), r.times)), p)
```

The times in `r.times` are dense enough for every transition that the states use.
So the derivative along the amplitude of a tone at such a transition is resolved even when that tone is weak or absent in the pulse.
Its error is relative to the largest derivative and not to itself.
A tone that is faster than all of these transitions needs denser times.
A `TonePulse` or a `WaveformPulse` gets them by itself, and so does [`optimize_pulse`](@ref).
A drive of `optimize_pulse` that is a function of its pulse counts four harmonics of it, and the docstring says what to do for more.
With a function of your own like the one here, the derivative along a fast tone that is absent from it can be wrong by as much as the largest derivative, without a warning.
Pass half a period of the fastest such tone as `shortest_feature` then, for instance `shortest_feature=0.05` for tones up to 10 GHz.

Solving the circuit again at slightly different values of `E_J1`, with the pulse unchanged, confirms its derivative.

```@example qt
function value_at(E_J1)
    s = materialize(root, spec, merge(sys.θ, (; E_J1)))
    return evolution_gradient(missed, s, [(:phi_1, nport()) => pulse], qt_ket(s, qubit), Tp; params=p, reltol=1e-9).value
end
(gradient=r.parameters.E_J1, finite_difference=(value_at(30.0 + 1e-3) - value_at(30.0 - 1e-3)) / 2e-3)
```

!!! warning "A converged fidelity does not mean a converged gradient"
    The gradient belongs to the circuit with the states the node keeps.
    Dropped states that hardly change the fidelity can still change its gradient a lot.
    Repeat the calculation with more kept states and compare the gradients themselves.

The coefficients of the drives are held fixed in the derivatives along the circuit parameters.
When a coefficient contains such a parameter itself, as `E_L δ(t)` does in a flux pulse, add that part by hand.

```julia
r.parameters.E_L + sum(r.drives[:, 1] .* δ.(r.times))                # the drive is E_L δ(t), and its slope in E_L is δ(t)
```

[`optimize_pulse`](@ref) adds this part by itself (see [The circuit too](@ref)).

The loss sees amplitudes on the dressed states, and these states move with the circuit.
A start state or a target that is fixed in the product basis adds a dependence that the gradient leaves out.

### Checking the kept states

In the dressed basis the pulse sees only the states that the node keeps.
With `basis=:bare` the evolution runs on all product states of the children, so nothing that the node dropped is missing.
Compare the two to see whether the node keeps enough states.

This root keeps 6 of the 36 product states.

```@example qt
few = materialize(Node([t1, t2]; solver=Dense(), keep=lowest(6), ports=[(:phi_1, nport())]), spec, sys.θ)
swap = [0 1; 1 0]
phases(U) = Diagonal(cis.(-angle.(diag(U * swap'))))                 # a rotation about Z after the gate is free
gate = gate_loss(swap, qubit; correction=phases)
in_basis(basis) = evolution_gradient(gate, few, [(:phi_1, nport()) => pulse], Tp; basis, params=p, reltol=1e-9)
(dressed=in_basis(:dressed).value, bare=in_basis(:bare).value)
```

A [`gate_loss`](@ref) starts from the same dressed states in both.
A loss of your own gets amplitudes on the product states, and its start states come from `qt_ket` with `basis=:bare` or from the columns of `eigenvectors(sys)`.
The bare basis gives the derivatives along the drives and along `T`.
It takes no rates and gives no derivatives along circuit parameters.
[`optimize_pulse`](@ref) takes `basis` too.

### Noise to first order

The tables `jumps` and `dephasing` of [`drive_liouvillian`](@ref) add the infidelity that the noise causes, averaged over the space of the start states.
It is the time spent in each state times the rates of that state, so no density has to be evolved.
The loss should be the average gate infidelity too, so that the two parts add up.

```@example qt
using LinearAlgebra

function infidelity(ψ)                                               # leakage counts, a phase on each state does not
    M = swapped' * ψ; d = diag(M); s = sum(abs, d)
    return 1 - (sum(abs2, M) + s^2) / 6, -swapped * (M + s * Diagonal(sign.(d))) ./ 3
end
R = [i < j ? 1e-4 : 0.0 for i in 1:36, j in 1:36]                    # decay into every lower state, in 1/ns
r = evolution_gradient(infidelity, sys, [(:phi_1, nport()) => pulse], qt_ket(sys, qubit), Tp; params=p, jumps=R)
(value=r.value, noise=r.noise)
```

The derivatives in `r` include the noise, and `r.jumps` holds the derivative along each rate.
The first order is good when the rates add little and the gate is close to its target.
The rates are held fixed in the derivatives along the circuit parameters.

### The full master equation

With `noise=:master` the densities evolve under the master equation, and the gradient is that of this evolution.
Use it when the noise is strong or the gate is still far from its target, and to check a result that was found with first order.
With a [`gate_loss`](@ref) nothing else in the call changes.

This compares the two, for the rates from above and for rates 100 times larger.

```@example qt
noisy(noise, scale) = evolution_gradient(gate, sys, [(:phi_1, nport()) => pulse], Tp; params=p, jumps=scale * R, noise).value
(weak=(first_order=noisy(:first_order, 1), master=noisy(:master, 1)),
 strong=(first_order=noisy(:first_order, 100), master=noisy(:master, 100)))
```

The weak rates give nearly the same loss.
With the strong ones first order counts too much noise, and it warns that the rates add more than 0.1.

A gate on `d` states needs `d²` densities of `n × n` entries for `n` kept states, where first order needs `d` kets of `n`.
The cost therefore grows quickly with the kept states, and so does the memory.
On an i7-11700K the full gradient took about 40 times as long as first order in this example.
The densities at all steps of the solve forward stay in memory.
For a waveform of 25 ns on 157 kept states and `Vern7`, the four densities took 8 GB at `reltol=1e-6`, 10 GB with `reltol=1e-8` and `abstol=1e-8`, and 13 GB with `abstol=1e-9`.

The error that the solver leaves in the gradient is absolute, so it does not shrink with the gradient.
Near an optimum the gradient is small, and at the default tolerances the error can be a large part of it.
Repeat the calculation there with a smaller `reltol` and see whether the gradient stays the same.

## Optimizing a pulse

[`optimize_pulse`](@ref) turns a rough pulse into a good gate.
You give it the gate, the circuit, a start pulse and the largest amplitude that your hardware can send.
It changes the pulse with the gradient of [`evolution_gradient`](@ref) and a solver of Optimization.jl, so it needs `using OptimizationOptimJL` as well.

The example is an X gate on transmon 1 in 1.8 ns, short enough that leakage matters.
The root keeps only 16 of the 36 product states, which makes each simulation fast.
A check at the end tells whether 16 are enough.
From the sections above come `E`, the energies of `sys`, and `qubit`, `i1` and `i2`, the labels and the indices of its two logical states.

```@example qt
using OptimizationOptimJL

small = materialize(Node([t1, t2]; solver=Dense(), keep=lowest(16), ports=[(:phi_1, nport())]), spec, sys.θ)
X = [0 1; 1 0]
z_phase(U) = Diagonal(cis.(-angle.(diag(U * X'))))                   # the best rotation about Z after the gate U
xgate = gate_loss(X, qubit; correction=z_phase)                      # transmon 1 in its state 1 or 2
nothing # hide
```

[`gate_loss`](@ref) is one minus the average gate fidelity and counts leakage as an error.
Its labels are the logical states in the order of the rows of `X`.
The correction takes out phases that are free, as [Phases corrected in software](@ref) explains.

### A few tones first

A [`TonePulse`](@ref) is a sum of tones under one envelope, a Gaussian unless you choose another.
Start on the transition with an amplitude that is roughly right.
For a π pulse this is about `1 / (2 * n01 * a)` in GHz, with `n01` the matrix element of the port and `a` the area of the envelope in ns.
The default Gaussian has an area of about `0.54 * Tg`.

```@example qt
Tg, limit = 1.8, 0.6                                                 # the length in ns and the largest amplitude in GHz
key = (:phi_1, nport())
n01 = abs(port(sys, key...)[i1, i2])
start = TonePulse(Tg; frequencies=[E[i2] - E[i1]], cosine=[1 / (2 * n01 * 0.54Tg)])
rough = optimize_pulse(xgate, small, [key => start]; max_amplitude=limit, maxiters=20)
(; before=rough.start_value, after=rough.value, tried=length(rough.history), rough.retcode)
```

The amplitudes of the cosine and the sine and the frequency have moved.
The new pulse is `rough.pulses[1]`.
`retcode` says how the run ended, and `MaxIters` means that it used up `maxiters`.
The default is 200, but here all 200 would lower the loss by less than 1 % more.

### Then the whole waveform

A [`WaveformPulse`](@ref) frees the whole waveform inside a frequency band.
The band says what your hardware can send, so it has no default.
Here the transition of the gate lies at 15.7 GHz, and the next one up, from state 2 to state 3 of the transmon, at 14.2 GHz.
A band from 13 to 19 GHz holds both and gives the pulse room to avoid the leakage.
Now is also the time to add decay and dephasing, in the tables `jumps` and `dephasing` of [`drive_liouvillian`](@ref).

```@example qt
decay = [i < j ? 2e-5 : 0.0 for i in 1:16, j in 1:16]                # into every lower state, in 1/ns
full = WaveformPulse(rough.pulses[1], Tg; band=(13, 19))
fine = optimize_pulse(xgate, small, [key => full]; max_amplitude=limit, jumps=decay)
(before=fine.start_value, after=fine.value, coefficients=length(full.coefficients))
```

Almost all of the error that is left is the decay.
The solvers stop at the knots of the waveform.
Its gradient is more accurate for it, and at a fixed tolerance it took 10 % to 50 % more time.
`fine.drives` holds the final pulse as `port => f`, ready for the other functions of this page.

A flux pulse on an inductor drives `phiport()` with `E_L` times the flux.
Write it as `(:phi_1, phiport()) => (pulse, (x, θ) -> θ.E_L * x)`, and the amplitudes and `max_amplitude` stay in rad.
The estimate for a π pulse then needs another division by `E_L`, as `1 / (2 * E_L * φ01 * a)` with `φ01` the matrix element of the phase.

With `using CUDA, cuTENSOR`, the keyword `on=CuArray` runs every simulation on a GPU.
[Running on a GPU](@ref) says from which size this was faster than a CPU.
On the CPU the threads of BLAS can cost time in a small problem, and `BLAS.set_num_threads(1)` of `LinearAlgebra` turns them off.
In one case with 157 kept states and two start states, a gradient took 1.45 s with 8 BLAS threads and 1.14 s with one, on a machine with 8 cores.

### Checking the pulse

Look at three things before you trust a pulse.

The first is the accuracy of the time evolution.
`fine.check` is the same loss at a hundred times tighter tolerances, and `optimize_pulse` warns when the two differ too much.

The second is the noise.
During the optimization it counts to first order in the rates, on top of the evolution without noise.
That is for gates close to their target, so optimize a rough pulse without rates and add them when the gate works.
`noise=:master` takes the rates in full, here at a tighter tolerance because the loss is small.

```@example qt
master = evolution_gradient(xgate, small, fine.drives, Tg; jumps=decay, noise=:master, reltol=1e-8)
(first_order=fine.value, master_equation=master.value)
```

The same `z_phase` serves for both kinds of noise.
For a noisy gate it gets the main Kraus operator, the one with the largest weight, which is close to the gate without noise when the noise is weak.
The correction stays a unitary at every noise level, so it can take out a phase but no noise.
`optimize_pulse` takes `noise=:master` too, for a run in which first order is not enough.

The third is the number of kept states.
A gate can look better than it is when the states that it leaks to are missing.
The bare basis has all product states of the two transmons and takes no rates, so compare without them.

```@example qt
without_noise(basis) = evolution_gradient(xgate, small, fine.drives, Tg; basis, reltol=1e-9).value
(kept_states=without_noise(:dressed), all_product_states=without_noise(:bare))
```

The 16 states promise a better gate than the 36 product states deliver.
Here the difference is far below the decay and does no harm.
Otherwise keep more states and run `optimize_pulse` again from `fine.pulses[1]`.
A strong pulse can also need more states in each transmon, so solve the circuit once more with larger leaves.

### Phases corrected in software

A rotation about Z after a gate costs nothing when the phase of the next pulses follows it.
The `correction` of `gate_loss` is a function that takes the gate and returns this rotation, so that such phases do not count as an error.
For one qubit it is `z_phase` from above.

For two qubits and a gate such as a CZ, each qubit has a phase of its own, and only the conditional phase that is left belongs to the gate.
With the labels in the order below the function is

```@example qt
function cz_phases(U)
    φ = angle.(diag(U))
    return Diagonal(cis.([-φ[1], -φ[2], -φ[3], φ[1] - φ[2] - φ[3]]))
end
cz = gate_loss(Diagonal([1, 1, 1, -1]), [(1, 1), (2, 1), (1, 2), (2, 2)]; correction=cz_phases)
nothing # hide
```

While the conditional phase is off by a small `δ`, this is not the best choice of the two rotations, and the loss is `3δ²/20` where the best one gives `δ²/20`.
Both vanish for a perfect CZ.

Start from a pulse that already does part of the gate.
A pulse that moves nothing gives an error for the X gate, since a phase has no derivative where its matrix element is zero.
For the CZ it gives no error, but the loss has no slope there, and the run ends where it began with a warning.

### The circuit too

When the best pulse is not good enough, the circuit may be the reason.
The keyword `circuit` frees parameters of the circuit within limits, and they move together with the pulse.

The example is an X gate on a fluxonium at half flux.
Its drive is a flux pulse of at most 0.01 Φ₀, and the gate takes 2.5 ns, less than one period of the qubit.

```@example qt
flux = (:phi_1, phiport())
fluxonium = materialize(Node([:phi_1 => PhaseGrid(-8π, 6π, 211)]; solver=Dense(), keep=lowest(8), ports=[flux]),
                        load_spec("fluxonium.json"), (E_J=5.7, E_C=1.4, E_L=0.8, varphi_ext=1.0π))
f01(s) = energies(s)[2] - energies(s)[1]                             # the frequency of the qubit
f0 = f01(fluxonium)

flux_gate = gate_loss(X, [1, 2]; correction=z_phase)
flux_run(pulse; kw...) = optimize_pulse(flux_gate, fluxonium, [flux => (pulse, (x, θ) -> θ.E_L * x)];
                                        max_amplitude=0.02π, maxiters=60, kw...)
flux_start = WaveformPulse(t -> 0.05 * sin(π * t / 2.5) * cos(2π * f0 * (t - 1.25)), 2.5; band=(0, 1.4))
limits = (E_C=(0.8, 2.0), E_L=(0.4, 1.4))
pulse_alone, joint = flux_run(flux_start), flux_run(flux_start; circuit=limits)
(pulse_alone=pulse_alone.value, joint=joint.value)
```

The flux `x` enters the energy as `E_L x φ`, so the drive changes with `E_L` even when the pulse does not.
With `circuit` every drive must therefore say how it depends on the circuit parameters `θ`, as `(x, θ) -> θ.E_L * x` does here.
Write `(x, θ) -> x` for a drive that does not depend on them.

A `penalty` holds the frequency of the qubit where it was, since the joint run moves it too.
It gets the [`derivatives`](@ref) `D` of each circuit that is tried, with the circuit itself as `D.sys`.
It returns a value that is added to the loss, and the slopes of this value along the free parameters.

```@example qt
function hold(D)
    δ = f01(D.sys) - f0
    slope(x) = (dE = energies(D, x); 200δ * (dE[2] - dE[1]))
    return 100δ^2, (E_C=slope(:E_C), E_L=slope(:E_L))                # 10 MHz count as much as a loss of 0.01
end
held = flux_run(flux_start; circuit=limits, penalty=hold)
runs = (; pulse_alone, joint, held)
(loss=map(r -> r.value, runs), frequency=map(r -> f01(r.sys), runs), circuit=(joint=joint.circuit, held=held.circuit))
```

The pulse alone is too weak.
It ends a little above its limit, with a warning, and still leaves an error of 19 %.
A larger `E_L` makes a stronger drive of the same flux, and the joint run takes the error down to about 1e-5.
But the joint run also raises the frequency of the qubit from 0.37 to 0.49 GHz.
With the penalty the frequency stays within 1 MHz, since a smaller `E_C` makes up for the larger `E_L`, and the error is 0.4 %.
In both runs `E_L` ends at its upper limit, so a higher one is worth a try.
The warnings about the highest quarter of the kept states come from trial pulses (see [When a run falls short](@ref)).

Another start can do much better.
The first start was even about the middle of the gate and this one is odd.
With the frequency held it ends at about 2e-5.

```@example qt
swing = WaveformPulse(t -> 0.04 * sin(2π * t / 2.5), 2.5; band=(0, 1.4))
better = flux_run(swing; circuit=limits, penalty=hold)
(loss=better.value, frequency=f01(better.sys), circuit=better.circuit)
```

`better.sys` is the solved circuit of this run, for the checks from above.
The maps in `better.drives` hold this circuit too, so use the two together.

Keep three things in mind in such a run.

- Every circuit on the way is solved with the grid and the kept states of the one you gave, so these must be good enough everywhere within the limits.
- Levels can cross on the way, and a label may then stand for another state.
  `optimize_pulse` compares the final states with those at the start and warns when this may have happened, since the loss is then that of another gate.
- The rates in `jumps` and `dephasing` stay the numbers that you gave and do not follow the circuit.

To tune a circuit without any pulse, see [Tuning a circuit](@ref).

### When a run falls short

- The optimizer finds a minimum near the start and not the best pulse there is.
  Try several starts, as at the end of [The circuit too](@ref).
- Start a joint run from the rough pulse, or from the result of the pulse alone.
  For the fluxonium above both ended at nearly the same loss.
  Tuning the circuit to the rough pulse first, with `free=()`, left some starts at a much larger loss when no penalty held the frequency.
- BFGS may stall on a waveform with hundreds of parameters, or still creep downward when `maxiters` ends the run.
  `history` has the loss of every pulse that was tried and shows whether the run still gains.
  Run it again from the result, or give a narrower band.
- `max_amplitude` is kept by a penalty, so a gate that needs more can end above it, with a warning from 1 % on.
  Make the pulse longer then.
- A run tries some pulses that are far too strong, and these can give the warning about the highest quarter of the kept states.
  For the final pulse look at `top_population` in the result of [`evolution_gradient`](@ref).

## Running on a GPU

With `using CUDA, cuTENSOR`, the keyword `on=CuArray` puts Hamiltonians and Liouvillians on the GPU.
[`evolution_gradient`](@ref) and [`optimize_pulse`](@ref) take it in either basis.
They move their start states there by themselves, and their results come back on the host.
For `sesolve` and `mesolve` put the initial state there too, as `Qobj(CuArray(ρ0.data); dims=N)`.
A state on the wrong device is refused before the solve starts.
A dressed Hamiltonian goes there with `frame=:interaction`.
In the lab frame it is a matrix on the CPU, and `on=CuArray` throws an error.

A GPU needs enough states to be faster.
These are the numbers of kept states from which `evolution_gradient` was faster on the GPU than on 8 threads of the processor next to it, for a gate of 3 ns with two drives and no noise.

| | RTX A4500, i7-11700K | A100, EPYC 7502 | H200, EPYC 9555 |
|---|---|---|---|
| one ket | 530 | 250 | 430 |
| 4 kets | 520 | 200 | 315 |

In the bare basis the A4500 needs more states, since each application is several small contractions and this card is slow in double precision.
For a gate of 1 ns it was faster than the same processor from these numbers of product states.

| | one ket | 4 kets |
|---|---|---|
| three children | 2500 | 480 |
| four children | 6600 | 1100 |

On the A100 and the H200 a gradient at 10 000 product states was at least 10 times faster than on 8 threads with one ket, and at least 30 times with 4 kets.
Smaller bare systems were not timed on these two cards.

With `noise=:master` and 4 densities a gradient on the A4500 took about as long as on 8 cores at 50 kept states, and a half to a third of the time from 100 to 300.

## Threads

Each object keeps its own work buffers, so give each task its own with `copy(L)` (see [Limitations and pitfalls](@ref "Time evolution")).
`sesolve_map` and `mesolve_map` already do this.
`mcsolve` takes these objects too, and [Limitations and pitfalls](@ref "Time evolution") says how to run it on threads.
[`evolve_states`](@ref) makes the copies for you.

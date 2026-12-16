# Time evolution with QuantumToolbox: stubs whose methods live in the QuantumToolbox extension
# (ext/KronFreeCircuitsQuantumToolboxExt.jl), so the core loads without QuantumToolbox and its SciML stack.
#
# Conventions shared by every function here:
# - `node` is the root (the default) or one of the root's direct children. A deeper node is refused.
# - `basis = :dressed`: the first `n` kept eigenstates of `node` in kept order (default: all kept), dense, on the host.
#   `basis = :bare`: `node`'s product basis of its direct children's kept states, each in its kept order, applied
#   matrix-free by the `KronFreeOperator` (on `on`, e.g. `CuArray` with `using CUDA, cuTENSOR`), never formed. It
#   refuses `n`.
# - Units: time in ns, Hamiltonians in rad/ns: `H/ħ = 2π [H0 − E₀ + Σ_k f_k(t) O_k]`, `f_k` in GHz, `E₀` the lowest
#   energy among all kept states of the node whatever `n` is, so both bases and every `n` share one energy zero. The
#   lowest kept state carries no phase. A state the keep left out may lie below it. Operators from `qt_operator` carry
#   no 2π.
# - `batch = true` (bare basis only) builds operators that act on an N×m block, for several initial states evolved at
#   once from the `Operator` of `qt_ket(sys, labels)`; `batch = false` ones act on a single ket. Dressed objects take
#   either.

"""
    Frame(ω, density=false)

The frame a [`drive_hamiltonian`](@ref) or [`drive_liouvillian`](@ref) is written in. `ω === nothing` is the lab
frame, else `ω` holds the angular frequencies Ω (rad/ns, one per basis state) of the interaction picture,
`ψ_I(t) = e^{iΩt} ψ_lab(t)`. With `density = true` the states are density matrices, `ρ_I(t) = e^{iΩt} ρ_lab(t) e^{−iΩt}`,
and [`to_lab`](@ref) rotates both sides.
"""
struct Frame
    ω::Union{Nothing,Vector{Float64}}
    density::Bool
end
Frame(ω) = Frame(ω, false)

"""
    to_lab(frame, ψ, t)

The lab-frame state `e^{−iΩt} ψ` of an interaction-picture state `ψ` at time `t` (ns). `ψ` is a vector, an N×m block
(each row rotated by its Ω) or, with the QuantumToolbox extension, a `Ket`/`Operator`, and the result has the same type
and dims, on the host or the device, wherever `ψ` lives. A density frame (`frame.density`, from
[`drive_liouvillian`](@ref)) takes a density matrix `ρ` to `e^{−iΩt} ρ e^{iΩt}`. For the lab frame
(`frame.ω === nothing`) this is the identity and returns `ψ` itself.
"""
to_lab(frame::Frame, ψ, t::Real) = frame.ω === nothing ? ψ : _rotate_back(frame.ω, ψ, t, frame.density)

function _rotate_back(ω::Vector{Float64}, ψ::AbstractVecOrMat, t::Real, density::Bool=false)
    size(ψ, 1) == length(ω) ||
        throw(DimensionMismatch("to_lab: the frame has $(length(ω)) frequencies, the state $(size(ψ, 1)) rows"))
    w = copyto!(similar(ψ, Float64, length(ω)), ω)                    # ω where ψ lives
    density || return cis.(-w .* t) .* ψ
    size(ψ) == (length(ω), length(ω)) ||
        throw(DimensionMismatch("to_lab: a density frame of $(length(ω)) states needs a square density, got $(size(ψ))"))
    return cis.(-w .* t) .* ψ .* transpose(cis.(w .* t))
end

const _QT_HINT = "load QuantumToolbox to use the time-evolution interface (`using QuantumToolbox`)"

const _QT_NODE = "`node` is the root of `sys` (the default) or one of the root's direct children, and a deeper node " *
    "throws an `ArgumentError`. With `basis = :dressed` the states are the kept eigenstates of `node` in kept order, " *
    "the order of [`energies`](@ref)`(sys, node)`, which the selection rule sets and which need not ascend. `n` takes " *
    "the first `n` of them in that order. With `basis = :bare` the basis is the product of the kept states of the " *
    "direct children of `node`, each child's in its own kept order, and never anything deeper (a leaf's is its own " *
    "basis). `n` belongs to the dressed basis and the bare basis refuses it. E₀ is the lowest energy among all kept " *
    "states of `node` whatever `n` is, so the bare basis and the dressed basis at any `n` share one energy zero. The " *
    "lowest kept state is at zero even when the first `n` leave it out, and a bare state that the keep left out may " *
    "lie below zero."

"""
    qt_hamiltonian(sys, node=root; basis=:dressed, n=nothing, on=Array, batch=false)

`node`'s Hamiltonian `2π (H0 − E₀)` in rad/ns as a QuantumToolbox object. It is a diagonal `Qobj` of the first `n` kept
energies (`basis=:dressed`), or a `QobjEvo` around the matrix-free `KronFreeOperator` on `node`'s product basis
(`basis=:bare`, on `on`, with `batch` as for [`drive_hamiltonian`](@ref)).

$_QT_NODE
Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function qt_hamiltonian end

"""
    qt_operator(sys, key, node=root; basis=:dressed, n=nothing, on=Array, batch=false)

The port `key = (mode, p)` or joint port `key = [(mode, p), ...]` of `node`, with no 2π. It is a `Qobj` of
`port(sys, key, node)` on the first `n` kept states (`basis=:dressed`), or a `QobjEvo` around
[`port_operator`](@ref) (`basis=:bare`). A dressed port `node` did not form (a joint port at the root, a port missing
from `node`'s `ports`) is `port_operator` projected onto the kept states, `V† O V`, which needs the children's ports.

$_QT_NODE
Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function qt_operator end

"""
    qt_ket(sys, label, node=root; basis=:dressed, n=nothing, on=Array)
    qt_ket(sys, labels::AbstractVector, node=root; basis=:dressed, n=nothing, on=Array)

The state of the bare label `label` (a tuple of child indices, as [`bare_labels`](@ref)). It is the dressed state that
[`dressed_index`](@ref) assigns to it, among the `n` retained (`basis=:dressed`), or the product state itself
(`basis=:bare`, on `on`). With a vector of labels it is the N×m `Operator` whose columns are those states, the initial
state of a partial propagator, evolved by `sesolve` as one block.

$_QT_NODE
Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function qt_ket end

"""
    to_dressed(sys, ψ, node=root; n=nothing, density=false)

The amplitudes `V† ψ` of a product-basis state `ψ` (a `Ket`, or an N×m `Operator` block) on the first `n` kept
dressed states of `node`, on the host, as a `Ket` or `n × m` `Operator`. Row `i` is the `i`-th kept state. `V` holds
the kept eigenvectors of `node` in kept order.

With `density = true` the state is a density matrix `ρ`, an N×N `Operator` on `node`'s product basis such as a state
of `mesolve` with `basis = :bare`, and the result is `V† ρ V` on the first `n` kept states, an `n × n` `Operator` on
the host. Without it an N×N `Operator` throws an `ArgumentError`, since it reads as a density, and with it a `Ket`
or a block that is not square throws one. Where `node` keeps every product state of its children, `to_dressed` after
[`to_lab`](@ref) takes a bare solution to the dressed one of the same physics.

$_QT_NODE
Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function to_dressed end

"""
    drive_hamiltonian(sys, drives, node=root; basis=:dressed, frame=:lab, n=nothing, on=Array, batch=false)
        -> (H::QobjEvo, frame::Frame)

`H(t)/ħ = 2π [H0 − E₀ + Σ_k f_k(t) O_k]` for `drives = [key_k => f_k, ...]`, `key_k` a port or joint-port key of `node`
and `f_k(p, t)` its coefficient in GHz (QuantumToolbox's coefficient signature), for `sesolve`.

`frame = :lab` returns `H(t)` itself. `frame = :interaction` returns it in a frame Ω, as
`H_I(t) = e^{iΩt} (H(t) − diag Ω) e^{−iΩt}`. In the dressed basis Ω is the diagonal of `2π (H0 − E₀)`, so H0 drops
out. In the bare basis Ω is the frame of the individual subsystems. The frequency of a product state is the sum of
one frequency per axis, `2π` times the kept energies of a child node or `GivenSystem`, and for a raw basis axis
`2π` times the diagonal of the part of H0 that acts on that axis alone. Each axis has its lowest frequency at zero.
The rest of H0, the diagonal of the couplings included, stays in `H_I(t)` and is rotated with the drives.
The returned [`Frame`](@ref) takes a solution back to the lab frame with [`to_lab`](@ref).

`batch = true` (bare basis only) evolves an N×m block of initial states at once (any m, from
`qt_ket(sys, labels; basis=:bare)`). It then rejects a single ket, and `batch = false` rejects a block.

$_QT_NODE
Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function drive_hamiltonian end

"""
    drive_liouvillian(sys, drives, node=root; basis=:dressed, c_ops=nothing, jumps=nothing, dephasing=nothing,
                      n=nothing, frame=:interaction, on=Array)
        -> (L::QobjEvo, frame::Frame)

The Lindblad master equation of `node` for `mesolve(L, ρ0, tlist)`. With `basis = :dressed` (the default) it is the
secular model on the first `n` kept dressed states. With `basis = :bare` it is the equation on `node`'s product basis
of its children's kept states, N states applied matrix free by the node's `KronFreeOperator`.
`L` is a `SuperOperator` acting on `vec(ρ)`, applied without forming the Liouvillian, which would be n²×n² or N²×N².

$_QT_NODE

The Hamiltonian is that of [`drive_hamiltonian`](@ref) for the same `drives`, `2π [H0 − E₀ + Σ_k f_k(t) O_k]` in
rad/ns. The coefficients `f_k(p, t)` must be real. The dissipator has the jumps `√jumps[i, j] |i⟩⟨j|` (rate from state
`j` to state `i`, in 1/ns, either direction, diagonal ignored) and the dephasing `√(2 dephasing[l]) |l⟩⟨l|`, so a
coherence `ρ_kl` decays at `dephasing[k] + dephasing[l]` besides half the outgoing jump rates of `k` and `l`. Rates
must be real, finite and not negative, the diagonal of `jumps` aside, so a rate-equation generator may be given as it
is. In the dressed basis row and column `i` of `jumps` and entry `i` of `dephasing` are the `i`-th kept state of
`node`. This dressed model needs only the populations and the elementwise coherences, so a call costs one product
per drive and O(n²) besides.

`c_ops` adds general collapse operators, each an n×n matrix or an `Operator` `Qobj` on the `n` kept dressed states,
dense, complex and not necessarily Hermitian, with its rate inside as in QuantumToolbox. Their dissipator adds to that
of `jumps` and `dephasing`, and each costs two products of n×n matrices per call, plus one for the whole set.

In the bare basis each element of `c_ops` is one of three forms. `child => M` is the `n_c`×`n_c` matrix `M` in the
kept eigenbasis of one child of `node`, the identity on the other axes, with `child` the `Node` or `GivenSystem` in
`node.children` or its axis index. A child that is a raw basis has no kept eigenbasis and takes the next form. A
`KronFreeOperator` `O` on `node`'s product basis (such as from [`port_operator`](@ref)) may be any operator, and
`(O, c)` with a number `c` stands for `c O`. A local operator costs three products along its axis per call. An
operator `O` costs two block applies when it is flagged Hermitian and three otherwise, one of them with its adjoint.
The `hermitian` flag of an operator built by hand is a claim that is spot-checked on a few fixed vectors, not proven.
An operator that fails the check is refused. An operator in single precision is applied in double precision.

In the bare basis `jumps` and `dephasing` are given per child, as `child => R` and `child => g` pairs in a vector, a
tuple or a `Dict`, with `R` and `g` that child's tables in its kept order and `child` as for `c_ops`. Each stands for
the operators above on that child's axis and adds to `c_ops`. All tables together cost one pass over `ρ` per call,
whose work per entry grows with the node's number of axes, and no buffer of the size of `ρ`. A raw basis axis takes
no table. Per-child tables describe noise local to each subsystem and are not the dressed tables, even without
coupling. A local jump carries the coherences of the other subsystems along, and local dephasing damps a coherence
only through the axes on which its two states differ, while the dressed tables treat every eigenstate of the node
on its own.

`n` applies to the dressed basis only. In the bare basis a call costs one block apply of the node's operator on the
N columns of `ρ` and one per drive port, plus O(N²).

`frame = :interaction` (the default) evolves `ρ_I = e^{iΩt} ρ e^{−iΩt}`. In the dressed basis Ω is the diagonal of
`2π (H0 − E₀)`. In the bare basis Ω is the frame of the individual subsystems, the same as that of
[`drive_hamiltonian`](@ref), and the rest of H0 stays in the evolution with the drives. The returned density
[`Frame`](@ref) takes a solution back with [`to_lab`](@ref). Populations are the same in both frames,
but `e_ops` with off-diagonal elements and the saved states are in the rotating frame. `frame = :lab` evolves `ρ`.

`ρ` must stay Hermitian. The commutator is formed from one product `Y = H ρ` as `Y − Y†`. A channel is therefore
reconstructed from Hermitian inputs (four for a qubit), not from the operator basis `|i⟩⟨j|`. In the bare basis both
frames act on the Hermitian part of their input and return a Hermitian matrix, so an anti-Hermitian part of `ρ0` stays
as it is and does not reach the trace.

`on = CuArray` (with `using CUDA, cuTENSOR`) keeps `L` and the state on the device. Give `ρ0` there too.
Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function drive_liouvillian end

# A MethodError on a time-evolution function with no method means the extension is not loaded; say how to load it.
function _qt_hint(io::IO, exc::MethodError, argtypes, kwargs)
    exc.f in (qt_hamiltonian, qt_operator, qt_ket, to_dressed, drive_hamiltonian, drive_liouvillian) || return
    Base.get_extension(@__MODULE__, :KronFreeCircuitsQuantumToolboxExt) === nothing || return
    print(io, "\n", _QT_HINT)
end

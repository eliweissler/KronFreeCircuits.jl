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
    Frame(ω, density=false, basis=nothing)

The frame that a [`drive_hamiltonian`](@ref) or [`drive_liouvillian`](@ref) object is written in. It is returned
beside the object, and [`to_lab`](@ref) uses it to take a solution back to the lab frame.

- `ω === nothing` is the lab frame. Otherwise `ω` holds the angular frequencies Ω of the interaction picture, in
  rad/ns and one per basis state, and `ψ_I(t) = e^{iΩt} ψ_lab(t)`.
- `density = true` marks a frame for density matrices, `ρ_I(t) = e^{iΩt} ρ_lab(t) e^{−iΩt}`. `to_lab` then rotates
  both sides. `drive_liouvillian` returns such a frame and `drive_hamiltonian` a ket frame.
- `basis` is the basis of the object the frame came with, `:bare` or `:dressed`. Both builders fill it in. A frame
  built by hand has `nothing`. No function refuses a state because of it.

The frame belongs to the object it came with and to that object's basis. A bare frame shows a reminder of the order
of the conversions. A bare state bound for the dressed basis goes through `to_lab` with this frame first and through
[`to_dressed`](@ref) after.

Phases count from `t = 0`. A solve that starts at `t0 ≠ 0` in an interaction frame needs its start state in the frame
at `t0`, which is `to_lab(frame, ψ0, -t0)`.
"""
struct Frame
    ω::Union{Nothing,Vector{Float64}}
    density::Bool
    basis::Union{Nothing,Symbol}
    function Frame(ω, density::Bool, basis::Union{Nothing,Symbol})
        basis === nothing || basis === :bare || basis === :dressed ||
            throw(ArgumentError("a frame's basis is :bare, :dressed or nothing, got $(repr(basis))"))
        return new(ω, density, basis)
    end
end
Frame(ω) = Frame(ω, false)
Frame(ω, density::Bool) = Frame(ω, density, nothing)

Base.:(==)(a::Frame, b::Frame) = a.ω == b.ω && a.density == b.density && a.basis === b.basis
Base.hash(f::Frame, h::UInt) = hash((f.ω, f.density, f.basis), hash(Frame, h))
Base.copy(f::Frame) = Frame(f.ω === nothing ? nothing : copy(f.ω), f.density, f.basis)

function Base.show(io::IO, f::Frame)
    print(io, "Frame(", f.ω === nothing ? "lab" : "interaction, $(length(f.ω)) states", ", ",
          f.density ? "density" : "ket", ", basis ", f.basis === nothing ? "unknown" : f.basis, ")")
end
function Base.show(io::IO, ::MIME"text/plain", f::Frame)
    show(io, f)
    f.basis === :bare && print(io, "\n  A state bound for the dressed basis goes through to_lab with this frame first ",
                               "and to_dressed after.")
end

# The reminder of the conversion order, once per session, from every to_lab method with a bare interaction frame. The
# flag is the package's own and not `maxlog`, which each logger counts for itself, so a test logger or a task with
# another logger would print it again.
const _REMINDED = Threads.Atomic{Bool}(false)
function _bare_reminder(frame::Frame)
    frame.basis === :bare && frame.ω !== nothing && !Threads.atomic_xchg!(_REMINDED, true) &&
        @info "to_lab with a bare-basis frame returns the state in the bare basis in the lab frame. For the dressed basis call to_dressed on the result, not before."
    return nothing
end

"""
    to_lab(frame, ψ, t; density=nothing)

The lab-frame state `e^{−iΩt} ψ` of an interaction-picture state `ψ` at time `t` in ns. `ψ` is a vector, an N×m
block whose rows are rotated by their Ω, or, with the QuantumToolbox extension, a `Ket` or an `Operator`. The result
has the type and dims of `ψ` and lives where `ψ` lives, on the host or the device. A density frame (`frame.density`,
from [`drive_liouvillian`](@ref)) takes a density matrix `ρ` to `e^{−iΩt} ρ e^{iΩt}`. A Hermitian `ρ` stays Hermitian
to the bit on the host and to rounding on the device. For the lab frame (`frame.ω === nothing`) `to_lab` returns `ψ` itself.

Keywords
- `density` says what `ψ` is. Unset, it follows the frame. A density frame then rotates both sides, and a ket
  frame rotates the rows but throws an `ArgumentError` for a square N×N matrix, since that matrix may be a density
  or a block of N kets. In an interaction frame `density = true` rotates both sides and `density = false` rotates
  the rows only, whatever kind the frame is. A lab frame returns `ψ` whatever the keyword. Rotating both sides of a
  state that is not a square N×N matrix throws a `DimensionMismatch`.

A density solved by `mesolve` with the interaction-frame `H` of [`drive_hamiltonian`](@ref) and no collapse
operators comes back right with `density = true`. With collapse operators given to `mesolve` that solve is itself
wrong in general, since QuantumToolbox does not rotate them. Give them to [`drive_liouvillian`](@ref) instead.

`to_lab` takes one state and one time. For the saved states of a solution broadcast it,
`to_lab.(Ref(frame), sol.states, sol.times_states)`. A vector of states throws an `ArgumentError`. Pair the states
with `sol.times_states` and not with `sol.times`. When `e_ops` are given, QuantumToolbox keeps only the final state
unless `saveat = tlist` is passed, and a broadcast of that one state against all of `sol.times` runs and is wrong.

A frame belongs to the object it came with and to the basis of that object. So `to_lab` comes first, in that basis,
and [`to_dressed`](@ref) after. The other order is accepted and gives wrong amplitudes, since the bare frequencies are
not those of the dressed states. With a bare interaction frame the first call of a session that succeeds logs this
order once as `@info`. A refused call logs nothing.

To go into an interaction frame at time `t0`, rotate the other way, `to_lab(frame, ψ, -t0)`. A solve that starts at
`t0 ≠ 0` needs its start state given so.
"""
function to_lab(frame::Frame, ψ, t::Real; density=nothing)
    _check_density_kw(density)
    ψ isa AbstractArray && !(eltype(ψ) <: Number) && _states_vector(ψ)
    frame.ω === nothing && return ψ
    d = _lab_density(frame, density, size(ψ))
    r = _rotate_back(frame.ω, ψ, t, d)
    _bare_reminder(frame)                                              # only once the call has succeeded
    return r
end

function _check_density_kw(density)
    density === nothing || density isa Bool ||
        throw(ArgumentError("density must be nothing, true or false, got $(repr(density)) of type $(typeof(density))"))
    return nothing
end

@noinline _states_vector(ψ) =
    throw(ArgumentError("to_lab takes one state, got a $(typeof(ψ)) of $(length(ψ)) elements. For the saved states of " *
                        "a solution broadcast it, to_lab.(Ref(frame), sol.states, sol.times_states)"))

# Whether `to_lab` rotates both sides of a state of size `sz`. Unset, the frame's own flag, except that a ket frame
# refuses a square N×N matrix, which may be a density or N kets.
function _lab_density(frame::Frame, density, sz)
    density === nothing || return density
    N = length(frame.ω)
    !frame.density && length(sz) == 2 && sz == (N, N) &&
        throw(ArgumentError("to_lab: this is a ket frame and the state is a square $(N)×$(N) matrix, a density or a " *
                            "block of $N kets. Pass density=true to rotate both sides of a density, or density=false " *
                            "to rotate the rows of a block of kets"))
    return frame.density
end

function _rotate_back(ω::Vector{Float64}, ψ::AbstractVecOrMat{<:Number}, t::Real, density::Bool=false)
    size(ψ, 1) == length(ω) ||
        throw(DimensionMismatch("to_lab: the frame has $(length(ω)) frequencies, the state $(size(ψ, 1)) rows"))
    w = copyto!(similar(ψ, Float64, length(ω)), ω)                    # ω where ψ lives
    density || return cis.(-w .* t) .* ψ
    size(ψ) == (length(ω), length(ω)) ||
        throw(DimensionMismatch("to_lab: rotating both sides (a density frame or density=true) needs a square density " *
                                "of $(length(ω))×$(length(ω)), got $(size(ψ)). Pass density=false for a ket or a block of kets"))
    # the phase product first, so entries (i, j) and (j, i) take conjugate factors formed alike and a Hermitian ψ
    # stays Hermitian to the bit on the host. The device contracts the products to fused multiply-adds, and there the
    # two factors differ in the last bit.
    return ψ .* (cis.(-w .* t) .* transpose(cis.(w .* t)))
end

const _QT_HINT = "load QuantumToolbox to use the time-evolution interface (`using QuantumToolbox`)"

const _QT_NODE = "`node` is the root of `sys` (the default) or one of the root's direct children. A deeper node " *
    "throws an `ArgumentError`. With `basis = :dressed` the states are the kept eigenstates of `node` in kept order, " *
    "the order of [`energies`](@ref)`(sys, node)`. The selection rule sets it, and a rule other than `lowest` can keep " *
    "states out of energy order. `n` takes " *
    "the first `n` of them in that order, not the `n` lowest. With `basis = :bare` the basis is the product of the " *
    "kept states of the direct children of `node`, each child's in its own kept order, and never anything deeper. A " *
    "leaf's bare basis is its own basis. Axis 1 runs fastest, so in QuantumToolbox's terms the product state `(i, j)` " *
    "is `tensor(child 2 state j, child 1 state i)`, the reverse of `node.children`. `n` belongs to the dressed basis " *
    "and the bare basis refuses it. Kept order is the index convention everywhere, for labels, table indices, local " *
    "operators and [`to_dressed`](@ref). E₀ is the lowest energy among all kept states of `node` whatever `n` is, so " *
    "the bare basis and the dressed basis at any `n` share one energy zero. The lowest kept state is at zero even when " *
    "the first `n` leave it out, and a bare state that the keep left out may lie below zero."

"""
    qt_hamiltonian(sys, node=root; basis=:dressed, n=nothing, on=Array, batch=false)

`node`'s static Hamiltonian `2π (H0 − E₀)` in rad/ns as a QuantumToolbox object. With `basis = :dressed` it is a
diagonal `Qobj` of the first `n` kept energies. With `basis = :bare` it is a `QobjEvo` around the matrix-free
`KronFreeOperator` on `node`'s product basis, on `on`, with `batch` as for [`drive_hamiltonian`](@ref). The bare
object is an observable in `e_ops` and `expect`, as the bare [`qt_operator`](@ref) is. The dressed static
Hamiltonian is an ordinary `Qobj` of a host matrix and behaves as any QuantumToolbox object does. This package does not
refuse a state on the device for it, and it holds no work buffers of this package. A bare object serves one task
at a time. A call that overlaps another on the same object throws an `ArgumentError`, and `copy(H)` gives a task its
own. `sesolve_map` and `mesolve_map` copy it per trajectory. A threaded `mcsolve` shares its observables between
trajectories, so a bare object in its `e_ops` needs `ensemblealg = EnsembleSerial()` or the dense matrix.

$_QT_NODE
Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function qt_hamiltonian end

"""
    qt_operator(sys, key, node=root; basis=:dressed, n=nothing, on=Array, batch=false)

The port `key = (mode, p)` or joint port `key = [(mode, p), ...]` of `node`, with no 2π, for expectation values. A
joint port is the product of the ports it lists. With
`basis = :dressed` it is a `Qobj` of `port(sys, key, node)` on the first `n` kept states. A dressed port that `node`
did not form, such as a joint port at the root or a port missing from `node`'s `ports`, is `port_operator` projected
onto the kept states, `V† O V`, which needs the children's ports. With `basis = :bare` it is a `QobjEvo` around
[`port_operator`](@ref), on `on`.

The bare object is an observable. It goes into `e_ops` of `sesolve` and `mesolve` and into `expect` of a `Ket` or a
density, stored dense or as a `Diagonal`, `Hermitian`, `Symmetric`, sparse or adjoint matrix. `expect` applies it
matrix free. `mesolve` asks for it as one dense N×N array, which is formed once per solve, on the device for a device
operator. Only the static objects, this one and [`qt_hamiltonian`](@ref), are observables. A driven `H` of
`drive_hamiltonian` in the bare basis or in the dressed interaction frame, given to `expect` or as an `e_op` of
`sesolve`, `mesolve`, `mcsolve` or `ssesolve`, throws an `ArgumentError` that names `H(ψ, p, t)`. A driven dressed
lab-frame `H` is QuantumToolbox's own `QobjEvo` and follows its rules.

!!! warning
    `e_ops` are evaluated on the states the solver holds. In an interaction frame those are the rotated states, so
    an observable that does not commute with the frame's Ω, a port for instance, gives a wrong value with no error.
    Solve with `frame = :lab`, or take the saved states to the lab frame with [`to_lab`](@ref) and call `expect`.

$_QT_NODE
Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function qt_operator end

"""
    qt_ket(sys, label, node=root; basis=:dressed, n=nothing, on=Array)
    qt_ket(sys, labels::AbstractVector, node=root; basis=:dressed, n=nothing, on=Array)

The state of the bare label `label`, a tuple of child indices in each child's kept order as [`bare_labels`](@ref)
gives them. With `basis = :dressed` it is the dressed state that [`dressed_index`](@ref) assigns to the label, which
must be among the `n` retained. With `basis = :bare` it is the product state itself, on `on`. In the bare basis
`(i, j)` is `tensor(child 2 state j, child 1 state i)`, so a state written with QuantumToolbox's `tensor` in the order
of `node.children` has the right length and is the wrong state.

When `node` keeps fewer states than its children's product, a label is meaningful only if its product state lies in
the kept space. Every other label returns the kept state of largest overlap, which may have almost none, and several
labels may then return the same state. `dressed_index` warns and names the overlap when it is below 0.5, so heed the
warning. A label with no weight on the kept states throws an `ArgumentError`. On a leaf the labels index the leaf's
own basis, such as its charge states, and a basis state may have no kept state or only a poor one. The `k`-th kept
state of any node is `basis(n, k - 1)` in QuantumToolbox's terms.

With a vector of labels the result is the N×m `Operator` whose columns are those states. It is the initial state of a
partial propagator, which `sesolve` evolves as one block. In the bare basis evolve it with `batch = true`.

States built by hand need flat dims, `Qobj(M; dims=N)`. These objects all have dims `N` (or `n`), and `mesolve`
refuses a state with tensor dims.

$_QT_NODE
Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function qt_ket end

"""
    to_dressed(sys, ψ, node=root; n=nothing, density=nothing)

The amplitudes `V† ψ` of a product-basis state `ψ` on the first `n` kept dressed states of `node`. `ψ` is a `Ket` or
an N×m `Operator` block of kets. The result is a `Ket` or an `n × m` `Operator` on the host, wherever `ψ` lives. Row
`i` is the `i`-th kept state. `V` holds the kept eigenvectors of `node` in kept order.

Keywords
- `n` takes the first `n` kept states, as everywhere.
- `density` says what `ψ` is. Unset, a `Ket` and a block whose width is not N are read by their shape, and a square
  N×N `Operator` throws an `ArgumentError`, since it may be a density or a block of N kets. With `density = true` the
  state is a density matrix `ρ` on `node`'s product basis, such as a state of `mesolve` with `basis = :bare`, and the
  result is `V† ρ V`, an `n × n` `Operator`. A `Ket` or a block that is not square then throws. With
  `density = false` every `Operator` is a block of kets, so an N×N block such as a full propagator gives `V† X`.

Types other than `Ket` and `Operator` throw. The result of `density = true` is Hermitian to rounding, not to the bit.

Where `node` keeps every product state of its children, `to_dressed` after [`to_lab`](@ref) takes a bare solution to
the dressed one of the same physics. A frame belongs to the object it came with, so `to_lab` comes first with the frame
of the bare object and `to_dressed` after. The other order is accepted and gives wrong amplitudes.

Where `node` keeps fewer states than its children's product, the two bases are different models. The dressed solve
is the truncated one and the bare solve runs in the full product space, so they part as the drive reaches the states
left out, more so the stronger the drive. `1 − tr(to_dressed(sys, ρ, node; density=true))` measures the weight a
bare state has outside the kept states.

No function goes the other way. With every product state kept, `V * ρd * V'` with `V = eigenvectors(sys, node)` takes
a dressed density back to the product basis, and `V * ψd` a dressed ket.

$_QT_NODE
Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function to_dressed end

"""
    drive_hamiltonian(sys, drives, node=root; basis=:dressed, frame=:lab, n=nothing, on=Array, batch=false)
        -> (H::QobjEvo, frame::Frame)

The Hamiltonian `H(t)/ħ = 2π [H0 − E₀ + Σ_k f_k(t) O_k]` in rad/ns for `sesolve`, with time in ns.
`drives = [key_k => f_k, ...]` is a `Vector` of pairs. Each pairs a port `(mode, p)` or a joint port
`[(mode, p), ...]` of `node`, the product of the ports it lists, with its coefficient. A coefficient is a function
`f_k(p, t)` in GHz, in QuantumToolbox's coefficient signature. A constant or a function of `t` alone builds and then
fails inside the solve with a `MethodError`. Any other container, such as a single pair, a tuple or a `Dict`, throws
an `ArgumentError`, so wrap a single pair in `[ ]`. An empty vector gives the static problem. Use `drive_liouvillian`
for densities and `mesolve`.

Keywords
- `basis` is `:dressed` (dense, on the host) or `:bare` (matrix free, on `on`). A bare drive needs its port formed by
  the child that owns the mode. A dressed drive uses `node`'s own port if it has one, and otherwise projects the
  children's ports onto the kept states.
  The dressed `H` of `frame = :lab` is an ordinary `QobjEvo` of host matrices and behaves as any QuantumToolbox object
  does. This package does not refuse a state on the device for it, and it holds no work buffers of this package.
- `frame = :lab` returns `H(t)` itself. `frame = :interaction` returns `H_I(t) = e^{iΩt} (H(t) − diag Ω) e^{−iΩt}`. In
  the dressed basis Ω is the diagonal of `2π (H0 − E₀)`, so H0 drops out. In the bare basis Ω is the subsystem frame,
  the frame of the individual subsystems and not of the coupled H0. The frequency of a product state is the sum of
  one frequency per axis, `2π` times the kept energies of a child node or `GivenSystem`, and for a raw basis axis
  `2π` times the diagonal of the part of H0 that acts on that axis alone. Each axis has its lowest frequency at zero.
  The rest of H0, the diagonal of the couplings included, stays in `H_I(t)` and is rotated with the drives.
- `n` takes the first `n` kept states of the dressed basis. The bare basis refuses it.
- `on = CuArray` (with `using CUDA, cuTENSOR`) puts the bare operator on the device. The dressed basis refuses it.
  The type is given without element type or dimension. The operator writes complex output and refuses a real output
  vector.
- `batch = true` (bare basis only) builds an `H` that evolves an N×m block of initial states at once, any m, such as
  `qt_ket(sys, labels; basis=:bare)`. It takes a single ket as well. `batch = false` rejects a block. Dressed
  objects take either.

The returned [`Frame`](@ref) takes a solution back to the lab frame with [`to_lab`](@ref). It is a ket frame that
knows its basis.

!!! warning "Expectation values in the interaction frame"
    The solver holds the rotated state `ψ_I`. `e_ops` given to `sesolve` with `frame = :interaction` are evaluated on
    `ψ_I`, so an observable that does not commute with Ω, a port for instance, comes out wrong with no error.
    Either solve with `frame = :lab`, or save the states (`saveat = tlist` when
    `e_ops` are given) and evaluate `expect` on `to_lab.(Ref(frame), sol.states, sol.times_states)`. Populations in
    the frame's own basis are the same in both frames.

Coefficients. In the dressed basis with `frame = :lab` a real port keeps its term real. A coefficient that returns a
complex value with a nonzero imaginary part then throws an `ArgumentError` during the solve, naming the drive. A
complex value with zero imaginary part passes as its real part. A complex dressed port, `frame = :interaction` and
`basis = :bare` take complex coefficients. A complex coefficient on a Hermitian port makes `H` non-Hermitian.

The lab frame needs tighter `reltol` and `abstol` than the interaction frame for the same accuracy, since the solver
then follows the fast phases of H0.

A freshly built `H` has its drives off until the solver first updates it, as QuantumToolbox's own `QobjEvo` does. To
apply it at a given time call `H(ψ, p, t)`. A dressed `H(p, t)` forms the matrix. A bare `H` cannot be formed, so
`H(p, t)` throws a `MethodError`. These operators have no inverse, and `\\` and `ldiv!` throw an error.
With a bare `H`, `mesolve(H, ψ0, tlist)` of a ket and no `c_ops` runs, since QuantumToolbox hands it to `sesolve`.
With a density or with `c_ops` it throws a `DimensionMismatch` inside QuantumToolbox, so take
[`drive_liouvillian`](@ref) for densities and noise. With a dressed interaction-frame `H`, `mesolve(H, ρ0, tlist)` runs,
and the result comes back with `to_lab(frame, ρ, t; density=true)`. `mesolve(H, ρ0, tlist, c_ops)` with an
interaction-frame `H` runs and is in general wrong with no error, since QuantumToolbox does not rotate the collapse
operators.
Give densities with noise to [`drive_liouvillian`](@ref).

An object of this package (bare, or dressed in the interaction frame) keeps its scratch inside and serves one task at
a time. A call that overlaps another on the same object throws an `ArgumentError`, `copy(H)` gives a task its own,
and QuantumToolbox's ensemble solves such as `sesolve_map` copy it per trajectory, which costs memory.

$_QT_NODE
Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function drive_hamiltonian end

"""
    drive_liouvillian(sys, drives, node=root; basis=:dressed, c_ops=nothing, jumps=nothing, dephasing=nothing,
                      n=nothing, frame=:interaction, on=Array, kernels=:reference)
        -> (L::QobjEvo, frame::Frame)

The Lindblad master equation of `node` for `mesolve(L, ρ0, tlist)`,

    dρ/dt = −i [H(t), ρ] + Σ_k ( L_k ρ L_k† − ½ {L_k† L_k, ρ} ),

with time in ns and rates in 1/ns. `H(t)` is the Hamiltonian of [`drive_hamiltonian`](@ref) for the same `drives`,
`2π [H0 − E₀ + Σ_k f_k(t) O_k]` in rad/ns, with `drives` in the same forms. `L` is a `SuperOperator` that acts on
`vec(ρ)` and is applied without forming the Liouvillian, which would be n²×n² or N²×N². The collapse operators come
from `c_ops`, `jumps` and `dephasing`, which may be given together. Their dissipators add.

$_QT_NODE

Keywords
- `basis = :dressed` (the default) writes the equation on the first `n` kept dressed states, dense, on the host unless
  `on` says otherwise. `basis = :bare` writes it on `node`'s product basis of its children's kept states, N states
  applied matrix free by the node's `KronFreeOperator`.
- `c_ops` is a vector, a tuple or a generator of general collapse operators, rates inside as in QuantumToolbox. The
  forms depend on the basis, see below.
- `jumps` and `dephasing` are rate tables. `jumps[i, j]` is the rate from state `j` to state `i` and stands for the
  collapse operator `√jumps[i, j] |i⟩⟨j|`, in either direction. `dephasing[l]` stands for `√(2 dephasing[l]) |l⟩⟨l|`,
  so a coherence `ρ_kl` decays at `dephasing[k] + dephasing[l]` besides half the outgoing jump rates of `k` and `l`.
  Rates must be real, finite and not negative. The diagonal of `jumps` is ignored, so a rate-equation generator can be
  passed as it is. In the dressed basis they are one n×n matrix and one vector of n rates for the kept states. In the
  bare basis they are given per child, see below.
- `n` takes the first `n` kept states of the dressed basis. The bare basis refuses it.
- `frame` is `:interaction` (the default) or `:lab`, see below.
- `on = CuArray` (with `using CUDA, cuTENSOR`) keeps `L` on the device, in either basis. Give `ρ0` there too. A
  state on the other device is refused with an `ArgumentError` before anything runs. The type is given without
  element type or dimension. `L` writes complex output and refuses a real output vector.
- `kernels = :reference` (the default) or `:fast` chooses how a bare `L` is applied. Both give the same equation to
  rounding. `:fast` forms 2π times each coefficient. Where drives share the product of a term of `H₀`, it adds their
  coefficients times their values at `t`, with the coefficient of a one-factor term they join, into one sum, and on
  the host it forms the term's other factor times the term's coefficient plus that sum on the diagonal, all before
  they meet the density. These must stay finite, where `:reference` can stay finite for a density small enough. A term
  of `H₀`, or the diagonal of `H₀`, whose coefficient times 2π is not finite is refused by `:fast` at build with an
  `ArgumentError`, and no drive shares a host product whose coefficient times the term's other factor is not finite.
  So are the local operators of one child whose damping, rates or sum of `M†M` is not finite. `:fast` takes a local
  operator `child => M` whose matrix is diagonal, or has a single nonzero entry off the diagonal, into the per-child
  tables, and applies every other local operator with two products along its axis, with the `M†M` of each axis summed
  once at build. Both are decided on the exact zeros of `M` after its conversion to double precision. It applies
  `H(t)` and the local operators factor by factor along their axes, with BLAS on the host and with a kernel of its own
  on the device, at every size of a factor. The damping of the tables and the separable diagonal of `H₀` go into the
  pass that forms the output, and the jump rates take one more pass for each child that has any. In an operator as
  given (a port, a term factor, a drive operator or a local `M`), imaginary parts no larger than `eps(Float64)^2`
  times the largest entry of that operator in magnitude are dropped, and the operator is stored real. The sum `M†M` it
  forms is stored real only when its imaginary parts are exactly zero. On the device a real factor is applied with
  real arithmetic, about half the work of a complex one, and on the host as a complex matrix with a zero imaginary
  part. A drive whose port is one factor equal to a factor of a term of `H₀` on the same child may share that term's
  product, its share added to the coefficient of a one-factor term or to the second product of a two-factor term,
  where that costs no more. A term shares the product of one of its factors, the first that a drive asks for. Equal
  means equal entry by entry as stored, after the rule above, so a port and the same port with imaginary parts under
  the threshold are equal.
  A part of the answer far smaller than the rest that passes through a complex factor of about 48 levels or more is
  right to rounding of its own size on the host and in the products `:fast` makes itself, and on the device only to
  rounding of the size of all terms in the reference path (cuTENSOR forms the product in the Gauss form at some
  shapes), which `:fast` also takes for a `KronFreeOperator` in `c_ops`.
  An operator stored as global bands, and a `KronFreeOperator` in `c_ops`, it applies as `:reference` does. The
  dressed basis refuses `:fast`.

The coefficients `f_k(p, t)` must return a real value. A complex value with an imaginary part of exactly zero passes as
its real part. Any other value throws an `ArgumentError` during the solve, naming the drive. Each drive port must be
Hermitian on the basis of the solve.

**Collapse operators in the dressed basis**

Each element of `c_ops` is an n×n matrix or an `Operator` `Qobj` on the `n` kept dressed states, dense, complex and
not necessarily Hermitian. A call costs two products of n×n matrices per operator, plus one for the whole set. The
table model needs only the populations and the elementwise coherences, so with tables alone a call costs one product
per drive and O(n²) besides. In the dressed basis row and column `i` of `jumps` and entry `i` of `dephasing` are the
`i`-th kept state of `node`. This is the secular model, in which every eigenstate of the node decays and dephases on
its own.

**Collapse operators in the bare basis**

Each element of `c_ops` takes one of three forms.
- `child => M` is a local operator. `M` is an `n_c × n_c` matrix, complex and of any structure, in the kept eigenbasis
  of one child of `node`, rows and columns in that child's kept order. It acts as the identity on the other axes.
  `child` is the `Node` or `GivenSystem` in `node.children` or its axis index. A child that is a raw basis has no
  kept eigenbasis and takes one of the next two forms.
- A `KronFreeOperator` `O` on `node`'s product basis, such as one from [`port_operator`](@ref). It may be any
  operator, Hermitian or not.
- `(O, c)` with a number `c` stands for `c O`.

A local operator costs three products along its axis per call with `kernels=:reference`. With `kernels=:fast` a
diagonal or single-entry one becomes table data, applied in the output pass and, for the rates, in one more pass per
child that has any, and any other costs two. The `M†M` of those others is summed per axis at build. A diagonal sum
joins the tables and any other is applied once per call, one product per axis that has one. An operator `O` costs two
block applies
when it is flagged Hermitian and three otherwise, one of them with its adjoint. The `hermitian` flag of an operator
built by hand is a claim that is spot-checked on a few fixed vectors at build, not proven. Only an operator
Hermitian to the rounding of double precision takes the two applies. One flagged Hermitian that is Hermitian only to
about 1e-10, the tolerance with which [`port_operator`](@ref) flags its factors, or only to the rounding of the
single precision it was built in, takes the three applies, which are right for any operator. One further from
Hermitian is refused with an `ArgumentError`, and so is an operator with an entry that is not finite and a local
operator `child => M` whose `M†M` is not finite, with either kernels. An operator in
single precision is promoted to double precision at build.

In the bare basis `jumps` and `dephasing` are given per child, as `child => R` and `child => g` pairs in a vector, a
tuple or a `Dict`, with `R` and `g` that child's tables in its kept order and `child` as for `c_ops`. Each table stands
for the rank-one operators above on that child's axis and adds to `c_ops`. All tables together cost one pass over `ρ`
per call, with work per entry that grows with the node's number of axes, and no buffer of the size of `ρ`. A raw
basis axis takes no table.

!!! note "Per-child tables are not the dressed tables"
    Per-child tables are local noise, a different model from the dressed tables even without coupling. Their dressed
    equivalent is a set of dressed `c_ops` `V' * kron(…, M, …) * V`, one per rank-one operator of the table, with
    `V = eigenvectors(sys, node)` and axis 1 last in `kron`. The manual section
    [Per-subsystem tables](@ref) says how the two models differ and shows it.

In the bare basis the commutator costs one block apply of the node's operator on the N columns of `ρ` and one per
drive port, plus O(N²).

**How many collapse operators**

With the default kernels `c_ops` is sized for a handful to a few tens of operators. The tables are for thousands of
rank-one terms. The script `bench/master_equation/rhs_timing.jl` times one call of the bare `L` at N = 576, two
subsystems of 24 states each and one drive. The figures below are with the default kernels. These figures are of one
machine, an Intel Core i7-11700K with 8 threads and an NVIDIA RTX A4500. On the host the tables (case `bare_tables`)
added about 5 % to the call without noise (`bare_none`), of about 7 ms, close to the scatter of the timing over
repeated runs. On the GPU the difference, about 0.1 ms on 1.3 ms, was within the scatter of the measurement. The same
noise given as 96 local `c_ops`, one per rank-one entry of the tables (`bare_local_equiv`), took 83.1 times as long
per call as the tables on the host and 78.5 times on the GPU. With `kernels=:fast` the call without noise took 2.8 ms
on the host and 0.33 ms on the GPU, and the 96 local `c_ops`, which it takes into the tables, cost 1.02 and 0.99 times
the tables.

**Frames**

`frame = :interaction` evolves `ρ_I = e^{iΩt} ρ e^{−iΩt}` and `frame = :lab` evolves `ρ`. In the dressed basis Ω is
the diagonal of `2π (H0 − E₀)`. In the bare basis Ω is the subsystem frame of [`drive_hamiltonian`](@ref), the frame
of the individual subsystems, and the rest of H0 stays in the evolution with the drives. In the subsystem frame a
local jump or projector only picks up a phase, which a Lindblad term does not see, so the per-child tables act on
`ρ_I` directly and exactly. A local `child => M` is rotated on its own axis. A `KronFreeOperator` is applied to the
lab-frame density inside the phase sandwich. The collapse operators are constant in the lab frame in every case.

The returned density [`Frame`](@ref) takes a solution back with [`to_lab`](@ref), as
`to_lab.(Ref(frame), sol.states, sol.times_states)`. A bare state bound for the dressed basis then goes through
[`to_dressed`](@ref) with `density = true`, in that order.

!!! warning "Expectation values in the interaction frame"
    `e_ops` are evaluated on the states the solver holds, which in the default interaction frame are `ρ_I`. An
    observable that does not commute with Ω, a port for instance, comes out wrong with no error. Either solve with
    `frame = :lab`, or save the states (`saveat = tlist` when `e_ops` are given)
    and evaluate `expect` on `to_lab.(Ref(frame), sol.states, sol.times_states)`. Populations in the frame's own
    basis are the same in both frames.

**Hermitian densities only**

The input `ρ` must be Hermitian, in both bases, and nothing warns when it is not. Every object is right for a
Hermitian input. A bare object reads only the Hermitian part of its input and returns an exactly Hermitian output, so
it projects an input that is not Hermitian. A dressed object does not project. It uses such an input as given and the
result is not specified. In the lab frame and with tables its output is not Hermitian either. To get a channel or a
process matrix, evolve Hermitian inputs, four for a qubit, and combine the results. Do not evolve `|i⟩⟨j|`.

!!! warning "Two-time correlation functions"
    QuantumToolbox's two-time correlation functions and spectra evolve `A ρ`, which is not Hermitian. With these
    objects they run and return wrong numbers without an error, in both bases. For two-time correlations use the
    dense dressed route,
    `drive_hamiltonian(sys, drives, node; basis=:dressed, frame=:lab)` with dense collapse operators, and let
    QuantumToolbox build the full Liouvillian. That is fine to a few tens of levels. Tables must first be written out
    as dense collapse operators.

Give the collapse operators to `drive_liouvillian`. `mesolve(L, ρ0, tlist, c_ops)` with this `L` runs, adds
QuantumToolbox's own N²×N² dissipator, and is in general wrong in the interaction frame, where QuantumToolbox does not
rotate the operators. The same holds for `mesolve(H, ρ0, tlist, c_ops)` with the interaction-frame `H` of
`drive_hamiltonian`. Use `drive_liouvillian` with `c_ops`, or QuantumToolbox's route with a lab-frame dressed `H`.

The lab frame needs tighter `reltol` and `abstol` than the interaction frame for the same accuracy.

A freshly built `L` has its drives off until the solver first updates it. To apply it at a given time call
`L(operator_to_vector(ρ), p, t)`. `L(p, t)` throws a `MethodError`, since the Liouvillian is never formed.
These objects have no inverse, and `\\` and `ldiv!` throw an error. One object keeps its scratch inside and serves one
task at a time. A call that overlaps another on the same object throws an `ArgumentError`, `copy(L)` gives a task its
own, and QuantumToolbox's ensemble solves such as `mesolve_map` copy it per trajectory, which costs memory.

Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function drive_liouvillian end

# A MethodError on a time-evolution function with no method means the extension is not loaded; say how to load it.
function _qt_hint(io::IO, exc::MethodError, argtypes, kwargs)
    exc.f in (qt_hamiltonian, qt_operator, qt_ket, to_dressed, drive_hamiltonian, drive_liouvillian) || return
    Base.get_extension(@__MODULE__, :KronFreeCircuitsQuantumToolboxExt) === nothing || return
    print(io, "\n", _QT_HINT)
end

# Time evolution with QuantumToolbox: stubs whose methods live in the QuantumToolbox extension
# (ext/KronFreeCircuitsQuantumToolboxExt.jl), so the core loads without QuantumToolbox and its SciML stack.
#
# Conventions shared by every function here:
# - `node` is the root (the default) or one of the root's direct children. A deeper node is refused.
# - `basis = :dressed`: the first `n` kept eigenstates of `node` in kept order (default: all kept), dense. Kets,
#   the interaction frame and Liouvillians go to `on`, and the other matrices stay on the host.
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
has the type and dims of `ψ` and lives where `ψ` lives, on the host or the device. A density frame (from
[`drive_liouvillian`](@ref)) takes a density `ρ` to `e^{−iΩt} ρ e^{iΩt}`, Hermitian to the bit on the host and to
rounding on the device. A lab frame (`frame.ω === nothing`) returns `ψ` itself. A solve in an interaction frame that
starts at `t0 ≠ 0` needs its start state rotated the other way, `to_lab(frame, ψ, -t0)`.

Keywords
- `density` says what `ψ` is. When it is not given it follows the frame, and a ket frame throws an `ArgumentError` for a square
  N×N matrix, which may be a density or N kets. In an interaction frame `density = true` rotates both sides and
  `density = false` the rows only, whatever the frame. A lab frame returns `ψ` whatever the keyword. Rotating both
  sides of a state that is not N×N throws a `DimensionMismatch`.

`to_lab` takes one state and one time, and a vector of states throws an `ArgumentError`. For a solution broadcast it,
`to_lab.(Ref(frame), sol.states, sol.times_states)`. Pair the states with `sol.times_states`, not `sol.times`, and
pass `saveat = tlist` with `e_ops`, since QuantumToolbox otherwise keeps only the final state and the broadcast runs
and is wrong.

A frame belongs to the basis of its object, so a bare state bound for the dressed basis goes through `to_lab` first
and [`to_dressed`](@ref) after. The other order runs and gives wrong amplitudes. A bare interaction frame logs this
order once per session as `@info`, on the first call that succeeds.

A density solved by `mesolve` with the interaction-frame `H` of [`drive_hamiltonian`](@ref) and no collapse operators
comes back right with `density = true`. Collapse operators given to that `mesolve` are not rotated, so give them to
[`drive_liouvillian`](@ref) instead.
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

function _rotate_back(ω::Vector{Float64}, ψ::AbstractVecOrMat{<:Number}, t::Real, density::Bool)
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

const _QT_NODE = "`node` is the root of `sys` (the default) or one of the root's direct children, and a deeper node " *
    "throws an `ArgumentError`. States are in kept order, the order of [`energies`](@ref)`(sys, node)`, so the first " *
    "`n` are the `n` lowest only under `lowest`. The bare product state `(i, j)` is " *
    "`tensor(child 2 state j, child 1 state i)`, and the bare basis refuses `n`. E₀ is the lowest energy among all " *
    "kept states of `node` whatever `n` is, so every basis shares one zero, and a bare state the keep left out may " *
    "lie below it. A leaf's bare basis is its own basis. " *
    "[Time evolution with QuantumToolbox](../manual/quantumtoolbox.md) gives the bases in full."

"""
    qt_hamiltonian(sys, node=root; basis=:dressed, n=nothing, on=Array, batch=false)

`node`'s static Hamiltonian `2π (H0 − E₀)` in rad/ns as a QuantumToolbox object. With `basis = :dressed` it is a
diagonal `Qobj` of the first `n` kept energies, an ordinary host matrix. With `basis = :bare` it is a `QobjEvo` around
the matrix-free `KronFreeOperator` on `node`'s product basis, on `on`, with `batch` as for
[`drive_hamiltonian`](@ref). Both are observables in `e_ops` and `expect`, as the bare [`qt_operator`](@ref) is.

A bare object serves one task at a time. A call that overlaps another on the same object throws an `ArgumentError`,
and `copy(H)` gives a task its own. `sesolve_map` and `mesolve_map` copy it per trajectory. A threaded `mcsolve`
shares its observables between trajectories, so a bare object in its `e_ops` needs `ensemblealg = EnsembleSerial()`
or the dense matrix.

$_QT_NODE
Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function qt_hamiltonian end

"""
    qt_operator(sys, key, node=root; basis=:dressed, n=nothing, on=Array, batch=false)

The port `key = (mode, p)` or joint port `key = [(mode, p), ...]` of `node`, the product of the ports it lists, with
no 2π, for expectation values. With `basis = :dressed` it is a `Qobj` of `port(sys, key, node)` on the first `n` kept
states. A dressed port that `node` did not form, such as a joint port at the root, is `port_operator` projected onto
the kept states, `V† O V`, which needs the children's ports. With `basis = :bare` it is a `QobjEvo` around
[`port_operator`](@ref), on `on`.

The bare object goes into `e_ops` of `sesolve` and `mesolve`, and into `expect` of a `Ket` or of a density stored
dense or as a `Diagonal`, `Hermitian`, `Symmetric`, sparse or adjoint matrix. `expect` applies it matrix free, and
`mesolve` forms it once per solve as a dense N×N array, on the device for a device operator.

Only the static objects, this one and [`qt_hamiltonian`](@ref), are observables. A driven `H` of
`drive_hamiltonian` in the bare basis or in the dressed interaction frame, given to `expect` or as an `e_op`,
throws an `ArgumentError`. A driven dressed lab-frame `H` is QuantumToolbox's own `QobjEvo` and follows its rules.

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
    qt_ket(sys, k::Integer, node=root; n=nothing, on=Array)

The state of the bare label `label`, a tuple of child indices in each child's kept order as [`bare_labels`](@ref)
gives them. With `basis = :dressed` it is the dressed state that [`dressed_index`](@ref) assigns to the label, which
must be among the `n` retained. With `basis = :bare` it is the product state itself. The state lives on `on`, in either
basis. Build states with `qt_ket`, since a QuantumToolbox `tensor` in the order of `node.children` has the right length and is the wrong state.

With a vector of labels the result is the N×m `Operator` whose columns are those states, which `sesolve` evolves as
one block (with `batch = true` in the bare basis). A state built by hand needs flat dims, `Qobj(M; dims=N)`, since
`mesolve` refuses tensor dims.

When `node` keeps fewer states than its children's product, a label whose product state lies outside the kept space
returns the kept state of largest overlap, which may have almost none, and several labels may return the same state.
`dressed_index` warns when that overlap is below 0.5. A label with no weight on the kept states throws an
`ArgumentError`.

An integer `k`, alone or in the vector, is the `k`-th kept state itself, on any node. Use it for the eigenstates of a
single leaf, as in `qt_ket(sys, [1, 2])`, since a label on a leaf is a state of the leaf's own basis, such as a charge
or a grid point.

$_QT_NODE
Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function qt_ket end

"""
    to_dressed(sys, ψ, node=root; n=nothing, density=nothing)

The amplitudes `V† ψ` of a product-basis state `ψ` on the first `n` kept dressed states of `node`, with `V` the kept
eigenvectors of `node` in kept order. `ψ` is a `Ket` or an N×m `Operator` block of kets, and the result is a `Ket` or
an `n × m` `Operator` on the host, wherever `ψ` lives. Other types throw.

Keywords
- `n` takes the first `n` kept states, as everywhere.
- `density` says what `ψ` is. When it is not given the shape decides, and a square N×N `Operator` throws an `ArgumentError`, since
  it may be a density or N kets. `density = true` reads a density `ρ` on the product basis, such as a bare `mesolve`
  state, and returns `V† ρ V`, Hermitian to rounding. A `Ket` or a block that is not square then throws.
  `density = false` reads every `Operator` as a block of kets, so a full propagator gives `V† X`.

A bare solution goes through [`to_lab`](@ref) with its frame first and `to_dressed` after. The other order runs and
gives wrong amplitudes. Where `node` keeps fewer states than its children's product, the bare and dressed solves are
different models that part as the drive reaches the states left out, and
`1 − tr(to_dressed(sys, ρ, node; density=true))` measures the weight outside the kept states.

No function goes the other way. With every product state kept, `V * ψd` and `V * ρd * V'` with
`V = eigenvectors(sys, node)` take a dressed state back to the product basis.

$_QT_NODE
Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function to_dressed end

"""
    drive_hamiltonian(sys, drives, node=root; basis=:dressed, frame=:lab, n=nothing, on=Array, batch=false)
        -> (H::QobjEvo, frame::Frame)

The Hamiltonian `H(t)/ħ = 2π [H0 − E₀ + Σ_k f_k(t) O_k]` in rad/ns for `sesolve`, with time in ns.
`drives = [key_k => f_k, ...]` is a `Vector` of pairs, even for one drive. Each pairs a port `(mode, p)` or a joint
port `[(mode, p), ...]` of `node`, the product of the ports it lists, with a coefficient `f_k(p, t)` in GHz, in
QuantumToolbox's coefficient signature. An empty vector gives the static problem. For densities and noise use
[`drive_liouvillian`](@ref).

$_QT_NODE

Keywords
- `basis` is `:dressed` (dense) or `:bare` (matrix free). A bare drive needs its port formed by
  the child that owns the mode. A dressed drive uses `node`'s own port if it has one, and otherwise projects the
  children's ports onto the kept states.
- `frame = :lab` returns `H(t)` itself, and needs tighter `reltol` and `abstol` for the same accuracy.
  `frame = :interaction` returns `H_I(t) = e^{iΩt} (H(t) − diag Ω) e^{−iΩt}`. In the dressed basis Ω is the diagonal of
  `2π (H0 − E₀)`, so H0 drops out. In the bare basis Ω is the subsystem frame, each axis at `2π` times its own energies
  (a child's kept energies, or on a raw basis axis the diagonal of the part of H0 on it alone), and the rest of H0 stays
  in `H_I(t)`. Each axis has its lowest frequency at zero.
- `n` takes the first `n` kept states of the dressed basis. The bare basis refuses it.
- `on = CuArray` (with `using CUDA, cuTENSOR`) puts the operator on the device, given without element type or
  dimension. The bare basis takes it in both frames. The dressed basis takes it with `frame = :interaction` and throws an
  error in the lab frame, whose matrix stays on the host. The operator refuses a real output vector. A GPU pays off for
  many states or many kets, see `on` in [`evolution_gradient`](@ref) for sizes.
- `batch = true` (bare basis only) builds an `H` that evolves an N×m block of initial states at once, any m, such as
  `qt_ket(sys, labels; basis=:bare)`, and takes a single ket as well. `batch = false` rejects a block. Dressed
  objects take either.

The returned ket [`Frame`](@ref) takes a solution back to the lab frame with [`to_lab`](@ref).

A `drives` that is not a `Vector`, such as a single pair, a tuple or a `Dict`, throws an `ArgumentError`. A
coefficient that is a constant or a function of `t` alone builds and then fails inside the solve with a
`MethodError`. In the dressed basis with `frame = :lab` a real port keeps its term real, and a coefficient that
returns a complex value with a nonzero imaginary part throws an `ArgumentError` during the solve, naming the drive.
The other cases take complex coefficients, and a complex coefficient on a Hermitian port makes `H` non-Hermitian.

A freshly built `H` has its drives off until the solver first updates it, so apply it at time `t` as `H(ψ, p, t)`.
A dressed `H(p, t)` forms the matrix, and a bare one throws a `MethodError`. `\\` and `ldiv!` throw an error. A bare
`H` in `mesolve` runs for a ket with no `c_ops`, and throws a `DimensionMismatch` for a density or with `c_ops`. A
dressed interaction-frame `H` in `mesolve` with a density runs on the host, and the result comes back with
`to_lab(frame, ρ, t; density=true)`. On a device it throws an `ArgumentError`, and `drive_liouvillian` evolves the density.

An object of this package (bare, or dressed in the interaction frame) serves one task at a time, a call that
overlaps another throws an `ArgumentError`, and `copy(H)` gives a task its own, as `sesolve_map` does per trajectory.

!!! warning "Wrong results without an error"
    In the interaction frame `e_ops` see `ψ_I`, so only populations of the frame's own basis come out right. Solve
    with `frame = :lab`, or save the states (`saveat = tlist` with `e_ops`) and call `expect` on
    `to_lab.(Ref(frame), sol.states, sol.times_states)`. `mesolve(H, ρ0, tlist, c_ops)` with an interaction-frame
    `H` does not rotate the collapse operators, so give them to [`drive_liouvillian`](@ref). `sesolve` can step over a
    pulse that follows an idle time, so pass it [`skipped_pulse_check`](@ref) as a callback. See
    [Limitations and pitfalls](@ref).

Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function drive_hamiltonian end

# The kernels of drive_liouvillian and their costs are described where they live, in
# ext/quantumtoolbox/bare_liouvillian.jl (bare, `kernels=:reference`), ext/quantumtoolbox/bare_fast.jl (bare,
# `kernels=:fast`) and ext/quantumtoolbox/dressed_collapse.jl (dressed `c_ops`).
"""
    drive_liouvillian(sys, drives, node=root; basis=:dressed, c_ops=nothing, jumps=nothing, dephasing=nothing,
                      n=nothing, frame=:interaction, on=Array, kernels=:reference)
        -> (L::QobjEvo, frame::Frame)

The Lindblad master equation of `node` for `mesolve(L, ρ0, tlist)`,

    dρ/dt = −i [H(t), ρ] + Σ_k ( L_k ρ L_k† − ½ {L_k† L_k, ρ} ),

with time in ns and rates in 1/ns. `H(t)` is the Hamiltonian of [`drive_hamiltonian`](@ref) for the same `drives`,
given in the same forms. `L` is a `SuperOperator` on `vec(ρ)`, applied without forming the Liouvillian. The collapse
operators of `c_ops`, `jumps` and `dephasing` may be given together, and their dissipators add.

`L` also acts on a matrix whose columns are the `vec(ρ)` of several densities. `mesolve` evolves such a stack in one
solve when it is given as a `SuperOperator` initial state, and [`evolve_states`](@ref) does this for you.

$_QT_NODE

Keywords
- `basis = :dressed` (the default) works on the first `n` kept dressed states, dense. `basis = :bare` works on
  `node`'s product basis of N states, matrix free.
- `c_ops` is a vector, a tuple or a generator of collapse operators, rates inside as in QuantumToolbox. In the dressed
  basis each is an n×n matrix or an `Operator` `Qobj`, of any structure. In the bare basis each is `child => M`, a
  matrix in one child's kept eigenbasis and kept order (`child` the `Node` or `GivenSystem` in `node.children`, or its
  axis index), a `KronFreeOperator` `O` on the product basis such as one from [`port_operator`](@ref), or `(O, c)`
  for `c O`. A raw basis axis has no kept eigenbasis and takes only the last two forms.
- `jumps[i, j]` is the rate from state `j` to state `i`, the operator `√jumps[i, j] |i⟩⟨j|`, and its diagonal is
  ignored. `dephasing[l]` is the operator `√(2 dephasing[l]) |l⟩⟨l|`. Rates must be real, finite and not negative.
  In the dressed basis they are an n×n matrix and a vector of n rates, the secular model in which every eigenstate
  decays and dephases on its own. In the bare basis they are given per child, as `child => R` and `child => g` pairs
  in a vector, a tuple or a `Dict`, and a raw basis axis takes none.
- `n` takes the first `n` kept states of the dressed basis. The bare basis refuses it.
- `frame = :interaction` (the default) evolves `ρ_I = e^{iΩt} ρ e^{−iΩt}`, with Ω as in `drive_hamiltonian`, and
  `frame = :lab` evolves `ρ` and needs tighter `reltol` and `abstol`. The collapse operators are constant in the lab
  frame. The returned density [`Frame`](@ref) takes a solution back with [`to_lab`](@ref).
- `on = CuArray` (with `using CUDA, cuTENSOR`) keeps `L` on the device, in either basis, and `ρ0` goes there too. The
  type is given without element type or dimension. A state on the other device throws an `ArgumentError` before
  anything runs, and a real output vector is refused.
- `kernels = :reference` (the default) or `:fast` chooses how a bare `L` is applied. Both give the same equation to
  rounding. `:fast` fuses the drives, the rate tables and the local collapse operators into fewer passes over `ρ`, and
  drops imaginary parts below `eps(Float64)^2` of an operator's largest entry. Collapse operators with nonzero entries
  on a few diagonals only, such as the lowering operator of a resonator or a loss shared by two of them, take one pass
  together. An entry of rounding size counts as nonzero. `:fast` refuses at build, with an `ArgumentError`, a term of
  `H₀` whose coefficient times 2π is not finite and a child's local operators whose damping, rates or sum of `M†M` is
  not finite, which `:reference` can still apply. The dressed basis refuses `:fast`. On the device, with either kernels,
  a part of the answer far smaller than the rest that passes through a complex factor of about 48 levels or more is
  right only to the rounding of the whole.

Each coefficient `f_k(p, t)` must return a real value, and a complex value with a nonzero imaginary part throws an
`ArgumentError` during the solve, naming the drive. Each drive port must be Hermitian on the basis of the solve.

An operator flagged Hermitian is spot-checked on a few vectors at build, which is not a proof, and one Hermitian only to
about 1e-10 (as [`port_operator`](@ref) flags its factors) takes the general path, which is right for any operator. One
further from Hermitian, one with an entry that is not finite and a local operator whose `M†M` is not finite are refused
with an `ArgumentError`, with either kernels. Single precision is promoted to double.

A freshly built `L` has its drives off until the solver first updates it, so apply it at time `t` as
`L(operator_to_vector(ρ), p, t)`. `L(p, t)` throws a `MethodError`, and `\\` and `ldiv!` throw an error. One object
serves one task at a time, a call that overlaps another throws an `ArgumentError`, and `copy(L)` gives a task its
own, as `mesolve_map` does per trajectory.

!!! warning "Wrong results without an error"
    In the interaction frame `e_ops` see `ρ_I`, so only populations of the frame's own basis come out right.
    The input `ρ` must be Hermitian and nothing checks it. A bare `L` reads only the Hermitian part of a non-Hermitian
    input, and a dressed `L` gives an unspecified result for one, so do not evolve `|i⟩⟨j|`, and QuantumToolbox's
    two-time correlation functions return wrong numbers with these objects. Collapse operators given to `mesolve`
    instead of here are not rotated into the interaction frame, and `mesolve(L, ρ0, tlist, c_ops)` adds them on top of
    the dissipators already in `L`. Per-child tables are local noise, a different model from the dressed tables.
    `mesolve` can step over a pulse that follows an idle time, so pass it [`skipped_pulse_check`](@ref) as a callback.
    [Limitations and pitfalls](@ref) gives each of these with its way out.

Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function drive_liouvillian end

"""
    evolve_states(L, states, T; shortest_feature=nothing, threads, stack, reltol=1e-8, abstol=1e-10, kwargs...) -> Vector{Qobj}
    evolve_states(H, states, T; shortest_feature=nothing, threads, stack, reltol=1e-8, abstol=1e-10, kwargs...) -> Vector{Qobj}

Evolve many initial states under the same drive from time 0 to `T` (in ns), and return the state at `T` of each, in the
same order.

`L` from [`drive_liouvillian`](@ref) takes kets and densities and returns densities. `H` from
[`drive_hamiltonian`](@ref) takes kets. The states are `Qobj`s in the basis of the solve, and the results are in its
frame, so [`to_lab`](@ref) takes them to the lab frame. States on the host are moved to the device of `L` or `H`, and
the results stay there.

The noise is part of `L`, so every form that `drive_liouvillian` takes works here, in either basis. These are
`jumps`, `dephasing` and `c_ops`. A `liouvillian(H, c_ops)` of QuantumToolbox itself, from a lab-frame dressed `H`, works too.

`shortest_feature` is the length in ns of the shortest pulse, gap or ramp in the drives. Give it when the drives have
parts that are short compared with `T`. Without it a pulse that the solver steps over throws an error, unless the pulse
is shorter than about `T / 10000` (see [`skipped_pulse_check`](@ref)).

There are two ways to divide the work.
- `stack = false` gives every state a solve of its own and runs `threads` of them at a time, each thread with its own
  copy of `L` or `H`. This is the default on the CPU, with `threads = Threads.nthreads()`.
- `stack = true` evolves all states in one solve, as the columns of one matrix. This is the default on a GPU, where a
  stack of small states takes little longer than one of them. The stack must fit in memory at once.

Giving `threads` alone chooses `stack = false` on a GPU too. A stack is a single solve, so `stack = true` with more than
one thread throws an `ArgumentError`. More `threads` than Julia was started with do not make it faster.

The states of a stack share the time steps, so the two ways agree within the tolerances and not to the last digit.

```julia
L, frame = drive_liouvillian(sys, drives; basis=:bare, jumps=[t1 => R])
ρs = evolve_states(L, states, T)                    # the default for the device of L
ρs = evolve_states(L, states, T; threads=4)         # four solves at a time
ρs = evolve_states(L, states, T; stack=true)        # one solve
```

Other keywords go to QuantumToolbox's `mesolve` or `sesolve`. A coefficient that changes data of its own gets a copy of
that data per thread, but `params` is shared between the threads.

A bare `H` must be built with `batch=true` for a stack. A density that is not Hermitian throws an `ArgumentError`, since
an `L` of this package would evolve it wrongly.

Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function evolve_states end

"""
    top_population(sys, ψ, node=root; density=nothing) -> Float64
    top_population(sys, states::AbstractVector, node=root; density=nothing) -> Float64

The population of `ψ` in the highest quarter, by energy, of the kept states of `node`. For a stack of kets or a vector
of states, such as `sol.states`, it is the largest one. Use it to see whether a drive needs more states than `node`
keeps. A flux pulse often does, since it moves the potential and the eigenstates at rest describe the moved states
badly.

```julia
sol = sesolve(H, ψ0, range(0, T, 201))
top_population(sys, sol.states)
```

Save states during the pulse, since the population is often back down at its end. In tests with a flux pulse on a
coupler, gate errors were wrong by more than 1e-4 wherever this number was above 1e-4. It should be well below the error
you want to resolve. It is a warning sign and no proof, so compare with more kept states as well.

`ψ` is on the dressed states, in either frame. `density` tells an n×n density (`true`) from n kets (`false`), which have
the same shape.

$_QT_NODE
Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function top_population end

"""
    evolution_gradient(loss, sys, drives, ψ0, T, node=root; basis=:dressed, on=Array, shortest_feature=nothing, wrt=(),
                       params, reltol=1e-6, abstol=reltol/10, alg=DP5(), tstops=Float64[], jumps=nothing, dephasing=nothing,
                       noise=:first_order)
    evolution_gradient(loss, sys, drives, ρ0, T, node=root; noise=:master, kwargs...)
    evolution_gradient(gate_loss(target, labels), sys, drives, T, node=root; kwargs...)
        -> (; value, noise, parameters, T, energies, ports, times, weights, drives, jumps, dephasing, top_population)

The value and the gradient of a loss of the states at time `T` (in ns), for a drive without noise, with noise to first
order in its rates, or with the noise of the full master equation (`noise=:master`, see below). One solve forward and one
backward in time give the derivatives along every circuit and every pulse parameter at once (the adjoint method).

For the average infidelity of a gate use the second form. [`gate_loss`](@ref) supplies the loss and the start states, and
the keywords and the result are the same. The first form takes a loss of your own.

- `drives` is as for [`drive_hamiltonian`](@ref), a vector of `port => f` with `f(p, t)` in GHz. The coefficients must
  return real numbers and the ports must be Hermitian, or an `ArgumentError` is thrown. A port may be complex, as the
  charge of a phase grid is. A [`TonePulse`](@ref) or a [`WaveformPulse`](@ref) longer than `T` is cut there, with a warning.
- `ψ0` is a ket at time 0, or a stack of kets, from [`qt_ket`](@ref) in the same `basis` and with all its states. In the
  dressed basis of a `node` that keeps every state, a ket or a density on the product states fits by its size too and is
  read as one on the dressed states without a warning.
- `loss(ψ)` takes the final amplitudes, a vector for a ket and a matrix with one column per ket for a stack. They are in
  the same `basis` and the lab frame, with phases counted from the lowest kept energy. It returns the tuple `(J, dJ)`
  of the real value and its cotangent `∂J/∂Re ψ + i ∂J/∂Im ψ`, an array of the size of `ψ`. This is the gradient that
  Zygote returns for a real function of `ψ`.

For the gate error `J = 1 − |tr(V† ψ)|²/m²` of `m` start states the loss is

```julia
loss(ψ) = (s = dot(V, ψ); (1 - abs2(s) / m^2, -2s / m^2 .* V))
```

The result is a named tuple.
- `value` is `J`, with the noise in it.
- `noise` is the part of `value` that the rates add to first order, zero without rates and `nothing` with `noise=:master`.
- `parameters` has the total derivative along each circuit parameter named in `wrt`, for instance `wrt=(:E_J, :E_C)`.
  They come from [`derivatives`](@ref), so `node` must form the port of every drive (its `ports` keyword). Every
  `f(p, t)` is held fixed. Where a coefficient contains the parameter itself, as in `E_L δ(t)` for a flux pulse, add the
  sum of `drives[j, k]` times the derivative of `f_k` along that parameter at `times[j]`.
- `T` is `∂J/∂T` with every `f(p, t)` held fixed as a function of `t`. A pulse whose shape depends on its length has
  that dependence on top.
- `drives[j, k]` belongs to drive `k` at `times[j]`, and has the quadrature weight `weights[j]` in it already. The
  derivative along a parameter of the pulses is the sum of `drives[j, k]` times the derivative of `f_k(p, times[j])`, so
  any tool differentiates `p -> sum(r.drives[j, k] * f[k](p, t) for (j, t) in enumerate(r.times), k in eachindex(f))`.
- `times` follow the steps of the solver and the transitions of the circuit. They are dense enough for every transition
  that the states use above `reltol` of the largest one, also when a tone at that transition is weak or absent in the
  pulse. Tighten `reltol` for a transition that they use less.
  - The error of a derivative is relative to the largest derivative and not to itself. On a weakly driven circuit about
    1e-7 of the largest one remains whatever `reltol` is, and `shortest_feature` lowers it.
  - A tone that is faster than every transition in use needs denser times. A [`TonePulse`](@ref) or a
    [`WaveformPulse`](@ref) given as the drive tells its highest frequency and gets them. The fast structure of an
    envelope of yours does not count.
  - For a function of yours, also one that calls a pulse, the highest frequency is not known. The derivative along a fast
    tone that is absent from it can then be wrong by as much as the largest derivative, without a warning. Give half a
    period of the fastest such tone as `shortest_feature`.
- `energies` and `ports` are the derivatives of `J` along each kept energy of `node` and each entry of the drives' ports,
  in the order of `drives`. `parameters` is their contraction with the circuit's derivatives. When any of the ports is
  complex, all of `ports` are complex, in the convention `∂J/∂Re P + i ∂J/∂Im P` of the loss, and a change `dP` changes
  `J` by `real(dot(r.ports[k], dP))`.
- `jumps` and `dephasing` are the derivatives of `J` along each rate, and `nothing` without rates.
- `top_population` is the largest population that any start state has in the highest quarter of the kept states during
  the evolution. Above 1e-4 there is a warning, since `node` may keep too few states (see [`top_population`](@ref)). In
  the bare basis it is the largest one in the highest quarter of the states of any child, and the warning names the child.

Keywords
- `basis` is `:dressed` for the kept states of `node`, or `:bare` for the product states of its children (see below).
- `on` is `Array`, or `CuArray` (with `using CUDA, cuTENSOR`) to run both solves and the integrals on a GPU, in either
  basis. `loss` gets its amplitudes on the host in any case, and all results are on the host. For a gate of 3 ns with two
  drives and no noise a card was faster than 8 threads of the processor next to it from these numbers of states on.
  - An RTX A4500 next to an i7-11700K was faster from 530 kept states with one ket and from 520 with 4. In the bare basis
    with three children it was faster from 900 product states with one ket and from 350 with 4.
  - An A100 next to an EPYC 7502 was faster from 250 kept states with one ket and from 200 with 4, and from 640 product
    states with one ket.
  - An H200 next to an EPYC 9555 was faster from 430 kept states with one ket and from 315 with 4, and from 660 product
    states with one ket.
  - With 4 kets in the bare basis the last two were faster below 343 product states already. With four children all three
    were faster from 256 product states at the latest.
  - With `noise=:master` and 4 densities a gradient on the A4500 took about as long as on 8 cores at 50 kept states, and a
    half to a third of the time from 100 to 300.
- `shortest_feature` is the length in ns of the shortest pulse, gap or ramp in the drives. Give it when the drives have
  parts that are short compared with `T`. Without it a pulse that a solver steps over throws an error, unless the pulse
  is shorter than about `T / 10000` (see [`skipped_pulse_check`](@ref)).
- `params` goes to the coefficients as `p`.
- `alg` is the solver of both solves, one of OrdinaryDiffEq with an interpolation.
- `reltol` and `abstol` are for both solves. The errors are absolute, so they do not shrink with the loss or with the
  gradient. On a 25 ns gate with 157 kept states and a [`WaveformPulse`](@ref) the defaults left about 1e-5 in the value
  and 1e-4 in the gradient. A loss below about 1e-4 therefore needs `Vern7` and a tighter tolerance. At the best pulse of
  that gate the gradient is small, and the defaults left 6% of it. `Vern7` left 0.06% at `reltol=1e-6` and 0.006% at 1e-7.
  With a function around the same pulse the solvers do not know its knots, and `Vern7` left 25% at 1e-7, 6% at 1e-8 and
  1.2% at 1e-9.
- `tstops` are times the solvers must step on. Give the times at which a function of yours has a kink. Where it jumps after
  the time `t`, give `t` and the next number after it, `nextfloat(t)`. A `WaveformPulse` or a
  [`TonePulse`](@ref) given as a drive adds its own stops, in either basis and with every kind of noise. Those of a
  waveform are the knots of its spline and its end. Those of a `TonePulse` are its end and the edges of its ramps, and the
  next number after its end where its value can jump. At a
  fixed tolerance a waveform then takes 10% to 50% more time. The drives that [`optimize_pulse`](@ref) returns keep the
  stops of their pulses, also under a map. Any other function around a pulse adds none, so compare two tolerances there.
- `jumps` and `dephasing` are rate tables on the kept states, as for the dressed [`drive_liouvillian`](@ref). They add
  the average gate infidelity that the noise causes to `J`, to first order in the rates.
- `noise` is `:first_order`, or `:master` to take the rates in full.

With rates and `noise=:first_order`, the noise acts on the states of the evolution without noise. This takes the time of a
closed system, since no density is evolved. The infidelity is averaged over all states in the space of the start states,
so these must be orthonormal. For one ket it is the infidelity of that state. The result is good when the rates add little
and the gate without noise is close to its target, and there is a warning when they add more than 0.1. Check the final
pulse with `noise=:master`. `loss` should be the average gate infidelity as well, so that the two parts add up. For `m`
start states, a target `V` with one column per start, and leakage counted as an error, it is

```julia
loss(ψ) = (M = V' * ψ; s = tr(M); (1 - (sum(abs2, M) + abs2(s)) / (m * (m + 1)), -2 / (m * (m + 1)) .* V * (M + s * I)))
```

The rates are held fixed in `parameters`, `energies` and `ports`. Where they depend on the circuit, as `|P_ij|²` does,
add the sum of `r.jumps` times the derivative of the rates, and the same for `r.dephasing`.

The start state and the loss count as fixed amplitudes on the dressed states, which move with the circuit. A state or a
target fixed in the product basis adds a dependence on the circuit that the gradient leaves out. A loss that depends on
the sign or phase of a dressed state is not smooth in the circuit parameters.

!!! warning "A converged fidelity does not mean a converged gradient"
    The gradient is that of the circuit with the states `node` keeps. States that hardly change `J` can still change its
    gradient a lot, so repeat the calculation with more kept states and compare the gradients themselves. In a
    three-qubit gate, 32 of 125 states gave `J` to 1e-6 and the gradient only to 2%.

The bare basis
- With `basis=:bare` the evolution has all product states of the children, also those that `node` dropped. Compare its
  `value` and `drives` with those of the dressed basis to see whether `node` keeps enough states.
- [`gate_loss`](@ref) starts from the dressed states of its labels and looks for them at the end, as in the dressed basis.
  For a loss of your own these states are columns of `eigenvectors(sys, node)`. When `node` keeps as many states as there
  are product states, a `ψ0` from the dressed basis fits by its size, and there is a warning when it could be one.
- The result has the derivatives along the drives and along `T`. `energies`, `ports`, `jumps` and `dephasing` are
  `nothing`, and `parameters` is empty.
- `wrt`, `jumps` and `dephasing` work in the dressed basis only and throw an error here.
- Every step of the solver applies the whole Hamiltonian, so a node that fits the dressed basis is slower here. The solver
  also follows the couplings between the children. On a 12 ns gate the value was off by 1.4e-5 at the default `reltol`,
  against 5e-6 in the dressed basis, and by 1.4e-8 with `Vern7` at 1e-8.
- For a joint port the threshold `reltol` of the `times` is relative to each factor, so a joint term just above it can be
  missed. This leaves an error of about the number of children times `reltol` of the largest derivative.

The master equation
- With `noise=:master` densities evolve under the master equation with the rates of `jumps` and `dephasing`, and the
  gradient is that of the same solve. Without rates the result is that of the kets. It works in the dressed basis only.
- With a [`gate_loss`](@ref) of `d` labels nothing else changes in the call. `value` is then the infidelity of the noisy
  gate itself. This evolves `d²` densities of `n × n` entries for `n` kept states, where the kets are `d` columns of `n`,
  and takes longer accordingly.
- With `noise=:first_order` the noise is measured against the evolution without noise and not against the target. For a
  gate that misses its target the two values therefore differ by an amount linear in the rates. Use `:first_order` for
  gates close to their target.
- For a loss of your own, `ρ0` is a vector of start matrices on the kept states, such as `[ket2dm(ψ1), ket2dm(ψ2)]` with
  kets from [`qt_ket`](@ref). They must be Hermitian, and may have any trace. `loss(ρ)` takes the final matrices as an
  `n × n × m` array in the lab frame, one slice for each start, and returns `(J, dJ)` with the cotangent
  `∂J/∂Re ρ + i ∂J/∂Im ρ` of the same size. Only the Hermitian part of each slice of `dJ` counts, since a change of a
  density is Hermitian. For the population of the state `k` at the end the loss is

```julia
loss(ρ) = (dJ = zero(ρ); dJ[k, k, 1] = 1; (real(ρ[k, k, 1]), dJ))
```

- The solver sees every matrix with norm one and judges the error of the matrix as a whole. Most entries are so small
  that `abstol` sets the accuracy and `reltol` hardly counts. In a long solve rounding moves the steps, so the GPU and the
  host can differ by as much as the errors below.
- With a [`WaveformPulse`](@ref) the solvers stop at its knots, and the errors then fall about as fast as the tolerances.
  At the optimized pulse of a 25 ns gate with 157 kept states the defaults left an error of 0.3% in the gradient as a
  whole and 0.9% in the slope along one direction of the pulse. `Vern7` with `reltol=1e-6` left 2e-5 of the gradient, and
  3e-4 with `abstol=1e-6` as well. Close to an optimum compare the gradients of two tolerances before you trust the looser
  one.
- With a function around the same pulse the defaults left 7% in the gradient and 63% in that slope. `Vern7` left 0.6% in
  the gradient with `reltol=1e-8` and `abstol=1e-8`, and 0.1% with `abstol=1e-9`.
- The densities at all steps of the solve forward stay in memory, on the GPU with `on=CuArray`, and take `16 m n²` bytes
  a step for `m` densities. With the waveform the four densities of that gate took 8 GB with `Vern7` at `reltol=1e-6`,
  10 GB with `reltol=1e-8` and `abstol=1e-8`, and 13 GB with `abstol=1e-9`.
- Each step of the solve forward in time is done again on the way back, so a drive must give the same number each time
  it is called with the same `p` and `t`, and `alg` must not use earlier steps. An error says so when this fails.

$_QT_NODE
Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function evolution_gradient end

"""
    skipped_pulse_check(H; shortest_feature=nothing) -> callback
    skipped_pulse_check(L; shortest_feature=nothing) -> callback

A callback for `sesolve` and `mesolve` that throws an error when the solver may have stepped over a pulse. `H` or `L` is
the object to solve, from [`drive_hamiltonian`](@ref), [`drive_liouvillian`](@ref) or QuantumToolbox's `liouvillian`.
[`evolve_states`](@ref), [`logical_channel`](@ref) and [`evolution_gradient`](@ref) use it on their own.

```julia
H, frame = drive_hamiltonian(sys, drives; frame=:interaction)
sol = sesolve(H, ψ0, tlist; callback=skipped_pulse_check(H; shortest_feature=0.5))
```

While a drive is zero the state may not move at all, and the steps then grow so long that the solver misses the next
pulse. No tolerance prevents this. After each step the check compares every drive with the smooth curve that the solver
can follow. It throws when the difference could turn the state by more than 1e-3 rad, or `100 reltol` rad if that is
more. The error names the drive and the time.

`shortest_feature` is the length in ns of the shortest pulse, gap or ramp in the drives. With it no step is longer than a
third of that length, so the solve does not miss the pulse in the first place. The other cure is `tstops` at both edges
of every pulse. The start alone is not enough.

These cases stay silent
- a pulse shorter than about `T / 10000` without `shortest_feature`, where `T` is the length of the solve
- a pulse much shorter than a given `shortest_feature`
- a solve of your own without this callback.

To use it next to a callback of your own, pass `CallbackSet(skipped_pulse_check(H), yours)`. One callback serves several
solves at the same time, as long as the coefficients of the drives do not change data of their own. An object whose
drives cannot be read throws an `ArgumentError`.

Defined by the QuantumToolbox extension, so $_QT_HINT.
"""
function skipped_pulse_check end

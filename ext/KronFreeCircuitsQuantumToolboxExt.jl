module KronFreeCircuitsQuantumToolboxExt

# QuantumToolbox objects from a materialized System (conventions in src/timeevolution/quantumtoolbox.jl). Dressed
# objects are plain `Qobj`s; bare-basis ones, the dressed interaction picture and the Liouvillians are
# `KronFreeSciMLOperator`s over a matrix-free callable (such as a `KronFreeOperator` apply and its drives), inside a
# `QobjEvo`.

using LinearAlgebra
using QuantumToolbox
using KernelAbstractions: KernelAbstractions, @kernel, @index, @Const, get_backend
using KronFreeCircuits
using KronFreeCircuits: System, Node, Port, KronFreeOperator, MaterializedNode, Derivatives, TimeEvolution, diagonal, operator,
                        materialized, _on_storage, adapt
using KronFreeCircuits.TimeEvolution: Frame
import KronFreeCircuits.TimeEvolution: qt_hamiltonian, qt_operator, qt_ket, to_dressed, drive_hamiltonian, drive_liouvillian,
                                       to_lab, logical_channel, evolve_states, evolution_gradient, skipped_pulse_check,
                                       top_population

const SMO = QuantumToolbox.SciMLOperators
const SciMLBase = QuantumToolbox.SciMLBase
const SOLVER_NORM = QuantumToolbox.OrdinaryDiffEqCore.ODE_DEFAULT_NORM     # of the error of a step

const _Key = Union{Tuple{Symbol,Port},AbstractVector{<:Tuple{Symbol,Port}}}

# `node` is the root of `sys` or one of the root's direct children, the levels every entry point takes. A node that is
# not in the tree keeps the error of `materialized`. Called first by every entry point.
function _check_node(sys::System, node::Node)
    node === sys.root.node && return nothing
    any(c -> c isa MaterializedNode && c.node === node, sys.root.children) && return nothing
    materialized(sys, node)
    throw(ArgumentError("node must be the root of the system or one of the root's direct children, got the node on " *
                        "modes $(KronFreeCircuits.modes(node)), which lies deeper. Evolve its ancestor among the root's " *
                        "children, or materialize the node as a system of its own"))
end

# E₀, the lowest kept energy of `node`, wherever it sits in the kept order. Every Hamiltonian is 2π (H0 − E₀ + …).
_ground_energy(sys::System, node::Node) = minimum(energies(sys, node))

# `on` is `Array` (the host) or a device array type such as `CuArray`, one that `adapt` moves an array to, given without
# element type or dimension. It must keep the element type and the shape of what it moves, a real vector and a complex
# matrix alike. Anything else, a symbol, an abstract type, a host array type such as `Vector` or `SparseMatrixCSC`, or
# a device type with its element type or dimension fixed such as `CuArray{Float64}` or `CuVector`, would run on the
# host with no word or fail later.
function _check_on(on)
    on === Array && return nothing
    device = on isa Type && on <: AbstractArray && !(on <: Array) && _moves(on, zeros(2)) && _moves(on, zeros(ComplexF64, 2, 2))
    device || throw(ArgumentError("on must be Array for the host or a device array type such as CuArray (with using " *
                                  "CUDA, cuTENSOR), given without element type or dimension, got $(repr(on))"))
    return nothing
end
# whether `adapt(on, x)` moves x off the host with its element type and its shape
function _moves(on, x)
    y = try adapt(on, x) catch; return false end
    return !(y isa Array) && eltype(y) === eltype(x) && size(y) == size(x)
end
_check_basis(basis) = basis in (:dressed, :bare) || throw(ArgumentError("basis must be :dressed or :bare, got :$basis"))

# The validated retained count `n` of a request as an `Int` (all kept when `nothing`), after checking `basis` and `on`.
# `n` belongs to the dressed basis. The bare basis keeps every product state and refuses any `n`. `device` tells that the
# request also works off the host in the dressed basis.
function _check_request(sys::System, node::Node, basis::Symbol, n, on; device::Bool=false)
    _check_basis(basis); _check_on(on)
    basis === :bare && n !== nothing &&
        throw(ArgumentError("n = $n applies to the dressed basis, the bare basis keeps every product state of the node"))
    nk = length(energies(sys, node))
    n === nothing || n isa Integer && !(n isa Bool) ||
        throw(ArgumentError("n must be an integer count of kept states, got $(repr(n)) of type $(typeof(n))"))
    n = n === nothing ? nk : n
    1 <= n <= nk || throw(ArgumentError("n = $n is outside 1:$nk, the kept states of the node"))
    n = Int(n)
    basis === :dressed && on !== Array && !device &&
        throw(ArgumentError("on = $on does not work here. In the dressed basis qt_hamiltonian, qt_operator and drive_hamiltonian " *
                            "in the lab frame are matrices on the host, so leave out on. qt_ket, drive_hamiltonian with " *
                            "frame=:interaction and drive_liouvillian take it, and so does all of basis=:bare. An observable is " *
                            "moved by hand, as Qobj($on(O.data); dims=n)"))
    return n
end

_keyvec(key::Tuple{Symbol,Port}) = Tuple{Symbol,Port}[key]
_keyvec(key::AbstractVector) = Tuple{Symbol,Port}[k for k in key]

# The port `key` on the first `n` kept states of `node`, in kept order: the stored port when `node` formed it, else the
# product-basis operator projected onto those states, V† O V (a joint port, which no node forms for itself, or a port
# missing from `node`'s `ports`; `port_operator` names what a child lacks).
function _dressed_port(sys::System, key, node::Node, n::Int)
    K = KronFreeCircuits._sortkey!(_keyvec(key))
    mn = materialized(sys, node)
    length(K) == 1 && haskey(mn.ports, only(K)) && return Matrix(port(sys, only(K)..., node)[1:n, 1:n])
    length(K) > 1 && haskey(mn.joint_ports, K) && return Matrix(port(sys, K, node)[1:n, 1:n])
    V = Matrix(view(eigenvectors(sys, node), :, 1:n))
    return V' * (port_operator(sys, K, node) * V)
end

# ---- matrix-free apply: w = α scale (H − shift) v + β w, for a ket (vector) or an N×m block.
# A real H applied to complex v packs [Re V | Im V] into one real N×2m block and applies once; a complex H applies
# directly. Buffers live with H and are reallocated when the block width changes. The core `mul!` applies H on the host and on
# a device. The fiber products of bare_fibers.jl did it on a device before and are off. `_fiber_steps(H)` in place of
# `nothing` in the constructor brings them back, for the driven Hamiltonian only together with a `_driven_sites` that gives nothing.
mutable struct KronFreeApply{O<:KronFreeOperator,R,C,F}
    H::O
    scale::Float64
    shift::Float64
    xr::R        # real input block (real H)
    yr::R        # real output block (real H)
    yc::C        # complex output block (complex H), or the scratch of the fiber products
    fibers::F    # nothing, or the steps of the fiber products
end

function KronFreeApply(H::KronFreeOperator, scale::Real, shift::Real)
    return KronFreeApply(H, Float64(scale), Float64(shift), similar(H.diag, Float64, 0, 0), similar(H.diag, Float64, 0, 0),
                         similar(H.diag, ComplexF64, 0, 0), nothing)
end

# H v into a complex N×m block (owned by A; valid until the next call), v reshaped to N×m.
function _apply_block(A::KronFreeApply, V::AbstractMatrix)
    N, m = size(V)
    if eltype(A.H) <: Real
        if size(A.xr) != (N, 2m)
            A.xr = similar(A.H.diag, Float64, N, 2m); A.yr = similar(A.xr)
        end
        A.xr[:, 1:m] .= real.(V); A.xr[:, m+1:2m] .= imag.(V)
        mul!(A.yr, A.H, A.xr)
        size(A.yc) == (N, m) || (A.yc = similar(A.H.diag, ComplexF64, N, m))
        A.yc .= complex.(view(A.yr, :, 1:m), view(A.yr, :, m+1:2m))
    else
        size(A.yc) == (N, m) || (A.yc = similar(A.H.diag, ComplexF64, N, m))
        mul!(A.yc, A.H, V)
    end
    return A.yc
end

function _apply!(A::KronFreeApply, w, v, α, β)
    A.fibers === nothing || return _apply_fibers!(A, w, v, α, β)
    N = size(A.H, 1)
    V = reshape(v, N, :); W = reshape(w, N, :)
    Y = _apply_block(A, V)
    s = α * A.scale
    if iszero(β)
        W .= s .* (Y .- A.shift .* V)
    else
        W .= s .* (Y .- A.shift .* V) .+ β .* W
    end
    return w
end
_update!(A::KronFreeApply, p, t) = A                          # no coefficients

# ---- one application at a time. An object owns its work buffers, its stored coefficients and its time, so that a
# call does not allocate them again, and two calls that overlap would write over each other. Each object carries a
# `Busy` flag, taken with one atomic compare-and-swap on entry to every call that reads or writes that state (an apply,
# an update, an observable) and given back on exit, also when the call throws. A call that finds the flag taken throws
# before it has written anything. Objects that share buffers (an adjoint over the same scratch, an out-of-place update)
# share the flag. Inside a call the parts of an object are applied through `_apply!`, which takes no flag. A copy or
# deepcopy gets a free flag of its own, so `copy(L)` gives a task its own object. The flag sees two calls that overlap,
# and not two tasks that take turns.
mutable struct Busy
    @atomic taken::Bool
end
Busy() = Busy(false)
# a copy is free whatever the state of the original, and one flag shared inside the original stays shared in the copy
Base.deepcopy_internal(b::Busy, d::IdDict) = haskey(d, b) ? d[b]::Busy : (d[b] = Busy())

@noinline _overlap() =
    throw(ArgumentError("the operator is already inside a call, from another task or from inside its own coefficient " *
                        "function, and its work buffers serve one call at a time. copy(L) gives a task its own " *
                        "object. In a threaded mcsolve the observables and the constant collapse operators are " *
                        "shared between trajectories, so there use ensemblealg = EnsembleSerial() or a dense operator"))
@inline function _take!(b::Busy)
    (@atomicreplace :acquire_release :monotonic b.taken false => true).success || _overlap()
    return nothing
end
@inline _give!(b::Busy) = (@atomic :release b.taken = false; nothing)
_taken(b::Busy) = @atomic :acquire b.taken

# ---- the SciMLOperator around each callable of this extension (KronFreeApply, InteractionApply, DressedInteraction,
# DressedLiouvillian, DressedCollapse, BareLiouvillian, BareFast). The solver hands its parameters to `update_coefficients!`, where `_update!`
# evaluates the coefficients f_k(p, t) and keeps them with t in the callable, so `p` may be of any type and is never
# stored. A `FunctionOperator` stores `p` in a field typed at construction and rejects any other `params`, those of
# `sesolve_map` and `mesolve_map` included. The apply `_apply!(A, w, v, α, β)` then reads the kept values.
struct KronFreeSciMLOperator{A} <: SMO.AbstractSciMLOperator{ComplexF64}
    op::A
    N::Int
    batch::Bool          # acts on N×m blocks (and N-vectors), else on N-vectors only
    hermitian::Bool
    constant::Bool
    busy::Busy           # taken while a call runs, shared with the objects over the same buffers
end
KronFreeSciMLOperator(op, N::Int, batch::Bool; hermitian::Bool, constant::Bool=true) =
    KronFreeSciMLOperator(op, N, batch, hermitian, constant, Busy())
_busy(L::KronFreeSciMLOperator) = L.busy

Base.size(L::KronFreeSciMLOperator) = (L.N, L.N)
SMO.getops(::KronFreeSciMLOperator) = ()
SMO.isconstant(L::KronFreeSciMLOperator) = L.constant
SMO.islinear(::KronFreeSciMLOperator) = true
SMO.isconvertible(::KronFreeSciMLOperator) = false
SMO.has_adjoint(L::KronFreeSciMLOperator) = L.hermitian || L.op isa Union{KronFreeApply,InteractionApply,DressedInteraction}
LinearAlgebra.ishermitian(L::KronFreeSciMLOperator) = L.hermitian
# The adjoint of a static object is the static object of the adjoint operator, scale (H† − shift) with scale and shift
# real, so it applies and forms its matrix like any other, with buffers and a flag of its own. That of a driven bare
# Hamiltonian is the driven Hamiltonian of the adjoint ports and the conjugate coefficients in the same frame, which
# shares H0 with `L` and so its flag. The Liouvillians get SciMLOperators' lazy wrapper, which applies `L` itself.
Base.adjoint(L::KronFreeSciMLOperator) = L.hermitian ? L : _adjoint(L.op, L)
_adjoint(A::KronFreeApply, L) =
    KronFreeSciMLOperator(KronFreeApply(A.H', A.scale, A.shift), L.N, L.batch; hermitian=false, constant=L.constant)
_adjoint(A, L) = SMO.AdjointOperator(L)

function SMO.update_coefficients!(L::KronFreeSciMLOperator, u, p, t; kwargs...)
    _take!(L.busy)
    try
        _update!(L.op, p, t)
    finally
        _give!(L.busy)
    end
    return nothing
end
# The out-of-place update leaves `L` as it was. The new operator holds a shallow copy of the callable with coefficients
# and time of its own, and shares the buffers (scratch of one apply) and the flag with `L`.
function SMO.update_coefficients(L::KronFreeSciMLOperator, u, p, t; kwargs...)
    _take!(L.busy)
    op = try
        _update!(_own_coefficients(L.op), p, t)
    finally
        _give!(L.busy)
    end
    return KronFreeSciMLOperator(op, L.N, L.batch, L.hermitian, L.constant, L.busy)
end

# A copy of the callable `A` that shares every field but the kept coefficients `c` (and the time, a plain field).
_shallow(A::T) where {T} = T(ntuple(i -> getfield(A, i), Val(fieldcount(T)))...)
_own_coefficients(A) = (B = _shallow(A); B.c = copy(A.c); B)
_own_coefficients(A::KronFreeApply) = A                                # no coefficients

# The shapes a FunctionOperator of the same `batch` accepts.
function _check_shapes(L::KronFreeSciMLOperator, w, v)
    N = L.N
    if L.batch
        size(v, 1) == N && size(w, 1) == N && size(v, 2) == size(w, 2) ||
            throw(DimensionMismatch("this operator acts on blocks of $N rows, got input $(size(v)) and output $(size(w))"))
    else
        size(v) == (N,) && size(w) == (N,) ||
            throw(DimensionMismatch("this operator acts on vectors of length $N, got input $(size(v)) and output $(size(w))"))
    end
    return nothing
end

# The output of every operator here is complex, so a real `w` is refused before any kernel runs (a kernel would fail
# on it, on the device only at a later call). The exception is a static real operator on the host (`qt_hamiltonian`,
# `qt_operator` of a real port) applied to a real input, whose output is real.
function _check_output(w, v, realok::Bool=false)
    eltype(w) <: Complex && return nothing
    realok && eltype(v) <: Real && _host(w) && return nothing
    throw(ArgumentError("the output has element type $(eltype(w)), and it must be complex (ComplexF64 or ComplexF32)"))
end
_host(x) = _innermost(x) isa Array
_realok(A) = A isa KronFreeApply && eltype(A.H) <: Real

# An operator applied to a state on the other device (host or GPU) is refused before any kernel runs, since a kernel
# would fail there with a compiler error that does not name the cause. `_op_storage` gives an array of the object, and
# the input and output must be on its device. The check reads the backend of three arrays and allocates nothing.
_op_storage(A::KronFreeApply) = A.H.diag
_on_host(x) = get_backend(x) isa KernelAbstractions.CPU
function _check_device(A, w, v)
    S = _op_storage(A)
    h = _on_host(S)
    _on_host(v) == h && _on_host(w) == h && return nothing
    place(x) = _on_host(x) ? "the host" : "the device"
    what, x = _on_host(v) == h ? ("output", w) : ("input", v)
    throw(ArgumentError("the operator is on $(place(S)) ($(nameof(typeof(S)))) and its $what is on $(place(x)) " *
                        "($(nameof(typeof(x)))). Give the state on the operator's device"))
end

function LinearAlgebra.mul!(w::AbstractVecOrMat, L::KronFreeSciMLOperator, v::AbstractVecOrMat, α, β)
    _take!(L.busy)
    try
        _check_shapes(L, w, v)
        _check_output(w, v, _realok(L.op))
        _check_device(L.op, w, v)
        _apply!(L.op, w, v, α, β)
    finally
        _give!(L.busy)
    end
    return w
end
LinearAlgebra.mul!(w::AbstractVecOrMat, L::KronFreeSciMLOperator, v::AbstractVecOrMat) = mul!(w, L, v, true, false)
Base.:*(L::KronFreeSciMLOperator, v::AbstractVecOrMat) = mul!(similar(v, ComplexF64), L, v)     # complex for a real v
Base.copy(L::KronFreeSciMLOperator) = deepcopy(L)

function Base.show(io::IO, L::KronFreeSciMLOperator)
    print(io, "KronFreeSciMLOperator(", nameof(typeof(L.op)), ", ", L.N, "×", L.N, L.batch ? ", batch" : "", ")")
end
Base.show(io::IO, ::MIME"text/plain", L::KronFreeSciMLOperator) = show(io, L)

# ---- the static bare objects as observables. `mesolve` takes an e_op as `mat2vec` of its adjoint, one vector of N²
# entries, the size of ρ, formed here once by applying the operator to the identity (nothing N²×N²). `expect` applies
# the operator to the state, a ket or a density as an N×N block, matrix free. `expect` and `dot` refuse a state on the
# other device as `mul!` does.
function _static(L::KronFreeSciMLOperator)
    L.op isa KronFreeApply && L.constant && return L.op
    L.op isa Union{KronFreeApply,InteractionApply,DressedInteraction} && _time_dependent(L)
    throw(ArgumentError("only a static operator of the bare basis (qt_operator, qt_hamiltonian) is an observable, got " *
                        "$L, a Liouvillian or a collapse operator"))
end
@noinline _time_dependent(L) =
    throw(ArgumentError("an observable of expect or of the e_ops of a solver is static, and $L depends on time (a " *
                        "driven Hamiltonian or one in an interaction frame). For its value at a time t apply it as " *
                        "H(ψ, p, t), or take a static object of qt_operator or qt_hamiltonian"))
function _dense(L::KronFreeSciMLOperator)
    A = _static(L)
    X = similar(A.H.diag, ComplexF64, L.N, L.N)
    copyto!(X, Matrix{ComplexF64}(I, L.N, L.N))
    _take!(L.busy)
    try
        return _apply!(A, similar(X), X, true, false)
    finally
        _give!(L.busy)
    end
end
QuantumToolbox.mat2vec(L::KronFreeSciMLOperator) = vec(_dense(L))
# ⟨x, L y⟩, what sesolve, mcsolve and ssesolve take of an e_op. Only a static object is an observable.
function LinearAlgebra.dot(x::AbstractVector, L::KronFreeSciMLOperator, y::AbstractVector)
    A = _static(L)
    w = similar(y, ComplexF64)
    _take!(L.busy)
    try
        _check_device(A, w, y)
        _check_device(A, w, x)
        _apply!(A, w, y, true, false)
    finally
        _give!(L.busy)
    end
    return dot(x, w)
end

const _BareObservable = QuantumObjectEvolution{Operator,<:Any,<:KronFreeSciMLOperator}
function _observe(O::_BareObservable, x::AbstractVecOrMat)
    A = _static(O.data)
    size(x, 1) == O.data.N ||
        throw(DimensionMismatch("expect: the operator acts on $(O.data.N) states, the state has $(size(x, 1)) rows"))
    w = similar(A.H.diag, ComplexF64, size(x))
    _take!(O.data.busy)
    try
        # A structured density (Diagonal, Hermitian, sparse, a lazy adjoint) is judged by the array under its wrappers
        # and then formed in the storage of the operator
        _check_device(A, w, _innermost(x))
        _apply!(A, w, _dense_state(A.H.diag, x), true, false)
    finally
        _give!(O.data.busy)
    end
    return w
end
_innermost(x) = (p = parent(x); p === x ? x : _innermost(p))
_dense_state(S, x::DenseArray) = x
_dense_state(S, x) = copyto!(similar(S, eltype(x), size(x)), x)
# CUDA has no copyto! from a Hermitian or Symmetric wrapper of a device array, a broadcast forms it
_dense_state(S, x::Union{Hermitian,Symmetric}) = similar(S, eltype(x), size(x)) .= x
QuantumToolbox.expect(O::_BareObservable, ψ::QuantumObject{Ket}) = ComplexF64(dot(ψ.data, _observe(O, ψ.data)))
function QuantumToolbox.expect(O::_BareObservable, ρ::QuantumObject{Operator})
    size(ρ.data, 2) == size(ρ.data, 1) ||
        throw(DimensionMismatch("expect: a density must be square, got $(size(ρ.data))"))
    return ComplexF64(sum(diag(_observe(O, ρ.data))))
end

# The function of a drive without its type. The operators hold their drives like this, so a solver is compiled once and not again
# for each new function. What depends on the kind of a drive, as its highest tone does, takes the function itself.
struct AnyDrive <: Function
    f::Any
    AnyDrive(f) = new(f isa AnyDrive ? f.f : f)
end
(d::AnyDrive)(p, t) = d.f(p, t)
# its values at some times, with one look at the type of the function
_values(f, p, ts) = [f(p, t) for t in ts]
_values(d::AnyDrive, p, ts) = _values(d.f, p, ts)

# The coefficients f_k(p, t) into `c`, by recursion over the tuple. The type of an `AnyDrive` is looked up once for each value, and
# the value is stored where its type is known, so that only p and t go on the heap.
_coefficients!(c, ::Tuple{}, p, t, k=1) = c
function _coefficients!(c, fs::Tuple, p, t, k=1)
    _coefficient!(c, k, first(fs), (p, t))
    return _coefficients!(c, Base.tail(fs), p, t, k + 1)
end
_coefficient!(c, k, f, (p, t)) = (c[k] = f(p, t); nothing)
_coefficient!(c, k, d::AnyDrive, at) = _coefficient!(c, k, d.f, at)

_bare_qobjevo(F, N) = QobjEvo(F; type=Operator(), dims=N)

# ---- static objects

function qt_hamiltonian(sys::System, node::Node=sys.root.node; basis::Symbol=:dressed, n=nothing, on=Array,
                        batch::Bool=false)
    _check_node(sys, node)
    n = _check_request(sys, node, basis, n, on)
    E = energies(sys, node); E₀ = _ground_energy(sys, node)
    basis === :dressed && return Qobj(2π * Diagonal(E[1:n] .- E₀); type=Operator(), dims=n)
    H = _on_storage(operator(sys, node), on)
    N = size(H, 1)
    return _bare_qobjevo(KronFreeSciMLOperator(KronFreeApply(H, 2π, E₀), N, batch; hermitian=true), N)
end

function qt_operator(sys::System, key::_Key, node::Node=sys.root.node; basis::Symbol=:dressed, n=nothing, on=Array,
                     batch::Bool=false)
    _check_node(sys, node)
    n = _check_request(sys, node, basis, n, on)
    basis === :dressed && return Qobj(_dressed_port(sys, key, node, n); type=Operator(), dims=n)
    O = port_operator(sys, key, node; on)
    N = size(O, 1)
    return _bare_qobjevo(KronFreeSciMLOperator(KronFreeApply(O, 1.0, 0.0), N, batch; hermitian=ishermitian(O)), N)
end

# The index of `label` in the requested basis (1-based), with errors naming the label. An integer is a kept state's own
# number.
function _label_index(sys::System, node::Node, k::Integer, basis::Symbol, n::Int)
    basis === :dressed || throw(ArgumentError("the integer $k names a kept state. In the bare basis give the label " *
                                              "of a product state, a tuple of child indices"))
    1 <= k <= n || throw(ArgumentError("$k is not one of the $n kept states"))
    return Int(k)
end
_label_index(sys::System, node::Node, label, basis::Symbol, n::Int) = _label_index(sys, node, Tuple(label), basis, n)
function _label_index(sys::System, node::Node, label::Tuple, basis::Symbol, n::Int)
    if basis === :dressed
        i = dressed_index(sys, node, label)
        i === nothing && throw(ArgumentError("bare state $label has no weight on the kept dressed states" *
            (KronFreeCircuits.isleaf(node) ? ". On a leaf a label is a state of its basis. For a kept state give its number as an integer" : "")))
        i <= n || throw(ArgumentError("bare state $label is dressed state $i, outside the n = $n retained"))
        return i
    end
    dims = Tuple(materialized(sys, node).dims)
    length(label) == length(dims) && all(l -> l isa Integer, label) && all(1 .<= collect(label) .<= collect(dims)) ||
        throw(ArgumentError("label $label is not a product state of dims $dims"))
    return LinearIndices(dims)[label...]
end

_basis_dim(sys, node, basis, n) = basis === :dressed ? n : prod(materialized(sys, node).dims)

function qt_ket(sys::System, label::Union{Tuple,Integer}, node::Node=sys.root.node; basis::Symbol=:dressed, n=nothing, on=Array)
    _check_node(sys, node)
    n = _check_request(sys, node, basis, n, on; device=true)
    N = _basis_dim(sys, node, basis, n)
    v = zeros(ComplexF64, N); v[_label_index(sys, node, label, basis, n)] = 1
    return Qobj(adapt(on, v); type=Ket(), dims=N)
end

function qt_ket(sys::System, labels::AbstractVector, node::Node=sys.root.node; basis::Symbol=:dressed, n=nothing,
                on=Array)
    _check_node(sys, node)
    isempty(labels) && throw(ArgumentError("qt_ket: no labels"))
    n = _check_request(sys, node, basis, n, on; device=true)
    N = _basis_dim(sys, node, basis, n)
    m = length(labels)
    M = zeros(ComplexF64, N, m)
    for (j, l) in enumerate(labels)
        M[_label_index(sys, node, l, basis, n), j] = 1
    end
    return Qobj(adapt(on, M); type=Operator(), dims=((N,), (m,)))
end

# Only kets and operators are states. Every other Qobj type is refused by both conversions.
function _check_state_type(ψ::QuantumObject, fname)
    isket(ψ) || isoper(ψ) ||
        throw(ArgumentError("$fname takes a Ket or an Operator (a block of kets or a density), got a " *
                            "$(nameof(typeof(ψ.type)))"))
    return nothing
end

# A ket, an N×m block of kets or a density, on the host whatever the input's storage. `density` unset reads a Ket and a
# block whose width is not N by shape and refuses a square N×N operator, which may be either. `density = true` gives
# V† ρ V, `density = false` gives V† X for any block, N kets included.
function to_dressed(sys::System, ψ::QuantumObject, node::Node=sys.root.node; n=nothing, density=nothing)
    _check_node(sys, node)
    TimeEvolution._check_density_kw(density)
    _check_state_type(ψ, "to_dressed")
    n = _check_request(sys, node, :dressed, n, Array)
    V = eigenvectors(sys, node)
    N = size(V, 1)
    data = Array(ψ.data)
    W = view(V, :, 1:n)
    if density === true
        isoper(ψ) || throw(ArgumentError("to_dressed: density=true takes a density matrix, an Operator of size " *
                                         "$(N)×$(N), got a Ket. Leave density unset for kets"))
        size(data) == (N, N) ||
            throw(ArgumentError("to_dressed: density=true takes a density on the node's product basis, of size " *
                                "$(N)×$(N), got $(join(size(data), "×"))"))
        return Qobj(W' * data * W; type=Operator(), dims=n)
    end
    size(data, 1) == N ||
        throw(ArgumentError("to_dressed: the state has $(size(data, 1)) rows, the node's product basis $N"))
    density === nothing && isoper(ψ) && size(data) == (N, N) &&
        throw(ArgumentError("to_dressed: a square Operator of size $(N)×$(N) may be a density matrix ρ or a block of " *
                            "$N kets. Pass density=true for V† ρ V, or density=false for V† X of a block of kets"))
    A = W' * data
    isket(ψ) && return Qobj(A; type=Ket(), dims=n)
    return Qobj(A; type=Operator(), dims=((n,), (size(A, 2),)))
end

# ---- driven Hamiltonians

# `drives` in any container but a vector, a pair, a tuple, a Dict, a generator or nothing, named in an ArgumentError.
@noinline _drives_form(drives) =
    throw(ArgumentError("drives must be a Vector of pairs key => f, as [(:phi_1, nport()) => f], got a " *
                        "$(typeof(drives)). Wrap a single pair in [ ], and give a Dict as collect(d)"))
drive_hamiltonian(sys::System, drives, node::Node=sys.root.node; kwargs...) = _drives_form(drives)
drive_liouvillian(sys::System, drives, node::Node=sys.root.node; kwargs...) = _drives_form(drives)

function _check_drives(sys, drives)
    for d in drives
        d isa Pair && d.first isa _Key ||
            throw(ArgumentError("each drive must be `key => f` with key a (mode, port) or [(mode, port), ...], got $d"))
        d.second isa Tuple && throw(ArgumentError("the drive of $(d.first) is a tuple. A pulse with a map, as port => (pulse, map), " *
            "belongs to optimize_pulse. Give result.drives of its result here. port => (p, t) -> map(pulse(t), θ) with θ = sys.θ works " *
            "too, but adds no stops at the knots and edges of the pulse"))
        made = TimeEvolution._made_for(d.second)
        made === nothing || _check_circuit(d.first, made, sys.θ)
    end
    return drives
end
function _check_circuit(key, made, θ)
    value(p, name) = get(p, name, "no value")
    same(a, b) = a == b || isequal(a, b)                                   # two NaN are the same number here, and so are 0.0 and -0.0
    off = [name for name in union(keys(made), keys(θ)) if !same(value(made, name), value(θ, name))]
    isempty(off) || throw(ArgumentError("the drive of $key comes from optimize_pulse and holds the circuit of that result, which is not the " *
        "circuit of sys. It has $(join(("$name = $(value(made, name)) and not $(value(θ, name))" for name in off), ", ")). Pass the sys of the " *
        "result. To drive another circuit on purpose take the pulse from result.pulses, as port => (p, t) -> map(pulse(t), sys.θ)"))
end

# The coefficient f of drive k where it must be real. A real value passes as it is, a complex one whose imaginary part
# is exactly zero as its real part, and any other throws naming the drive. `why(x)` ends that message.
struct RealCoefficient{F,W} <: Function
    f::F
    k::Int
    name::String
    why::W
end
@inline (g::RealCoefficient)(p, t) = _real_value(g, g.f(p, t))
@inline _real_value(g, x::Real) = x
@inline _real_value(g, x::Complex) = iszero(imag(x)) ? real(x) : _not_real(g, x)
_real_value(g, x) = _not_real(g, x)
@noinline _not_real(g, x) =
    throw(ArgumentError("the coefficient of drive $(g.k), $(g.name), returned $(repr(x))" * g.why(x)))
_real_port(x) = ". Its port is real in the dressed basis and the lab frame keeps such a term real. frame=:interaction or " *
                "basis=:bare takes a complex coefficient"
_real_liouvillian(x) = " of type $(typeof(x)). The coefficients of drive_liouvillian must be real. A complex value is " *
                       "taken only when its imaginary part is exactly zero"
# the coefficients of a master equation
_real_drives(drives) = Tuple(AnyDrive(RealCoefficient(f, k, string(key), _real_liouvillian)) for (k, (key, f)) in enumerate(drives))

function drive_hamiltonian(sys::System, drives::AbstractVector, node::Node=sys.root.node; basis::Symbol=:dressed,
                           frame::Symbol=:lab, n=nothing, on=Array, batch::Bool=false)
    _check_node(sys, node)
    frame in (:lab, :interaction) || throw(ArgumentError("frame must be :lab or :interaction, got :$frame"))
    lab = frame === :lab
    n = _check_request(sys, node, basis, n, on; device=!lab)
    _check_drives(sys, drives)
    if basis === :bare
        # without drives the lab frame gives the static object, an observable as qt_hamiltonian's is
        lab && isempty(drives) && return qt_hamiltonian(sys, node; basis, on, batch), Frame(nothing, false, :bare)
        ω = lab ? nothing : _axis_frequencies(sys, node, operator(sys, node))
        F = _bare_driven(sys, drives, node, on, batch, ω)
        return _bare_qobjevo(F, F.N), Frame(lab ? nothing : adapt(Array, F.op.Ω), false, :bare)
    end
    ports = [2π * _dressed_port(sys, k, node, n) for (k, _) in drives]
    if lab
        H0 = qt_hamiltonian(sys, node; n)
        isempty(drives) && return QobjEvo(H0), Frame(nothing, false, :dressed)
        terms = [(Qobj(P; type=Operator(), dims=n), AnyDrive(eltype(P) <: Real ? RealCoefficient(f, i, string(k), _real_port) : f))
                 for (i, ((k, f), P)) in enumerate(zip(drives, ports))]
        return QobjEvo((H0, terms...)), Frame(nothing, false, :dressed)
    end
    Ω = 2π .* (energies(sys, node)[1:n] .- _ground_energy(sys, node))
    L = _dressed_driven(DressedInteraction(adapt(on, Ω), Tuple(adapt(on, P) for P in ports), Tuple(AnyDrive(f) for (_, f) in drives)))
    return QobjEvo(L; type=Operator(), dims=n), Frame(Ω, false, :dressed)
end

include("quantumtoolbox/bare_frame.jl")

# ---- interaction picture, in the frame Ω of the evolved basis:
#      H_I(t) = e^{iΩt} [2π(H0 − E₀) − diag Ω + Σ_k f_k(t) 2π O_k] e^{−iΩt}.
# Dressed: Ω is the diagonal of 2π(H0 − E₀). Bare: Ω is the frame of the individual subsystems (bare_frame.jl).
# Dressed: H0 is diagonal and drops out, and the rest is a `DressedInteraction`. Bare: an `InteractionApply`, which forms the phase vector once per call and lets its buffers follow the block width. The drives
# are tuples (operators of different element types), applied by recursion so the loop is unrolled and every product is
# concretely typed.
# The driven bare Hamiltonian of the lab frame is the same callable with the frame off (`isempty(ω)`), which
# applies 2π(H0 − E₀) + Σ_k f_k(t) 2π O_k straight into the output, with no phases and no buffers of its own.
# On a device the whole of it, in either frame, is one chain of sites (`_driven_sites`). H0 and the ports then serve what reads them
# one by one, the gradient and the check for skipped pulses, and the buffers here stay empty.
mutable struct InteractionApply{V,C,M,A<:KronFreeApply,O<:Tuple,F<:Tuple,S}
    ω::Vector{Vector{Float64}}    # rad/ns for each child, empty in the lab frame
    Ω::V                 # their sum for each product state, where the states live (empty in the lab frame)
    ph::C                # e^{−iΩt}
    H0::A                # 2π(H0 − E₀)
    ops::O               # 2π O_k
    fs::F                # f_k(p, t)
    X::M                 # ph .* V
    acc::M               # the bracket applied to X
    sites::S             # nothing, or the chain of sites
    c::Vector{ComplexF64}    # f_k at the last update
    t::Float64               # the time of the last update
end
function InteractionApply(ω, Ω, H0::KronFreeApply, ops::Tuple, fs::Tuple, c, t)
    sites = _driven_sites(H0, ops, ω)
    X = similar(Ω, ComplexF64, sites === nothing ? length(Ω) : 0, 0)         # sized on the first apply in a frame
    return InteractionApply(ω, Ω, similar(X, size(X, 1)), H0, ops, fs, X, similar(X), sites, c, t)
end

# The driven Hamiltonian as a chain of sites (src/site_product.jl), for storage whose library contracts an axis in the middle, so on
# a CUDA device. Nothing on the host, and nothing where H0 and all ports are stored as a few bands. The large energies
# cancel against the frame here, on the host, and not on the states.
function _driven_sites(H0::KronFreeApply, ops::Tuple, ω)
    H = H0.H
    KronFreeCircuits._contracts_in_place(H.diag) && any(O -> O.H.bands === nothing, (H0, ops...)) || return nothing
    term(t, k, scale) = (scale * t.coeff, k, [(a, KronFreeCircuits.dense(op)) for (a, op) in t.factors])
    terms = [[term(t, 0, H0.scale) for t in H.terms]; [term(t, k, O.scale) for (k, O) in enumerate(ops) for t in KronFreeCircuits._axis_terms(O.H)]]
    isempty(ω) && (ω = zeros.(H.dims))                       # the lab frame
    return KronFreeCircuits._SiteProduct(H.on, H.dims, terms, ω, H0.scale .* (Array(H.diag) .- H0.shift) .- _bare_frequencies(ω))
end
_op_storage(A::InteractionApply) = _op_storage(A.H0)

function _update!(A::InteractionApply, p, t)
    A.t = t
    _coefficients!(A.c, A.fs, p, t)
    return A
end

# H† = 2π(H0 − E₀) + Σ_k conj(f_k) 2π O_k† in the same frame (H0 and Ω are real), with the kept values conjugated. It
# shares H0, Ω, the Hermitian ports and so the flag of `L`, and has the other buffers and a chain of sites of its own.
function _adjoint(A::InteractionApply, L)
    ops = map(O -> ishermitian(O.H) ? O : KronFreeApply(O.H', O.scale, O.shift), A.ops)
    B = InteractionApply(A.ω, A.Ω, A.H0, ops, map(_conjugate, A.fs), conj.(A.c), A.t)
    return KronFreeSciMLOperator(B, L.N, L.batch, false, L.constant, L.busy)
end

# w += α Σ_k c_k 2π O_k v. A drive whose coefficient is zero adds nothing and is not applied.
_add_drives!(w, v, ::Tuple{}, c, α, k=1) = w
function _add_drives!(w, v, ops::Tuple, c, α, k=1)
    iszero(c[k]) || _apply!(first(ops), w, v, α * c[k], true)
    return _add_drives!(w, v, Base.tail(ops), c, α, k + 1)
end

function _apply!(A::InteractionApply, w, v, α, β)
    A.sites === nothing || return KronFreeCircuits._apply_sites!(w, A.sites, v, A.t, A.c, α, β)
    if isempty(A.ω)
        _apply!(A.H0, w, v, α, β)
        return _add_drives!(w, v, A.ops, A.c, α)
    end
    t = A.t
    N = length(A.Ω)
    V = reshape(v, N, :); W = reshape(w, N, :)
    m = size(V, 2)
    if size(A.X) != (N, m)
        A.X = similar(A.X, N, m); A.acc = similar(A.X)
    end
    A.ph .= cis.(-A.Ω .* t)
    A.X .= A.ph .* V
    _apply!(A.H0, A.acc, A.X, true, false)
    A.acc .-= A.Ω .* A.X
    _add_drives!(A.acc, A.X, A.ops, A.c, true)
    if iszero(β)
        W .= α .* conj.(A.ph) .* A.acc
    else
        W .= α .* conj.(A.ph) .* A.acc .+ β .* W
    end
    return w
end

# Dressed: H_I(t) = Σ_k f_k(t) D (2π P_k) D†, D = diag e^{iΩt}, applied as D [Σ_k f_k 2π P_k X] with X = D† V. A port
# multiplies the packed block [Re X | Im X], and a complex port goes in with the real and the imaginary part of each row
# as two rows. So every product is a real one, on the host and on a device, where cuBLAS is slow for a complex product with a
# few columns. A drive whose coefficient is zero is not applied. On a narrow block each drive has a product of its own. On a
# wide one the real ports with real coefficients are first added into one matrix M, so they share one product. `concretize`
# (QobjEvo's H(p, t)) forms H_I(t) at the last update. Buffers follow the block width, and M is allocated when first used.
mutable struct DressedInteraction{O<:Tuple,F<:Tuple,V,C,RM,CM}
    Ω::V                     # rad/ns
    ops::O                   # 2π P_k, real or complex
    fs::F                    # f_k(p, t)
    c::Vector{ComplexF64}    # f_k at the last update
    ph::C                    # e^{iΩt} at the last update
    acc::CM                  # Σ_k f_k 2π P_k X
    xr::RM                   # [Re X | Im X]
    yr::RM                   # a real port, or M, applied to xr
    yc::CM                   # a complex port applied to xr, without columns when there is none
    M::RM                    # Σ_k f_k 2π P_k over the real ports with real f_k, empty until a wide block comes
end

function DressedInteraction(Ω::AbstractVector{Float64}, ops::Tuple, fs::Tuple)
    n = length(Ω); real_(d...) = similar(Ω, Float64, d...); complex_(d...) = similar(Ω, ComplexF64, d...)
    return DressedInteraction(Ω, ops, fs, zeros(ComplexF64, length(ops)), fill!(complex_(n), 1), complex_(n, 0), real_(n, 0),
                              real_(n, 0), complex_(n, 0), real_(0, 0))
end
_op_storage(A::DressedInteraction) = A.ph
# mesolve takes a density through the lazy products I ⊗ H and Hᵀ ⊗ I, which SciMLOperators applies on the host only
Base.kron(A::AbstractMatrix, L::KronFreeSciMLOperator{<:DressedInteraction}) = (_check_density(L); SMO.TensorProductOperator(A, L))
Base.kron(L::KronFreeSciMLOperator{<:DressedInteraction}, A::AbstractMatrix) = (_check_density(L); SMO.TensorProductOperator(L, A))
_check_density(L) = _on_host(_op_storage(L.op)) || throw(ArgumentError(
    "a drive_hamiltonian with on = $(nameof(typeof(L.op.Ω))) evolves kets and not a density. Use drive_liouvillian with the same on, or leave out on"))

function _update!(A::DressedInteraction, p, t)
    A.ph .= cis.(A.Ω .* t)
    _coefficients!(A.c, A.fs, p, t)
    return A
end

# The operator around it, on a ket or an n×m block, not Hermitian since f_k(t) may be complex.
const _DressedDriven = KronFreeSciMLOperator{<:DressedInteraction}
_dressed_driven(A::DressedInteraction) = KronFreeSciMLOperator(A, length(A.Ω), true; hermitian=false, constant=false)
SMO.isconvertible(::_DressedDriven) = true
# A new object with buffers and a flag of its own, so H(p, t) may run on several tasks. It reads only what no call
# writes (Ω, the ports, the drives).
SMO.update_coefficients(L::_DressedDriven, u, p, t; kwargs...) =
    _dressed_driven(_update!(DressedInteraction(L.op.Ω, L.op.ops, L.op.fs), p, t))

# H_I(t) at the last update. It reads the coefficients and phases an update writes, so it takes the flag.
function Base.convert(::Type{AbstractMatrix}, L::_DressedDriven)
    A = L.op
    M = fill!(similar(A.ph, size(L)), 0)
    _take!(L.busy)
    try
        for (c, P) in zip(A.c, A.ops)
            M .+= c .* A.ph .* P .* A.ph'
        end
    finally
        _give!(L.busy)
    end
    return M
end

# Whether a drive may go into the real sum M. A coefficient is stored complex and is real when its imaginary part is zero.
_summable(P, f) = eltype(P) <: Real && isreal(f) && !iszero(f)
_count_summable(::Tuple{}, c, k=1) = 0
_count_summable(ops::Tuple, c, k=1) = _summable(first(ops), c[k]) + _count_summable(Base.tail(ops), c, k + 1)

# Adding K ports costs K n² and saves K − 1 products on 2m real columns. Timed on 100 to 512 states with 2 to 9 drives
# the sum pays off from about this many saved columns (K − 1) m, on one BLAS thread or eight. On 1024 states and eight
# threads it pays off from twice as many.
const _SUM_COLUMNS = 32

# M += f_k P_k over the summable drives
_sum_drives!(M, ::Tuple{}, c, k=1) = M
function _sum_drives!(M, ops::Tuple, c, k=1)
    _summable(first(ops), c[k]) && axpy!(real(c[k]), first(ops), M)
    return _sum_drives!(M, Base.tail(ops), c, k + 1)
end

# acc += f P X, where xr is packed already
function _add_port!(L, P, f, m)
    y = eltype(P) <: Real ? L.yr : L.yc
    mul!(_real_rows(y), _real_rows(P), L.xr)
    L.acc .+= f .* (view(y, :, 1:m) .+ im .* view(y, :, m+1:2m))
    return nothing
end
# The real and the imaginary part of each row as two rows, for a product with a real matrix from the right
_real_rows(A::AbstractMatrix{Float64}) = A
_real_rows(A::AbstractMatrix{ComplexF64}) = reinterpret(Float64, A)

# acc += f_k P_k X for each drive that is not in the sum, by recursion so every call is concretely typed
_dressed_drives!(L, ::Tuple{}, k, m, summed) = nothing
function _dressed_drives!(L, ops::Tuple, k, m, summed)
    P, f = first(ops), L.c[k]
    iszero(f) || summed && _summable(P, f) || _add_port!(L, P, f, m)
    return _dressed_drives!(L, Base.tail(ops), k + 1, m, summed)
end

function _apply!(L::DressedInteraction, w, v, α, β)
    n = length(L.Ω)
    V = reshape(v, n, :); W = reshape(w, n, :)
    m = size(V, 2)
    if size(L.acc, 2) != m
        L.acc = similar(L.acc, n, m); L.xr = similar(L.xr, n, 2m); L.yr = similar(L.xr)
        L.yc = similar(L.acc, n, any(P -> eltype(P) <: Complex, L.ops) ? 2m : 0)
    end
    L.xr[:, 1:m] .= real.(conj.(L.ph) .* V); L.xr[:, m+1:2m] .= imag.(conj.(L.ph) .* V)
    fill!(L.acc, 0)
    summed = (_count_summable(L.ops, L.c) - 1) * m >= _SUM_COLUMNS
    if summed
        isempty(L.M) && (L.M = similar(L.M, n, n))
        _add_port!(L, _sum_drives!(fill!(L.M, 0), L.ops, L.c), true, m)
    end
    _dressed_drives!(L, L.ops, 1, m, summed)
    if iszero(β)
        W .= α .* L.ph .* L.acc
    else
        W .= α .* L.ph .* L.acc .+ β .* W
    end
    return w
end

# transpose(H_I) = D† (Σ_k f_k 2π P_kᵀ) D and conj(H_I) = D† (Σ_k conj(f_k) 2π conj(P_k)) D, so each is a
# DressedInteraction of −Ω with the ports transposed (or conjugated, with conjugated coefficients). Both start from the
# values of the last update of `L` and update on their own after that, and so does the adjoint made of the two.
struct ConjugateCoefficient{F}
    f::F
end
(g::ConjugateCoefficient)(p, t) = conj(g.f(p, t))
_conjugate(f) = ConjugateCoefficient(f)
_conjugate(d::AnyDrive) = AnyDrive(ConjugateCoefficient(d.f))

# The coefficients (mapped by `fc`) and the phases of `L` are read under its flag, as an update writes them.
function _mirrored(L::_DressedDriven, ops::Tuple, fs::Tuple, fc)
    M = DressedInteraction(-L.op.Ω, ops, fs)
    _take!(L.busy)
    try
        M.c .= fc.(L.op.c)
        M.ph .= conj.(L.op.ph)
    finally
        _give!(L.busy)
    end
    return _dressed_driven(M)
end
Base.transpose(L::_DressedDriven) = _mirrored(L, map(permutedims, L.op.ops), L.op.fs, identity)
Base.conj(L::_DressedDriven) = _mirrored(L, map(conj, L.op.ops), map(_conjugate, L.op.fs), conj)
_adjoint(::DressedInteraction, L) = conj(transpose(L))

# No operator has an inverse. Without these methods SciMLOperators' fallbacks call each other until the stack overflows.
@noinline _no_inverse(L) = throw(ArgumentError("$L is matrix free and has no inverse, so it cannot divide"))
Base.:\(L::KronFreeSciMLOperator, ::AbstractVecOrMat) = _no_inverse(L)
LinearAlgebra.ldiv!(L::KronFreeSciMLOperator, ::AbstractVecOrMat) = _no_inverse(L)
LinearAlgebra.ldiv!(::AbstractVecOrMat, L::KronFreeSciMLOperator, ::AbstractVecOrMat) = _no_inverse(L)

# The driven bare Hamiltonian in the frame of the subsystems with the frequencies ω, or in the lab frame for `ω === nothing`, as one
# operator. With drives it is not flagged Hermitian, since a coefficient may be complex.
function _bare_driven(sys::System, drives, node::Node, on, batch::Bool, ω)
    H = _on_storage(operator(sys, node), on)
    N = size(H, 1)
    ops = Tuple(KronFreeApply(port_operator(sys, k, node; on), 2π, 0.0) for (k, _) in drives)
    ω = something(ω, Vector{Float64}[])                      # one type for both frames
    Ω = isempty(ω) ? similar(H.diag, Float64, 0) : adapt(on, _bare_frequencies(ω))
    A = InteractionApply(ω, Ω, KronFreeApply(H, 2π, _ground_energy(sys, node)), ops, Tuple(AnyDrive(f) for (_, f) in drives),
                         zeros(ComplexF64, length(drives)), 0.0)
    return KronFreeSciMLOperator(A, N, batch; hermitian=isempty(drives), constant=false)
end

function to_lab(frame::Frame, ψ::QuantumObject, t::Real; density=nothing)
    _check_state_type(ψ, "to_lab")
    x = to_lab(frame, ψ.data, t; density)
    return x === ψ.data ? ψ : Qobj(x; type=ψ.type, dims=ψ.dimensions)
end

# ---- master equation in the dressed basis (secular model), on vec(ρ), or on a stack of them side by side:
#      dρ/dt = −i [H, ρ] + Σ_ij R_ij (|i⟩⟨j| ρ |j⟩⟨i| − ½{|j⟩⟨j|, ρ}) + Σ_l 2g_l (|l⟩⟨l| ρ |l⟩⟨l| − ½{|l⟩⟨l|, ρ}),
#      which in the dressed basis is dρ_ij = −i[H, ρ]_ij + damp_ij ρ_ij + δ_ij (R diag ρ)_i, with q_j = Σ_i R_ij,
#      damp_ii = −q_i and damp_ij = −(q_i + q_j)/2 − g_i − g_j.
# The drive part of [H, ρ] is Y − Y† with Y = V ρ, V = Σ_k f_k 2π P_k Hermitian (real f_k) and ρ Hermitian. In the
# interaction picture ρ_I = D ρ D†, D = diag e^{iΩt}, and [H_I, ρ_I] = D [V, D† ρ_I D] D†; H0 drops out and the
# dissipator, diagonal in the dressed basis, is unchanged. A real port multiplies the packed block [Re | Im], a complex
# port the complex density. On a wide enough block the real ports are first added into one matrix M, as in
# DressedInteraction, so they share one product.
mutable struct DressedLiouvillian{V,C,M,RM,RV,O<:Tuple,F<:Tuple}
    Ω::V                 # rad/ns
    interaction::Bool
    ops::O               # 2π P_k, real or complex Hermitian
    fs::F                # f_k(p, t), real
    hasc::Bool           # some port is complex
    damp::RM             # n×n
    rates::RM            # jumps, zero diagonal
    ph::C                # e^{iΩt}
    ρr::M                # D† ρ_I D, kept only for complex ports
    Yc::M                # the complex ports applied to ρr
    xr::RM               # [Re ρr | Im ρr]
    yr::RM               # the real ports applied to xr
    M::RM                # Σ_k f_k 2π P_k over the real ports, empty until it is first used
    pop::RV              # diag ρ
    gain::RV             # rates · pop
    c::Vector{Float64}   # f_k at the last update
    t::Float64           # the time of the last update
end

function _update!(L::DressedLiouvillian, p, t)
    L.t = t
    _coefficients!(L.c, L.fs, p, t)
    return L
end

# yr = Σ f_k P_k xr over the real ports, unless they are `summed` in yr already, and Yc = Σ f_k P_k ρr over the complex
# ones, by recursion (concretely typed); the first port of each kind overwrites. Returns whether yr was written.
_liouvillian_drives!(L, ::Tuple{}, k, r::Bool, c::Bool, summed::Bool) = r
function _liouvillian_drives!(L, ops::Tuple, k, r::Bool, c::Bool, summed::Bool)
    P = first(ops)
    a = L.c[k]
    if eltype(P) <: Real
        summed || mul!(L.yr, P, L.xr, a, r)
        r = true
    else
        mul!(L.Yc, P, L.ρr, a, c)
        c = true
    end
    return _liouvillian_drives!(L, Base.tail(ops), k + 1, r, c, summed)
end

_op_storage(L::DressedLiouvillian) = L.ph

function _apply!(L::DressedLiouvillian, w, v, α, β)
    n = length(L.Ω)
    t = L.t
    ρ = reshape(v, n, :); W = reshape(w, n, :)
    m = size(ρ, 2) ÷ n
    if length(L.pop) != n * m                              # the buffers for a stack of m densities
        m0 = length(L.pop) ÷ n
        L.pop = similar(L.pop, n * m); L.gain = similar(L.gain, n * m)
        L.ρr = _widened(L.ρr, m0, m); L.Yc = _widened(L.Yc, m0, m); L.xr = _widened(L.xr, m0, m); L.yr = _widened(L.yr, m0, m)
    end
    KronFreeCircuits._density_prep!(L.ph, L.pop, ρ, L.Ω, t, L.interaction)
    KronFreeCircuits._density_pack!(L.xr, L.ρr, ρ, L.ph, L.interaction, L.hasc)
    summed = (_count_summable(L.ops, L.c) - 1) * n * m >= _SUM_COLUMNS
    if summed
        isempty(L.M) && (L.M = similar(L.rates))
        mul!(L.yr, _sum_drives!(fill!(L.M, 0), L.ops, L.c), L.xr)
    end
    _liouvillian_drives!(L, L.ops, 1, false, false, summed) || fill!(L.yr, 0)
    m == 1 ? mul!(L.gain, L.rates, L.pop) : mul!(reshape(L.gain, n, m), L.rates, reshape(L.pop, n, m))
    KronFreeCircuits._density_rhs!(W, ρ, L.yr, L.Yc, L.damp, L.ph, L.Ω, L.gain, L.interaction, L.hasc, α, β)
    return w
end

# Whether `P`, 2π times the port `k` on the first `n` kept states, is Hermitian. The tolerance is relative to the port
# on all kept states of the node, so a block that is tiny at small n (rounding of the size of the whole port) passes.
# The whole port is formed only when the block fails on its own scale.
function _hermitian_port(sys::System, k, node::Node, n::Int, P)
    ishermitian(P) && return true
    d = norm(P - P')
    d <= 1e-12 * norm(P) && return true
    nk = length(energies(sys, node))
    n == nk && return false
    return d <= 1e-12 * norm(2π * _dressed_port(sys, k, node, nk))
end
@noinline _not_hermitian(k, states, what) = throw(ArgumentError("the port $k is not Hermitian on the $states, so it cannot " *
    "drive a $what. Drive Hermitian ports instead, for instance cosphi(k) and sinphi(k) in place of expiphi(k)"))

# The rates R (n×n, diagonal ignored) and g (n) and the damping matrix of the dressed model, checked. The diagonal of R
# is zeroed before any check, so a generator R − Diagonal(sum(R, dims=1)) is taken as it is. A rate must be real,
# finite and not negative, and so must the outgoing rate of each state and the damping. Run at build only.
function _rate_tables(jumps, dephasing, n)
    J = jumps === nothing ? zeros(n, n) : _real_rates(jumps, "jumps")
    d = dephasing === nothing ? zeros(n) : _real_rates(dephasing, "dephasing")
    ndims(J) == 2 || throw(ArgumentError("jumps must be a matrix of rates, got $(ndims(J)) dimensions"))
    ndims(d) == 1 || throw(ArgumentError("dephasing must be a vector of rates, got $(ndims(d)) dimensions"))
    size(J) == (n, n) || throw(ArgumentError("jumps must be $n×$n for n = $n kept states, got $(size(J))"))
    length(d) == n || throw(ArgumentError("dephasing must have n = $n entries, got $(length(d))"))
    R = Matrix{Float64}(J); g = Vector{Float64}(d)            # R and g are assigned once, so the comprehension below does not box them
    R[diagind(R)] .= 0
    for (name, x) in (("jumps", R), ("dephasing", g))
        k = findfirst(!isfinite, x)
        k === nothing || throw(ArgumentError("$name has the rate $(x[k]) at $(Tuple(CartesianIndices(x)[k])), which is not finite"))
        k = findfirst(<(0), x)
        k === nothing || throw(ArgumentError("$name has the negative rate $(x[k]) at $(Tuple(CartesianIndices(x)[k]))"))
    end
    q = vec(sum(R; dims=1))                                   # outgoing rate of each state
    s = findfirst(!isfinite, q)
    s === nothing || throw(ArgumentError("jumps has rates out of state $s whose sum is not finite"))
    damp = [i == j ? -q[i] : -(q[i] + q[j]) / 2 - g[i] - g[j] for i in 1:n, j in 1:n]
    all(isfinite, damp) || throw(ArgumentError("jumps and dephasing have rates whose sum is not finite"))
    return R, damp
end

# A table of rates as a host array of real numbers. A complex table is taken at its real part when every imaginary part
# is zero and refused otherwise.
function _real_rates(x, name)
    x isa AbstractArray || throw(ArgumentError("$name must be an array of rates, got a $(typeof(x))"))
    h = Array(x)
    eltype(h) <: Number || all(z -> z isa Number, h) ||
        throw(ArgumentError("$name must hold numbers, got a $(typeof(x))"))
    isreal(h) || throw(ArgumentError("$name has a rate with an imaginary part. Rates must be real"))
    return real.(h)
end

# The dressed basis takes one matrix and one vector for the node's kept states. Per-child tables are refused.
function _check_dressed_table(x, name::Symbol)
    x === nothing && return nothing
    per = x isa Union{AbstractDict,Tuple,Pair} || (x isa AbstractVector && any(e -> e isa Pair, x))
    per && throw(ArgumentError("in the dressed basis $name is one $(name === :jumps ? "n×n matrix" : "vector of n rates") " *
                               "for the node's kept states. Tables per child, child => table, belong to basis=:bare"))
    return nothing
end

include("quantumtoolbox/dressed_collapse.jl")

function drive_liouvillian(sys::System, drives::AbstractVector, node::Node=sys.root.node; basis::Symbol=:dressed,
                           c_ops=nothing, jumps=nothing, dephasing=nothing, n=nothing, frame::Symbol=:interaction,
                           on=Array, kernels=:reference)
    _check_node(sys, node)
    _check_basis(basis)
    frame in (:lab, :interaction) || throw(ArgumentError("frame must be :lab or :interaction, got :$frame"))
    kernels === :reference || kernels === :fast ||
        throw(ArgumentError("kernels must be :reference or :fast, got $(repr(kernels))"))
    basis === :dressed && kernels === :fast &&
        throw(ArgumentError("kernels=:fast applies to basis=:bare. The dressed basis has one set of kernels, leave " *
                            "kernels at :reference"))
    basis === :bare && return _bare_liouvillian(sys, drives, node, c_ops, jumps, dephasing, n, frame, on, kernels)
    return _dressed_liouvillian(sys, drives, node, c_ops, jumps, dephasing, n, frame, on)
end

function _dressed_liouvillian(sys::System, drives, node::Node, c_ops, jumps, dephasing, n, frame::Symbol, on)
    _check_on(on)
    n = _check_request(sys, node, :dressed, n, Array)            # the dressed basis, here also on the device
    _check_drives(sys, drives)
    _check_dressed_table(jumps, :jumps); _check_dressed_table(dephasing, :dephasing)
    R, damp = _rate_tables(jumps, dephasing, n)
    Ls = _dressed_cops(c_ops, n)
    E = energies(sys, node)
    Ω = 2π .* (E[1:n] .- _ground_energy(sys, node))
    hops = [2π * _dressed_port(sys, k, node, n) for (k, _) in drives]
    for ((k, _), P) in zip(drives, hops)
        _hermitian_port(sys, k, node, n, P) ||
            _not_hermitian(k, "kept states", "Lindblad Hamiltonian")
    end
    ops = Tuple(adapt(on, P) for P in hops)
    Ωd = adapt(on, Ω)
    Rd = adapt(on, R)
    hasc = any(P -> !(eltype(P) <: Real), ops)
    m = hasc ? n : 0                                              # complex buffers only for complex ports
    ph = fill!(similar(Ωd, ComplexF64), 1)
    A = DressedLiouvillian(Ωd, frame === :interaction, ops, _real_drives(drives), hasc, adapt(on, damp), Rd, ph,
                           similar(Ωd, ComplexF64, m, m), similar(Ωd, ComplexF64, m, m), similar(Rd, n, 2n),
                           similar(Rd, n, 2n), similar(Rd, 0, 0), similar(Ωd), similar(Ωd), zeros(length(drives)), 0.0)
    B = isempty(Ls) ? A : DressedCollapse(A, Ls, frame === :interaction, on)
    F = KronFreeSciMLOperator(B, n^2, true; hermitian=false, constant=false)
    return QobjEvo(F; type=SuperOperator(), dims=_liouville_dims(n)), Frame(frame === :interaction ? Ω : nothing, true, :dressed)
end

include("quantumtoolbox/bare_liouvillian.jl")
include("quantumtoolbox/bare_fibers.jl")

# The dims of a superoperator on n-state densities, as QuantumToolbox's own `liouvillian` gives them.
_liouville_space(n::Int) =
    QuantumToolbox.LiouvilleSpace(QuantumToolbox.Dimensions(QuantumToolbox.Space(n), QuantumToolbox.Space(n)))
_liouville_dims(n::Int) = QuantumToolbox.Dimensions(_liouville_space(n), _liouville_space(n))

include("quantumtoolbox/evolve_states.jl")
include("quantumtoolbox/logical_channel.jl")
include("quantumtoolbox/top_population.jl")
include("quantumtoolbox/first_order_noise.jl")
include("quantumtoolbox/evolution_gradient.jl")
include("quantumtoolbox/master_gradient.jl")
include("quantumtoolbox/bare_gradient.jl")
include("quantumtoolbox/skipped_pulse_check.jl")

end # module

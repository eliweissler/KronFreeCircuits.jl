module KronFreeCircuitsQuantumToolboxExt

# QuantumToolbox objects from a materialized System (conventions in src/quantumtoolbox.jl). Dressed objects are plain
# `Qobj`s; bare-basis ones and the Liouvillians are `KronFreeSciMLOperator`s over a matrix-free callable (a
# `KronFreeOperator` apply and its drives), inside a `QobjEvo`.

using LinearAlgebra
using QuantumToolbox
using KernelAbstractions: KernelAbstractions, @kernel, @index, @Const, get_backend
using KronFreeCircuits
using KronFreeCircuits: System, Node, Port, KronFreeOperator, MaterializedNode, Frame, diagonal, operator, materialized,
                        _on_storage, adapt
import KronFreeCircuits: qt_hamiltonian, qt_operator, qt_ket, to_dressed, drive_hamiltonian, drive_liouvillian, to_lab,
                         _rotate_back

const SMO = QuantumToolbox.SciMLOperators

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

# The validated retained count `n` of a request as an `Int` (all kept when `nothing`), after checking `basis` and `on`.
# `n` belongs to the dressed basis. The bare basis keeps every product state and refuses any `n`.
function _check_request(sys::System, node::Node, basis::Symbol, n, on)
    basis in (:dressed, :bare) || throw(ArgumentError("basis must be :dressed or :bare, got :$basis"))
    _check_on(on)
    basis === :bare && n !== nothing &&
        throw(ArgumentError("n = $n applies to the dressed basis, the bare basis keeps every product state of the node"))
    nk = length(energies(sys, node))
    n === nothing || n isa Integer && !(n isa Bool) ||
        throw(ArgumentError("n must be an integer count of kept states, got $(repr(n)) of type $(typeof(n))"))
    n = n === nothing ? nk : n
    1 <= n <= nk || throw(ArgumentError("n = $n is outside 1:$nk, the kept states of the node"))
    n = Int(n)
    basis === :dressed && on !== Array &&
        throw(ArgumentError("the dressed basis builds its states, operators and Hamiltonians on the host, and on=$on " *
                            "applies to basis=:bare. The dressed drive_liouvillian takes on=$on, and its start state " *
                            "and observables are built here and moved by hand, as Qobj($on(ρ.data); dims=n)"))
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
# directly. Buffers live with H and are reallocated when the block width changes.
mutable struct KronFreeApply{O<:KronFreeOperator,R,C}
    H::O
    scale::Float64
    shift::Float64
    xr::R        # real input block (real H)
    yr::R        # real output block (real H)
    yc::C        # complex output block (complex H)
end

function KronFreeApply(H::KronFreeOperator, scale::Real, shift::Real)
    return KronFreeApply(H, Float64(scale), Float64(shift), similar(H.diag, Float64, 0, 0), similar(H.diag, Float64, 0, 0),
                         similar(H.diag, ComplexF64, 0, 0))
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

# ---- the SciMLOperator around each callable of this extension (KronFreeApply, InteractionApply, DressedLiouvillian,
# DressedCollapse, BareLiouvillian). The solver hands its parameters to `update_coefficients!`, where `_update!`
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
KronFreeSciMLOperator(op, N::Int, batch::Bool, hermitian::Bool, constant::Bool) =
    KronFreeSciMLOperator(op, N, batch, hermitian, constant, Busy())
_busy(L::KronFreeSciMLOperator) = L.busy

Base.size(L::KronFreeSciMLOperator) = (L.N, L.N)
SMO.getops(::KronFreeSciMLOperator) = ()
SMO.isconstant(L::KronFreeSciMLOperator) = L.constant
SMO.islinear(::KronFreeSciMLOperator) = true
SMO.isconvertible(::KronFreeSciMLOperator) = false
SMO.has_adjoint(L::KronFreeSciMLOperator) = L.hermitian || L.op isa Union{KronFreeApply,InteractionApply}
LinearAlgebra.ishermitian(L::KronFreeSciMLOperator) = L.hermitian
# The adjoint of a static object is the static object of the adjoint operator, scale (H† − shift) with scale and shift
# real, so it applies and forms its matrix like any other, with buffers and a flag of its own. That of a driven bare
# Hamiltonian is the driven Hamiltonian of the adjoint ports and the conjugate coefficients in the same frame, which
# shares H0 with `L` and so its flag. The Liouvillians get SciMLOperators' lazy wrapper, which applies `L` itself.
Base.adjoint(L::KronFreeSciMLOperator) = L.hermitian ? L : _adjoint(L.op, L)
_adjoint(A::KronFreeApply, L) =
    KronFreeSciMLOperator(KronFreeApply(A.H', A.scale, A.shift), L.N, L.batch, false, L.constant)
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
_host(x) = (p = parent(x); p === x ? x isa Array : _host(p))
_realok(A) = A isa KronFreeApply && eltype(A.H) <: Real

# An operator applied to a state on the other device (host or GPU) is refused before any kernel runs, since a kernel
# would fail there with a compiler error that does not name the cause. `_op_storage` gives an array of the object
# (`nothing` for an object without the check), and the input and output must be on its device. The check reads the
# backend of three arrays and allocates nothing.
_op_storage(A) = nothing
_op_storage(A::KronFreeApply) = A.H.diag
_on_host(x) = get_backend(x) isa KernelAbstractions.CPU
function _check_device(A, w, v)
    S = _op_storage(A)
    S === nothing && return nothing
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
    L.op isa Union{KronFreeApply,InteractionApply} && _time_dependent(L)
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

# The coefficients f_k(p, t) into `c`, by recursion over the tuple so that every call is concretely typed. `names`
# (the drives' keys) is given where the coefficients must be real.
_coefficients!(c, ::Tuple{}, p, t, k, names) = c
function _coefficients!(c, fs::Tuple, p, t, k, names)
    x = first(fs)(p, t)
    c[k] = names === nothing ? x : _real_coefficient(x, k, names)
    return _coefficients!(c, Base.tail(fs), p, t, k + 1, names)
end
# A real value, or a complex one whose imaginary part is exactly zero, at its real part. Anything else is refused.
@inline _real_coefficient(x::Real, k, names) = x
@inline _real_coefficient(x::Complex, k, names) = iszero(imag(x)) ? real(x) : _not_real(k, names[k], x)
_real_coefficient(x, k, names) = _not_real(k, names[k], x)
@noinline _not_real(k, name, x) =
    throw(ArgumentError("the coefficient of drive $k, $name, returned $(repr(x)) of type $(typeof(x)). The coefficients " *
                        "of drive_liouvillian must be real. A complex value is taken only when its imaginary part is " *
                        "exactly zero"))

# The operator over the callable `f` on a basis of dimension N: on an N-vector (`batch = false`) or on N×m blocks of
# any m (`batch = true`).
_scimlop(f, N::Int, batch::Bool; hermitian::Bool, constant::Bool=true) =
    KronFreeSciMLOperator(f, N, batch, hermitian, constant)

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
    return _bare_qobjevo(_scimlop(KronFreeApply(H, 2π, E₀), N, batch; hermitian=true), N)
end

function qt_operator(sys::System, key::_Key, node::Node=sys.root.node; basis::Symbol=:dressed, n=nothing, on=Array,
                     batch::Bool=false)
    _check_node(sys, node)
    n = _check_request(sys, node, basis, n, on)
    basis === :dressed && return Qobj(_dressed_port(sys, key, node, n); type=Operator(), dims=n)
    O = port_operator(sys, key, node; on)
    N = size(O, 1)
    return _bare_qobjevo(_scimlop(KronFreeApply(O, 1.0, 0.0), N, batch; hermitian=ishermitian(O)), N)
end

# The index of `label` in the requested basis (1-based), with errors naming the label.
function _label_index(sys::System, node::Node, label::Tuple, basis::Symbol, n::Int)
    if basis === :dressed
        i = dressed_index(sys, node, label)
        i === nothing && throw(ArgumentError("bare state $label has no weight on the kept dressed states"))
        i <= n || throw(ArgumentError("bare state $label is dressed state $i, outside the n = $n retained"))
        return i
    end
    dims = Tuple(materialized(sys, node).dims)
    length(label) == length(dims) && all(l -> l isa Integer, label) && all(1 .<= collect(label) .<= collect(dims)) ||
        throw(ArgumentError("label $label is not a product state of dims $dims"))
    return LinearIndices(dims)[label...]
end

_basis_dim(sys, node, basis, n) = basis === :dressed ? n : prod(materialized(sys, node).dims)

function qt_ket(sys::System, label::Tuple, node::Node=sys.root.node; basis::Symbol=:dressed, n=nothing, on=Array)
    _check_node(sys, node)
    n = _check_request(sys, node, basis, n, on)
    N = _basis_dim(sys, node, basis, n)
    v = zeros(ComplexF64, N); v[_label_index(sys, node, label, basis, n)] = 1
    return Qobj(adapt(on, v); type=Ket(), dims=N)
end

function qt_ket(sys::System, labels::AbstractVector, node::Node=sys.root.node; basis::Symbol=:dressed, n=nothing,
                on=Array)
    _check_node(sys, node)
    isempty(labels) && throw(ArgumentError("qt_ket: no labels"))
    n = _check_request(sys, node, basis, n, on)
    N = _basis_dim(sys, node, basis, n)
    m = length(labels)
    M = zeros(ComplexF64, N, m)
    for (j, l) in enumerate(labels)
        M[_label_index(sys, node, Tuple(l), basis, n), j] = 1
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
    KronFreeCircuits._check_density_kw(density)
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

function _check_drives(drives)
    for d in drives
        d isa Pair && d.first isa _Key ||
            throw(ArgumentError("each drive must be `key => f` with key a (mode, port) or [(mode, port), ...], got $d"))
    end
    return drives
end

# The coefficient of a real dressed port in the lab frame, whose term QuantumToolbox keeps real. A real value passes as
# it is, a complex one with zero imaginary part as its real part, and any other throws naming the drive, where it would
# otherwise fail inside the solver.
struct RealCoefficient{F} <: Function
    f::F
    k::Int
    name::String
end
@inline function (g::RealCoefficient)(p, t)
    x = g.f(p, t)
    x isa Real && return x
    iszero(imag(x)) || _complex_on_real(g, x)
    return real(x)
end
@noinline _complex_on_real(g, x) =
    throw(ArgumentError("the coefficient of drive $(g.k), $(g.name), returned $(repr(x)). Its port is real in the " *
                        "dressed basis and the lab frame keeps such a term real. frame=:interaction or basis=:bare takes " *
                        "a complex coefficient"))

function drive_hamiltonian(sys::System, drives::AbstractVector, node::Node=sys.root.node; basis::Symbol=:dressed,
                           frame::Symbol=:lab, n=nothing, on=Array, batch::Bool=false)
    _check_node(sys, node)
    frame in (:lab, :interaction) || throw(ArgumentError("frame must be :lab or :interaction, got :$frame"))
    n = _check_request(sys, node, basis, n, on)
    _check_drives(drives)
    frame === :interaction && return _interaction_hamiltonian(sys, drives, node, basis, n, on, batch)
    if basis === :dressed
        H0 = qt_hamiltonian(sys, node; n)
        isempty(drives) && return QobjEvo(H0), Frame(nothing, false, :dressed)
        terms = [(P = 2π * _dressed_port(sys, k, node, n);
                  (Qobj(P; type=Operator(), dims=n), eltype(P) <: Real ? RealCoefficient(f, i, string(k)) : f))
                 for (i, (k, f)) in enumerate(drives)]
        return QobjEvo((H0, terms...)), Frame(nothing, false, :dressed)
    end
    # without drives the static object, an observable as qt_hamiltonian's is
    isempty(drives) && return qt_hamiltonian(sys, node; basis, on, batch), Frame(nothing, false, :bare)
    F = _bare_driven(sys, drives, node, on, batch, nothing)
    return _bare_qobjevo(F, F.N), Frame(nothing, false, :bare)
end

include("quantumtoolbox/bare_frame.jl")

# ---- interaction picture, in the frame Ω of the evolved basis:
#      H_I(t) = e^{iΩt} [2π(H0 − E₀) − diag Ω + Σ_k f_k(t) 2π O_k] e^{−iΩt}.
# Dressed: Ω is the diagonal of 2π(H0 − E₀). Bare: Ω is the frame of the individual subsystems (bare_frame.jl).
# Dressed: H0 is diagonal and drops out; H_I(t) is a dense matrix refilled at each t (a MatrixOperator, so it takes a
# ket or a block). Bare: a KronFreeSciMLOperator; the phase vector is formed once per call, buffers follow the block
# width. The drives are tuples (operators of different element types, one closure type per coefficient), applied by
# recursion so the loop is unrolled and every call is concretely typed.
# The driven bare Hamiltonian of the lab frame is the same callable with the frame off (`interaction = false`), which
# applies 2π(H0 − E₀) + Σ_k f_k(t) 2π O_k straight into the output, with no phases and no buffers of its own.
mutable struct InteractionApply{V,C,M,A<:KronFreeApply,O<:Tuple,F<:Tuple}
    Ω::V                 # rad/ns, where the states live (empty in the lab frame)
    interaction::Bool    # false for the lab frame
    ph::C                # e^{−iΩt}
    H0::A                # 2π(H0 − E₀)
    ops::O               # 2π O_k
    fs::F                # f_k(p, t)
    X::M                 # ph .* V
    acc::M               # the bracket applied to X
    c::Vector{ComplexF64}    # f_k at the last update
    t::Float64               # the time of the last update
end
_op_storage(A::InteractionApply) = _op_storage(A.H0)

function _update!(A::InteractionApply, p, t)
    A.t = t
    _coefficients!(A.c, A.fs, p, t, 1, nothing)
    return A
end

# H† = 2π(H0 − E₀) + Σ_k conj(f_k) 2π O_k† in the same frame (H0 and Ω are real), with the kept values conjugated. It
# shares H0, Ω, the Hermitian ports and so the flag of `L`, and has the other buffers of its own.
function _adjoint(A::InteractionApply, L)
    ops = map(O -> ishermitian(O.H) ? O : KronFreeApply(O.H', O.scale, O.shift), A.ops)
    X0 = similar(A.X, size(A.X, 1), 0)
    B = InteractionApply(A.Ω, A.interaction, similar(A.ph), A.H0, ops, map(ConjugateCoefficient, A.fs), X0, similar(X0),
                         conj.(A.c), A.t)
    return KronFreeSciMLOperator(B, L.N, L.batch, false, L.constant, L.busy)
end

_add_drives!(acc, X, ::Tuple{}, c, k) = acc
function _add_drives!(acc, X, ops::Tuple, c, k)
    _apply!(first(ops), acc, X, c[k], true)
    return _add_drives!(acc, X, Base.tail(ops), c, k + 1)
end

# w = α Σ_k f_k 2π O_k v + w for the lab frame. A drive whose coefficient is zero adds nothing and is not applied.
_lab_drives!(w, v, ::Tuple{}, c, α, k) = w
function _lab_drives!(w, v, ops::Tuple, c, α, k)
    iszero(c[k]) || _apply!(first(ops), w, v, α * c[k], true)
    return _lab_drives!(w, v, Base.tail(ops), c, α, k + 1)
end

function _apply!(A::InteractionApply, w, v, α, β)
    if !A.interaction
        _apply!(A.H0, w, v, α, β)
        return _lab_drives!(w, v, A.ops, A.c, α, 1)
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
    _add_drives!(A.acc, A.X, A.ops, A.c, 1)
    if iszero(β)
        W .= α .* conj.(A.ph) .* A.acc
    else
        W .= α .* conj.(A.ph) .* A.acc .+ β .* W
    end
    return w
end

# Dressed: H_I(t) = Σ_k f_k(t) D (2π P_k) D†, D = diag e^{iΩt}, applied as D [Σ_k f_k 2π P_k (D† V)], so a call costs
# one product per drive and O(n m) phases, never the O(n²) rebuild of H_I(t). The real ports share one real product
# on the packed block [Re | Im] (as KronFreeApply); a complex port multiplies the complex block. A SciMLOperator of its
# own rather than a FunctionOperator, whose buffers fix the shape, so it takes a ket or an n×m block like a matrix;
# `concretize` (QobjEvo's H(p, t)) forms H_I(t) at the last update. Buffers follow the block width.
mutable struct DressedInteraction{O<:Tuple,F<:Tuple} <: SMO.AbstractSciMLOperator{ComplexF64}
    Ω::Vector{Float64}       # rad/ns
    ops::O                   # 2π P_k: Matrix{Float64} (real port) or Matrix{ComplexF64}
    fs::F                    # f_k(p, t)
    c::Vector{ComplexF64}    # f_k at the last update
    ph::Vector{ComplexF64}   # e^{iΩt} at the last update
    X::Matrix{ComplexF64}    # D† V
    acc::Matrix{ComplexF64}  # Σ_k f_k 2π P_k X
    xr::Matrix{Float64}      # [Re X | Im X]
    yr::Matrix{Float64}      # a real port applied to xr
    busy::Busy               # taken while a call runs
end

function DressedInteraction(Ω::Vector{Float64}, ops::Tuple, fs::Tuple)
    n = length(Ω)
    return DressedInteraction(Ω, ops, fs, zeros(ComplexF64, length(ops)), ones(ComplexF64, n), zeros(ComplexF64, n, 0),
                              zeros(ComplexF64, n, 0), zeros(n, 0), zeros(n, 0), Busy())
end
_busy(L::DressedInteraction) = L.busy

Base.size(L::DressedInteraction) = (n = length(L.Ω); (n, n))
SMO.getops(::DressedInteraction) = ()
SMO.isconstant(::DressedInteraction) = false
SMO.islinear(::DressedInteraction) = true
SMO.isconvertible(::DressedInteraction) = true
SMO.has_adjoint(::DressedInteraction) = false
LinearAlgebra.ishermitian(L::DressedInteraction) = false     # f_k(t) may be complex

function SMO.update_coefficients!(L::DressedInteraction, u, p, t; kwargs...)
    _take!(L.busy)
    try
        L.ph .= cis.(L.Ω .* t)
        _coefficients!(L.c, L.fs, p, t, 1, nothing)
    finally
        _give!(L.busy)
    end
    return nothing
end
# A new object with buffers and a flag of its own. It reads only what no call writes (Ω, the ports, the drives).
function SMO.update_coefficients(L::DressedInteraction, u, p, t; kwargs...)
    L2 = DressedInteraction(L.Ω, L.ops, L.fs)
    SMO.update_coefficients!(L2, u, p, t; kwargs...)
    return L2
end

# H_I(t) at the last update. It reads the coefficients and phases an update writes, so it takes the flag.
function Base.convert(::Type{AbstractMatrix}, L::DressedInteraction)
    M = zeros(ComplexF64, size(L))
    _take!(L.busy)
    try
        for (c, P) in zip(L.c, L.ops)
            M .+= c .* L.ph .* P .* L.ph'
        end
    finally
        _give!(L.busy)
    end
    return M
end

# acc += c_k P_k X for each drive, by recursion so every call is concretely typed; xr is packed already.
_dressed_drives!(L, ::Tuple{}, k, m) = nothing
function _dressed_drives!(L, ops::Tuple, k, m)
    P = first(ops)
    if eltype(P) <: Real
        mul!(L.yr, P, L.xr)
        L.acc .+= L.c[k] .* complex.(view(L.yr, :, 1:m), view(L.yr, :, m+1:2m))
    else
        mul!(L.acc, P, L.X, L.c[k], true)
    end
    return _dressed_drives!(L, Base.tail(ops), k + 1, m)
end

function _dressed_apply!(w, L::DressedInteraction, v, α, β)
    n = length(L.Ω)
    V = reshape(v, n, :); W = reshape(w, n, :)
    m = size(V, 2)
    if size(L.X, 2) != m
        L.X = zeros(ComplexF64, n, m); L.acc = similar(L.X)
        L.xr = zeros(n, 2m); L.yr = similar(L.xr)
    end
    L.X .= conj.(L.ph) .* V
    if any(P -> eltype(P) <: Real, L.ops)
        L.xr[:, 1:m] .= real.(L.X); L.xr[:, m+1:2m] .= imag.(L.X)
    end
    fill!(L.acc, 0)
    _dressed_drives!(L, L.ops, 1, m)
    if iszero(β)
        W .= α .* L.ph .* L.acc
    else
        W .= α .* L.ph .* L.acc .+ β .* W
    end
    return w
end
LinearAlgebra.mul!(w::AbstractVecOrMat, L::DressedInteraction, v::AbstractVecOrMat) = mul!(w, L, v, true, false)
function LinearAlgebra.mul!(w::AbstractVecOrMat, L::DressedInteraction, v::AbstractVecOrMat, α, β)
    _take!(L.busy)
    try
        _check_output(w, v)
        _check_device(L, w, v)
        _dressed_apply!(w, L, v, α, β)
    finally
        _give!(L.busy)
    end
    return w
end
Base.:*(L::DressedInteraction, v::AbstractVecOrMat) = mul!(similar(v, ComplexF64), L, v)
_op_storage(L::DressedInteraction) = L.ph
Base.copy(L::DressedInteraction) = deepcopy(L)

# transpose(H_I) = D† (Σ_k f_k 2π P_kᵀ) D and conj(H_I) = D† (Σ_k conj(f_k) 2π conj(P_k)) D, so each is a
# DressedInteraction of −Ω with the ports transposed (or conjugated, with conjugated coefficients). Both start from the
# values of the last update of `L` and update on their own after that.
struct ConjugateCoefficient{F}
    f::F
end
(g::ConjugateCoefficient)(p, t) = conj(g.f(p, t))

# The coefficients (mapped by `fc`) and the phases of `L` are read under its flag, as an update writes them.
function _mirrored(L::DressedInteraction, ops::Tuple, fs::Tuple, fc)
    M = DressedInteraction(-L.Ω, ops, fs)
    _take!(L.busy)
    try
        M.c .= fc.(L.c)
        M.ph .= conj.(L.ph)
    finally
        _give!(L.busy)
    end
    return M
end
Base.transpose(L::DressedInteraction) = _mirrored(L, map(permutedims, L.ops), L.fs, identity)
Base.conj(L::DressedInteraction) = _mirrored(L, map(conj, L.ops), map(ConjugateCoefficient, L.fs), conj)

# The adjoint is SciMLOperators' lazy wrapper, applied through the matrix of `L` at its last update (`convert` takes the
# flag of `L`). Its products refuse a state on the other device as `L` does.
const _DressedAdjoint = SMO.AdjointOperator{<:Any,<:DressedInteraction}
function LinearAlgebra.mul!(w::AbstractVecOrMat, A::_DressedAdjoint, v::AbstractVecOrMat, α, β)
    _check_output(w, v)
    _check_device(A.L, w, v)
    return mul!(w, SMO.concretize(A), v, α, β)
end
LinearAlgebra.mul!(w::AbstractVecOrMat, A::_DressedAdjoint, v::AbstractVecOrMat) = mul!(w, A, v, true, false)
Base.:*(A::_DressedAdjoint, v::AbstractVecOrMat) = mul!(similar(v, ComplexF64), A, v)

Base.show(io::IO, L::DressedInteraction) = print(io, "DressedInteraction(", size(L, 1), "×", size(L, 2), ")")
Base.show(io::IO, ::MIME"text/plain", L::DressedInteraction) = show(io, L)

# Neither operator has an inverse. Without these methods SciMLOperators' fallbacks call each other until the stack
# overflows.
@noinline _no_inverse(L) = throw(ArgumentError("$L is matrix free and has no inverse, so it cannot divide"))
for T in (:KronFreeSciMLOperator, :DressedInteraction)
    @eval begin
        Base.:\(L::$T, ::AbstractVecOrMat) = _no_inverse(L)
        LinearAlgebra.ldiv!(L::$T, ::AbstractVecOrMat) = _no_inverse(L)
        LinearAlgebra.ldiv!(::AbstractVecOrMat, L::$T, ::AbstractVecOrMat) = _no_inverse(L)
    end
end

function _interaction_hamiltonian(sys::System, drives, node::Node, basis::Symbol, n::Int, on, batch::Bool)
    E = energies(sys, node); E₀ = _ground_energy(sys, node)
    if basis === :dressed
        Ω = 2π .* (E[1:n] .- E₀)
        ops = Tuple(2π * _dressed_port(sys, k, node, n) for (k, _) in drives)
        L = DressedInteraction(Ω, ops, Tuple(f for (_, f) in drives))
        return QobjEvo(L; type=Operator(), dims=n), Frame(Ω, false, :dressed)
    end
    Ω = _bare_frequencies(_axis_frequencies(sys, node, operator(sys, node)))
    F = _bare_driven(sys, drives, node, on, batch, Ω)
    return _bare_qobjevo(F, F.N), Frame(Ω, false, :bare)
end

# The driven bare Hamiltonian in the subsystem frame Ω, or in the lab frame for `Ω === nothing`, as one operator. With
# drives it is not flagged Hermitian, since a coefficient may be complex.
function _bare_driven(sys::System, drives, node::Node, on, batch::Bool, Ω)
    H = _on_storage(operator(sys, node), on)
    N = size(H, 1)
    ops = Tuple(KronFreeApply(port_operator(sys, k, node; on), 2π, 0.0) for (k, _) in drives)
    Ωd = Ω === nothing ? similar(H.diag, Float64, 0) : adapt(on, Ω)
    X0 = similar(Ωd, ComplexF64, N, 0)                                  # sized on the first apply in a frame
    A = InteractionApply(Ωd, Ω !== nothing, similar(Ωd, ComplexF64), KronFreeApply(H, 2π, _ground_energy(sys, node)),
                         ops, Tuple(f for (_, f) in drives), X0, similar(X0), zeros(ComplexF64, length(drives)), 0.0)
    return _scimlop(A, N, batch; hermitian=isempty(drives), constant=false)
end

# The dressed Hamiltonian of the interaction frame is a DressedInteraction. QuantumToolbox's generic `expect` of a ket
# reads it at whatever coefficients it last held, the drives off for a fresh object, and has no method for a density.
# Both are refused here. The driven bare objects are KronFreeSciMLOperators, refused by `_static`.
const _TimeDependent = QuantumObjectEvolution{Operator,<:Any,<:DressedInteraction}
QuantumToolbox.expect(O::_TimeDependent, ::QuantumObject{Ket}) = _time_dependent(O.data)
QuantumToolbox.expect(O::_TimeDependent, ::QuantumObject{Operator}) = _time_dependent(O.data)
LinearAlgebra.dot(::AbstractVector, L::DressedInteraction, ::AbstractVector) = _time_dependent(L)   # e_ops of sesolve

function to_lab(frame::Frame, ψ::QuantumObject, t::Real; density=nothing)
    KronFreeCircuits._check_density_kw(density)
    _check_state_type(ψ, "to_lab")
    frame.ω === nothing && return ψ
    d = KronFreeCircuits._lab_density(frame, density, size(ψ.data))
    r = Qobj(_rotate_back(frame.ω, ψ.data, t, d); type=ψ.type, dims=ψ.dimensions)
    KronFreeCircuits._bare_reminder(frame)                             # only once the call has succeeded
    return r
end

# ---- master equation in the dressed basis (secular model), on vec(ρ):
#      dρ/dt = −i [H, ρ] + Σ_ij R_ij (|i⟩⟨j| ρ |j⟩⟨i| − ½{|j⟩⟨j|, ρ}) + Σ_l 2g_l (|l⟩⟨l| ρ |l⟩⟨l| − ½{|l⟩⟨l|, ρ}),
#      which in the dressed basis is dρ_ij = −i[H, ρ]_ij + damp_ij ρ_ij + δ_ij (R diag ρ)_i, with q_j = Σ_i R_ij,
#      damp_ii = −q_i and damp_ij = −(q_i + q_j)/2 − g_i − g_j.
# The drive part of [H, ρ] is Y − Y† with Y = V ρ, V = Σ_k f_k 2π P_k Hermitian (real f_k) and ρ Hermitian. In the
# interaction picture ρ_I = D ρ D†, D = diag e^{iΩt}, and [H_I, ρ_I] = D [V, D† ρ_I D] D†; H0 drops out and the
# dissipator, diagonal in the dressed basis, is unchanged. Real ports share one real product on [Re | Im].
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
    pop::RV              # diag ρ
    gain::RV             # rates · pop
    c::Vector{Float64}   # f_k at the last update
    names::Vector{String}    # the drives' keys, for errors
    t::Float64           # the time of the last update
end

function _update!(L::DressedLiouvillian, p, t)
    L.t = t
    _coefficients!(L.c, L.fs, p, t, 1, L.names)
    return L
end

# yr = Σ f_k P_k xr over the real ports and Yc = Σ f_k P_k ρr over the complex ones, by recursion (concretely typed);
# the first port of each kind overwrites. Returns whether any real port wrote yr.
_liouvillian_drives!(L, ::Tuple{}, k, r::Bool, c::Bool) = r
function _liouvillian_drives!(L, ops::Tuple, k, r::Bool, c::Bool)
    P = first(ops)
    a = L.c[k]
    if eltype(P) <: Real
        mul!(L.yr, P, L.xr, a, r)
        r = true
    else
        mul!(L.Yc, P, L.ρr, a, c)
        c = true
    end
    return _liouvillian_drives!(L, Base.tail(ops), k + 1, r, c)
end

_op_storage(L::DressedLiouvillian) = L.ph

function _apply!(L::DressedLiouvillian, w, v, α, β)
    n = length(L.Ω)
    t = L.t
    ρ = reshape(v, n, n); W = reshape(w, n, n)
    KronFreeCircuits._density_prep!(L.ph, L.pop, ρ, L.Ω, t, L.interaction)
    KronFreeCircuits._density_pack!(L.xr, L.ρr, ρ, L.ph, L.interaction, L.hasc)
    _liouvillian_drives!(L, L.ops, 1, false, false) || fill!(L.yr, 0)
    mul!(L.gain, L.rates, L.pop)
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

# The rates R (n×n, diagonal ignored) and g (n) and the damping matrix of the dressed model, checked. The diagonal of R
# is zeroed before any check, so a generator R − Diagonal(sum(R, dims=1)) is taken as it is. A rate must be real,
# finite and not negative, and so must the outgoing rate of each state and the damping. Run at build only.
function _rate_tables(jumps, dephasing, n)
    R = jumps === nothing ? zeros(n, n) : _real_rates(jumps, "jumps")
    g = dephasing === nothing ? zeros(n) : _real_rates(dephasing, "dephasing")
    ndims(R) == 2 || throw(ArgumentError("jumps must be a matrix of rates, got $(ndims(R)) dimensions"))
    ndims(g) == 1 || throw(ArgumentError("dephasing must be a vector of rates, got $(ndims(g)) dimensions"))
    size(R) == (n, n) || throw(ArgumentError("jumps must be $n×$n for n = $n kept states, got $(size(R))"))
    length(g) == n || throw(ArgumentError("dephasing must have n = $n entries, got $(length(g))"))
    R = Matrix{Float64}(R); g = Vector{Float64}(g)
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
    any(z -> !(z isa Real) && !iszero(imag(z)), h) &&
        throw(ArgumentError("$name has a rate with an imaginary part. Rates must be real"))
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
    basis in (:dressed, :bare) || throw(ArgumentError("basis must be :dressed or :bare, got :$basis"))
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
    _check_drives(drives)
    _check_dressed_table(jumps, :jumps); _check_dressed_table(dephasing, :dephasing)
    R, damp = _rate_tables(jumps, dephasing, n)
    Ls = _dressed_cops(c_ops, n)
    E = energies(sys, node)
    Ω = 2π .* (E[1:n] .- _ground_energy(sys, node))
    hops = [2π * _dressed_port(sys, k, node, n) for (k, _) in drives]
    for ((k, _), P) in zip(drives, hops)
        _hermitian_port(sys, k, node, n, P) ||
            throw(ArgumentError("the port $k is not Hermitian on the kept states, so it cannot drive a Lindblad Hamiltonian"))
    end
    ops = Tuple(adapt(on, P) for P in hops)
    Ωd = adapt(on, Ω)
    Rd = adapt(on, R)
    hasc = any(P -> !(eltype(P) <: Real), ops)
    m = hasc ? n : 0                                              # complex buffers only for complex ports
    ph = fill!(similar(Ωd, ComplexF64), 1)
    A = DressedLiouvillian(Ωd, frame === :interaction, ops, Tuple(f for (_, f) in drives), hasc, adapt(on, damp), Rd,
                           ph, similar(Ωd, ComplexF64, m, m), similar(Ωd, ComplexF64, m, m), similar(Rd, n, 2n),
                           similar(Rd, n, 2n), similar(Ωd), similar(Ωd), zeros(length(drives)),
                           String[string(k) for (k, _) in drives], 0.0)
    B = isempty(Ls) ? A : DressedCollapse(A, Ls, frame === :interaction, on)    # no c_ops, today's operator
    F = _scimlop(B, n^2, false; hermitian=false, constant=false)
    return QobjEvo(F; type=SuperOperator(), dims=_liouville_dims(n)), Frame(frame === :interaction ? Ω : nothing, true, :dressed)
end

include("quantumtoolbox/bare_liouvillian.jl")

# The dims of a superoperator on n-state densities, as QuantumToolbox's own `liouvillian` gives them.
function _liouville_dims(n::Int)
    S = QuantumToolbox.LiouvilleSpace(QuantumToolbox.Dimensions(QuantumToolbox.Space(n), QuantumToolbox.Space(n)))
    return QuantumToolbox.Dimensions(S, S)
end

# The callables as functions of (w, v, u, p, t[, α, β]) and (v, u, p, t), as SciMLOperators calls an operator. They are
# internal entries past every check and the flag, reached only through the field `op` of the operator. The solvers call
# the operator, whose update and apply take the flag.
for T in (:KronFreeApply, :InteractionApply, :DressedLiouvillian, :DressedCollapse, :BareLiouvillian, :BareFast)
    @eval begin
        (A::$T)(w, v, u, p, t) = (_update!(A, p, t); _apply!(A, w, v, true, false))
        (A::$T)(w, v, u, p, t, α, β) = (_update!(A, p, t); _apply!(A, w, v, α, β))
        (A::$T)(v, u, p, t) = (_update!(A, p, t); _apply!(A, similar(v, ComplexF64), v, true, false))
    end
end

end # module

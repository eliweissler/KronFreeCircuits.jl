module KronFreeCircuitsQuantumToolboxExt

# QuantumToolbox objects from a materialized System (conventions in src/quantumtoolbox.jl). Dressed objects are plain
# `Qobj`s; bare-basis ones are SciMLOperators `FunctionOperator`s over the `KronFreeOperator`, inside a `QobjEvo`.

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

# The validated retained count `n` of a request (all kept when `nothing`), after checking `basis` and `on`.
function _check_request(sys::System, node::Node, basis::Symbol, n, on)
    basis in (:dressed, :bare) || throw(ArgumentError("basis must be :dressed or :bare, got :$basis"))
    nk = length(energies(sys, node))
    n = n === nothing ? nk : n
    1 <= n <= nk || throw(ArgumentError("n = $n is outside 1:$nk, the kept states of the node"))
    basis === :dressed && on !== Array &&
        throw(ArgumentError("the dressed basis lives on the host; on=$on applies to basis=:bare only"))
    return n
end

_keyvec(key::Tuple{Symbol,Port}) = Tuple{Symbol,Port}[key]
_keyvec(key::AbstractVector) = Tuple{Symbol,Port}[k for k in key]

# The port `key` on the `n` lowest kept states of `node`: the stored port when `node` formed it, else the product-basis
# operator projected onto those states, V† O V (a joint port, which no node forms for itself, or a port missing from
# `node`'s `ports`; `port_operator` names what a child lacks).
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
(A::KronFreeApply)(w, v, u, p, t) = _apply!(A, w, v, true, false)
(A::KronFreeApply)(w, v, u, p, t, α, β) = _apply!(A, w, v, α, β)
(A::KronFreeApply)(v, u, p, t) = _apply!(A, similar(v, ComplexF64), v, true, false)    # complex even for a real v

# A FunctionOperator over the callable `f` on a product basis of dimension N: on an N-vector (`batch = false`) or on
# N×m blocks of any m (`batch = true`). `u = proto` is required: without it SciMLOperators fails in
# `update_coefficients!` ("cannot convert a value to nothing").
function _function_operator(f, N::Int, on, batch::Bool; hermitian::Bool, constant::Bool=true)
    proto = adapt(on, batch ? zeros(ComplexF64, N, 1) : zeros(ComplexF64, N))
    return SMO.FunctionOperator(f, proto, proto; u=proto, p=QuantumToolbox.NullParameters(), batch=batch, T=ComplexF64,
                                islinear=true, isconstant=constant, has_mul5=true, ishermitian=hermitian)
end

_bare_qobjevo(F, N) = QobjEvo(F; type=Operator(), dims=N)

# ---- static objects

function qt_hamiltonian(sys::System, node::Node=sys.root.node; basis::Symbol=:dressed, n=nothing, on=Array,
                        batch::Bool=false)
    n = _check_request(sys, node, basis, n, on)
    E = energies(sys, node)
    basis === :dressed && return Qobj(2π * Diagonal(E[1:n] .- E[1]); type=Operator(), dims=n)
    H = _on_storage(operator(sys, node), on)
    N = size(H, 1)
    return _bare_qobjevo(_function_operator(KronFreeApply(H, 2π, E[1]), N, on, batch; hermitian=true), N)
end

function qt_operator(sys::System, key::_Key, node::Node=sys.root.node; basis::Symbol=:dressed, n=nothing, on=Array,
                     batch::Bool=false)
    n = _check_request(sys, node, basis, n, on)
    basis === :dressed && return Qobj(_dressed_port(sys, key, node, n); type=Operator(), dims=n)
    O = port_operator(sys, key, node; on)
    N = size(O, 1)
    return _bare_qobjevo(_function_operator(KronFreeApply(O, 1.0, 0.0), N, on, batch; hermitian=ishermitian(O)), N)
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
    n = _check_request(sys, node, basis, n, on)
    N = _basis_dim(sys, node, basis, n)
    v = zeros(ComplexF64, N); v[_label_index(sys, node, label, basis, n)] = 1
    return Qobj(adapt(on, v); type=Ket(), dims=N)
end

function qt_ket(sys::System, labels::AbstractVector, node::Node=sys.root.node; basis::Symbol=:dressed, n=nothing,
                on=Array)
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

function to_dressed(sys::System, ψ::QuantumObject, node::Node=sys.root.node; n=nothing)
    n = _check_request(sys, node, :dressed, n, Array)
    V = eigenvectors(sys, node)
    data = Array(ψ.data)
    size(data, 1) == size(V, 1) ||
        throw(ArgumentError("to_dressed: the state has $(size(data, 1)) rows, the node's product basis $(size(V, 1))"))
    A = view(V, :, 1:n)' * data
    isket(ψ) && return Qobj(A; type=Ket(), dims=n)
    return Qobj(A; type=Operator(), dims=((n,), (size(A, 2),)))
end

# ---- driven Hamiltonians

function _check_drives(drives)
    for d in drives
        d isa Pair && d.first isa _Key ||
            throw(ArgumentError("each drive must be `key => f` with key a (mode, port) or [(mode, port), ...], got $d"))
    end
    return drives
end

# The coefficient of a bare-basis drive term: a ScalarOperator that QuantumToolbox's solver updates at each t.
_coefficient(f) = SMO.ScalarOperator(zero(ComplexF64); update_func=(a, u, p, t) -> ComplexF64(f(p, t)))

function drive_hamiltonian(sys::System, drives::AbstractVector, node::Node=sys.root.node; basis::Symbol=:dressed,
                           frame::Symbol=:lab, n=nothing, on=Array, batch::Bool=false)
    frame in (:lab, :interaction) || throw(ArgumentError("frame must be :lab or :interaction, got :$frame"))
    n = _check_request(sys, node, basis, n, on)
    _check_drives(drives)
    frame === :interaction && return _interaction_hamiltonian(sys, drives, node, basis, n, on, batch)
    if basis === :dressed
        H0 = qt_hamiltonian(sys, node; n)
        isempty(drives) && return QobjEvo(H0), Frame(nothing)
        terms = [(Qobj(2π * _dressed_port(sys, k, node, n); type=Operator(), dims=n), f) for (k, f) in drives]
        return QobjEvo((H0, terms...)), Frame(nothing)
    end
    E = energies(sys, node)
    H = _on_storage(operator(sys, node), on)
    N = size(H, 1)
    L = _function_operator(KronFreeApply(H, 2π, E[1]), N, on, batch; hermitian=true)
    for (k, f) in drives
        Ok = port_operator(sys, k, node; on)
        L = L + _coefficient(f) * _function_operator(KronFreeApply(Ok, 2π, 0.0), N, on, batch; hermitian=ishermitian(Ok))
    end
    return _bare_qobjevo(L, N), Frame(nothing)
end

include("quantumtoolbox/bare_frame.jl")

# ---- interaction picture, in the frame Ω of the evolved basis:
#      H_I(t) = e^{iΩt} [2π(H0 − E₀) − diag Ω + Σ_k f_k(t) 2π O_k] e^{−iΩt}.
# Dressed: Ω is the diagonal of 2π(H0 − E₀). Bare: Ω is the frame of the individual subsystems (bare_frame.jl).
# Dressed: H0 is diagonal and drops out; H_I(t) is a dense matrix refilled at each t (a MatrixOperator, so it takes a
# ket or a block). Bare: a FunctionOperator; the phase vector is formed once per call, buffers follow the block
# width. The drives are tuples (operators of different element types, one closure type per coefficient), applied by
# recursion so the loop is unrolled and every call is concretely typed.
mutable struct InteractionApply{V,C,M,A<:KronFreeApply,O<:Tuple,F<:Tuple}
    Ω::V                 # rad/ns, where the states live
    ph::C                # e^{−iΩt}
    H0::A                # 2π(H0 − E₀)
    ops::O               # 2π O_k
    fs::F                # f_k(p, t)
    X::M                 # ph .* V
    acc::M               # the bracket applied to X
end

_add_drives!(acc, X, ::Tuple{}, ::Tuple{}, p, t) = acc
function _add_drives!(acc, X, ops::Tuple, fs::Tuple, p, t)
    _apply!(first(ops), acc, X, ComplexF64(first(fs)(p, t)), true)
    return _add_drives!(acc, X, Base.tail(ops), Base.tail(fs), p, t)
end

function _apply!(A::InteractionApply, w, v, p, t, α, β)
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
    _add_drives!(A.acc, A.X, A.ops, A.fs, p, t)
    if iszero(β)
        W .= α .* conj.(A.ph) .* A.acc
    else
        W .= α .* conj.(A.ph) .* A.acc .+ β .* W
    end
    return w
end
(A::InteractionApply)(w, v, u, p, t) = _apply!(A, w, v, p, t, true, false)
(A::InteractionApply)(w, v, u, p, t, α, β) = _apply!(A, w, v, p, t, α, β)
(A::InteractionApply)(v, u, p, t) = _apply!(A, similar(v, ComplexF64), v, p, t, true, false)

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
end

function DressedInteraction(Ω::Vector{Float64}, ops::Tuple, fs::Tuple)
    n = length(Ω)
    return DressedInteraction(Ω, ops, fs, zeros(ComplexF64, length(ops)), ones(ComplexF64, n), zeros(ComplexF64, n, 0),
                              zeros(ComplexF64, n, 0), zeros(n, 0), zeros(n, 0))
end

Base.size(L::DressedInteraction) = (n = length(L.Ω); (n, n))
SMO.getops(::DressedInteraction) = ()
SMO.isconstant(::DressedInteraction) = false
SMO.islinear(::DressedInteraction) = true
SMO.isconvertible(::DressedInteraction) = true
SMO.has_adjoint(::DressedInteraction) = false
LinearAlgebra.ishermitian(L::DressedInteraction) = false     # f_k(t) may be complex

function SMO.update_coefficients!(L::DressedInteraction, u, p, t; kwargs...)
    L.ph .= cis.(L.Ω .* t)
    for (k, f) in enumerate(L.fs)
        L.c[k] = ComplexF64(f(p, t))
    end
    return nothing
end
function SMO.update_coefficients(L::DressedInteraction, u, p, t; kwargs...)
    L2 = DressedInteraction(L.Ω, L.ops, L.fs)
    SMO.update_coefficients!(L2, u, p, t; kwargs...)
    return L2
end

function Base.convert(::Type{AbstractMatrix}, L::DressedInteraction)
    M = zeros(ComplexF64, size(L))
    for (c, P) in zip(L.c, L.ops)
        M .+= c .* L.ph .* P .* L.ph'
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
LinearAlgebra.mul!(w::AbstractVecOrMat, L::DressedInteraction, v::AbstractVecOrMat) = _dressed_apply!(w, L, v, true, false)
LinearAlgebra.mul!(w::AbstractVecOrMat, L::DressedInteraction, v::AbstractVecOrMat, α, β) = _dressed_apply!(w, L, v, α, β)
Base.:*(L::DressedInteraction, v::AbstractVecOrMat) = _dressed_apply!(similar(v, ComplexF64), L, v, true, false)

function _interaction_hamiltonian(sys::System, drives, node::Node, basis::Symbol, n::Int, on, batch::Bool)
    E = energies(sys, node)
    if basis === :dressed
        Ω = 2π .* (E[1:n] .- E[1])
        ops = Tuple(2π * _dressed_port(sys, k, node, n) for (k, _) in drives)
        L = DressedInteraction(Ω, ops, Tuple(f for (_, f) in drives))
        return QobjEvo(L; type=Operator(), dims=n), Frame(Ω)
    end
    H0 = operator(sys, node)
    H = _on_storage(H0, on)
    N = size(H, 1)
    Ω = _bare_frequencies(_axis_frequencies(sys, node, H0))
    ops = Tuple(KronFreeApply(port_operator(sys, k, node; on), 2π, 0.0) for (k, _) in drives)
    Ωd = adapt(on, Ω)
    X0 = similar(Ωd, ComplexF64, N, 0)                                  # sized on the first apply
    A = InteractionApply(Ωd, similar(Ωd, ComplexF64), KronFreeApply(H, 2π, E[1]), ops, Tuple(f for (_, f) in drives),
                         X0, similar(X0))
    F = _function_operator(A, N, on, batch; hermitian=all(O -> ishermitian(O.H), ops), constant=false)
    return _bare_qobjevo(F, N), Frame(Ω)
end

to_lab(frame::Frame, ψ::QuantumObject, t::Real) =
    frame.ω === nothing ? ψ : Qobj(_rotate_back(frame.ω, ψ.data, t, frame.density); type=ψ.type, dims=ψ.dimensions)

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
end

# yr = Σ f_k P_k xr over the real ports and Yc = Σ f_k P_k ρr over the complex ones, by recursion (concretely typed);
# the first port of each kind overwrites. Returns whether any real port wrote yr.
_liouvillian_drives!(L, ::Tuple{}, ::Tuple{}, p, t, r::Bool, c::Bool) = r
function _liouvillian_drives!(L, ops::Tuple, fs::Tuple, p, t, r::Bool, c::Bool)
    P = first(ops)
    a = Float64(first(fs)(p, t))
    if eltype(P) <: Real
        mul!(L.yr, P, L.xr, a, r)
        r = true
    else
        mul!(L.Yc, P, L.ρr, a, c)
        c = true
    end
    return _liouvillian_drives!(L, Base.tail(ops), Base.tail(fs), p, t, r, c)
end

function _apply!(L::DressedLiouvillian, w, v, p, t, α, β)
    n = length(L.Ω)
    ρ = reshape(v, n, n); W = reshape(w, n, n)
    KronFreeCircuits._density_prep!(L.ph, L.pop, ρ, L.Ω, t, L.interaction)
    KronFreeCircuits._density_pack!(L.xr, L.ρr, ρ, L.ph, L.interaction, L.hasc)
    _liouvillian_drives!(L, L.ops, L.fs, p, t, false, false) || fill!(L.yr, 0)
    mul!(L.gain, L.rates, L.pop)
    KronFreeCircuits._density_rhs!(W, ρ, L.yr, L.Yc, L.damp, L.ph, L.Ω, L.gain, L.interaction, L.hasc, α, β)
    return w
end
(L::DressedLiouvillian)(w, v, u, p, t) = _apply!(L, w, v, p, t, true, false)
(L::DressedLiouvillian)(w, v, u, p, t, α, β) = _apply!(L, w, v, p, t, α, β)
(L::DressedLiouvillian)(v, u, p, t) = _apply!(L, similar(v, ComplexF64), v, p, t, true, false)

# Whether `P`, 2π times the port `k` on the `n` lowest kept states, is Hermitian. The tolerance is relative to the port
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

function _rate_tables(jumps, dephasing, n)
    R = jumps === nothing ? zeros(n, n) : Matrix{Float64}(jumps)
    g = dephasing === nothing ? zeros(n) : Vector{Float64}(dephasing)
    size(R) == (n, n) || throw(ArgumentError("jumps must be $n×$n for n = $n kept states, got $(size(R))"))
    length(g) == n || throw(ArgumentError("dephasing must have n = $n entries, got $(length(g))"))
    all(>=(0), R) || throw(ArgumentError("jumps has a negative rate"))
    all(>=(0), g) || throw(ArgumentError("dephasing has a negative rate"))
    R[diagind(R)] .= 0
    q = vec(sum(R; dims=1))                                   # outgoing rate of each state
    damp = [i == j ? -q[i] : -(q[i] + q[j]) / 2 - g[i] - g[j] for i in 1:n, j in 1:n]
    return R, damp
end

include("quantumtoolbox/dressed_collapse.jl")

function drive_liouvillian(sys::System, drives::AbstractVector, node::Node=sys.root.node; basis::Symbol=:dressed,
                           c_ops=nothing, jumps=nothing, dephasing=nothing, n=nothing, frame::Symbol=:interaction,
                           on=Array)
    basis in (:dressed, :bare) || throw(ArgumentError("basis must be :dressed or :bare, got :$basis"))
    frame in (:lab, :interaction) || throw(ArgumentError("frame must be :lab or :interaction, got :$frame"))
    basis === :bare && return _bare_liouvillian(sys, drives, node, c_ops, jumps, dephasing, n, frame, on)
    return _dressed_liouvillian(sys, drives, node, c_ops, jumps, dephasing, n, frame, on)
end

function _dressed_liouvillian(sys::System, drives, node::Node, c_ops, jumps, dephasing, n, frame::Symbol, on)
    n = _check_request(sys, node, :dressed, n, Array)            # the dressed basis, here also on the device
    _check_drives(drives)
    R, damp = _rate_tables(jumps, dephasing, n)
    Ls = _dressed_cops(c_ops, n)
    E = energies(sys, node)
    Ω = 2π .* (E[1:n] .- E[1])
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
                           similar(Rd, n, 2n), similar(Ωd), similar(Ωd))
    B = isempty(Ls) ? A : DressedCollapse(A, Ls, frame === :interaction, on)    # no c_ops, today's operator
    F = _function_operator(B, n^2, on, false; hermitian=false, constant=false)
    return QobjEvo(F; type=SuperOperator(), dims=_liouville_dims(n)), Frame(frame === :interaction ? Ω : nothing, true)
end

include("quantumtoolbox/bare_liouvillian.jl")

# The dims of a superoperator on n-state densities, as QuantumToolbox's own `liouvillian` gives them.
function _liouville_dims(n::Int)
    S = QuantumToolbox.LiouvilleSpace(QuantumToolbox.Dimensions(QuantumToolbox.Space(n), QuantumToolbox.Space(n)))
    return QuantumToolbox.Dimensions(S, S)
end

end # module

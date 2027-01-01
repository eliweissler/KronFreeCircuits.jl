# Apply layer: one structured local operator along one axis of a state tensor, and a
# Hamiltonian composed as a sum of products of such applications.
#
# A method is chosen by the structure of the operator, and inside it the host and a device may take
# different code. BandedOp and ShiftOp run as loops on the host (`_host_axis!`) and as
# KernelAbstractions kernels on a device. DiagonalOp uses broadcasting. A DenseOp uses `mul!` in the
# public `apply_axis!` (the reference) and an ITensor contraction inside `KronFreeOperator`, in
# place where the storage allows it (`_contract_axis!`) and with permutes elsewhere
# (`_apply_dense!`).

function _check_axis(Y::AbstractArray, op::LocalOp, X::AbstractArray, k::Int)
    size(Y) == size(X) || throw(DimensionMismatch("apply_axis!: size(Y) = $(size(Y)) differs from size(X) = $(size(X))"))
    1 <= k <= ndims(X) || throw(ArgumentError("apply_axis!: axis $k out of range for a $(ndims(X))-dimensional array"))
    size(X, k) == dimension(op) ||
        throw(DimensionMismatch("apply_axis!: size(X, $k) = $(size(X, k)) but dimension(op) = $(dimension(op))"))
    Base.mightalias(Y, X) && throw(ArgumentError("apply_axis!: Y must not alias X"))
    return nothing
end

# (stride_k, d_k): stride of axis k in the flat column-major layout, and its length.
_axis_layout(X::AbstractArray, k::Int) = (prod(size(X)[1:k-1]), size(X, k))

"""
    apply_axis!(Y, op::LocalOp, X, k) -> Y

Overwrite `Y` with `op` applied along axis `k` of `X`, that is
`Y[…, i, …] = Σ_j A[i, j] X[…, j, …]` with `A = dense(op)` acting on axis `k`.
`X` and `Y` have identical size, `size(X, k) == dimension(op)`, and may carry any number of
further axes, such as a trailing block axis. `Y` must not alias `X`.
"""
function apply_axis! end

function apply_axis!(Y::AbstractArray, op::DenseOp, X::AbstractArray, k::Int)
    _check_axis(Y, op, X, k)
    return _dense_axis!(Y, op.M, X, k)
end

# Y = M applied along axis k of X, with M already stored like Y.
function _dense_axis!(Y::AbstractArray, M::AbstractMatrix, X::AbstractArray, k::Int)
    isempty(Y) && return Y
    left, d = _axis_layout(X, k)
    right = length(X) ÷ (left * d)
    if left == 1
        mul!(reshape(Y, d, right), M, reshape(X, d, right))
    elseif right == 1
        mul!(reshape(Y, left, d), reshape(X, left, d), transpose(M))
    else
        Xr = reshape(X, left, d, right)
        Yr = reshape(Y, left, d, right)
        for r in 1:right
            @views mul!(Yr[:, :, r], Xr[:, :, r], transpose(M))   # Y[l,i,r] = Σ_j M[i,j] X[l,j,r]
        end
    end
    return Y
end

function apply_axis!(Y::AbstractArray, op::DiagonalOp, X::AbstractArray, k::Int)
    _check_axis(Y, op, X, k)
    return _diagonal_axis!(Y, op.d, X, k)
end

function _diagonal_axis!(Y::AbstractArray, dvec::AbstractVector, X::AbstractArray, k::Int)
    isempty(Y) && return Y
    if get_backend(Y) isa KernelAbstractions.CPU
        Y .= reshape(dvec, ntuple(i -> i == k ? size(X, k) : 1, ndims(X))) .* X
    else                                                         # three axes on a device, see `_flat`
        left, d = _axis_layout(X, k)
        reshape(Y, left, d, :) .= reshape(dvec, 1, d) .* reshape(X, left, d, :)
    end
    return Y
end

# `A` as a vector on a device and as it is on the host. A broadcast on a device computes an index along every axis for
# every entry. On a real state of 8 modes and a block axis it takes 2 to 3 times as long as the same broadcast on vectors.
_flat(A::AbstractArray) = get_backend(A) isa KernelAbstractions.CPU ? A : vec(A)

# Y[t] = Σ_b W[i_k+1, b] X[t with i_k -> i_k + off_b], all indices 0-based except array access.
@kernel function _banded_kernel!(Y, @Const(X), @Const(W), @Const(offsets), stride, d)
    t = @index(Global, Linear)
    t0 = t - 1
    i = (t0 ÷ stride) % d
    base = t0 - i * stride
    acc = zero(eltype(Y))
    for b in 1:length(offsets)
        j = i + offsets[b]
        if 0 <= j < d
            acc += W[i + 1, b] * X[base + j * stride + 1]
        end
    end
    Y[t] = acc
end

# Kernel-ready host data of a BandedOp: weights as a (d_k × nbands) matrix, and the offsets.
function _banded_data(op::BandedOp{T}) where {T}
    Wh = Matrix{T}(undef, op.n, length(op.offsets))
    for b in eachindex(op.weights)
        Wh[:, b] .= op.weights[b]
    end
    return Wh, copy(op.offsets)
end

function apply_axis!(Y::AbstractArray, op::BandedOp{T}, X::AbstractArray, k::Int) where {T}
    _check_axis(Y, op, X, k)
    isempty(Y) && return Y
    # Kernel-ready weights and offsets, allocated like Y so they live on its device.
    Wh, offsh = _banded_data(op)
    W = copyto!(similar(Y, T, size(Wh)), Wh)
    offs = copyto!(similar(Y, Int, length(offsh)), offsh)
    return _banded_axis!(Y, W, offs, X, k)
end

# W and offs already stored like Y.
function _banded_axis!(Y::AbstractArray, W::AbstractMatrix, offs::AbstractVector, X::AbstractArray, k::Int)
    isempty(Y) && return Y
    stride, d = _axis_layout(X, k)
    backend = get_backend(Y)
    backend isa KernelAbstractions.CPU && return _host_axis!(Y, X, stride, d, W, offs, nothing)
    _banded_kernel!(backend, 256)(vec(Y), vec(X), W, offs, stride, d; ndrange=length(Y))
    KernelAbstractions.synchronize(backend)
    return Y
end

# Y[t] = factor * X[t with i_k -> i_k - s] when 0 <= i_k - s < d_k, else 0.
@kernel function _shift_kernel!(Y, @Const(X), factor, s, stride, d)
    t = @index(Global, Linear)
    t0 = t - 1
    i = (t0 ÷ stride) % d
    base = t0 - i * stride
    j = i - s
    Y[t] = (0 <= j < d) ? factor * X[base + j * stride + 1] : zero(eltype(Y))
end

function apply_axis!(Y::AbstractArray, op::ShiftOp, X::AbstractArray, k::Int)
    _check_axis(Y, op, X, k)
    isempty(Y) && return Y
    stride, d = _axis_layout(X, k)
    backend = get_backend(Y)
    backend isa KernelAbstractions.CPU && return _host_axis!(Y, X, stride, d, nothing, nothing, op)
    _shift_kernel!(backend, 256)(vec(Y), vec(X), op.factor, op.s, stride, d; ndrange=length(Y))
    KernelAbstractions.synchronize(backend)
    return Y
end

# The per-axis kernels on the host, without a div and mod per element. Seen as (stride, d, rest), a banded factor
# adds W[i, b] X[:, i + o_b, r] to the contiguous slab Y[:, i, r] and a shift copies one slab, so the inner loops
# vectorize, 3 to 8 times faster than the kernels on KernelAbstractions' CPU backend for a 7-band stencil on a
# 181 × 300 × 16 state. On axis 1 (stride 1) the slabs are single elements, and the factor is the fused-band host
# loop on the columns of the (d, rest) matrix. The sums run in the kernels' band order, so the results agree bitwise.
function _host_axis!(Y, X, stride, d, W, offs, shift)
    rest = length(Y) ÷ (stride * d)
    if stride == 1 && shift === nothing
        _host_bands!(reshape(Y, d, rest), reshape(X, d, rest), W, Tuple(offs), false, false, nothing)
        return Y
    end
    Yr, Xr = reshape(Y, stride, d, rest), reshape(X, stride, d, rest)
    npairs = d * rest
    nt = min(Threads.nthreads(), _HOST_BAND_THREADS)
    if nt == 1 || length(Y) < 4096
        _host_axis_range!(Yr, Xr, W, offs, shift, 1:npairs)
    else
        @sync for ps in Iterators.partition(1:npairs, cld(npairs, nt))
            Threads.@spawn _host_axis_range!(Yr, Xr, W, offs, shift, ps)
        end
    end
    return Y
end

# Slabs `ps` of `_host_axis!`, the pair p = (i, r) with i fastest.
function _host_axis_range!(Yr, Xr, W, offs, shift, ps)
    stride, d = size(Yr, 1), size(Yr, 2)
    @inbounds for p in ps
        i, r = (p - 1) % d + 1, (p - 1) ÷ d + 1
        if shift === nothing
            @simd for l in 1:stride
                Yr[l, i, r] = zero(eltype(Yr))
            end
            for b in eachindex(offs)
                j = i + offs[b]
                1 <= j <= d || continue
                w = W[i, b]
                @simd for l in 1:stride
                    Yr[l, i, r] += w * Xr[l, j, r]
                end
            end
        else
            j = i - shift.s
            if 1 <= j <= d
                @simd for l in 1:stride
                    Yr[l, i, r] = shift.factor * Xr[l, j, r]
                end
            else
                @simd for l in 1:stride
                    Yr[l, i, r] = zero(eltype(Yr))
                end
            end
        end
    end
    return Yr
end

# The array data an application of `op` reads, stored as `on`: the matrix of a DenseOp converted to the
# operator's element type `T` (so a gemm never mixes real and complex), the diagonal of a DiagonalOp,
# (weights, offsets) of a BandedOp; a ShiftOp needs only scalars.
_factor_data(on, op::DenseOp, ::Type{T}) where {T} = adapt(on, Matrix{T}(op.M))
_factor_data(on, op::DiagonalOp, ::Type) = adapt(on, op.d)
_factor_data(on, op::BandedOp, ::Type) = adapt(on, _banded_data(op))
_factor_data(on, ::ShiftOp, ::Type) = nothing

# apply_axis! reading the factor's data from `data` (see `_factor_data`) instead of from `op`.
# DenseOp factors inside an operator go through `_contract_axis!` or `_apply_dense!` instead.
function _apply_factor!(Y::AbstractArray, op::DiagonalOp, data, X::AbstractArray, k::Int)
    _check_axis(Y, op, X, k)
    return _diagonal_axis!(Y, data, X, k)
end
function _apply_factor!(Y::AbstractArray, op::BandedOp, data, X::AbstractArray, k::Int)
    _check_axis(Y, op, X, k)
    return _banded_axis!(Y, data[1], data[2], X, k)
end
_apply_factor!(Y::AbstractArray, op::ShiftOp, ::Nothing, X::AbstractArray, k::Int) = apply_axis!(Y, op, X, k)

"""
    AxisTerm(coeff, factors)

One product term `coeff * ⊗_k A_k`, with `factors = [(axis, op), ...]` listing the axes it
touches in strictly increasing order (at most one factor per axis), and the identity elsewhere.
The coefficient keeps its own type (`AxisTerm{typeof(coeff)}`).
A vector of terms builds a [`KronFreeOperator`](@ref), their sum. A sum of local operators such as
`KronFreeOperator(dims, [AxisTerm(1.0, [(1, DenseOp(n1))]), AxisTerm(1.0, [(2, DenseOp(n2))])])` is the collective
`n1 + n2`, which [`drive_liouvillian`](@ref KronFreeCircuits.TimeEvolution.drive_liouvillian) takes as a collapse operator
in the bare basis.
"""
struct AxisTerm{T<:Number}
    coeff::T
    factors::Vector{Tuple{Int,LocalOp}}
    function AxisTerm(coeff::T, factors::AbstractVector{<:Tuple{Int,LocalOp}}) where {T<:Number}
        axes = first.(factors)
        all(diff(axes) .> 0) || throw(ArgumentError("AxisTerm: factor axes must be strictly increasing, got $axes"))
        return new{T}(coeff, Vector{Tuple{Int,LocalOp}}(factors))
    end
end

# A term kept in the contraction sum: its coefficient and, per factor, `(axis, op, data)` with
# `op` for dispatch and `data = _factor_data(on, op)` the stored array the application reads.
struct _OperatorTerm{T<:Number}
    coeff::T
    factors::Vector{Tuple{Int,LocalOp,Any}}
end

# How a KronFreeOperator is stored. Terms whose factors are all DiagonalOp are fused with `constant` into one
# state-shaped vector H.diag, which is all the application reads of them. H.diagterms keeps the terms themselves (the
# constant as a term with no factors) for the adjoint, the per-axis eigenbases and the extensions. Every other term is
# in H.terms, with the array the application reads beside each factor. DenseOp factors are applied as ITensor
# contractions. Where the storage takes a middle axis in place and the output has the operator's element type, they run
# over indices made for each contraction (`_contract_axis!`). Elsewhere they run over H.inds (one index per axis) and
# H.blockinds (one block index per width). The other factors are applied by loops on the host, by kernels on a device and
# by broadcasts. An operator with no DenseOp factor and at most 64 distinct offsets in the flat index (a leaf, typically)
# is also stored as those bands, and mul! then applies them in one pass.
"""
    KronFreeOperator(dims, terms; constant=0.0, block_capacity=1, on=Array, hermitian=true)

`H = Σ_t c_t ⊗_k A_{t,k} + constant * I` on the tensor-product space with axis sizes `dims`
(axis 1 fastest), applied without forming Kronecker products. `terms` holds
[`AxisTerm`](@ref KronFreeCircuits.AxisTerm)s. Every array `H` owns is stored on `on` at construction.
See [Extending](../extending.md).

`mul!(y, H, x)` writes into caller-owned output, and `H * x` allocates its output on `on`, for vectors and blocks.
Work buffers reserve `block_capacity` columns at construction and grow when a larger block comes, so reserve the solver's
largest block width to avoid reallocations. There are two of them on the host. On a CUDA device the second one is made when an
application first needs it.
The scratch belongs to `H`, so simultaneous applications require separate operators.
Derived quantities (`sparse(H)`, `gershgorin_bound`, `separable_eigenbases`, `product_seed`) are computed on request
and memoized.

`ishermitian(H)` returns `hermitian`, a claim the constructor stores without checking. Callers are responsible for
building `terms` that sum to a Hermitian operator when they leave it `true` (every Hamiltonian), and set it `false` for
one that is not (a port such as `e^{iφ}`, see [`port_operator`](@ref)).
"""
mutable struct KronFreeOperator{V<:AbstractVector,B<:AbstractArray}
    dims::Vector{Int}
    diag::V
    terms::Vector{_OperatorTerm}
    buf1::B
    buf2::B
    on::Any
    inds::Vector{ITensors.Index}               # one distinct index per axis, even for equal sizes
    blockinds::Dict{Int,ITensors.Index}        # block-axis index per block width, made on demand
    diagterms::Vector{AxisTerm}                # the terms fused into `diag` (the constant as a term with no factors)
    hermitian::Bool                            # what `ishermitian` reports (stored, not checked)
    bands::Any                                 # `nothing`, or the whole operator as global bands (see `_fused_bands`)
    # Derived quantities, computed on first request and memoized (host data, valid for every storage);
    # shared by `with_block_capacity` and `_on_storage` copies.
    sparse::Base.RefValue{Any}                 # `sparse(H)`
    gershgorin::Base.RefValue{Any}             # `gershgorin_bound(H)`
    separable::Base.RefValue{Any}              # `separable_eigenbases(H)`
    # A lower bound on the lowest eigenvalue known from how the operator was built (`_spectral_lower_bound`), or a
    # function computing it on first request, or `nothing` when none is known. Set by `materialize` on a leaf.
    lowerbound::Base.RefValue{Any}
end

_empty_memos() = (Ref{Any}(nothing), Ref{Any}(nothing), Ref{Any}(nothing), Ref{Any}(nothing))

# The lower bound on the lowest eigenvalue of `H` recorded at construction (evaluated and memoized on first request when
# a function was recorded), or `nothing`.
function _spectral_lower_bound(H::KronFreeOperator)
    b = H.lowerbound[]
    b isa Function && (b = H.lowerbound[] = b())
    return b
end

function KronFreeOperator(dims::AbstractVector{<:Integer}, terms::AbstractVector{<:AxisTerm};
                          constant::Number=0.0, block_capacity::Integer=1, on=Array, hermitian::Bool=true)
    dims = Vector{Int}(dims)
    all(>=(1), dims) || throw(ArgumentError("KronFreeOperator: dims must be positive, got $dims"))
    for term in terms, (a, op) in term.factors
        1 <= a <= length(dims) || throw(ArgumentError("KronFreeOperator: factor axis $a outside 1:$(length(dims))"))
        dimension(op) == dims[a] ||
            throw(DimensionMismatch("KronFreeOperator: factor on axis $a has dimension $(dimension(op)), expected $(dims[a])"))
    end
    block_capacity >= 1 || throw(ArgumentError("KronFreeOperator: block_capacity must be positive"))
    T = float(promote_type(typeof(constant), (typeof(t.coeff) for t in terms)...,
                     (eltype(f[2]) for t in terms for f in t.factors)...))
    D = fill(T(constant), dims...)
    kept = _OperatorTerm[]
    fused = AxisTerm[]
    iszero(constant) || push!(fused, AxisTerm(constant, Tuple{Int,LocalOp}[]))
    for term in terms
        if all(f -> f[2] isa DiagonalOp, term.factors)
            _add_term_diagonal!(D, term.coeff, term.factors)
            push!(fused, term)
        else
            push!(kept, _OperatorTerm{T}(T(term.coeff),
                                         Tuple{Int,LocalOp,Any}[(a, op, _factor_data(on, op, T)) for (a, op) in term.factors]))
        end
    end
    shape = (dims..., Int(block_capacity))
    diag = adapt(on, vec(D))
    bands = _fused_bands(on, dims, vec(D), kept)
    # Scratch allocated like the stored diagonal, so directly on `on` (no host staging).
    return KronFreeOperator(dims, diag, kept, _scratch(diag, shape)..., on,
                            ITensors.Index[ITensors.Index(d, "axis$k") for (k, d) in enumerate(dims)],
                            Dict{Int,ITensors.Index}(), fused, hermitian, bands, _empty_memos()...)
end

# `H` with other scratch (and storage), sharing the dimensions, indices, fused terms and memos.
_share(H::KronFreeOperator, buf1, buf2; diag=H.diag, terms=H.terms, on=H.on, bands=H.bands) =
    KronFreeOperator(H.dims, diag, terms, buf1, buf2, on, H.inds, H.blockinds, H.diagterms, H.hermitian, bands,
                     H.sparse, H.gershgorin, H.separable, H.lowerbound)

# `H` with its fused diagonal, factor data and fresh scratch for `capacity` columns stored as `on`
# (`H` itself, unchanged, when it is already stored as `on`). Terms' operators, the fused terms, ITensor
# indices and the memos of derived quantities (host data, valid for both) are shared.
function _on_storage(H::KronFreeOperator, on; capacity::Integer=_block_capacity(H))
    H.on === on && return H
    diag = adapt(on, H.diag)
    T = eltype(H)
    terms = _OperatorTerm[_OperatorTerm{T}(t.coeff, Tuple{Int,LocalOp,Any}[(a, op, _factor_data(on, op, T)) for (a, op, _) in t.factors])
                          for t in H.terms]
    shape = (H.dims..., Int(capacity))
    bands = H.bands === nothing ? nothing : (offsets=H.bands.offsets, W=adapt(on, H.bands.W))
    return _share(H, _scratch(diag, shape)...; diag, terms, on, bands)
end

Base.size(H::KronFreeOperator) = (n = prod(H.dims); (n, n))
Base.size(H::KronFreeOperator, i::Integer) = size(H)[i]
Base.eltype(H::KronFreeOperator) = eltype(H.diag)
LinearAlgebra.ishermitian(H::KronFreeOperator) = H.hermitian

# The two scratch arrays of an operator with the diagonal `diag`. Where contractions go into the output (`_add_term!`), a
# term needs the second one only for two or more factors besides its last dense one, so it starts with no columns.
# `_accumulate_term!` always takes both.
_scratch(diag::AbstractVector, shape::Tuple) =
    (similar(diag, shape), similar(diag, _contracts_in_place(diag) ? (shape[1:end-1]..., 0) : shape))

# Scratch array 1 or 2 of `H` as an array of `shape`, replaced by a larger one when it is too small.
function _buffer!(H::KronFreeOperator, i::Int, shape::Tuple)
    buf = i == 1 ? H.buf1 : H.buf2
    if length(buf) < prod(shape)
        buf = similar(buf, shape)
        i == 1 ? (H.buf1 = buf) : (H.buf2 = buf)
    end
    return _active_buffer(buf, shape)
end

# A contiguous prefix preserves physical-axis layout as the active block shrinks.
_active_buffer(buf::AbstractArray, shape::Tuple) =
    size(buf) == shape ? buf : reshape(view(vec(buf), 1:prod(shape)), shape)

# The ITensor index of the block axis of width `w`, created on first use and reused after.
_block_index(H::KronFreeOperator, w::Int) = get!(() -> ITensors.Index(w, "block"), H.blockinds, w)

# dst = M applied along axis k of src, M = data (the factor matrix, stored like dst), as an
# ITensor contraction into wrappers of the arrays themselves (no copies, no result ITensor). It is
# for `_accumulate_term!`, where the backend of the output does not take a middle axis where it is
# (`_contracts_in_place`) or the output has another element type than the operator.
# Every wrapper lists its indices in storage order, and the operator is A = M[k', k], so
# NDTensors runs one gemm without hidden permutations or temporaries:
#   left == 1 (axis k leads in memory):   dst(k', rest) = A(k', k) src(k, rest)
#   right == 1 (axis k trails in memory): dst(rest, k') = src(rest, k) A(k', k)  (gemm, A transposed)
#   otherwise axis k is moved to the front through scratch:
#     dst <- permutedims(src), work(k', rest) = A(k', k) dst(k, rest), dst <- permutedims(work).
# `rest` is every other axis in order, then the block axis; size-1 axes may sit anywhere.
# `work` is state-shaped scratch distinct from dst that may be overwritten; it may be src
# itself when src is chain scratch (src is fully read before work is written). Only the last case uses it.
function _apply_dense!(dst::AbstractArray, data::AbstractMatrix, src::AbstractArray, k::Int,
                       H::KronFreeOperator, work::AbstractArray)
    size(dst) == size(src) == size(work) || throw(DimensionMismatch("_apply_dense!: state shapes differ"))
    size(src, k) == size(data, 1) == size(data, 2) ||
        throw(DimensionMismatch("_apply_dense!: size(src, $k) = $(size(src, k)), factor is $(size(data))"))
    (Base.mightalias(dst, src) || Base.mightalias(dst, work)) &&
        throw(ArgumentError("_apply_dense!: dst must not alias src or work"))
    isempty(dst) && return dst
    left, d = _axis_layout(src, k)
    right = length(src) ÷ (left * d)
    ik = H.inds[k]
    ik′ = ITensors.prime(ik)
    rest = (H.inds[1:k-1]..., H.inds[k+1:end]..., _block_index(H, size(src, ndims(src))))
    if left == 1
        _contract!(dst, (ik′, rest...), data, (ik′, ik), src, (ik, rest...))
    elseif right == 1
        _contract!(dst, (rest..., ik′), src, (rest..., ik), data, (ik′, ik))
    else
        # (left, d, right) -> (d, left, right), contract, and back
        GC.@preserve dst src work begin
            d_, s_, w_ = length(dst) < _THREADED_MIN ? (nothing, nothing, nothing) :
                         (_host_alias(dst), _host_alias(src), _host_alias(work))
            if d_ === nothing || s_ === nothing || w_ === nothing
                permutedims!(reshape(dst, d, left, right), reshape(src, left, d, right), (2, 1, 3))
                _contract!(work, (ik′, rest...), data, (ik′, ik), dst, (ik, rest...))
                permutedims!(reshape(dst, left, d, right), reshape(work, d, left, right), (2, 1, 3))
            else
                blk = rest[end]
                ITensors.itensor(d_, (ik, rest...)) .= ITensors.itensor(s_, (H.inds[1:k-1]..., ik, H.inds[k+1:end]..., blk))
                _contract!(w_, (ik′, rest...), data, (ik′, ik), d_, (ik, rest...))
                ITensors.itensor(d_, (H.inds[1:k-1]..., ik′, H.inds[k+1:end]..., blk)) .= ITensors.itensor(w_, (ik′, rest...))
            end
        end
    end
    return dst
end

# C = α A B + β C as an ITensor contraction, each array with its indices in storage order. β = 0 overwrites C whatever it
# held. The shape of a tensor is that of its indices, and the array may have another shape of the same length. Extensions add
# methods for storage on which the ITensors `mul!` does work that another call can save.
function _contract!(C::AbstractArray, Cinds, A::AbstractArray, Ainds, B::AbstractArray, Binds, α::Number=true, β::Number=false)
    T = eltype(C)
    mul!(ITensors.itensor(C, Cinds), ITensors.itensor(A, Ainds), ITensors.itensor(B, Binds), T(α), T(β))
    return C
end

# Y[p, r′, q] = α Σ_r M[r′, r] X[p, r, q] + β Y[p, r′, q], the product on one axis where it is. `p` is the length of all axes
# before it, and all axes after it make up q. M need not be square. The axis r may lie in two parts, the first of length `lead`,
# with an axis of length `gap` between them that M leaves alone. That one comes before r′ in the output, so X[p, lead, gap, rest, q]
# gives Y[p, gap, r′, q]. All indices are given, also those of length 1, so that their number is known when this is compiled.
function _contract_axis!(Y::AbstractArray, M::AbstractMatrix, X::AbstractArray, p::Int, α::Number=true, β::Number=false;
                         lead::Int=1, gap::Int=1)
    r′, r = size(M)
    Base.mightalias(Y, X) && throw(ArgumentError("_contract_axis!: Y must not alias X"))
    isempty(Y) && return Y
    i, l, g, j, j′, k = ITensors.Index.((p, lead, gap, r ÷ lead, r′, length(X) ÷ (p * gap * r)))      # `_contract!` throws where the lengths do not fit
    return _contract!(Y, (i, g, j′, k), M, (j′, l, j), X, (i, l, g, j, k), α, β)
end

# Below this many entries the permutes and the accumulation run as serial Base `permutedims!` and broadcasts (which
# allocate nothing); above it, as ITensor assignments, which NDTensors runs through Strided on Julia's threads (Base's
# forms run on one thread: 0.33 s a permute on a 2e8-entry state, most of a large root's apply). The ITensor forms
# allocate a few hundred bytes per thread in task metadata.
const _THREADED_MIN = 1 << 16

# `A` as a plain `Array` sharing its memory, or `nothing`. NDTensors permutes and broadcasts in place, threaded
# (Strided), only between `Array`s: a view or reshaped view is converted to a common storage type first, which copies
# the destination, so the result would land in a temporary. Contiguous host views (the active-column buffers and
# the solver's block views) are aliased with `unsafe_wrap`; the caller keeps the parent alive (`GC.@preserve`). Any
# other storage (a device array, a strided non-contiguous view) gets `nothing`, and the Base forms are used: on a
# device those are parallel already.
function _host_alias(A::AbstractArray)
    A isa Array && return A
    A isa StridedArray || return nothing
    p = pointer(A)
    p isa Ptr || return nothing
    strides(A) == Base.size_to_strides(1, size(A)...) || return nothing
    return unsafe_wrap(Array, p, size(A))
end

# Whether the contraction backend of this storage takes an axis in the middle of the state where it is, without a permute.
# For an output with the element type of the operator, `mul!` then runs `_add_term!` in place of `_accumulate_term!`.
# Extensions add methods for such storage.
_contracts_in_place(::AbstractArray) = false

# Y .+= coeff * (⊗ factors) X where every axis is contracted in place. A contraction can add to its output, so the last dense
# factor goes into Y with the coefficient, and the factors before it take turns in the scratch arrays. Factors on different
# axes commute, so the others may all come first. A term without a dense factor is added from scratch.
function _add_term!(Y::AbstractArray, term::_OperatorTerm, X::AbstractArray, H::KronFreeOperator)
    into = findlast(f -> f[2] isa DenseOp, term.factors)
    src, n = X, 0
    for (i, (a, op, data)) in enumerate(term.factors)
        i == into && continue
        n += 1
        dst = _buffer!(H, isodd(n) ? 1 : 2, size(X))
        op isa DenseOp ? _contract_axis!(dst, data, src, _axis_layout(src, a)[1]) : _apply_factor!(dst, op, data, src, a)
        src = dst
    end
    if into === nothing
        _flat(Y) .+= term.coeff .* _flat(src)
    else
        a, _, data = term.factors[into]
        _contract_axis!(Y, data, src, _axis_layout(src, a)[1], term.coeff, true)
    end
    return Y
end

# Y .+= coeff * (⊗ factors) X, chaining factor applications through the two buffers.
# `other` is free scratch for a dense factor: b2 for the first factor, then the consumed src.
function _accumulate_term!(Y::AbstractArray, term::_OperatorTerm, X::AbstractArray, b1::AbstractArray, b2::AbstractArray,
                           H::KronFreeOperator)
    src = X
    dst, other = b1, b2
    for (a, op, data) in term.factors
        if op isa DenseOp
            _apply_dense!(dst, data, src, a, H, other)
        else
            _apply_factor!(dst, op, data, src, a)
        end
        src = dst
        dst, other = other, dst
    end
    GC.@preserve Y src begin
        Y_, s_ = length(Y) < _THREADED_MIN ? (nothing, nothing) : (_host_alias(Y), _host_alias(src))
        if Y_ === nothing || s_ === nothing
            _flat(Y) .+= term.coeff .* _flat(src)
        else
            is = (H.inds..., _block_index(H, size(Y, ndims(Y))))
            ITensors.itensor(Y_, is) .+= term.coeff .* ITensors.itensor(s_, is)
        end
    end
    return Y
end

# ---------------------------------------------------------------------------------------------
# Fused global bands. When no kept term has a dense factor, the whole operator is a banded matrix
# in the flat index, with one band per distinct global offset `Σ_k off_k stride_k`. The bands are
# built from the terms (no sparse assembly) and applied by one kernel that reads each block entry
# once per band from cache and writes the result once, instead of a kernel and a state-sized
# accumulation per factor.

# Above this many global bands the fused form is not built and the factored application is kept.
const _MAX_FUSED_BANDS = 64
# Block columns each kernel thread sweeps, reusing its row's band weights from registers.
const _BAND_COLUMNS = 16

# The bands of one factor on its own axis as `(offset, weights)`, weights zero where the source
# index falls outside the axis, or `nothing` for a dense factor.
_axis_bands(op::DiagonalOp) = [(0, Vector(op.d))]
_axis_bands(op::BandedOp) = [(o, [1 <= i + o <= op.n ? w[i] : zero(eltype(w)) for i in 1:op.n])
                             for (o, w) in zip(op.offsets, op.weights)]
_axis_bands(op::ShiftOp) = [(-op.s, [1 <= i - op.s <= op.n ? op.factor : zero(op.factor) for i in 1:op.n])]
_axis_bands(::DenseOp) = nothing

"""
    _fused_bands(on, dims, D, terms) -> (; offsets, W) or nothing

The operator `Diagonal(D) + Σ_t c_t ⊗_k A_{t,k}` as global bands, `(H x)[i] = Σ_b W[i, b] x[i + offsets[b]]`
with the flat index `i` taken axis 1 fastest. `offsets` is a sorted tuple and `W` (n × nbands) is stored as
`on`, zero wherever a source index leaves its axis. Returns `nothing` when a term has a dense factor or the
bands number more than `_MAX_FUSED_BANDS`.
"""
function _fused_bands(on, dims::AbstractVector{Int}, D::AbstractVector{T}, terms) where {T}
    # Decide from the offsets alone before allocating anything state-sized.
    any(t -> any(f -> f[2] isa DenseOp, t.factors), terms) && return nothing
    N = length(dims)
    strides = cumprod([1; dims[1:end-1]])
    _offsets(op::DiagonalOp) = [0]
    _offsets(op::BandedOp) = op.offsets
    _offsets(op::ShiftOp) = [-op.s]
    seen = Set(0)
    for t in terms
        prod((length(_offsets(op)) for (_, op, _) in t.factors); init=1) > 4 * _MAX_FUSED_BANDS && return nothing
        for combo in Iterators.product((_offsets(op) .* strides[a] for (a, op, _) in t.factors)...)
            push!(seen, sum(combo; init=0))
        end
        length(seen) > _MAX_FUSED_BANDS && return nothing
    end
    bands = Dict{Int,Array{T,N}}(0 => copy(reshape(D, dims...)))
    for t in terms
        per = [[(o * strides[a], reshape(w, ntuple(i -> i == a ? dims[a] : 1, N))) for (o, w) in _axis_bands(op)]
               for (a, op, _) in t.factors]
        for combo in Iterators.product(per...)
            acc = get!(() -> zeros(T, dims...), bands, sum(first, combo; init=0))
            acc .+= t.coeff .* broadcast(*, map(last, combo)...)
        end
    end
    offsets = sort!(collect(keys(bands)))
    W = Matrix{T}(undef, prod(dims), length(offsets))
    for (b, o) in enumerate(offsets)
        W[:, b] .= vec(bands[o])
    end
    return (offsets=Tuple(offsets), W=adapt(on, W))
end

# acc + Σ_b w[b] X[js[b], c] as straight-line code, b = 1 first. A loop over the bands is unrolled only at the
# compiler's discretion, and once it is not the row's weights go to the stack, about 5 times slower on an A4500.
# A branch in the loop stopped the unrolling from 11 bands (real) or at any count (complex), and the branch-free
# loop still stopped at some counts from 22 bands.
@generated function _band_sum(acc, w::NTuple{N,Any}, X, js::NTuple{N,Any}, c) where {N}
    ex = :acc
    for b in 1:N
        ex = :(muladd(w[$b], X[js[$b], c], $ex))
    end
    return Expr(:block, Expr(:meta, :inline), :(@inbounds $ex))
end

# Y[i, c] = Σ_b W[i, b] X[i + offsets[b], c] for the `cc` columns of chunk `g`, the row's weights held in registers.
# The source rows are clamped into the vector, not tested, since W is zero wherever a source leaves its axis.
@kernel function _bands_kernel!(Y, @Const(X), @Const(W), offsets, cc)
    i, g = @index(Global, NTuple)
    n = size(Y, 1)
    w = ntuple(b -> @inbounds(W[i, b]), Val(length(offsets)))
    js = ntuple(b -> clamp(i + offsets[b], 1, n), Val(length(offsets)))
    c0 = (g - 1) * cc
    @inbounds for c in c0+1:min(c0 + cc, size(Y, 2))
        Y[i, c] = _band_sum(zero(eltype(Y)), w, X, js, c)
    end
end

# The Chebyshev step fused into the band kernel, C[i, c] = α Σ_b W[i, b] B[i + o_b, c] − β B[i, c] − A[i, c],
# so B, A and C are each read or written once per step instead of twice.
@kernel function _bands_cheb_kernel!(C, @Const(B), @Const(A), @Const(W), offsets, cc, α, β)
    i, g = @index(Global, NTuple)
    n = size(C, 1)
    w = ntuple(b -> @inbounds(W[i, b]), Val(length(offsets)))
    js = ntuple(b -> clamp(i + offsets[b], 1, n), Val(length(offsets)))   # clamped as in `_bands_kernel!`
    c0 = (g - 1) * cc
    @inbounds for c in c0+1:min(c0 + cc, size(C, 2))
        acc = _band_sum(zero(eltype(C)), w, B, js, c)
        C[i, c] = muladd(α, acc, -muladd(β, B[i, c], A[i, c]))
    end
end

# Most threads the host band loop uses. The loop is memory-bound, and on the 8-core benchmark desktop the
# fused Chebyshev filter ran 21.6, 12.2, 8.7 and 8.1 s on 1, 2, 4 and 8 threads, so threads past 4 add
# little there and are better left to other nodes.
const _HOST_BAND_THREADS = 4

# Host band loop over rows `rows` of columns `cols`: Y = Σ_b W[:, b] X[· + o_b], or with `A` given the fused
# Chebyshev step Y = α Σ_b W[:, b] X[· + o_b] − β X − A. Rows whose sources can leave the vector are
# bounds-checked, the interior ones are not and vectorize.
function _host_bands_range!(Y, X, W, offsets::NTuple{NB,Int}, α, β, A, rows, cols) where {NB}
    n = size(X, 1)
    lo = max(first(rows), 1 - minimum(offsets; init=0))       # with no bands every row is interior and gets zero
    hi = min(last(rows), n - maximum(offsets; init=0))
    @inbounds for c in cols
        for i in Iterators.flatten((first(rows):min(lo - 1, last(rows)), max(hi + 1, lo, first(rows)):last(rows)))
            acc = zero(eltype(Y))
            for b in 1:NB
                j = i + offsets[b]
                1 <= j <= n && (acc += W[i, b] * X[j, c])
            end
            Y[i, c] = A === nothing ? acc : α * acc - β * X[i, c] - A[i, c]
        end
        if A === nothing
            @simd for i in lo:hi
                acc = zero(eltype(Y))
                for b in 1:NB
                    acc += W[i, b] * X[i + offsets[b], c]
                end
                Y[i, c] = acc
            end
        else
            @simd for i in lo:hi
                acc = zero(eltype(Y))
                for b in 1:NB
                    acc += W[i, b] * X[i + offsets[b], c]
                end
                Y[i, c] = α * acc - β * X[i, c] - A[i, c]
            end
        end
    end
    return Y
end

# The host band loop on up to `_HOST_BAND_THREADS` tasks, split over columns (each task streams whole
# contiguous columns) or over rows when there are fewer columns than tasks.
function _host_bands!(Y, X, W, offsets, α, β, A)
    n, nc = size(X)
    nt = min(Threads.nthreads(), _HOST_BAND_THREADS)
    if nt == 1 || n * nc < 4096
        return _host_bands_range!(Y, X, W, offsets, α, β, A, 1:n, 1:nc)
    end
    if nc >= nt
        chunks = [(1:n, r) for r in Iterators.partition(1:nc, cld(nc, nt))]
    else
        chunks = [(r, 1:nc) for r in Iterators.partition(1:n, cld(n, nt))]
    end
    @sync for (rows, cols) in chunks
        Threads.@spawn _host_bands_range!(Y, X, W, offsets, α, β, A, rows, cols)
    end
    return Y
end

function _apply_bands!(y::AbstractVecOrMat, bands, x::AbstractVecOrMat)
    isempty(y) && return y
    n = size(x, 1)
    Y, X = reshape(y, n, :), reshape(x, n, :)
    backend = get_backend(y)
    if backend isa KernelAbstractions.CPU
        _host_bands!(Y, X, bands.W, bands.offsets, false, false, nothing)
        return y
    end
    _bands_kernel!(backend, (256, 1))(Y, X, bands.W, bands.offsets, _BAND_COLUMNS;
                                      ndrange=(n, cld(size(X, 2), _BAND_COLUMNS)))
    KernelAbstractions.synchronize(backend)
    return y
end

# The fused Chebyshev step on the bands, on the host loop or the device kernel.
function _cheb_bands!(C::AbstractMatrix, bands, B::AbstractMatrix, A::AbstractMatrix, α, β)
    isempty(C) && return C
    backend = get_backend(C)
    T = eltype(C)
    if backend isa KernelAbstractions.CPU
        return _host_bands!(C, B, bands.W, bands.offsets, T(α), T(β), A)
    end
    _bands_cheb_kernel!(backend, (256, 1))(C, B, A, bands.W, bands.offsets, _BAND_COLUMNS, T(α), T(β);
                                           ndrange=(size(C, 1), cld(size(C, 2), _BAND_COLUMNS)))
    KernelAbstractions.synchronize(backend)
    return C
end

# `mul!` for a real operator and complex vectors: `H` applied to `real(x)` and `imag(x)` through real
# temporaries (allocating). A convenience path that solvers never take; they carry vectors of `eltype(H)`.
function _mul_real_operator!(y::AbstractVecOrMat, H::KronFreeOperator, x::AbstractVecOrMat)
    _check_mul_args(y, H, x)
    xr = real.(x)
    yr = similar(xr)
    mul!(yr, H, xr)
    xr .= imag.(x)
    yi = similar(xr)
    mul!(yi, H, xr)
    y .= complex.(yr, yi)
    return y
end

function _check_mul_args(y, H::KronFreeOperator, x)
    size(x, 1) == prod(H.dims) || throw(DimensionMismatch("KronFreeOperator of size $(size(H)) applied to x with $(size(x, 1)) rows"))
    size(y) == size(x) || throw(DimensionMismatch("mul!: size(y) = $(size(y)) differs from size(x) = $(size(x))"))
    Base.mightalias(y, x) && throw(ArgumentError("mul!: y must not alias x"))
    return nothing
end

function LinearAlgebra.mul!(y::AbstractVecOrMat, H::KronFreeOperator, x::AbstractVecOrMat)
    eltype(H) <: Real && eltype(x) <: Complex && return _mul_real_operator!(y, H, x)
    _check_mul_args(y, H, x)
    H.bands === nothing || return _apply_bands!(y, H.bands, x)
    shape = (H.dims..., size(x, 2))
    X = reshape(x, shape)
    Y = reshape(y, shape)
    # Initialize with the fused diagonal on the concretely typed caller array. Writing
    # the dynamically ranked reshape can box every element for active-column views.
    y .= H.diag .* x
    if _contracts_in_place(y) && eltype(y) === eltype(H)
        foreach(term -> _add_term!(Y, term, X, H), H.terms)
        return y
    end
    b1, b2 = _buffer!(H, 1, shape), _buffer!(H, 2, shape)
    for term in H.terms
        _accumulate_term!(Y, term, X, b1, b2, H)
    end
    return y
end

Base.:*(H::KronFreeOperator, x::AbstractVecOrMat) =
    mul!(similar(H.diag, promote_type(eltype(H), eltype(x)), size(x)), H, x)

# D .+= coeff * ⊗_k diagonal(op_k) over a term's factors (ones on axes it does not touch), with D stored as `on`.
function _add_term_diagonal!(D::AbstractArray, coeff::Number, factors, on=Array)
    N = ndims(D)
    acc = fill!(similar(D, typeof(coeff), ntuple(_ -> 1, N)), coeff)
    for (a, op) in factors
        acc = acc .* reshape(adapt(on, diagonal(op)), ntuple(i -> i == a ? size(D, a) : 1, N))
    end
    D .+= acc
    return D
end

"""
    diagonal(H::KronFreeOperator) -> Vector

`H.diag + Σ_t c_t ⊗_k diag(A_{t,k})` over the terms not fused into `H.diag` (ones on axes a
term does not touch), axis 1 fastest, returned on the host.
"""
diagonal(H::KronFreeOperator) = Array(_device_diagonal(H))

# The diagonal of H on `H.on`: the fused `H.diag` plus, for each term kept in the contraction
# sum, `coeff * ⊗_k diagonal(op_k)`, built by broadcasts on the device.
function _device_diagonal(H::KronFreeOperator)
    D = copy(reshape(H.diag, H.dims...))
    foreach(t -> _add_term_diagonal!(D, t.coeff, t.factors, H.on), H.terms)
    return vec(D)
end

"""
    _full_diagonal(H::KronFreeOperator)

The real diagonal of the Hermitian operator `H` (fused part plus the diagonals of the terms
kept in the contraction sum), as an array on `H.on`.
"""
_full_diagonal(H::KronFreeOperator) = real.(_device_diagonal(H))

# The number of block columns the scratch buffers currently hold.
_block_capacity(H::KronFreeOperator) = length(H.buf1) ÷ prod(H.dims)

"""
    with_block_capacity(H::KronFreeOperator, m::Integer) -> KronFreeOperator

The same operator, sharing `H`'s factor data, `diag`, terms, indices and memoized derived
quantities, with its own fresh scratch buffers reserved for blocks of `m` columns (scratch is
never shared with `H`).
"""
function with_block_capacity(H::KronFreeOperator, m::Integer)
    m >= 1 || throw(ArgumentError("with_block_capacity: m must be positive, got $m"))
    shape = (H.dims..., Int(m))
    return _share(H, _scratch(H.diag, shape)...)
end

"""
    with_shared_scratch(H::KronFreeOperator, S::KronFreeOperator) -> KronFreeOperator

The same operator as `H`, sharing its factor data, `diag`, terms, indices and memoized derived quantities, that applies
with the scratch buffers of `S`. `S` must have the dimensions, the element type and the storage of `H`. The two
operators must then never be applied at the same time. On a CUDA device the second buffer is shared only if `S` has made
it before, and otherwise each operator makes its own when an application needs it.
"""
function with_shared_scratch(H::KronFreeOperator, S::KronFreeOperator)
    S.dims == H.dims && typeof(S.buf1) == typeof(H.buf1) ||
        throw(ArgumentError("with_shared_scratch: the scratch of an operator on dims $(S.dims) with buffers " *
                            "$(typeof(S.buf1)) does not fit one on dims $(H.dims) with buffers $(typeof(H.buf1))"))
    return _share(H, S.buf1, S.buf2)
end

"""
    adjoint(H::KronFreeOperator) -> KronFreeOperator

The adjoint `H'` as an operator of its own, built from the terms of `H` with conjugated coefficients and adjointed
factors of every kind, the constant and the fused diagonal conjugated with them. It keeps the element type (a real
operator has a real adjoint), the storage `on`, the block capacity and the `hermitian` flag of `H`, and has scratch
of its own.
"""
Base.adjoint(H::KronFreeOperator) = _rebuild(H, adjoint, conj, eltype(H), "adjoint")

# Every product term of `H`, the kept ones and then those fused into `H.diag` (the constant has no factors).
_axis_terms(H::KronFreeOperator) =
    AxisTerm[[AxisTerm(t.coeff, Tuple{Int,LocalOp}[(a, op) for (a, op, _) in t.factors]) for t in H.terms]; H.diagterms]

# H rebuilt from its terms with each factor mapped by `fop` and each coefficient by `fc`, the constant and the fused
# diagonal mapped with them. It keeps the storage `on`, the block capacity and the `hermitian` flag of H, has scratch of
# its own and must come out with the element type T.
function _rebuild(H::KronFreeOperator, fop, fc, ::Type{T}, what) where {T}
    terms = AxisTerm[AxisTerm(fc(t.coeff), Tuple{Int,LocalOp}[(a, fop(op)) for (a, op) in t.factors])
                     for t in _axis_terms(H)]
    A = KronFreeOperator(H.dims, terms; constant=zero(T), block_capacity=max(_block_capacity(H), 1), on=H.on,
                         hermitian=H.hermitian)
    eltype(A) == T || error("$what of a KronFreeOperator{$(eltype(H))} came out as $(eltype(A)), not $T")
    return A
end

# H with every coefficient and factor in Float64 or ComplexF64 (a real number stays real). An operator in double
# precision already is returned as is. The fused diagonal is summed again in double precision.
_double(x::Real) = Float64(x)
_double(x::Complex) = ComplexF64(x)
function _in_double_precision(H::KronFreeOperator)
    eltype(H) in (Float64, ComplexF64) && return H
    return _rebuild(H, op -> _mapdata(_double, op), _double, typeof(_double(zero(eltype(H)))), "double precision")
end

const _MATRIX_BLOCK = 256

"""
    Matrix(H::KronFreeOperator) -> Matrix{eltype(H)}

The explicit `n × n` matrix, built by applying `H` to blocks of at most 256 identity columns,
so the peak memory beyond the result is a few `n × 256` blocks.
This works for host operators only. An operator stored on a device throws `ArgumentError`.
"""
function Base.Matrix(H::KronFreeOperator)
    H.diag isa Array || throw(ArgumentError("Matrix(H) is host-only, but H is stored as $(typeof(H.diag)); " *
                                            "build the operator with on=Array to form its matrix"))
    T, n = eltype(H), prod(H.dims)
    M = Matrix{T}(undef, n, n)
    for cols in Iterators.partition(1:n, _MATRIX_BLOCK)
        E = zeros(T, n, length(cols))
        E[diagind(E, 1 - first(cols))] .= 1               # columns `cols` of the identity
        M[:, cols] = H * E
    end
    return M
end

# ---------------------------------------------------------------------------------------------
# Derived quantities: computed when asked for, memoized on the operator in
# `Ref` fields that start empty, never built at construction. All are host data.

"""
    sparse(H::KronFreeOperator; maxnnz=10^8) -> SparseMatrixCSC

The sparse matrix of `H`, the Kronecker sum `Σ_t c_t ⊗_k A_{t,k}` of the terms kept in the
contraction sum (each factor's sparse matrix built from its data, identity on absent axes, axis 1
fastest, i.e. `kron(A_N, …, A_1)`) plus the fused diagonal `H.diag`, with exact zeros dropped.
Before anything is assembled, the nonzeros are estimated as `prod(dims)` (the diagonal) plus
`Σ_t Π_k nnz(A_{t,k}) · Π_{absent} d` over the terms with nonzero coefficient. An estimate above
`maxnnz` throws `ArgumentError`, so a branch with dense port factors cannot ask for it.
Memoized in `H.sparse`. The memo is a host matrix whatever `H.on` is, and a later call returns it
regardless of `maxnnz`.
"""
function SparseArrays.sparse(H::KronFreeOperator; maxnnz::Integer=10^8)
    H.sparse[] === nothing || return H.sparse[]
    T = eltype(H)
    n = prod(H.dims)
    local_ = [Dict(a => sparse(op) for (a, op, _) in t.factors) for t in H.terms]
    estimate = Int128(n)
    for (t, ops) in zip(H.terms, local_)
        iszero(t.coeff) && continue
        estimate += prod((haskey(ops, a) ? Int128(nnz(ops[a])) : Int128(d) for (a, d) in enumerate(H.dims)); init=Int128(1))
    end
    estimate > maxnnz &&
        throw(ArgumentError("sparse(H): an estimated $estimate nonzeros exceed the cap maxnnz = $maxnnz; " *
                            "raise maxnnz to assemble it anyway"))
    rows, cols, vals = collect(1:n), collect(1:n), Vector{T}(Array(H.diag))
    for (t, ops) in zip(H.terms, local_)
        iszero(t.coeff) && continue
        M = sparse(fill(one(T), 1, 1))
        for (a, d) in enumerate(H.dims)                          # kron(A_N, …, A_1): axis 1 fastest
            M = kron(haskey(ops, a) ? ops[a] : sparse(one(T) * I, d, d), M)
        end
        i, j, v = findnz(M)
        append!(rows, i); append!(cols, j); append!(vals, t.coeff .* v)
    end
    S = dropzeros!(sparse(rows, cols, vals, n, n))
    H.sparse[] = S
    return S
end

"""
    gershgorin_bound(H::KronFreeOperator) -> real(eltype(H))

A rigorous upper bound on the largest eigenvalue of the Hermitian operator `H`,
`maximum(real(H.diag)) + Σ_t |c_t| Π_k infnorm(A_{t,k})` over the terms kept in the contraction sum
(plus `maximum(abs ∘ imag, H.diag)`, zero for a Hermitian fused diagonal).
It holds because `H − Re(diag)` is Hermitian, so its 2-norm is at most its ∞-norm, and the ∞-norm
of a Kronecker product is the product of the factors' ∞-norms. Memoized in `H.gershgorin`.
"""
function gershgorin_bound(H::KronFreeOperator)
    H.gershgorin[] === nothing || return H.gershgorin[]
    R = real(eltype(H))
    off = sum((abs(t.coeff) * prod((infnorm(op) for (_, op, _) in t.factors); init=one(R)) for t in H.terms); init=zero(R))
    b = maximum(real, H.diag) + maximum(x -> abs(imag(x)), H.diag) + off
    H.gershgorin[] = b
    return b
end

"""
    separable_eigenbases(H::KronFreeOperator) -> (; U, λ)

Per axis `k`, the eigendecomposition `U[k] * Diagonal(λ[k]) * U[k]'` of the `d_k × d_k` sum of
every term with exactly one factor, on axis `k` (`c_t · dense(A)`, terms fused into the diagonal
included). The constant `H` was built with is added to axis 1. Terms on two or more axes, diagonal or
not, are coupling and are ignored. An axis whose single-axis sum is diagonal (in particular one with
no single-axis term) keeps the identity as `U[k]` and the diagonal, unsorted, as `λ[k]`. Otherwise
`λ[k]` is ascending from `eigen!`. A single-axis sum that is not Hermitian to round-off means `H` is
not Hermitian and throws `ArgumentError`. Memoized in `H.separable`, as host data.
"""
function separable_eigenbases(H::KronFreeOperator)
    H.separable[] === nothing || return H.separable[]
    T = eltype(H)
    A = [zeros(T, d, d) for d in H.dims]
    for t in _axis_terms(H)
        if length(t.factors) == 1
            a, op = only(t.factors)
            A[a] .+= t.coeff .* dense(op)
        elseif isempty(t.factors)                                # the constant
            A[1] .+= t.coeff .* Matrix{T}(I, H.dims[1], H.dims[1])
        end
    end
    U = Matrix{T}[]
    λ = Vector{real(T)}[]
    for (k, M) in enumerate(A)
        asym, nrm = norm(M - M'), norm(M)
        asym <= sqrt(eps(real(T))) * nrm ||
            throw(ArgumentError("separable_eigenbases: the single-axis terms on axis $k sum to a non-Hermitian " *
                                "matrix (‖M − M'‖ = $asym, ‖M‖ = $nrm), so the operator is not Hermitian"))
        if isdiag(M)
            push!(U, Matrix{T}(I, size(M)...))
            push!(λ, real(diag(M)))
        else
            F = eigen!(Hermitian((M + M') / 2))
            push!(U, F.vectors)
            push!(λ, F.values)
        end
    end
    sep = (U=U, λ=λ)
    H.separable[] = sep
    return sep
end

"""
    product_seed(H::KronFreeOperator, k::Integer, on=Array) -> Matrix

`k` orthonormal product states of size `(prod(dims), k)`, stored as `on` (the host by default). They are the
columns `⊗_a U_a[:, i_a]` (axis 1 fastest) of `separable_eigenbases(H)` with the `k` smallest summed energies
`Σ_a λ_a[i_a]` (`partialsortperm` over the length-`prod(dims)` Kronecker sum of the `λ_a`, which is
smaller than the result). The block is built on `on` from the chosen per-axis eigenvectors with one broadcast per
axis, so on a device its entries are never held or moved on the host, except in the case below.
When every `U_a` is the identity (a branch, whose axes are already eigenbases) the columns are the
unit vectors of the `k` smallest entries of the real part of `diagonal(H)`.
"""
function product_seed(H::KronFreeOperator, k::Integer, on=Array)
    n = prod(H.dims)
    1 <= k <= n || throw(ArgumentError("product_seed: k must lie in 1:$n (the operator's dimension), got $k"))
    sep = separable_eigenbases(H)
    if all(U -> U == I, sep.U)
        X = zeros(eltype(H), n, k)
        for (j, i) in enumerate(partialsortperm(Array(_full_diagonal(H)), 1:k))
            X[i, j] = 1
        end
        return adapt(on, X)
    end
    sums = sep.λ[1]
    for a in 2:length(H.dims)
        sums = vec(sums .+ transpose(sep.λ[a]))                   # axis 1 fastest
    end
    states = CartesianIndices(Tuple(H.dims))[partialsortperm(sums, 1:k)]
    X = adapt(on, sep.U[1][:, getindex.(states, 1)])
    for a in 2:length(H.dims)
        Ua = adapt(on, sep.U[a][:, getindex.(states, a)])
        X = reshape(reshape(X, :, 1, k) .* reshape(Ua, 1, :, k), :, k)
    end
    return X
end

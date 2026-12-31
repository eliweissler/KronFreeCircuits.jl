# cuTENSOR plans kept between the contractions of `_contract!`.
#
# The `mul!` of cuTENSOR.jl 6 makes a plan and destroys it in every call. That takes 17 to 80 us on top of the launch
# (A4500), also when the library finds the contraction in a cache of its own. The first plan of a contraction in a
# session can take far longer. With `JIT_MODE_DEFAULT` the library then compiles a kernel for some contractions, which
# took 2.3 to 4.5 s on that card. A solver repeats a few contractions thousands of times, so their plans are kept here.
# This file can go once cuTENSOR.jl keeps plans itself. Its release notes will say so, and the ITensors method of
# `_contract!` then takes as long as the one below.

const _MAX_KEPT_PLANS = 64      # for each task, as many as the library has in its cache

struct _KeptPlan
    key::Any
    plan::cuTENSOR.CuTensorPlan
end

# The plans that this task made with its cuTENSOR handle `h`, the least recently used first. No two tasks share a
# handle. A task gets another one in another context and after `CUDA.reclaim()`, and the plans of the one before are
# then left to the garbage collector. The entry has the handle too, since that is how a new one is noticed.
function _kept_plans(h)
    entry = get(task_local_storage(), :KronFreeCircuits_kept_plans, nothing)
    if entry === nothing || entry[1] !== h
        entry = task_local_storage(:KronFreeCircuits_kept_plans, (h, _KeptPlan[]))
    end
    return entry[2]::Vector{_KeptPlan}
end

# An array for the planner, that may start at any element. A `CuArray` promises to start at a multiple of 128 bytes, and a
# view of some columns of a block does not. Without the promise the kernels of the library are as fast (A4500).
struct _AnyStart{T,N,P<:AbstractArray{T,N}} <: AbstractArray{T,N}
    parent::P
end
Base.size(A::_AnyStart) = size(A.parent)
cuTENSOR.CuTensorDescriptor(A::_AnyStart{T}) where {T} =
    cuTENSOR.CuTensorDescriptor(collect(Int64, size(A)), collect(Int64, strides(A.parent)), T, UInt32(sizeof(T)))

# C = α A B + β C with a kept plan and tuples of labels. The key has everything that `plan_contraction` reads from its
# arguments. It also has the stream, because cuTENSOR does not say that one plan may run on two streams at once. α and β are
# arguments of the contraction and not of the plan, and the library documents that β = 0 ignores NaN in C.
# The workspace is the smallest one that the library works with. On an RTX A4500 a product of a block of 56 columns then peaks
# at 1.1 to 1.2 blocks above its input and output, and at 3 with the default of the library. A solve takes 1 to 2 percent
# more time than with the default.
function _contract_kept!(C::AbstractArray{T}, Clabels, A::AbstractArray{T}, Alabels, B::AbstractArray{T}, Blabels,
                         α::Number=true, β::Number=false;
                         jit=cuTENSOR.JIT_MODE_DEFAULT, workspace=cuTENSOR.WORKSPACE_MIN) where {T}
    h = cuTENSOR.handle()
    plans = _kept_plans(h)
    key = (stream(), T, jit, workspace,
           size(C), strides(C), Clabels, size(A), strides(A), Alabels, size(B), strides(B), Blabels)
    i = findfirst(p -> p.key === key, plans)
    if i === nothing
        id = cuTENSOR.OP_IDENTITY
        plan = cuTENSOR.plan_contraction(_AnyStart(A), collect(Alabels), id, _AnyStart(B), collect(Blabels), id,
                                         _AnyStart(C), collect(Clabels), id, id; jit, workspace)
        CUDA.unsafe_free!(plan.workspace)
        length(plans) < _MAX_KEPT_PLANS || CUDA.unsafe_free!(popfirst!(plans).plan)
        push!(plans, _KeptPlan(key, plan))
    else
        push!(plans, popat!(plans, i))
        plan = plans[end].plan
    end
    # The workspace is there for this call only. Its allocation may reclaim memory, after which `cuTENSOR.handle()` is
    # another handle than the one of the plan.
    buffer = similar(plan.workspace)
    cuTENSOR.cutensorContract(h, plan, Ref(T(α)), A, B, Ref(T(β)), C, C, buffer, sizeof(buffer), stream())
    CUDA.unsafe_free!(buffer)
    return nothing
end

# The same arrays, shapes and labels as the ITensors `mul!` hands to cuTENSOR. The ITensors method still does the
# contractions of arrays with different element types, which are converted first, and those that cuTENSOR refuses. After an
# error with β ≠ 0 the output may hold a part of the sum, so only the status "not supported" goes on to ITensors then.
function _contract!(C::CuArray{T}, Cinds, A::CuArray{T}, Ainds, B::CuArray{T}, Binds,
                    α::Number=true, β::Number=false) where {T<:CUDA.CUBLAS.CublasFloat}
    Clabels, Alabels, Blabels = ITensors.compute_contraction_labels(Cinds, Ainds, Binds)
    shaped(X, inds) = reshape(X, ITensors.dim.(inds))
    try
        _contract_kept!(shaped(C, Cinds), Clabels, shaped(A, Ainds), Alabels, shaped(B, Binds), Blabels, α, β)
        return C
    catch e
        e isa cuTENSOR.CUTENSORError && (iszero(β) || e.code == cuTENSOR.CUTENSOR_STATUS_NOT_SUPPORTED) || rethrow()
    end
    return @invoke _contract!(C::AbstractArray, Cinds, A::AbstractArray, Ainds, B::AbstractArray, Binds, α::Number, β::Number)
end

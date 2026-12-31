# The core `mul!` of a KronFreeOperator inside the bare Liouvillian, piece by piece, against
# direct BLAS/cuBLAS calls and a prototype fiber kernel, on the operators of a model.
#   julia --project=test/quantumtoolbox -t 8 bench/master_equation/profile/core.jl --inputs DIR [--model p24|g40|g3x10]
#         [--devices cpu,gpu]
# Every figure is the median of the stated number of calls, the GPU synchronized after each call (CUDA.@sync).
include(joinpath(@__DIR__, "models.jl"))
using KronFreeCircuits.KernelAbstractions
const KA = KronFreeCircuits.KernelAbstractions; using .KA: @kernel, @index, @Const

function args()
    o = Dict("inputs" => "", "model" => "p24", "devices" => "cpu,gpu", "budget" => "1.0")
    i = 1
    while i <= length(ARGS)
        o[ARGS[i][3:end]] = ARGS[i+1]; i += 2
    end
    return o
end

# ---- a prototype fiber kernel, Y = M along axis k of X, one work item per fiber of length d (Val), the fiber held in
# registers and M read from global memory (cached). `stride` is the stride of axis k, d its length.
@kernel function fiber_kernel!(Y, @Const(X), @Const(M), stride::Int, ::Val{d}) where {d}
    t = @index(Global, Linear)
    t0 = t - 1
    l = t0 % stride
    r = t0 ÷ stride
    base = l + r * stride * d
    x = ntuple(j -> @inbounds(X[base+(j-1)*stride+1]), Val(d))
    for i in 1:d
        acc = sum(ntuple(j -> @inbounds(M[i, j]) * x[j], Val(d)))
        @inbounds Y[base+(i-1)*stride+1] = acc
    end
end
function fiber!(Y, M, X, stride, d)
    be = KA.get_backend(Y)
    nfib = length(X) ÷ d
    fiber_kernel!(be, 256)(Y, X, M, stride, Val(d); ndrange=nfib)
    return Y
end

# The same with a complex M given as its real and imaginary parts, two real matrices (real loads only).
@kernel function fiber2_kernel!(Y, @Const(X), @Const(Mr), @Const(Mi), stride::Int, ::Val{d}) where {d}
    t = @index(Global, Linear)
    t0 = t - 1
    l = t0 % stride
    r = t0 ÷ stride
    base = l + r * stride * d
    x = ntuple(j -> @inbounds(X[base+(j-1)*stride+1]), Val(d))
    for i in 1:d
        acc = sum(ntuple(j -> complex(@inbounds(Mr[i, j]), @inbounds(Mi[i, j])) * x[j], Val(d)))
        @inbounds Y[base+(i-1)*stride+1] = acc
    end
end
function fiber2!(Y, Mr, Mi, X, stride, d)
    fiber2_kernel!(KA.get_backend(Y), 256)(Y, X, Mr, Mi, stride, Val(d); ndrange=length(X) ÷ d)
    return Y
end

# The term data of a KronFreeOperator on `on`, the diagonal and, per kept term, (coeff, [(axis, matrix)]).
termdata(H) = (H.diag, [(t.coeff, [(a, data) for (a, op, data) in t.factors]) for t in H.terms])

function run(io, m, dev; budget)
    gpu = dev == "gpu"
    on = gpu ? CuArray : Array
    BLAS.set_num_threads(gpu ? 1 : 8)
    node = m.sys.root.node
    H = KF._on_storage(KF.operator(m.sys, node), on)
    dims = H.dims; N = prod(dims); nax = length(dims)
    H = KF.with_block_capacity(H, N)
    P = KF.with_block_capacity(KF._on_storage(KF.port_operator(m.sys, first(first(m.drives)), node), on), N)
    ρ = on(density(N)); Y = similar(ρ); Y2 = similar(ρ); B1 = similar(ρ); B2 = similar(ρ)
    tag = "$(m.n) $dev"
    T = eltype(H)
    println(io, "== core of $tag: N = $N, H0 eltype $T, terms $(length(H.terms)) factors ",
            [[a for (a, _, _) in t.factors] for t in H.terms], ", port factors ", [[a for (a, _, _) in t.factors] for t in P.terms])
    tmx(f; b=budget) = tm(f; gpu, budget=b)
    # the whole products
    r_h = tmx(() -> mul!(Y, H, ρ)); row(io, "$tag  mul!(Y, H0, ρ) whole", r_h)
    mul!(Y, H, ρ)
    println(io, rpad("$tag  host bytes allocated by mul!(Y, H0, ρ)", 58), gpu ? @allocated(CUDA.@sync mul!(Y, H, ρ)) : @allocated(mul!(Y, H, ρ)))
    row(io, "$tag  mul!(Y, port, ρ) whole", tmx(() -> mul!(Y, P, ρ)))
    # the pieces of mul!(Y, H0, ρ), each alone
    shape = (dims..., N)
    X4 = reshape(ρ, shape); Y4 = reshape(Y, shape); b1 = reshape(B1, shape); b2 = reshape(B2, shape)
    row(io, "$tag    diagonal pass y .= diag .* x", tmx(() -> (Y .= H.diag .* ρ)))
    for (k, t) in enumerate(H.terms)
        src = X4; dst, other = b1, b2
        for (i, (a, op, data)) in enumerate(t.factors)
            s, d_, o_ = src, dst, other; left = KF._axis_layout(s, a)[1]
            contract() = !KF._contracts_in_place(d_) ? KF._apply_dense!(d_, data, s, a, H, o_) :
                         i < length(t.factors) ? KF._contract_axis!(d_, data, s, left) :
                         KF._contract_axis!(Y4, data, s, left, t.coeff, true)      # the last factor adds into Y
            row(io, "$tag    term $k factor on axis $a (ITensors)", tmx(contract))
            contract()
            src = dst; dst, other = other, dst
        end
        s = src
        KF._contracts_in_place(Y4) || row(io, "$tag    term $k accumulate Y .+= c .* src", tmx(() -> (Y4 .+= t.coeff .* s)))
    end
    # direct alternatives for each axis of a d×d complex factor M
    for (a, op, data) in first(H.terms).factors
        M = data; d = dims[a]; left = prod(dims[1:a-1]); right = N * prod(dims[a+1:end])
        if a == 1
            row(io, "$tag    axis 1 direct gemm (d × d)(d × $(right))",
                tmx(() -> mul!(reshape(B1, d, right), M, reshape(ρ, d, right))))
        else
            Xr = reshape(ρ, left, d, right); Br = reshape(B1, d, left, right); Cr = reshape(B2, d, left, right)
            row(io, "$tag    axis $a permutedims! alone (Base)", tmx(() -> permutedims!(Br, Xr, (2, 1, 3))))
            row(io, "$tag    axis $a gemm after permute (d × d)(d × $(left * right))",
                tmx(() -> mul!(reshape(B2, d, left * right), M, reshape(B1, d, left * right))))
            if gpu
                # strided batched: for each r, B[:, :, r] = X[:, :, r] * Mᵀ (left × d)(d × d), no permute
                Mt = copy(transpose(M))
                row(io, "$tag    axis $a strided batched gemm, $(right) × ($(left) × $d)($d × $d)",
                    tmx(() -> CUBLAS.gemm_strided_batched!('N', 'N', one(T), reshape(ρ, left, d, right),
                                                           reshape(Mt, d, d, 1), zero(T), reshape(B1, left, d, right))))
            else
                row(io, "$tag    axis $a loop of $(right) small gemms (_dense_axis!)",
                    tmx(() -> KF._dense_axis!(reshape(B1, left, d, right), Array(M), reshape(ρ, left, d, right), 2)))
            end
            if a == nax
                # the Hermitian trick: (I ⊗ M) ρ = [ρ (I ⊗ M)]† for Hermitian ρ and M, one right gemm on the column axis
                row(io, "$tag    axis $a as right gemm on the last column axis ($(N * left) × $d)($d × $d)",
                    tmx(() -> mul!(reshape(B1, N * left, d), reshape(ρ, N * left, d), M)))
            end
        end
        if gpu
            stride = left
            fiber!(B1, M, ρ, stride, d); ref = similar(B1)
            if a == 1
                mul!(reshape(ref, d, right), M, reshape(ρ, d, right))
            else
                permutedims!(reshape(B2, d, left, right), reshape(ρ, left, d, right), (2, 1, 3))
                mul!(reshape(ref, d, left * right), M, reshape(B2, d, left * right))
                permutedims!(reshape(B2, left, d, right), reshape(ref, d, left, right), (2, 1, 3)); ref .= B2
            end
            err = maximum(abs, Array(B1) - Array(ref)) / maximum(abs, Array(ref))
            row(io, "$tag    axis $a prototype fiber kernel, complex M (rel err $(round(err; sigdigits=2)))",
                tmx(() -> fiber!(B1, M, ρ, stride, d)))
            Mr = on(real.(Array(M))); Mi = on(imag.(Array(M)))
            row(io, "$tag    axis $a prototype fiber kernel, real M on complex ρ", tmx(() -> fiber!(B1, Mr, ρ, stride, d)))
            fiber2!(B2, Mr, Mi, ρ, stride, d)
            err2 = maximum(abs, Array(B2) - Array(ref)) / maximum(abs, Array(ref))
            row(io, "$tag    axis $a fiber kernel, complex M as Re and Im (rel err $(round(err2; sigdigits=2)))",
                tmx(() -> fiber2!(B2, Mr, Mi, ρ, stride, d)))
        end
    end
    # a real factor on the packed block [Re ρ | Im ρ] (N × 2N), axis 1, the route of a real operator
    let (a, op, data) = first(first(H.terms).factors), d = dims[1]
        Mr = on(real.(Array(data)))
        xr = on(zeros(N, 2N)); yr = similar(xr)
        row(io, "$tag    axis 1 real gemm on the packed block (d × d)(d × $(2N * N ÷ d))",
            tmx(() -> mul!(reshape(yr, d, :), Mr, reshape(xr, d, :))))
        if gpu
            row(io, "$tag    axis 1 fiber kernel, real M on the packed block", tmx(() -> fiber!(yr, Mr, xr, 1, d)))
            row(io, "$tag    axis 2 fiber kernel, real M on the packed block", tmx(() -> fiber!(yr, Mr, xr, dims[1], dims[2])))
        end
    end
    # memory floors
    row(io, "$tag  floor: copyto! of one N×N complex array", tmx(() -> copyto!(B1, ρ)))
    row(io, "$tag  floor: B1 .= B1 .+ c .* ρ (read 2, write 1)", tmx(() -> (B1 .= B1 .+ 2.0im .* ρ)))
    # a dense N×N product, for scale
    if N <= 1600
        Hd = on(Matrix{T}(Matrix(KF._on_storage(H, Array))))
        row(io, "$tag  for scale: dense (N × N)(N × N) product", tmx(() -> mul!(Y2, Hd, ρ); b=budget / 2))
    end
    flush(io)
end

function main()
    o = args()
    C = deserialize(joinpath(o["inputs"], "cz_inputs.jls"))
    name = o["model"]
    m = name == "p24" ? packet(C, 24) : name == "g40" ? given_model([40, 40]) : name == "g3x10" ? given_model([10, 10, 10]) :
        name == "g12x30" ? given_model([12, 30]) : error(name)
    println("core.jl  $(Threads.nthreads()) Julia threads, ", CUDA.functional() ? CUDA.name(CUDA.device()) : "no GPU", ", ",
            Sys.cpu_info()[1].model, ", BLAS ", BLAS.get_config())
    for dev in split(o["devices"], ",")
        run(stdout, m, dev; budget=parse(Float64, o["budget"]))
    end
end
main()

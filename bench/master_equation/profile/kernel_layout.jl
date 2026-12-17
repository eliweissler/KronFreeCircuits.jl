# The mode product of kernels=:fast on the device, its layout and what it is measured against. Not part of the package.
# It is the sweep behind the work groups of `_bare_fiber_groups` and behind the single fiber path on the device.
#
#   groups     the fiber kernel with the work groups of the package against other groups, for a real and a complex
#              factor, on the shapes that decided the rule (P == 1, short and long P, ragged and tiny groups).
#   prime      (on request) a short P without a divisor up to 8, where the rule takes one item along p, against a
#              ragged group of 8 and against the whole of P in one group.
#   blas       the fiber kernel against cuBLAS as a function of the child size. For a complex factor ZGEMM and the
#              Gauss form `cublasZgemm3m`. For a real factor one DGEMM on the arrays reinterpreted as real (2P, n),
#              which exists without a copy for Q == 1 only, and the strided batch of DGEMMs with the factor at stride
#              zero for the other geometries.
#   accuracy   what each route does to a small part beside a large one. One child of d levels, ρ = 1/N + i ε A / N
#              with A real and antisymmetric, H a real symmetric or a complex Hermitian matrix. The product H ρ by
#              each route, then −i (Y − Y†) against the exact (ε/N) [H, A], relative to its norm, with the time of
#              the product at that shape.
#
# usage, julia --project=test/quantumtoolbox -t 8 bench/master_equation/profile/kernel_layout.jl
#            [--parts groups,prime,blas,accuracy] [--smoke]
# Lines start with LAYOUT. Times are medians in ms over repeats that fill 0.25 s (at least 5, at most 300), the device
# synchronized after every call.
using LinearAlgebra, Random, Printf, Statistics
using CUDA, cuTENSOR
using KronFreeCircuits
const KF = KronFreeCircuits
const KA = KF.KernelAbstractions

function layout_time(f; budget=0.25)
    f(); CUDA.synchronize(); f(); CUDA.synchronize()
    t0 = time_ns(); f(); CUDA.synchronize(); one = (time_ns() - t0) / 1e9
    reps = one > 1 ? 3 : clamp(ceil(Int, budget / max(one, 1e-7)), 5, 300)
    ms = Vector{Float64}(undef, reps)
    for k in 1:reps
        t0 = time_ns(); f(); CUDA.synchronize()
        ms[k] = (time_ns() - t0) / 1e6
    end
    return median(ms)
end
geometry(dims, a, geom) = (N = prod(dims); geom === :row ? (prod(dims[1:a-1]), dims[a], prod(dims[a+1:end]) * N) :
                                                           (N * prod(dims[1:a-1]), dims[a], prod(dims[a+1:end])))
# the fiber kernel as the package launches it, with the given work group
function fiber_groups!(Y, X, G, P, n, Q, wg)
    be = KA.get_backend(Y)
    KF._bare_fiber_kernel!(be)(reshape(Y, P, n, Q), reshape(X, P, n, Q), G, ComplexF64(1), ComplexF64(0), nothing, Val(n); ndrange=(P, n, Q),
                               workgroupsize=wg)
    return nothing
end
zgemm3m!(C, A, B) = (CUDA.CUBLAS.cublasZgemm3m(CUDA.CUBLAS.handle(), 'N', 'N', size(A, 1), size(B, 2), size(A, 2), ComplexF64(1), A,
                                                size(A, 1), B, size(B, 1), ComplexF64(0), C, size(C, 1)); nothing)

function part_groups(smoke)
    println("LAYOUT groups, ms. rule is the package's work group, the others are (a, b, c) along (p, j, q)")
    shapes = smoke ? [([6, 6], 1, :row), ([5, 9], 2, :row)] :
             [([8, 8], 1, :row), ([24, 24], 1, :row), ([24, 24], 2, :row), ([24, 24], 2, :col), ([64, 64], 1, :row), ([64, 64], 2, :col),
              ([10, 10, 10], 2, :row), ([10, 10, 10], 2, :col), ([9, 25], 2, :row), ([11, 13, 17], 2, :row), ([480, 4], 2, :col),
              ([4, 480], 1, :row), ([24, 2], 2, :col), ([4, 4, 4, 4, 4], 3, :row), ([8, 256], 2, :col)]
    for (dims, a, geom) in shapes
        P, n, Q = geometry(dims, a, geom); N = prod(dims)
        rng = MersenneTwister(1); X = CuArray(randn(rng, ComplexF64, N, N)); Y = similar(X)
        rule = KF._bare_fiber_groups(P, n, Q)
        cands = Any[rule]
        for a1 in (1, 2, 4, 8, 16, 32), tot in (64, 256, 1024)
            a1 > P && continue
            b1 = min(n, max(1, tot ÷ a1)); c1 = min(Q, max(1, tot ÷ (a1 * b1)), 64)
            (a1, b1, c1) in cands || push!(cands, (a1, b1, c1))
        end
        for (factor, G) in (("real", CuArray(randn(rng, n, n))), ("complex", CuArray(randn(rng, ComplexF64, n, n))))
            ts = [layout_time(() -> fiber_groups!(Y, X, G, P, n, Q, wg)) for wg in cands]
            best = argmin(ts)
            @printf("LAYOUT groups %-12s a%d %-3s P=%-7d n=%-3d Q=%-8d %-7s rule %-10s %.4g  best %-10s %.4g  worst %-10s %.4g  rule/best %.2f\n",
                    join(dims, "x"), a, geom, P, n, Q, factor, join(rule, ","), ts[1], join(cands[best], ","), ts[best],
                    join(cands[argmax(ts)], ","), maximum(ts), ts[1] / ts[best])
        end
        CUDA.unsafe_free!(X); CUDA.unsafe_free!(Y)
    end
end

# A short P without a divisor up to 8 (a prime, or 143 = 11·13), where the rule takes one item along p. Every
# candidate is printed, one item along p, a ragged group of 8, and the whole of P in a group where it fits.
function part_prime(smoke)
    println("LAYOUT prime, ms. (a, b, c) along (p, j, q), the first is the package's work group")
    shapes = smoke ? [([11, 5], 2, :row)] :
             [([11, 13], 2, :row), ([11, 24, 24], 2, :row), ([12, 24, 24], 2, :row), ([13, 24, 24], 2, :row), ([13, 17, 19], 2, :row),
              ([13, 17, 19], 3, :row), ([11, 13, 17], 2, :row), ([11, 13, 17], 3, :row), ([17, 64, 4], 2, :row), ([16, 64, 4], 2, :row)]
    for (dims, a, geom) in shapes
        P, n, Q = geometry(dims, a, geom); N = prod(dims)
        rng = MersenneTwister(1); X = CuArray(randn(rng, ComplexF64, N, N)); Y = similar(X)
        cands = Any[KF._bare_fiber_groups(P, n, Q)]
        for a1 in (1, 8, 16, P), tot in (64, 256, 1024)
            (a1 > 1024 || (a1 > P && a1 != 8)) && continue
            b1 = min(n, max(1, tot ÷ a1)); c1 = min(Q, max(1, tot ÷ (a1 * b1)), 64)
            (a1, b1, c1) in cands || push!(cands, (a1, b1, c1))
        end
        for (factor, G) in (("real", CuArray(randn(rng, n, n))), ("complex", CuArray(randn(rng, ComplexF64, n, n))))
            ts = [layout_time(() -> fiber_groups!(Y, X, G, P, n, Q, wg)) for wg in cands]
            @printf("LAYOUT prime %-10s a%d %-3s P=%-4d n=%-3d Q=%-8d %-7s", join(dims, "x"), a, geom, P, n, Q, factor)
            for (wg, t) in zip(cands, ts)
                @printf("  %s %.4g", join(wg, ","), t)
            end
            println()
        end
        CUDA.unsafe_free!(X); CUDA.unsafe_free!(Y)
    end
end

function part_blas(smoke)
    println("LAYOUT blas, ms. The fiber kernel of the package against cuBLAS")
    shapes = smoke ? [([6, 6], 2, :col), ([6, 6], 1, :row), ([3, 6, 2], 2, :col)] :
             [([d, d], 2, :col) for d in (16, 24, 32, 40, 48, 64, 96, 128)] ∪ [([8, d], 2, :col) for d in (64, 128, 256)] ∪
             [([d, d], 1, :row) for d in (24, 40, 64, 96, 128)] ∪ [([d, 8], 1, :row) for d in (128, 256)] ∪
             [([4, 64, 4], 2, :row), ([4, 64, 4], 2, :col), ([4, 128, 4], 2, :col)]
    for (dims, a, geom) in shapes
        P, n, Q = geometry(dims, a, geom); N = prod(dims)
        rng = MersenneTwister(2); X = CuArray(randn(rng, ComplexF64, N, N)); Y = similar(X)
        Fr = randn(rng, n, n); Fc = randn(rng, ComplexF64, n, n)
        Gr = CuArray(Fr); Gc = CuArray(Fc); Gct = CuArray(permutedims(Fc)); G3 = reshape(Gr, n, n, 1)
        t = Dict{String,Float64}()
        t["fiber real"] = layout_time(() -> KF._bare_mode!(Y, X, Gr, P, n, Q, 1.0, 0.0))
        t["fiber complex"] = layout_time(() -> KF._bare_mode!(Y, X, Gc, P, n, Q, 1.0, 0.0))
        if P == 1
            t["Zgemm3m"] = layout_time(() -> zgemm3m!(reshape(Y, n, Q), Gct, reshape(X, n, Q)))
            t["ZGEMM"] = layout_time(() -> (mul!(reshape(Y, n, Q), Gct, reshape(X, n, Q)); nothing))
        elseif Q == 1
            t["Zgemm3m"] = layout_time(() -> zgemm3m!(reshape(Y, P, n), reshape(X, P, n), Gc))
            t["ZGEMM"] = layout_time(() -> (mul!(reshape(Y, P, n), reshape(X, P, n), Gc); nothing))
            Xr = reshape(reinterpret(Float64, X), 2P, n); Yr = reshape(reinterpret(Float64, Y), 2P, n)
            t["DGEMM"] = layout_time(() -> (mul!(Yr, Xr, Gr); nothing))
        end
        X3 = reshape(reinterpret(Float64, X), 2P, n, Q); Y3 = reshape(reinterpret(Float64, Y), 2P, n, Q)
        t["DGEMM batch"] = layout_time(() -> (CUDA.CUBLAS.gemm_strided_batched!('N', 'N', 1.0, X3, G3, 0.0, Y3); nothing))
        s = join(("$k $(@sprintf("%.4g", t[k]))" for k in ("fiber real", "DGEMM", "DGEMM batch", "fiber complex", "Zgemm3m", "ZGEMM") if haskey(t, k)), "  ")
        @printf("LAYOUT blas %-10s a%d %-3s P=%-7d n=%-3d Q=%-7d %s\n", join(dims, "x"), a, geom, P, n, Q, s)
        CUDA.unsafe_free!(X); CUDA.unsafe_free!(Y)
    end
end

function part_accuracy(smoke)
    println("LAYOUT accuracy. ‖−i (Y − Y†) − exact‖ / ‖exact‖ with Y = H ρ by each route, and the time of the product in ms")
    relerr(x, y) = norm(x - y) / norm(y)
    for d in (smoke ? (8,) : (33, 64, 128, 256)), kind in ("real", "complex"), ε in (1e-8, 1e-12)
        N = d; rng = MersenneTwister(d)
        C = randn(rng, ComplexF64, N, N); C ./= opnorm(C)
        H = kind == "real" ? complex.(real.(C + C')) : Matrix(C + C')
        A = randn(rng, N, N); A = (A - A') / 2; A ./= norm(A)
        ρ = Matrix{ComplexF64}(I / N, N, N) + im * (ε / N) * A; ρ = (ρ + ρ') / 2
        Hr = real.(H); Hi = imag.(H)
        ex = (ε / N) * (Hr * A - A * Hr) + im * (ε / N) * (Hi * A - A * Hi)
        X = CuArray(ρ); Y = similar(X); Hd = CuArray(H)
        Gt = kind == "real" ? CuArray(permutedims(Hr)) : CuArray(permutedims(H))        # the fiber kernel's factor, G = H^T
        routes = Any[("fiber", () -> KF._bare_mode!(Y, X, Gt, 1, N, N, 1.0, 0.0)), ("Zgemm3m", () -> zgemm3m!(Y, Hd, X)),
                     ("ZGEMM", () -> (mul!(Y, Hd, X); nothing))]
        Gtc = CuArray(permutedims(H))
        kind == "real" && push!(routes, ("fiber, factor stored complex", () -> KF._bare_mode!(Y, X, Gtc, 1, N, N, 1.0, 0.0)))
        out = String[]
        for (name, f) in routes
            f(); CUDA.synchronize(); y = Array(Y)
            push!(out, @sprintf("%s %.1e (%.4g ms)", name, relerr(-im * (y - y'), ex), layout_time(f)))
        end
        @printf("LAYOUT accuracy d=%-4d %-7s factor ε=%.0e  %s\n", d, kind, ε, join(out, "  "))
    end
end

function layout_main(args)
    smoke = "--smoke" in args
    i = findfirst(==("--parts"), args)
    parts = i === nothing ? ["groups", "blas", "accuracy"] : split(args[i+1], ",")
    CUDA.functional() || error("kernel_layout.jl needs a device")
    BLAS.set_num_threads(1)
    println("LAYOUT ", CUDA.name(CUDA.device()), ", CUDA.jl ", pkgversion(CUDA), ", KernelAbstractions ", pkgversion(KA))
    "groups" in parts && part_groups(smoke)
    "prime" in parts && part_prime(smoke)
    "blas" in parts && part_blas(smoke)
    "accuracy" in parts && part_accuracy(smoke)
end

abspath(PROGRAM_FILE) == @__FILE__() && layout_main(ARGS)

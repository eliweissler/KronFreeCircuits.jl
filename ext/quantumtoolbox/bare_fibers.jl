# A bare operator applied to kets on a device, one fiber product of src/bare_fast_kernels.jl for each factor of each term.
# The steps are those of kernels=:fast in bare_fast.jl, here on a ket or a block of kets in place of a density. Each step is one
# launch without a permutation. With 2 to 4 children, 256 to 1e5 states and 1 to 64 kets this was faster than the general
# products of the core at every size on an RTX A4500, by 1.2 to 10 times. The core of that comparison made a plan in every
# contraction, permuted the state for a middle axis of more than 16 levels and added each term in a pass of its own.

# The steps of the terms of H, or nothing where another form serves, on the host and for global bands
function _fiber_steps(H::KronFreeOperator)
    (_on_host(H.diag) || H.bands !== nothing) && return nothing
    p = _Plan(H.on, H.dims, 1, true)
    return [s for t in H.terms for s in _term_steps(p, _real_factors(t)...)]
end

# The factors of a term as matrices and its coefficient. An imaginary factor, such as a charge in the basis of the phase, is
# stored as a real one with i in the coefficient, which halves its arithmetic.
function _real_factors(t)
    c = ComplexF64(t.coeff)
    factors = map(t.factors) do (a, op, _)
        F = KronFreeCircuits.dense(op)
        _isrealish(F) || !_isrealish(im .* F) || (c *= im; F = imag.(F))
        (a, F)
    end
    return factors, c
end

# w = α scale (H − shift) v + β w
function _apply_fibers!(A::KronFreeApply, w, v, α, β)
    N = size(A.H, 1); V = reshape(v, N, :); W = reshape(w, N, :); m = size(V, 2)
    eltype(V) == ComplexF64 || (V = ComplexF64.(V))
    scratch = maximum(f -> f.dst == _Z ? 0 : f.dst - _Z, A.fibers; init=0)      # none without a term of two factors
    size(A.yc) == (N, scratch * m) || (A.yc = similar(A.yc, N, scratch * m))
    s = α * A.scale
    if iszero(β)
        W .= s .* (A.H.diag .- A.shift) .* V
    else
        W .= s .* (A.H.diag .- A.shift) .* V .+ β .* W
    end
    at(k) = k == _RHO ? V : k == _Z ? W : view(A.yc, :, k == _S1 ? (1:m) : (m+1:2m))
    for f in A.fibers
        X, Y = at(f.src), at(f.dst); G = isempty(f.Gr) ? f.G : f.Gr
        c, keep = f.dst == _Z ? (s * f.α, true) : (f.α, false)            # the last factor of a term adds to w
        if isempty(f.os)
            KronFreeCircuits._bare_mode!(Y, X, G, f.P, f.n, f.Q * m, c, keep)
        else
            KronFreeCircuits._bare_band!(Y, X, G, f.os, f.P, f.n, f.Q * m, c, keep)
        end
    end
    return w
end

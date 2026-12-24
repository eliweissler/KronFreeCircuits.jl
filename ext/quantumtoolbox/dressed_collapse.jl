# ---- general collapse operators in the dressed basis, added to the table path of DressedLiouvillian:
#      Σ_k (L_k ρ L_k† − ½{K, ρ}), K = Σ_k L_k† L_k formed once.
# Each L_k is constant in the lab frame, so in the interaction picture the dissipator acts on ρr = D† ρ_I D and is
# rotated back, D = diag e^{iΩt}. With ρ Hermitian the dissipator is M + M†, M = ½ Σ_k (L_k ρr) L_k† − ½ K ρr, which costs
# one product for K and two per operator. Both elementwise kernels read the phases ph = e^{iΩt} of the tables.

# ρr = D† ρ D (interaction) or ρ (lab).
@kernel function _collapse_in_kernel!(ρr, @Const(ρ), @Const(ph), interaction::Bool)
    i, j, b = @index(Global, NTuple)
    o = length(ph) * (b - 1)
    @inbounds ρr[i, o+j] = interaction ? (conj(ph[i]) * ph[j]) * ρ[i, o+j] : ρ[i, o+j]
end

# W += α D (M + M†) D† (interaction) or α (M + M†) (lab).
@kernel function _collapse_out_kernel!(W, @Const(M), @Const(ph), interaction::Bool, α)
    i, j, b = @index(Global, NTuple)
    o = length(ph) * (b - 1)
    @inbounds begin
        d = M[i, o+j] + conj(M[j, o+i])
        interaction && (d *= ph[i] * conj(ph[j]))
        W[i, o+j] += α * d
    end
end

mutable struct DressedCollapse{T<:DressedLiouvillian,V,M}
    tables::T            # the drives and the rate tables
    Ω::V                 # rad/ns
    interaction::Bool
    Ls::Vector{M}        # the collapse operators, complex n×n
    K::M                 # Σ_k L_k† L_k
    ρr::M                # D† ρ_I D
    A::M                 # L_k ρr
    Mb::M                # ½ Σ_k L_k ρr L_k† − ½ K ρr
end

_update!(C::DressedCollapse, p, t) = (_update!(C.tables, p, t); C)
_own_coefficients(C::DressedCollapse) = (B = _shallow(C); B.tables = _own_coefficients(C.tables); B)

_op_storage(C::DressedCollapse) = C.ρr

function _apply!(C::DressedCollapse, w, v, α, β)
    n = length(C.Ω)
    ph = C.tables.ph
    ρ = reshape(v, n, :); W = reshape(w, n, :)
    m = size(ρ, 2) ÷ n
    m0 = size(C.ρr, 2) ÷ n
    m == m0 || (C.ρr = _widened(C.ρr, m0, m); C.A = _widened(C.A, m0, m); C.Mb = _widened(C.Mb, m0, m))
    backend = get_backend(C.ρr)
    C.interaction && (ph .= cis.(C.Ω .* C.tables.t))
    _collapse_in_kernel!(backend)(C.ρr, ρ, ph, C.interaction; ndrange=(n, n, m))
    _apply!(C.tables, w, v, α, β)                          # reads v before it writes w, so w may be v
    mul!(C.Mb, C.K, C.ρr, -0.5, false)
    for L in C.Ls
        mul!(C.A, L, C.ρr)
        if m == 1
            mul!(C.Mb, C.A, L', 0.5, true)
        else
            for b in 1:m
                c = n*(b-1)+1:n*b
                mul!(view(C.Mb, :, c), view(C.A, :, c), L', 0.5, true)
            end
        end
    end
    _collapse_out_kernel!(backend)(W, C.Mb, ph, C.interaction, ComplexF64(α); ndrange=(n, n, m))
    return w
end

# `c_ops` must be a collection of operators, in either basis.
function _check_collection(c_ops)
    c_ops isa Union{AbstractMatrix,QuantumObject,KronFreeOperator,Pair} &&
        throw(ArgumentError("c_ops must be a collection of operators, got a single $(typeof(c_ops)), wrap it in [ ]"))
    c_ops isa Union{AbstractVector,Tuple,Base.Generator} ||
        throw(ArgumentError("c_ops must be a vector, tuple or generator of operators, got a $(typeof(c_ops))"))
    return nothing
end

# The general operators of `c_ops` as complex n×n host matrices. `nothing` and an empty collection give none.
function _dressed_cops(c_ops, n::Int)
    c_ops === nothing && return Matrix{ComplexF64}[]
    _check_collection(c_ops)
    return Matrix{ComplexF64}[_dressed_cop(c, k, n) for (k, c) in enumerate(c_ops)]
end

function _dressed_cop(c, k::Int, n::Int)
    if c isa QuantumObject
        isoper(c) || throw(ArgumentError("c_ops[$k] must be an Operator, got a $(c.type)"))
        M = c.data
    elseif c isa AbstractMatrix
        M = c
    else
        throw(ArgumentError("c_ops[$k] must be an n×n matrix or an Operator Qobj, got a $(typeof(c))"))
    end
    ndims(M) == 2 && eltype(M) <: Number ||
        throw(ArgumentError("c_ops[$k] must have numeric entries, got a $(typeof(M))"))
    size(M) == (n, n) || throw(ArgumentError("c_ops[$k] must be $n×$n for n = $n kept states, got $(size(M))"))
    L = Matrix{ComplexF64}(Array(M))
    all(isfinite, L) || throw(ArgumentError("c_ops[$k] has a non-finite entry"))
    return L
end

function DressedCollapse(tables::DressedLiouvillian, Ls::Vector{Matrix{ComplexF64}}, interaction::Bool, on)
    n = length(tables.Ω)
    K = sum(L -> L' * L, Ls)
    Lsd = [adapt(on, L) for L in Ls]
    Kd = adapt(on, K)
    return DressedCollapse(tables, tables.Ω, interaction, Lsd, Kd, similar(Kd), similar(Kd), similar(Kd))
end

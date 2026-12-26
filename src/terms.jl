"""
    Port(kind, k)

A named single-mode operator, one of `:n` (charge), `:n2` (charge squared), `:phi`, `:phi2`,
`:expiphi` (`exp(i k φ)`), `:cosphi` (`cos(k φ)`), `:sinphi` (`sin(k φ)`) or `:exp2pin` (`exp(2π i k n)`).
`k` is the coefficient in the exponent, cosine or sine (zero for the polynomial ports).
"""
struct Port
    kind::Symbol
    k::Float64
    Port(kind::Symbol, k::Real) = new(kind, Float64(k) + 0.0)     # + 0.0 maps -0.0 to 0.0 (hash)
end

Base.:(==)(a::Port, b::Port) = a.kind === b.kind && a.k == b.k
Base.hash(p::Port, h::UInt) = hash(p.k, hash(p.kind, hash(:Port, h)))

"""
    nport(), n2port(), phiport(), phi2port(), expiphi(k), cosphi(k=1), sinphi(k=1), exp2pin(k) -> Port

The single-mode ports are the charge `n`, `n²`, the phase `φ`, `φ²`, `exp(i k φ)`, `cos(k φ)`, `sin(k φ)` and `exp(2π i k n)`.
Which ports a mode serves depends on its basis. A compact mode in a `ChargeBasis` has no `φ`, for example.
Every basis that serves `expiphi(k)` serves `cosphi(k)` and `sinphi(k)`.
These two are Hermitian, so each can be a drive, as `cos(φ)` and `sin(φ)` are for the flux of a SQUID.
"""
nport() = Port(:n, 0)
"The port `n2port()`. See [`nport`](@ref)."
n2port() = Port(:n2, 0)
"The port `phiport()`. See [`nport`](@ref)."
phiport() = Port(:phi, 0)
"The port `phi2port()`. See [`nport`](@ref)."
phi2port() = Port(:phi2, 0)
"The port `expiphi(k)`. See [`nport`](@ref)."
expiphi(k::Real) = Port(:expiphi, k)
"The port `cosphi(k=1)`. See [`nport`](@ref)."
cosphi(k::Real=1) = Port(:cosphi, k)
"The port `sinphi(k=1)`. See [`nport`](@ref)."
sinphi(k::Real=1) = Port(:sinphi, k)
"The port `exp2pin(k)`. See [`nport`](@ref)."
exp2pin(k::Real) = Port(:exp2pin, k)

"""
    port_of_kind(kind::Symbol, k) -> Port

The `Port` named by `kind` (`:n, :n2, :phi, :phi2, :expiphi, :cosphi, :sinphi, :exp2pin`).
`k` is the coefficient in the exponent, cosine or sine and must be zero for the others.
It defaults to 1 for `:cosphi` and `:sinphi`, as in `cosphi()`, and to 0 otherwise.
"""
function port_of_kind(kind::Symbol, k::Real=_default_k(kind))
    kind in (:n, :n2, :phi, :phi2, :expiphi, :cosphi, :sinphi, :exp2pin) ||
        throw(ArgumentError("unknown port kind :$kind; expected :n, :n2, :phi, :phi2, :expiphi, :cosphi, :sinphi or :exp2pin"))
    kind in (:expiphi, :cosphi, :sinphi, :exp2pin) || iszero(k) ||
        throw(ArgumentError("port kind :$kind takes no exponent, got k = $k"))
    return Port(kind, k)
end
# The `k` of a port named by its kind alone, the default of `cosphi()` and `sinphi()`
_default_k(kind::Symbol) = kind in (:cosphi, :sinphi) ? 1.0 : 0.0

"""
    Factor(mode, port)

The operator `port` acting on the mode named `mode`.
"""
struct Factor
    mode::Symbol
    port::Port
end

"""
    Term(coeff, factors)

A product term, a parameter-dependent coefficient times single-mode port operators.
"""
struct Term
    coeff::Coefficient
    factors::Vector{Factor}
end

"""
    modes(t::Term) -> Vector{Symbol}

The modes the term acts on, in factor order.
"""
modes(t::Term) = [f.mode for f in t.factors]

# Structural test for an expression that is identically zero, seeing through
# sums and products of zero literals (which the Coefficient algebra does not simplify).
_iszero_ex(x::Number) = iszero(x)
_iszero_ex(::Any) = false
function _iszero_ex(ex::Expr)
    ex.head === :call || return false
    op, args = ex.args[1], ex.args[2:end]
    op === :+ && return all(_iszero_ex, args)
    op === :* && return any(_iszero_ex, args)
    op === :- && return all(_iszero_ex, args)
    op === :/ && return _iszero_ex(args[1])
    return false
end
_iszero(c::Coefficient) = _iszero_ex(c.ex)

# Sum of coefficients, skipping those that are identically zero.
function _sum(cs)
    acc = nothing
    for c in cs
        _iszero(c) && continue
        acc = acc === nothing ? c : acc + c
    end
    return acc === nothing ? Coefficient(0) : acc
end

"""
    circuit_terms(spec::Spec) -> Vector{Term}

Expand the spec into product terms. The constant is excluded (see [`constant_term`](@ref)).
Terms whose coefficient is identically zero are dropped.

The expansion is the same for every basis. The quadratic form `4 (n - n_g)ᵀ E_C (n - n_g)` becomes
the diagonal terms `4 E_C[i,i] n_i²` (`n2port()`), the cross terms `4 (E_C[i,j] + E_C[j,i]) n_i n_j`
(`nport() ⊗ nport()`), the linear terms `-4 Σ_j (E_C[i,j] + E_C[j,i]) n_g,j n_i` (`nport()`) and the
constant of [`constant_term`](@ref), so the offset charge enters only through the linear and constant
pieces.
A compact mode on a [`PeriodicGrid`](@ref) is expanded exactly like one in the charge basis (the
periodic gauge). A literal `n_g = "0"` drops its linear term.
"""
function circuit_terms(spec::Spec)
    N = length(spec.modes)
    names = [m.name for m in spec.modes]
    terms = Term[]
    add!(c, fs) = _iszero(c) || push!(terms, Term(c, fs))

    for i in 1:N
        add!(4 * spec.E_C[i, i], [Factor(names[i], n2port())])
    end
    for i in 1:N, j in i+1:N
        add!(4 * (spec.E_C[i, j] + spec.E_C[j, i]), [Factor(names[i], nport()), Factor(names[j], nport())])
    end
    for i in 1:N
        lin = _sum((spec.E_C[i, j] + spec.E_C[j, i]) * spec.n_g[j] for j in 1:N)
        add!(-4 * lin, [Factor(names[i], nport())])
    end
    for i in 1:N
        add!(0.5 * spec.E_L[i, i], [Factor(names[i], phi2port())])
    end
    for i in 1:N, j in i+1:N
        add!(0.5 * (spec.E_L[i, j] + spec.E_L[j, i]),
             [Factor(names[i], phiport()), Factor(names[j], phiport())])
    end
    for i in 1:N
        add!(spec.flux_linear[i], [Factor(names[i], phiport())])
    end

    for c in spec.cosines, s in (1, -1)
        fs = [Factor(names[j], expiphi(s * c.omega[j])) for j in 1:N if c.omega[j] != 0]
        add!(-0.5 * (c.energy * phase_factor(c.offset, s)), fs)
    end
    for c in spec.charge_cosines, s in (1, -1)
        fs = [Factor(names[j], exp2pin(s * c.kappa[j])) for j in 1:N if c.kappa[j] != 0]
        shift = _sum(c.kappa[j] * spec.n_g[j] for j in 1:N)
        offset = c.offset + (-2π) * shift
        add!(-0.5 * (c.energy * phase_factor(offset, s)), fs)
    end
    return terms
end

"""
    constant_term(spec::Spec) -> Coefficient

The scalar part `constant + 4 n_gᵀ E_C n_g` produced by expanding `(n - n_g)`, the same for every basis.
"""
function constant_term(spec::Spec)
    N = length(spec.modes)
    quad = _sum(spec.n_g[i] * spec.E_C[i, j] * spec.n_g[j] for i in 1:N, j in 1:N)
    return spec.constant + 4 * quad
end

const _FactorKey = Vector{Tuple{Symbol,Port}}

_sortkey!(K::_FactorKey) = sort!(K; by=((m, p),) -> (m, p.kind, p.k))
_factor_key(t::Term) = _sortkey!(Tuple{Symbol,Port}[(f.mode, f.port) for f in t.factors])

_key_string(K::_FactorKey) = isempty(K) ? "no factors (a constant)" : join(("$(_portname(p)) on :$m" for (m, p) in K), " ⊗ ")
_term_string(t::Term) = "$(_key_string(_factor_key(t))) with coefficient `$(t.coeff.ex)`"

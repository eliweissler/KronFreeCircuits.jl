using RuntimeGeneratedFunctions

const _CONSTANT_SYMBOLS = (:pi, :π, :im, :ℯ, :e)

"""
    free_symbols(ex) -> Vector{Symbol}

Symbols in value position of `ex`, in first-appearance order without duplicates.
Call heads (function names) and the constants `pi, π, im, ℯ, e` are skipped.
"""
function free_symbols(ex)
    out = Symbol[]
    _collect_symbols!(out, ex)
    return out
end

function _collect_symbols!(out::Vector{Symbol}, ex)
    if ex isa Symbol
        (ex in _CONSTANT_SYMBOLS || ex in out) || push!(out, ex)
    elseif ex isa Expr
        args = ex.head === :call ? ex.args[2:end] : ex.args
        for a in args
            _collect_symbols!(out, a)
        end
    end
    return out
end

"""
    Coefficient

A compiled scalar expression of named circuit parameters.
`ex` is the expression, `deps` the parameters it uses, and `f(θ::NamedTuple)` its `ComplexF64` evaluation.
A constant has a number as `ex`, no `deps`, and a `_Constant` as `f`.
"""
struct Coefficient
    ex::Union{Expr,Symbol,Number}
    deps::Vector{Symbol}
    f::Function
end

# The argument name is fixed so that identical expressions hash alike and share one compiled function (a gensym'd name
# would give every build its own function type and a first-call compile of several milliseconds per coefficient).
# It is safe because `check_parameter_names` forbids it, so no parameter can shadow it, and the result type is
# interpolated as a value so no parameter can shadow that either.
const _COEFF_ARG = Symbol("#θarg")

function _compile(ex, deps::Vector{Symbol})
    assigns = [:($d = $_COEFF_ARG.$d) for d in deps]
    fex = :($_COEFF_ARG -> begin
        $(assigns...)
        $(ComplexF64)($ex)
    end)
    return @RuntimeGeneratedFunction(fex)
end

"""
    _Constant(value)

The function of a constant `Coefficient`. It returns `value` for any `NamedTuple`, with nothing compiled.
"""
struct _Constant <: Function
    value::ComplexF64
end
(k::_Constant)(::NamedTuple) = k.value

_make(ex, deps::Vector{Symbol}) = Coefficient(ex, deps, _compile(ex, deps))
_make(ex::Number, ::Vector{Symbol}) = Coefficient(ex, Symbol[], _Constant(ComplexF64(ex)))

# Functions a coefficient expression may call, and the named constants it may use.
const _ALLOWED_CALLS = (:+, :-, :*, :/, :^, ://, :sqrt, :exp, :cos, :sin, :tan, :cosh, :sinh, :tanh,
                       :log, :abs, :cis, :cispi, :sign, :conj, :real, :imag)
const _ALLOWED_CONSTANTS = (:pi, :π, :im, :ℯ)

"""
    check_parameter_names(params)

Throw an `ArgumentError` if a parameter name is reserved, that is one of the constants `pi, π, im, ℯ, e`,
a function name allowed in coefficient expressions, or the internal argument name of compiled coefficients.
"""
function check_parameter_names(params)
    for p in params
        p === _COEFF_ARG && throw(ArgumentError("parameter name :$p is reserved for the coefficient argument"))
        p in _CONSTANT_SYMBOLS && throw(ArgumentError("parameter name :$p is reserved for a constant"))
        p in _ALLOWED_CALLS && throw(ArgumentError("parameter name :$p is reserved for a function"))
    end
    return nothing
end

# SymPy's Julia printer emits the dotted operators; for scalars they mean the plain operators.
# Normalize them at parse time so everything downstream sees only scalar call heads (and integer literals, below).
const _DOTTED_OPS = Dict(:.+ => :+, :.- => :-, :.* => :*, :./ => :/, :.^ => :^)

# Meta.parse turns an integer literal beyond typemax(Int64) into a macrocall of @int128_str or @big_str (e.g. the
# SI-valued constants of an exported circuit); fold exactly those, with a decimal-integer string, into the integer.
const _BIG_INT_MACROS = Dict(Symbol("@int128_str") => Int128, Symbol("@big_str") => BigInt)

function _big_int_literal(ex::Expr)
    (ex.head === :macrocall && length(ex.args) == 3) || return nothing
    m, s = ex.args[1], ex.args[3]
    name = m isa GlobalRef ? m.name : m
    (name isa Symbol && haskey(_BIG_INT_MACROS, name)) || return nothing
    (s isa String && occursin(r"^[+-]?[0-9]+$", s)) || return nothing   # the parser folds a leading sign in
    return parse(_BIG_INT_MACROS[name], s)
end

_normalize_dots(ex) = ex
function _normalize_dots(ex::Expr)
    n = _big_int_literal(ex)
    n === nothing || return n
    ex.head === :call || return ex
    f = ex.args[1]
    f = get(_DOTTED_OPS, f, f)
    return Expr(:call, f, map(_normalize_dots, ex.args[2:end])...)
end

# Accept only numeric literals, symbols, and calls of allowlisted functions on such expressions.
function _check_expr(ex, src::AbstractString)
    bad(what) = throw(ArgumentError("coefficient \"$src\": $what is not allowed"))
    if ex isa Number
        return nothing
    elseif ex isa Symbol
        ex in _CONSTANT_SYMBOLS && !(ex in _ALLOWED_CONSTANTS) && bad("the symbol :$ex")
        return nothing
    elseif ex isa Expr
        ex.head === :call || bad("expression head :$(ex.head)")
        f = ex.args[1]
        (f isa Symbol && f in _ALLOWED_CALLS) || bad("calling $(repr(f))")
        for a in @view ex.args[2:end]
            _check_expr(a, src)
        end
        return nothing
    else
        bad("the literal $(repr(ex))")
    end
end

# The save loader's one extension of the grammar: `Complex(a, b)` and `Rational(a, b)` of numeric literals (a unary minus
# on a literal counts) are the literals themselves; any other call is left for `_check_expr`.
_literal(x::Number) = x
_literal(ex::Expr) = ex.head === :call && length(ex.args) == 2 && ex.args[1] === :- && ex.args[2] isa Number ?
                     -ex.args[2] : nothing
_literal(_) = nothing

_restore_literals(ex) = ex
function _restore_literals(ex::Expr)
    ex.head === :call || return ex
    f, args = ex.args[1], ex.args[2:end]
    lits = map(_literal, args)
    if length(args) == 2 && !any(isnothing, lits)
        f === :Complex && all(x -> x isa Real, lits) && return Complex(lits...)
        f === :Rational && all(x -> x isa Integer, lits) && return Rational(lits...)
    end
    return Expr(:call, f, map(_restore_literals, args)...)
end

"""
    _saved_coefficient(src, deps) -> Coefficient

Read back a coefficient written by `_coefficient_string`, with the stored `deps`. Only the spec grammar's checks
(`_check_expr`) let anything through, plus the `Complex`/`Rational` literal forms.
"""
function _saved_coefficient(src::AbstractString, deps::Vector{Symbol})
    check_parameter_names(deps)
    ex = _normalize_dots(_restore_literals(Meta.parse(src; raise=false)))
    _check_expr(ex, src)
    for d in free_symbols(ex)
        d in deps || throw(ArgumentError("symbol :$d in \"$src\" is not among the declared dependencies"))
    end
    return _make(ex, deps)
end

# Same `ex` with the same `typeof` at every literal (Julia's `==` accepts `1 == 1.0`), and the same `deps`.
_same(a, b) = typeof(a) == typeof(b) && a == b
_same(a::Expr, b::Expr) = a.head === b.head && length(a.args) == length(b.args) && all(_same.(a.args, b.args))
_identical(a::Coefficient, b::Coefficient) = _same(a.ex, b.ex) && a.deps == b.deps

"""
    Coefficient(src::AbstractString, params::Vector{Symbol})
    Coefficient(x::Number)

Compile the expression `src` of the declared `params`.
`src` may use numeric literals, the parameters, the constants `pi, π, im, ℯ`, and calls of
`+ - * / ^ // sqrt exp cos sin tan cosh sinh tanh log abs cis cispi sign conj real imag`.
The dotted operators `.+ .- .* ./ .^` mean the scalar operators.
Integer literals beyond `typemax(Int64)` are `Int128` or `BigInt` values. Anything else (blocks, assignments, macros, string literals, other functions) throws an `ArgumentError`.
`Coefficient(x)` is the constant `x`, and so is a `src` that parses to a number. Nothing is compiled for it.
Arithmetic among constants (`*`, `+`, unary `-`, a number times a constant, `phase_factor`) folds to a constant.
"""
function Coefficient(src::AbstractString, params::AbstractVector{Symbol})
    isempty(strip(src)) && throw(ArgumentError("coefficient expression is empty"))
    check_parameter_names(params)
    ex = _normalize_dots(Meta.parse(src; raise=false))
    _check_expr(ex, src)
    deps = free_symbols(ex)
    for d in deps
        d in params || throw(ArgumentError("symbol :$d in \"$src\" is not a declared parameter"))
    end
    return _make(ex, deps)
end

Coefficient(x::Number) = _make(x, Symbol[])

function (c::Coefficient)(θ::NamedTuple)
    for d in c.deps
        haskey(θ, d) || throw(ArgumentError("parameter :$d missing from θ"))
    end
    return c.f(θ)::ComplexF64
end

_union_deps(a::Coefficient, b::Coefficient) = union(a.deps, b.deps)

# Arithmetic among constants folds to a constant, computed as the compiled expression would compute it.
Base.:*(x::Number, c::Coefficient) =
    c.ex isa Number ? Coefficient(x * c.ex) : _make(:($x * $(c.ex)), copy(c.deps))
Base.:*(a::Coefficient, b::Coefficient) =
    a.ex isa Number && b.ex isa Number ? Coefficient(a.ex * b.ex) : _make(:($(a.ex) * $(b.ex)), _union_deps(a, b))
Base.:+(a::Coefficient, b::Coefficient) =
    a.ex isa Number && b.ex isa Number ? Coefficient(a.ex + b.ex) : _make(:($(a.ex) + $(b.ex)), _union_deps(a, b))
Base.:-(c::Coefficient) = c.ex isa Number ? Coefficient(-c.ex) : _make(:(-($(c.ex))), copy(c.deps))

"""
    phase_factor(offset::Coefficient, sign::Int) -> Coefficient

The coefficient `exp(sign * im * offset)`, a constant when `offset` is.
"""
phase_factor(offset::Coefficient, sign::Int) =
    offset.ex isa Number ? Coefficient(exp(sign * im * offset.ex)) :
                           _make(:(exp($(sign) * im * $(offset.ex))), copy(offset.deps))

iszero_expr(c::Coefficient) = c.ex isa Number && iszero(c.ex)

free_symbols(c::Coefficient) = free_symbols(c.ex)

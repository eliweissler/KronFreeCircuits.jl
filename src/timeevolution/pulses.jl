# Pulses are plain data that can be called. They are Functions, because QuantumToolbox takes no other coefficient.
#
# At the end of this file are the functions through which an optimizer moves a pulse. `free` is a tuple of parameter names.

"""
    TonePulse(T; frequencies, cosine, sine=zeros(length(frequencies)), envelope=:gaussian, shape=(;))

A pulse of length `T` (in ns) made of a few tones under one envelope,

`f(t) = envelope(t) Σ_k [cosine[k] cos(2π frequencies[k] t) + sine[k] sin(2π frequencies[k] t)]`

and zero outside `[0, T]`. `frequencies`, `cosine` and `sine` have one number per tone. Frequencies are in GHz and
amplitudes in the units of the drive. Call it as `pulse(t)`, or pass `port => pulse` as a drive.

`envelope` is one of these.
- `:gaussian` is a Gaussian around `T/2`, shifted and scaled so that its peak is one and both ends are zero.
  `shape=(sigma=5.0,)` sets its width σ in ns. The default is `T/4`.
- `:flat` is one everywhere. `shape=(ramp=2.0,)` adds a cosine ramp of that length in ns at both ends. The default is no
  ramp.
- A function `envelope(t, T, shape)` is used as it is, without normalization. The amplitudes then count in units of its
  values. `shape` holds its parameters, which are real numbers with names of your choice.

`pulse.T`, `pulse.frequencies`, `pulse.cosine`, `pulse.sine`, `pulse.envelope` and `pulse.shape` give everything back,
with the defaults of `shape` filled in.

```julia
pulse = TonePulse(25.0; frequencies=[0.5, 7.0], cosine=[0.3, 0.2], shape=(sigma=5.0,))
pulse(12.5)                                                       # the value in the middle
TonePulse(25.0; frequencies=[7.0], cosine=[0.2], envelope=:flat, shape=(ramp=2.0,))
TonePulse(25.0; frequencies=[7.0], cosine=[0.2], envelope=(t, T, s) -> sinpi(t / T)^s.n, shape=(n=2.0,))
```

Lengths that do not match, a number that is not finite or an unknown name in `shape` throw an `ArgumentError`.
See also [`WaveformPulse`](@ref).
"""
struct TonePulse{R<:Real,E,S<:NamedTuple} <: Function
    T::R
    frequencies::Vector{R}
    cosine::Vector{R}
    sine::Vector{R}
    envelope::E
    shape::S
    function TonePulse(T::Real; frequencies::AbstractVector{<:Real}, cosine::AbstractVector{<:Real},
                       sine::AbstractVector{<:Real}=zeros(eltype(cosine), length(frequencies)), envelope=:gaussian, shape=(;))
        _check_length(T)
        length(frequencies) == length(cosine) == length(sine) || throw(ArgumentError(
            "frequencies, cosine and sine need one number per tone, got $(length(frequencies)), $(length(cosine)) and $(length(sine))"))
        for (name, v) in pairs((; frequencies, cosine, sine))
            all(isfinite, v) || throw(ArgumentError("$name must hold finite numbers, got $v"))
        end
        full = _full_shape(envelope, shape, float(T))
        R = float(promote_type(typeof(T), eltype(frequencies), eltype(cosine), eltype(sine), map(typeof, values(full))...))
        return new{R,typeof(envelope),typeof(full)}(T, Vector{R}(frequencies), Vector{R}(cosine), Vector{R}(sine), envelope, full)
    end
end

_check_length(T) = 0 < T < Inf || throw(ArgumentError("T must be a positive and finite length in ns, got $T"))

# the shape with the defaults of a built-in envelope filled in
function _full_shape(envelope, shape, T)
    shape isa NamedTuple || throw(ArgumentError("shape must be a NamedTuple such as (sigma=5.0,) with the comma, got $(repr(shape))"))
    for (name, x) in pairs(shape)
        x isa Real && isfinite(x) || throw(ArgumentError("shape must hold finite real numbers, got $name = $(repr(x))"))
        name in (:cosine, :sine, :frequencies) && throw(ArgumentError(
            "shape holds $name, but cosine, sine and frequencies are names of the tones. Use another name"))
    end
    envelope isa Symbol || return shape
    default = envelope === :gaussian ? (; sigma=T / 4) : envelope === :flat ? (; ramp=zero(T)) : throw(ArgumentError(
        "envelope must be :gaussian, :flat or a function (t, T, shape) -> value, got $(repr(envelope))"))
    for name in keys(shape)
        haskey(default, name) || throw(ArgumentError(
            "shape holds $name, but the envelope $(repr(envelope)) only takes $(only(keys(default)))"))
    end
    full = merge(default, shape)
    envelope === :gaussian && !(full.sigma > 0) && throw(ArgumentError("sigma in shape must be positive, got $(full.sigma)"))
    envelope === :flat && !(0 <= full.ramp <= T / 2) && throw(ArgumentError(
        "ramp in shape must lie between 0 and T/2 = $(T / 2) ns, since there is one at each end, got $(full.ramp)"))
    return full
end

_envelope(envelope, t, T, shape) = envelope(t, T, shape)
_envelope(name::Symbol, t, T, shape) = name === :gaussian ? _gaussian(t, T, shape.sigma) : _flat(t, T, shape.ramp)
# (e^{-(t - T/2)²/2σ²} - e₀) / (1 - e₀) with e₀ = e^{-T²/8σ²}, in a form that keeps its digits when σ is much longer than T
function _gaussian(t, T, σ)
    e0 = expm1(-(T / 2σ)^2 / 2)
    return (e0 - expm1(-((t - T / 2) / σ)^2 / 2)) / e0
end
function _flat(t, T, ramp)
    s = min(t, T - t)                               # the time to the nearer end
    return iszero(ramp) || s >= ramp ? one(s) : sinpi(s / 2ramp)^2
end

function (f::TonePulse{R})(t) where {R}
    total = zero(promote_type(R, typeof(t)))
    (t < 0 || t > f.T) && return total
    for k in eachindex(f.frequencies)
        s, c = sincospi(2 * f.frequencies[k] * t)
        total += f.cosine[k] * c + f.sine[k] * s
    end
    return _envelope(f.envelope, t, f.T, f.shape) * total
end
(f::TonePulse)(p, t) = f(t)

Base.show(io::IO, f::TonePulse) = print(io, "TonePulse(", f.T, " ns, ", length(f.frequencies), " tones, envelope ", repr(f.envelope), ")")

# The coefficients of a waveform. Without `setindex!` a write throws, since `spline` would not follow it.
struct _ReadOnly <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(x::_ReadOnly) = size(x.data)
Base.getindex(x::_ReadOnly, i::Int) = x.data[i]
Base.IndexStyle(::Type{_ReadOnly}) = IndexLinear()

"""
    WaveformPulse(f, T; band)

A pulse of length `T` (in ns) with a free waveform inside a frequency band. It is zero at both ends and outside `[0, T]`.

`f` is the function of `t` that the waveform is fitted to, for instance a [`TonePulse`](@ref) or another
`WaveformPulse`. `band` is `(low, high)` in GHz or a vector of such pairs. It says which frequencies the hardware can
send, so it has no default.

The waveform is a cubic spline whose coefficients are a sum of sines. The sines have the frequencies `k/2T` that lie in
the band, and their amplitudes `pulse.coefficients` are the parameters of the pulse. They are fitted by least squares.
`pulse.misfit` is the root-mean-square difference from `f`, relative to that of `f` itself. Above 1 % there is a warning.
What gets lost is content of `f` outside the band and a value at the ends that is not zero.

The band is not perfectly strict. A cubic spline is only close to a sine, so each sine has weak images above the band.
For `(0, 10)` the 10 GHz sine has 1.2 % of its amplitude at 30 GHz, and lower ones have less.

Call it as `pulse(t)`, or pass `port => pulse` as a drive. The coefficients are read-only. Make another waveform with the
constructor. A waveform that comes from an optimizer was not fitted, so its `misfit` is `NaN`.

```julia
rough = TonePulse(25.0; frequencies=[0.5, 7.0], cosine=[0.3, 0.2])
full = WaveformPulse(rough, 25.0; band=(0, 10))                       # 500 coefficients
narrow = WaveformPulse(rough, 25.0; band=[(0.2, 0.8), (6.5, 7.5)])    # 82 coefficients
```

A band that contains none of the frequencies `k/2T`, or a pulse `f` that is longer than `T`, throws an `ArgumentError`.
"""
struct WaveformPulse <: Function
    T::Float64
    band::Vector{Tuple{Float64,Float64}}
    coefficients::_ReadOnly
    misfit::Float64
    sines::Vector{Int}                               # internal, the k of each coefficient
    spline::Vector{Float64}                          # internal, the spline coefficients c_j for j = -1 … m+1
end

function WaveformPulse(f, T::Real; band)
    _check_length(T)
    pairs = band isa Tuple{Real,Real} ? [band] : band
    pairs isa AbstractVector && !isempty(pairs) && all(b -> b isa Tuple{Real,Real} && 0 <= b[1] <= b[2] < Inf, pairs) ||
        throw(ArgumentError("band must be (low, high) in GHz with 0 ≤ low ≤ high, or a vector of such pairs, got $band"))
    f isa Union{TonePulse,WaveformPulse} && f.T > T && throw(ArgumentError(
        "f is a pulse of $(f.T) ns, longer than T = $T ns, and would be cut. Give a T of at least its length"))
    inside(ν) = any(b -> b[1] * (1 - 1e-12) <= ν <= b[2] * (1 + 1e-12), pairs)      # an edge of the band is not lost to rounding
    ks = [k for k in 1:ceil(Int, 2T * maximum(last, pairs)) if inside(k / 2T)]
    isempty(ks) && throw(ArgumentError("band = $band contains no multiple of 1/2T = $(1 / 2T) GHz, so there is no sine " *
                                       "to build the waveform from. Widen the band or make T longer"))
    m = max(8, 2 * last(ks))                         # the number of spline pieces
    ts = range(0, T; length=8m + 1)
    values = _samples(f, ts)
    # The splines of two different sines are orthogonal on this grid, so least squares is a projection on each of them.
    S = _sines(ks, m)
    x = S' * _to_spline(ts, values, T, m) ./ [sum(t -> abs2(_spline(c, t, T)), ts) for c in eachcol(S)]
    spline = S * x
    # Content near a multiple of the grid's own rate looks like content in the band there. Points between those of the
    # grid tell the two apart. They follow the golden ratio, since a fixed offset would have blind spots of its own.
    between = [(n + mod(n * (√5 - 1) / 2, 1)) * step(ts) for n in 0:8m-1]
    misfit = max(_misfit(spline, ts, values, T), _misfit(spline, between, _samples(f, between), T))
    misfit > 0.01 && @warn "WaveformPulse: the waveform differs from the function by $(round(100misfit; sigdigits=2)) %. " *
                           "Content outside the band $band is lost, and so is a value at 0 or T that is not zero. A tone " *
                           "at the top of the band loses a little too. Widen the band a little for such a tone and more " *
                           "for content outside, or let the function go to zero at both ends"
    return WaveformPulse(T, pairs, _ReadOnly(x), misfit, ks, spline)
end

function _samples(f, ts)
    values = Float64[f(t) for t in ts]
    bad = findfirst(!isfinite, values)
    bad === nothing || throw(ArgumentError("f must be finite on [0, T], got $(values[bad]) at t = $(ts[bad])"))
    return values
end

# the relative root-mean-square difference of the spline from the values of the function
function _misfit(spline, ts, values, T)
    total = norm(values)
    return total == 0 ? 0.0 : norm(_spline(spline, t, T) - v for (t, v) in zip(ts, values)) / total
end

# the map from the amplitudes of the sines to the spline coefficients, c_j = Σ_k x_k sin(π k j/m)
_sines(ks, m) = [sinpi(k * j / m) for j in -1:m+1, k in ks]

# The piece i that t lies in and the values there of the four cubic B-splines that are not zero, j = i-1 … i+2.
function _piece(t, T, m)
    u = t / T * m
    i = min(floor(Int, u), m - 1)
    w = u - i
    return i, ((1 - w)^3 / 6, (3w^3 - 6w^2 + 4) / 6, (-3w^3 + 3w^2 + 3w + 1) / 6, w^3 / 6)
end

# Σ_j c_j B(t/h - j) with h = T/m, for t in [0, T]
function _spline(c, t, T)
    i, b = _piece(t, T, length(c) - 3)
    return b[1] * c[i+1] + b[2] * c[i+2] + b[3] * c[i+3] + b[4] * c[i+4]
end

# the transpose of `_spline`, Σ_n d[n] B(ts[n]/h - j) for each j
function _to_spline(ts, d, T, m)
    out = zeros(m + 3)
    for n in eachindex(ts, d)
        0 <= ts[n] <= T || continue                  # the pulse is zero there
        i, b = _piece(ts[n], T, m)
        for l in 1:4
            out[i+l] += b[l] * d[n]
        end
    end
    return out
end

function (f::WaveformPulse)(t)
    (t < 0 || t > f.T) && return zero(promote_type(Float64, typeof(t)))
    return _spline(f.spline, t, f.T)
end
(f::WaveformPulse)(p, t) = f(t)

Base.show(io::IO, f::WaveformPulse) = print(io, "WaveformPulse(", f.T, " ns, ", length(f.coefficients), " coefficients, band ", f.band, ")")
Base.show(io::IO, ::MIME"text/plain", f::Union{TonePulse,WaveformPulse}) = show(io, f)      # not the text of a function

# ---- the parameters of a pulse as one vector

_named(f::TonePulse, name) =
    name in (:cosine, :sine, :frequencies) ? getfield(f, name) :
    haskey(f.shape, name) ? f.shape[name] :
    throw(ArgumentError("free holds $(repr(name)), but the parameters of this pulse are " *
                        join((:cosine, :sine, :frequencies, keys(f.shape)...), ", ")))

# the free parameters in the order of the names
function _parameters(f::TonePulse, free)
    f.envelope === :flat && :ramp in free && iszero(f.shape.ramp) && throw(ArgumentError(
        "free holds :ramp, but a ramp of zero has no derivative. Start from a ramp above zero, such as shape=(ramp=1.0,)"))
    return Float64[x for name in free for x in _named(f, name)]
end
_parameters(f::WaveformPulse, free) = copy(f.coefficients)

# the same pulse with other values of the free parameters
function _with_parameters(f::TonePulse, free, x)
    _check_count(x, sum(name -> length(_named(f, name)), free; init=0))
    tones, shape, i = (; f.frequencies, f.cosine, f.sine), f.shape, 0
    for name in free
        if haskey(tones, name)
            n = length(tones[name])
            tones = merge(tones, (; name => x[i+1:i+n]))
            i += n
        else
            shape = merge(shape, (; name => x[i+1]))
            i += 1
        end
    end
    return TonePulse(f.T; tones..., f.envelope, shape)
end
function _with_parameters(f::WaveformPulse, free, x)
    _check_count(x, length(f.sines))
    # It was not fitted to a function, so it has no misfit.
    return WaveformPulse(f.T, f.band, _ReadOnly(collect(x)), NaN, f.sines, _sines(f.sines, length(f.spline) - 3) * x)
end
_check_count(x, n) = length(x) == n || throw(DimensionMismatch("the pulse has $n free parameters, got $(length(x)) values"))

# Σ_n d[n] ∂f(ts[n])/∂x along each free parameter x. The method for a TonePulse is in the ForwardDiff extension.
_pull(f::WaveformPulse, free, ts, d) = _sines(f.sines, length(f.spline) - 3)' * _to_spline(ts, d, f.T, length(f.spline) - 3)

# The highest frequency in GHz, for grids that must resolve the pulse. The envelope of a TonePulse widens its tones by
# about 1/sigma or 1/ramp. The width of an envelope of the user is not known and adds nothing.
_top_frequency(f::TonePulse) = Float64(maximum(abs, f.frequencies; init=0.0) + _width(f.envelope, f.shape))
_width(envelope, shape) = 0.0
_width(name::Symbol, shape) = name === :gaussian ? 1 / shape.sigma : iszero(shape.ramp) ? 0.0 : 1 / shape.ramp
_top_frequency(f::WaveformPulse) = last(f.sines) / 2f.T
_top_frequency(f) = 0.0                                                    # not known for other functions

# The times after 0 at which a pulse is not smooth. A solver that steps over one of them loses its order there, so evolution_gradient stops at
# them. At an edge the pulse or its derivative along a parameter jumps or has a kink. These are the end of the pulse, its last edge, and the
# edges of the ramps of a pulse of tones. An envelope of the user may have other edges, which are not known. At a knot only the third derivative
# in time jumps. These are the ends of the equal pieces of the spline of a waveform, without the end of the last one. `_solver_stops` reads
# the length of the pulse off the last edge and the length of a piece off the first knot, so a new method must keep both in their places.
_edges(f::WaveformPulse) = [f.T]
function _edges(f::TonePulse)
    ramp = f.envelope === :flat ? f.shape.ramp : zero(f.T)
    return iszero(ramp) ? [f.T] : [ramp, f.T - ramp, f.T]
end
_edges(f) = Float64[]                                                      # not known for other functions
# Whether the value of a pulse can jump at its last edge. It still has its last value there and is zero from the next number on.
_jumps(f::TonePulse) = !(f.envelope isa Symbol) || f.envelope === :flat && iszero(f.shape.ramp)
_jumps(f) = false
# Whether a gate of length T ends before a drive does, above rounding
_is_cut(f, T) = (edges = _edges(f); !isempty(edges) && last(edges) > T * (1 + 1e-9))
_knots(f::WaveformPulse) = range(0, f.T; length=length(f.spline) - 2)[2:end-1]
_knots(f) = Float64[]

# The parameters of the circuit that a drive was made for, or nothing where it holds none
_made_for(f) = nothing

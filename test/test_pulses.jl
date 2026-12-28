# TonePulse and WaveformPulse against their formulas, and the derivatives of their parameters against central differences.
using ForwardDiff

@testset "TonePulse" begin
    T = 25.0
    p = TonePulse(T; frequencies=[1.0], cosine=[0.3])
    zp(t) = (exp(-8t * (t - T) / T^2) - 1) / (exp(2) - 1)               # the envelope of the zero-pi paper, σ = T/4
    @test all(t -> p(t) ≈ 0.3 * zp(t) * cos(2π * t), 0:0.7:T)
    for σ in (2.0, 5.0, 40.0)                                            # the peak is one for every width
        g = TonePulse(T; frequencies=[0.0], cosine=[1.0], shape=(sigma=σ,))
        @test g(T / 2) ≈ 1 && abs(g(0.0)) < 1e-12 && abs(g(T)) < 1e-12 && maximum(g, 0:0.01:T) <= 1 + 1e-12
    end
    q = TonePulse(T; frequencies=[1.0, 2.0], cosine=[0.1, 0.2], sine=[0.3, 0.4], envelope=:flat)
    @test q(3.3) ≈ 0.1cos(6.6π) + 0.2cos(13.2π) + 0.3sin(6.6π) + 0.4sin(13.2π)
    @test q(-0.1) == 0 && q(T + 0.1) == 0 && q(nothing, 3.3) == q(3.3)
    r = TonePulse(T; frequencies=[0.0], cosine=[1.0], envelope=:flat, shape=(ramp=2.0,))
    @test r(0.0) == 0 && r(1.0) ≈ 0.5 && r(2.0) ≈ 1 && r(12.0) == 1 && r(24.0) ≈ 0.5
    own = TonePulse(T; frequencies=[0.0], cosine=[2.0], envelope=(t, T, s) -> 3sinpi(t / T)^s.n, shape=(n=2.0,))
    @test own(T / 2) ≈ 6 && own.shape.n == 2.0                           # used as it is, not normalized
    for bad in ((; frequencies=[1.0], cosine=[1.0, 2.0]), (; frequencies=[NaN], cosine=[1.0]), (; frequencies=[1.0], cosine=[1.0], envelope=:square),
                (; frequencies=[1.0], cosine=[1.0], shape=(width=3.0,)), (; frequencies=[1.0], cosine=[1.0], envelope=:flat, shape=(ramp=13.0,)))
        @test_throws ArgumentError TonePulse(T; bad...)
    end
    @test_throws ArgumentError TonePulse(-1.0; frequencies=[1.0], cosine=[1.0])
end

@testset "WaveformPulse" begin
    T = 25.0; tone = TonePulse(T; frequencies=[0.5, 7.0], cosine=[0.3, 0.2], sine=[0.1, 0.0])
    w = WaveformPulse(tone, T; band=(0, 10))
    @test w.misfit < 2e-3 && maximum(t -> abs(w(t) - tone(t)), 0:0.013:T) < 1e-3
    @test abs(w(0.0)) < 1e-12 && abs(w(T)) < 1e-12 && w(T + 1) == 0
    @test WaveformPulse(t -> sinpi(t / T)^2, T; band=(0, 1)).misfit < 1e-3                       # any function
    @test WaveformPulse(w, T; band=(0, 10)).coefficients ≈ w.coefficients rtol = 1e-8
    lost = @test_logs (:warn, r"band") match_mode = :any WaveformPulse(tone, T; band=(0, 5))
    @test lost.misfit > 0.1
    @test_logs (:warn, r"tone at the top of the band.*Widen the band a little") WaveformPulse(tone, T; band=(0, 7))
    two = @test_logs min_level = Base.CoreLogging.Warn WaveformPulse(tone, T; band=[(0.2, 0.8), (6.5, 7.5)])
    @test length(two.coefficients) < length(w.coefficients) / 4
    @test_throws UndefKeywordError WaveformPulse(tone, T)
    @test_throws ArgumentError WaveformPulse(tone, T; band=(0.501, 0.509))                       # no sine k/2T inside
end

@testset "parameters of a pulse and their derivatives" begin
    T = 10.0; ts = collect(range(0, T; length=101)); d = sin.(3 .* ts)
    tone = TonePulse(T; frequencies=[1.0, 2.0], cosine=[0.1, 0.2], sine=[0.3, 0.4], shape=(sigma=3.0,)); all4 = (:cosine, :sine, :frequencies, :sigma)
    for (p, free, n) in ((tone, all4, 7), (tone, (:frequencies,), 2), (WaveformPulse(tone, T; band=(0, 4)), (), 80))
        x = KronFreeCircuits.TimeEvolution._parameters(p, free); g = KronFreeCircuits.TimeEvolution._pull(p, free, ts, d); @test length(x) == n
        J(y) = sum(d .* KronFreeCircuits.TimeEvolution._with_parameters(p, free, y).(ts)); v = [cos(i) for i in 1:n]
        @test dot(g, v) ≈ (J(x .+ 1e-5v) - J(x .- 1e-5v)) / 2e-5 rtol = 1e-6
    end
end

# the misfit of the waveform is the smallest one its band allows
@testset "WaveformPulse is the least-squares fit" begin
    T = 6.0; f(t) = t * (T - t)^2 * cos(3t); band = [(0.0, 0.4), (0.9, 1.3)]
    w = @test_logs (:warn, r"WaveformPulse") WaveformPulse(f, T; band)
    n = length(w.coefficients); ts = range(0, T; length=8 * 2 * 15 + 1)             # the highest sine is k = 15 = 2T * 1.25, so m = 30
    A = reduce(hcat, [KronFreeCircuits.TimeEvolution._with_parameters(w, (), 1.0 .* (1:n .== i)).(ts) for i in 1:n])
    @test w.coefficients ≈ A \ f.(ts) rtol = 1e-10
    onthegrid = norm(A * w.coefficients - f.(ts)) / norm(f.(ts))
    @test w.misfit >= onthegrid * (1 - 1e-10) && isapprox(w.misfit, onthegrid; rtol=0.05)
    @test w.band == band && w(nothing, 2.2) == w(2.2) && w(-0.1) == 0
end

@testset "a pulse refuses what it cannot represent" begin
    T = 25.0; tone(; kwargs...) = TonePulse(T; frequencies=[1.0], cosine=[1.0], kwargs...)
    @test_throws "sine" tone(sine=[1.0, 2.0])
    @test_throws "comma" tone(shape=(sigma=5.0))                          # a number, not a NamedTuple
    @test_throws "sigma" tone(shape=(sigma=0.0,))
    @test_throws "shape" tone(shape=(sigma=Inf,))
    @test_throws "shape" tone(envelope=(t, T, s) -> 1.0, shape=(n=[1.0],))
    @test_throws "T must be" TonePulse(Inf; frequencies=[1.0], cosine=[1.0])
    for band in ((10, 0), (-1, 10), (0, Inf), 10, [0, 10], Tuple{Int,Int}[])
        @test_throws ArgumentError WaveformPulse(sin, T; band)
    end
    @test_throws "T must be" WaveformPulse(sin, 0.0; band=(0, 1))
    @test_throws "finite" WaveformPulse(t -> 1 / t, T; band=(0, 1))
    @test_throws "width" KronFreeCircuits.TimeEvolution._parameters(tone(), (:cosine, :width))
    @test_throws DimensionMismatch KronFreeCircuits.TimeEvolution._with_parameters(tone(), (:cosine,), [1.0, 2.0])
    @test_throws DimensionMismatch KronFreeCircuits.TimeEvolution._with_parameters(WaveformPulse(t -> 0.0, T; band=(0, 1)), (), [1.0])
end

@testset "pulses in the hands of a solver" begin
    T = 10.0; amplitudes = [0.3]
    p = TonePulse(T; frequencies=[-2.0, 1.0], cosine=[amplitudes; 0.1]); w = WaveformPulse(p, T; band=(0, 4))
    @test p isa Function && w isa Function                                # QuantumToolbox takes no other coefficient
    @test p.shape.sigma == T / 4                                          # the default is filled in
    @test KronFreeCircuits.TimeEvolution._top_frequency(p) == 2 + 4 / T && KronFreeCircuits.TimeEvolution._top_frequency(w) == 4
    @test (@inferred p(3.0)) isa Float64 && (@inferred p(11)) === 0.0 && (@inferred w(3.0)) isa Float64 && (@inferred w(-1)) === 0.0
    cosine = [0.3, 0.1]; q = TonePulse(T; frequencies=[-2.0, 1.0], cosine); cosine[1] = 9
    @test q(3.0) == p(3.0)                                                # the pulse keeps its own numbers
    for g in (p, w)                                                       # the slope in time that the solver of a stiff problem may ask for
        @test ForwardDiff.derivative(g, 3.3) ≈ (g(3.3 + 1e-6) - g(3.3 - 1e-6)) / 2e-6 rtol = 1e-6
    end
end

@testset "derivatives of the shapes of the other envelopes" begin
    T = 10.0; ts = collect(range(0, T; length=101)); d = cos.(ts); common = (frequencies=[0.3], cosine=[0.5], sine=[0.2])
    for (p, name) in ((TonePulse(T; common..., envelope=:flat, shape=(ramp=2.05,)), :ramp),
                      (TonePulse(T; common..., envelope=(t, T, s) -> sinpi(t / T)^s.n, shape=(n=2.0,)), :n))
        free = (name, :sine); x = KronFreeCircuits.TimeEvolution._parameters(p, free)
        J(y) = sum(d .* KronFreeCircuits.TimeEvolution._with_parameters(p, free, y).(ts))
        @test KronFreeCircuits.TimeEvolution._pull(p, free, ts, d) ≈
              [(J(x + 1e-5e) - J(x - 1e-5e)) / 2e-5 for e in ([1, 0], [0, 1])] rtol = 1e-6
    end
end

@testset "the misfit sees content that folds into the band" begin
    T = 25.0; folds(f, band) = @test_logs (:warn, r"band") WaveformPulse(f, T; band)
    difference(w, f) = (ts = range(0, T; length=100_003); norm(w.(ts) - f.(ts)) / norm(f.(ts)))
    single = TonePulse(T; frequencies=[7.0], cosine=[0.3])                # the fit grid of this band has 7.04 points per ns
    full = WaveformPulse(TonePulse(T; frequencies=[0.1, 7.0], cosine=[0.3, 0.2]), T; band=(0, 10))
    for f in (single, full)
        w = folds(f, (0, 0.22))
        @test w.misfit ≈ difference(w, f) rtol = 0.2
    end
    for n in (1, 2, 8, 13, 25, 50, 100, 1000)                             # multiples of that rate, also those that a fixed offset misses
        @test folds(t -> sinpi(t / T) * cospi(2 * (7.04n + 0.1) * t), (0, 0.22)).misfit > 0.3
    end
    @test_throws "finite" WaveformPulse(t -> 7.04t ≈ round(7.04t) ? 0.0 : NaN, T; band=(0, 0.22))
end

@testset "a ramp of zero length" begin
    T = 10.0; ts = collect(range(0, T; length=11)); flat = TonePulse(T; frequencies=[0.3], cosine=[0.5], sine=[0.2], envelope=:flat)
    @test_throws "ramp above zero" KronFreeCircuits.TimeEvolution._parameters(flat, (:cosine, :ramp))
    @test_throws "ramp above zero" KronFreeCircuits.TimeEvolution._pull(flat, (:cosine, :ramp), ts, ones(11))
    @test KronFreeCircuits.TimeEvolution._pull(flat, (:cosine, :sine), ts, ones(11)) ≈ [sum(cospi.(0.6 .* ts)), sum(sinpi.(0.6 .* ts))]
    @test all(isfinite, KronFreeCircuits.TimeEvolution._pull(flat, (:cosine, :sine, :frequencies), ts, ones(11)))
    @test all(t -> isfinite(ForwardDiff.derivative(flat, t)), (0.0, 5.0, T))
end

@testset "a pulse as data" begin
    T = 25.0; tone = TonePulse(T; frequencies=[0.5, 7.0], cosine=[0.3, 0.2]); w = WaveformPulse(tone, T; band=(0, 10))
    @test_throws Exception w.coefficients .*= 2                           # the spline would not follow
    @test_throws Exception w.coefficients[1] = 2.0
    x = copy(w.coefficients); x .*= 2
    @test x isa Vector{Float64} && x ≈ 2 .* w.coefficients && length(w.coefficients) == 500
    @test isnan(KronFreeCircuits.TimeEvolution._with_parameters(w, (), x).misfit)
    for f in (tone, w)
        @test_throws "longer than T" WaveformPulse(f, T - 1; band=(0, 10))
    end
    for name in (:cosine, :sine, :frequencies)
        @test_throws "names" TonePulse(T; frequencies=[1.0], cosine=[1.0], envelope=(t, T, s) -> 1.0, shape=(; name => 1.0))
    end
    @test KronFreeCircuits.TimeEvolution._top_frequency(WaveformPulse(t -> 0.0, 95.6; band=(14.9, 15.0))) ≈ 15    # 15 is k/2T up to rounding
    ramped = TonePulse(T; frequencies=[1.0], cosine=[1.0], envelope=:flat, shape=(ramp=2.0,))
    own = TonePulse(T; frequencies=[1.0], cosine=[1.0], envelope=(t, T, s) -> 1.0)
    @test KronFreeCircuits.TimeEvolution._top_frequency.((ramped, own, TonePulse(T; frequencies=[1.0], cosine=[1.0], envelope=:flat))) == (1.5, 1.0, 1.0)
    @test repr(tone) == repr("text/plain", tone) == "TonePulse(25.0 ns, 2 tones, envelope :gaussian)"
    @test repr(w) == repr("text/plain", w) == "WaveformPulse(25.0 ns, 500 coefficients, band [(0.0, 10.0)])"
end

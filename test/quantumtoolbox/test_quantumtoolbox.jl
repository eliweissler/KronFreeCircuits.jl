using KronFreeCircuits: operator

# Two coupled transmons, every product state kept at the top, so the dressed basis (n = 36) and the bare basis
# span the same space. Real: charge-basis leaves (n_g only shifts their diagonal). Complex: periodic-grid leaves.
spec = load_spec(fixture("two_transmons.json"))
_extra(b) = b isa ChargeBasis ? exp2pin(0.1) : expiphi(1)      # exp2pin is a complex-character port on a real node
leaf(i, b) = Node([Symbol("phi_$i") => b]; keep=lowest(6), ports=[(Symbol("phi_$i"), q) for q in (nport(), _extra(b))])
top(b) = Node([leaf(1, b), leaf(2, b)]; solver=Dense(), keep=lowest(36), ports=[(:phi_1, nport()), (:phi_1, _extra(b))])
const SYSTEMS = [(:real, materialize(top(ChargeBasis(15)), spec, two_transmons_params(g=0.3))),
                 (:complex, materialize(top(PeriodicGrid(32)), spec, two_transmons_params(g=0.3)))]
@test arithmetic(SYSTEMS[1][2]) === :real && arithmetic(SYSTEMS[2][2]) === :complex

# The first to_lab with a bare interaction frame in the process logs the conversion order (`@info`) and no later call
# does, whatever the logger. So that call happens here, before any other test calls to_lab, inside @test_logs, and no
# later test prints it. Dressed frames, lab frames and frames built by hand never log, a broadcast over saved states
# logs once.
const _REMINDER = "to_lab with a bare-basis frame returns the state in the bare basis in the lab frame. For the " *
                  "dressed basis call to_dressed on the result, not before."
# The extension loads from a valid cache under the flags of this run. A method defined twice in it, for one, makes its
# precompilation fail, and Julia then loads it without a cache and with only a warning. Not asserted when caches are
# off or coverage is on, since then no cache is expected.
@testset "the extension is precompiled" begin
    ext = Base.get_extension(KronFreeCircuits, :KronFreeCircuitsQuantumToolboxExt)
    @test ext !== nothing
    o = Base.JLOptions()
    if o.use_compiled_modules == 1 && o.code_coverage == 0
        @test Base.isprecompiled(Base.PkgId(ext))
    end
end

@testset "to_lab reminds of the conversion order once" begin
    ω = [0.0, 1.0, 2.5]; ψ = ComplexF64[1, 0, 0]; ρ = ψ * ψ'
    @test_logs to_lab(Frame(ω, false, :dressed), ψ, 0.3)
    @test_logs to_lab(Frame(ω, true, :dressed), Qobj(ρ; dims=3), 0.3)
    @test_logs to_lab(Frame(nothing, false, :bare), ψ, 0.3)
    @test_logs to_lab(Frame(nothing, true, :bare), Qobj(ρ; dims=3), 0.3)
    @test_logs to_lab(Frame(ω, true), ρ, 0.3)
    @test_throws ArgumentError to_lab(Frame(ω, false, :bare), ρ, 0.3)                   # refused before any log
    @test_logs (:info, _REMINDER) to_lab.(Ref(Frame(ω, false, :bare)), [ψ, ψ, ψ], [0.1, 0.2, 0.3])
    @test_logs to_lab(Frame(ω, true, :bare), Qobj(ρ; dims=3), 0.3)                       # once per session
    # a refused call, whatever it throws, leaves the reminder for the first call that succeeds
    KronFreeCircuits.TimeEvolution._REMINDED[] = false
    fb = Frame(ω, false, :bare); fbd = Frame(ω, true, :bare)
    @test_logs @test_throws DimensionMismatch to_lab(fb, ComplexF64[1, 2], 0.1)          # wrong length
    @test_logs @test_throws DimensionMismatch to_lab(fbd, ψ, 0.1)                        # a density frame on a ket
    @test_logs @test_throws DimensionMismatch to_lab(fb, ψ, 0.1; density=true)           # density=true on a ket
    @test_logs @test_throws DimensionMismatch to_lab(fb, Qobj(ψ; type=Ket(), dims=3), 0.1; density=true)
    @test_logs @test_throws ArgumentError to_lab(fb, ψ, 0.1; density=1)
    @test_logs @test_throws ArgumentError to_lab(fb, [ψ, ψ], 0.1)
    @test !KronFreeCircuits.TimeEvolution._REMINDED[]
    @test_logs (:info, _REMINDER) to_lab(fb, Qobj(ψ; type=Ket(), dims=3), 0.1)
    @test KronFreeCircuits.TimeEvolution._REMINDED[]
    @test_logs to_lab(fb, ψ, 0.1)
end

dense_operator(O) = O * Matrix{ComplexF64}(I, size(O)...)
errmsg(f) = try f(); nothing catch e; e isa ArgumentError ? e.msg : e end

@testset "static objects ($kind)" for (kind, sys) in SYSTEMS
    E = energies(sys); V = eigenvectors(sys); N = 36
    @test qt_hamiltonian(sys).data ≈ 2π * Diagonal(E .- E[1])
    @test size(qt_hamiltonian(sys; n=10)) == (10, 10)

    Href = 2π * (dense_operator(operator(sys)) - E[1] * I)
    x = randn(ComplexF64, N)
    y = similar(x); mul!(y, qt_hamiltonian(sys; basis=:bare).data, x)
    @test y ≈ Href * x
    X = randn(ComplexF64, N, 3)
    Y = similar(X); mul!(Y, qt_hamiltonian(sys; basis=:bare, batch=true).data, X)
    @test Y ≈ Href * X

    @test qt_operator(sys, (:phi_1, nport())).data ≈ port(sys, :phi_1, nport())
    @test size(qt_operator(sys, (:phi_1, nport()); n=10)) == (10, 10)
    Pref = dense_operator(port_operator(sys, (:phi_1, nport())))
    mul!(y, qt_operator(sys, (:phi_1, nport()); basis=:bare).data, x)
    @test y ≈ Pref * x

    p11 = LinearIndices((6, 6))[1, 1]
    kf = qt_ket(sys, (1, 1); basis=:bare)
    @test isket(kf) && kf.data == Float64.(1:N .== p11)
    @test to_dressed(sys, kf).data ≈ conj(V[p11, :])
    @test size(to_dressed(sys, kf; n=10)) == (10,)
    kd = qt_ket(sys, (1, 1))
    @test isket(kd) && kd.data == Float64.(1:N .== dressed_index(sys, (1, 1)))

    B = qt_ket(sys, [(1, 1), (2, 1)])
    @test isoper(B) && size(B) == (N, 2)
    @test B.data[:, 1] == qt_ket(sys, (1, 1)).data && B.data[:, 2] == qt_ket(sys, (2, 1)).data
    Bf = qt_ket(sys, [(1, 1), (2, 1)]; basis=:bare)
    @test to_dressed(sys, Bf).data ≈ V' * Bf.data && size(to_dressed(sys, Bf)) == (N, 2)

    @test occursin("37", errmsg(() -> qt_hamiltonian(sys; n=37)))
    @test occursin("bogus", errmsg(() -> qt_hamiltonian(sys; basis=:bogus)))
    @test occursin("(7, 1)", errmsg(() -> qt_ket(sys, (7, 1))))
    @test occursin("(7, 1)", errmsg(() -> qt_ket(sys, (7, 1); basis=:bare)))
    @test occursin("37", errmsg(() -> qt_operator(sys, (:phi_1, nport()); n=37)))
    if CUDA.functional()
        # what stays on the host in the dressed basis, and the refusal says what runs on the device
        for f in (() -> qt_hamiltonian(sys; on=CuArray), () -> qt_operator(sys, (:phi_1, nport()); on=CuArray),
                  () -> drive_hamiltonian(sys, [(:phi_1, nport()) => (p, t) -> 0.05 * cos(t)]; on=CuArray))
            m = errmsg(f)
            @test m isa String && occursin("on = CuArray", m) && occursin("leave out on", m) && occursin("frame=:interaction", m) &&
                  occursin("basis=:bare", m) && occursin("Qobj(CuArray(O.data); dims=n)", m)
        end
        @test qt_ket(sys, (1, 1); on=CuArray).data isa CuArray && Array(qt_ket(sys, [(1, 1), (2, 1)]; on=CuArray).data) == B.data
    end
end

# `on` is Array or a device array type. A symbol, a host array type other than Array, an abstract or wrapper array type
# and a value that is no type are refused by every entry point, in both bases, before anything is built
@testset "on is validated ($kind)" for (kind, sys) in SYSTEMS
    key = (:phi_1, nport()); dr = [key => (p, t) -> 0.05 * cos(t)]
    for on in (:gpu, Vector, Matrix{ComplexF64}, "CuArray", nothing, identity, AbstractArray, DenseArray, SubArray, Diagonal,
               KronFreeCircuits.SparseArrays.SparseMatrixCSC, BitArray), basis in (:dressed, :bare)
        calls = Any[() -> qt_hamiltonian(sys; basis, on), () -> qt_operator(sys, key; basis, on),
                    () -> qt_ket(sys, (1, 1); basis, on), () -> drive_hamiltonian(sys, dr; basis, on),
                    () -> drive_hamiltonian(sys, dr; basis, on, frame=:interaction), () -> drive_liouvillian(sys, dr; basis, on)]
        for f in calls
            m = errmsg(f)
            @test m isa String && occursin("on must be Array for the host or a device array type", m) && occursin(repr(on), m)
        end
    end
end

# drives in any container but a vector, one pair, a tuple, a Dict, a generator, a NamedTuple, a Set or nothing, is an
# ArgumentError naming the accepted form, on both builders
@testset "drives in another container ($kind)" for (kind, sys) in SYSTEMS
    key = (:phi_1, nport()); f = (p, t) -> 0.05 * cos(t)
    for d in (key => f, (key => f,), (key, f), Dict(key => f), (key => f for _ in 1:1), (a=key => f,), Set([key => f]), nothing),
        build in (drive_hamiltonian, drive_liouvillian),
        basis in (:dressed, :bare)
        m = errmsg(() -> build(sys, d; basis))
        @test m isa String && occursin("drives must be a Vector of pairs key => f", m) && occursin(string(typeof(d)), m)
        m = errmsg(() -> build(sys, d, sys.root.node.children[1]; basis))
        @test m isa String && occursin("drives must be a Vector of pairs key => f", m)
    end
    for build in (drive_hamiltonian, drive_liouvillian), basis in (:dressed, :bare)      # the form of a drive that optimize_pulse takes
        m = errmsg(() -> build(sys, [key => (f, (x, θ) -> x)]; basis))
        @test m isa String && occursin("belongs to optimize_pulse", m)
    end
end

# The old name of the bare basis is rejected by every function that takes `basis`, on every path
@testset "basis=:free is rejected ($kind)" for (kind, sys) in SYSTEMS
    msg = "basis must be :dressed or :bare, got :free"
    key = (:phi_1, nport()); f = (p, t) -> 0.05 * cos(t)
    child = sys.root.node.children[1]
    rejected = [() -> qt_hamiltonian(sys; basis=:free), () -> qt_hamiltonian(sys, child; basis=:free),
                () -> qt_operator(sys, key; basis=:free), () -> qt_operator(sys, key, child; basis=:free),
                () -> qt_ket(sys, (1, 1); basis=:free), () -> qt_ket(sys, [(1, 1), (2, 1)]; basis=:free),
                () -> qt_ket(sys, (2,), child; basis=:free),
                () -> drive_hamiltonian(sys, [key => f]; basis=:free),
                () -> drive_hamiltonian(sys, [key => f]; basis=:free, frame=:interaction),
                () -> drive_hamiltonian(sys, [key => f]; basis=:free, batch=true),
                () -> drive_hamiltonian(sys, [key => f], child; basis=:free, frame=:interaction),
                () -> qt_hamiltonian(sys; basis=:free, n=37),        # the basis is checked before n
                () -> qt_ket(sys, (7, 1); basis=:free)]              # and before the label
    for g in rejected
        @test_throws ArgumentError(msg) g()
    end
    if CUDA.functional()
        for g in (() -> qt_hamiltonian(sys; basis=:free, on=CuArray), () -> qt_ket(sys, (1, 1); basis=:free, on=CuArray),
                  () -> drive_hamiltonian(sys, [key => f]; basis=:free, frame=:interaction, on=CuArray, batch=true))
            @test_throws ArgumentError(msg) g()
        end
    end
end
@test_throws ArgumentError("basis must be :dressed or :bare, got :Bare") qt_hamiltonian(SYSTEMS[1][2]; basis=:Bare)

# The docstrings do not bring back the old name of the bare basis
@testset "docstrings name the bare basis" begin
    for fn in (qt_hamiltonian, qt_operator, qt_ket, to_dressed, drive_hamiltonian, drive_liouvillian)
        d = string(Base.Docs.doc(fn))
        @test !occursin(":free", d)
        @test !occursin("matrix-free basis", d) && !occursin("matrix free basis", d)
    end
end

const TLIST = collect(range(0, 20; length=21))
evolve(H, ψ0) = sesolve(H, ψ0, TLIST; reltol=1e-10, abstol=1e-12, progress_bar=Val(false)).states[end]
function drive_of(sys)
    E = energies(sys); ωd = 2π * (E[2] - E[1])
    return (p, t) -> 0.05 * cos(ωd * t)
end
const LABELS = [(1, 1), (2, 1), (1, 2)]

@testset "lab drives ($kind)" for (kind, sys) in SYSTEMS
    f = drive_of(sys)
    drives = [(:phi_1, nport()) => f]
    Hd, frd = drive_hamiltonian(sys, drives; n=36)
    Hf, frf = drive_hamiltonian(sys, drives; basis=:bare)
    @test frd.ω === nothing && frf.ω === nothing

    # the same physical initial state in both bases: the product state (2, 1), and its dressed amplitudes
    ψf0 = qt_ket(sys, (2, 1); basis=:bare)
    ψd = evolve(Hd, to_dressed(sys, ψf0))
    ψf = evolve(Hf, ψf0)
    @test isapprox(to_dressed(sys, ψf).data, ψd.data; atol=1e-7)

    # partial propagator: an N×3 block evolves as three single kets
    Hfb, _ = drive_hamiltonian(sys, drives; basis=:bare, batch=true)
    Bf = evolve(Hfb, qt_ket(sys, LABELS; basis=:bare))
    for (j, l) in enumerate(LABELS)
        @test isapprox(Bf.data[:, j], evolve(Hf, qt_ket(sys, l; basis=:bare)).data; atol=1e-7)
    end
    Bd = evolve(Hd, qt_ket(sys, LABELS))
    for (j, l) in enumerate(LABELS)
        @test isapprox(Bd.data[:, j], evolve(Hd, qt_ket(sys, l)).data; atol=1e-7)
    end

    # the other formed port: complex-character on the real system (exp2pin), expiphi on the complex one
    drives2 = [(:phi_1, kind === :real ? exp2pin(0.1) : expiphi(1)) => f]
    ψd2 = evolve(first(drive_hamiltonian(sys, drives2; n=36)), to_dressed(sys, ψf0))
    ψf2 = evolve(first(drive_hamiltonian(sys, drives2; basis=:bare)), ψf0)
    @test isapprox(to_dressed(sys, ψf2).data, ψd2.data; atol=1e-7)

    @test errmsg(() -> drive_hamiltonian(sys, [(:phi_2, n2port()) => f])) isa String
    @test errmsg(() -> drive_hamiltonian(sys, [(:phi_2, n2port()) => f]; basis=:bare)) isa String
    @test occursin("bogus", errmsg(() -> drive_hamiltonian(sys, drives; frame=:bogus)))
end

@testset "to_lab on arrays" begin
    ψ = [1.0, 2.0]
    @test to_lab(Frame(nothing), ψ, 3.0) === ψ
    @test to_lab(Frame([0.0, 1.0]), [1.0, 1.0], π) ≈ [1, -1]
    @test to_lab(Frame([0.0, 1.0]), [1.0 2.0; 1.0 2.0], π; density=false) ≈ [1 2; -1 -2]     # a square block needs the keyword
    @test_throws ArgumentError to_lab(Frame([0.0, 1.0]), [1.0 2.0; 1.0 2.0], π)
end

@testset "interaction picture ($kind)" for (kind, sys) in SYSTEMS
    f = drive_of(sys)
    drives = [(:phi_1, nport()) => f]
    T = TLIST[end]
    for basis in (:dressed, :bare)
        kw = basis === :dressed ? (; n=36) : (; basis=:bare)
        ket(l) = basis === :dressed ? qt_ket(sys, l) : qt_ket(sys, l; basis=:bare)
        Hl, _ = drive_hamiltonian(sys, drives; kw...)
        Hi, fr = drive_hamiltonian(sys, drives; frame=:interaction, kw...)
        @test fr.ω isa Vector{Float64} && length(fr.ω) == 36
        ψ0 = ket((2, 1))
        @test isapprox(to_lab(fr, evolve(Hi, ψ0), T).data, evolve(Hl, ψ0).data; atol=1e-7)

        Hlb, _ = drive_hamiltonian(sys, drives; batch=true, kw...)
        Hib, frb = drive_hamiltonian(sys, drives; frame=:interaction, batch=true, kw...)
        B0 = ket(LABELS)
        Bi = evolve(Hib, B0)
        @test size(to_lab(frb, Bi, T)) == (36, 3)
        @test isapprox(to_lab(frb, Bi, T).data, evolve(Hlb, B0).data; atol=1e-7)
    end
    @test drive_hamiltonian(sys, drives; n=36, frame=:interaction)[2].ω ≈ 2π * (energies(sys) .- energies(sys)[1])

    # no drives: the dressed interaction-picture Hamiltonian vanishes and the state stays put
    Hi0, _ = drive_hamiltonian(sys, Pair[]; frame=:interaction, n=36)
    ψ0 = qt_ket(sys, (2, 1))
    @test isapprox(evolve(Hi0, ψ0).data, ψ0.data; atol=1e-12)
end

@testset "no drives, every basis and frame ($kind)" for (kind, sys) in SYSTEMS
    Ω = 2π * (energies(sys) .- energies(sys)[1])
    T = TLIST[end]
    ψd0 = qt_ket(sys, (2, 1))
    i = dressed_index(sys, (2, 1))
    ψd = evolve(first(drive_hamiltonian(sys, Pair[])), ψd0)                         # dressed lab: H0 alone
    @test isapprox(ψd.data, cis(-Ω[i] * T) .* ψd0.data; atol=1e-7)
    ψf0 = qt_ket(sys, (2, 1); basis=:bare)
    ψfl = evolve(first(drive_hamiltonian(sys, Pair[]; basis=:bare)), ψf0)
    @test isapprox(to_dressed(sys, ψfl).data, cis.(-Ω .* T) .* to_dressed(sys, ψf0).data; atol=1e-7)
    Hfi, fr = drive_hamiltonian(sys, Pair[]; basis=:bare, frame=:interaction)
    @test isapprox(to_lab(fr, evolve(Hfi, ψf0), T).data, ψfl.data; atol=1e-7)
end

@testset "GPU ($kind)" for (kind, sys) in SYSTEMS
    if !CUDA.functional()
        @test_skip "no functional CUDA device"
    else
        f = drive_of(sys)
        drives = [(:phi_1, nport()) => f]
        # 2 ns, not 20: at 36 states the device is kernel-launch bound (20 ns took ~10 min per system)
        tg = [0.0, 1.0, 2.0]
        evolve_g(H, ψ0) = sesolve(H, ψ0, tg; reltol=1e-10, abstol=1e-12, progress_bar=Val(false)).states[end]
        T = tg[end]
        for frame in (:lab, :interaction), batch in (false, true)
            ket(on) = batch ? qt_ket(sys, LABELS; basis=:bare, on) : qt_ket(sys, (2, 1); basis=:bare, on)
            ψ0g = ket(CuArray)
            @test ψ0g.data isa CuArray
            Hc, frc = drive_hamiltonian(sys, drives; basis=:bare, frame, batch)
            Hg, frg = drive_hamiltonian(sys, drives; basis=:bare, frame, batch, on=CuArray)
            ψc = evolve_g(Hc, ket(Array))
            ψg = evolve_g(Hg, ψ0g)
            @test ψg.data isa CuArray
            @test isapprox(Array(ψg.data), ψc.data; atol=1e-7)
            lg = to_lab(frg, ψg, T)
            @test lg.data isa CuArray
            @test isapprox(Array(lg.data), to_lab(frc, ψc, T).data; atol=1e-7)
        end
        @test to_dressed(sys, qt_ket(sys, (2, 1); basis=:bare, on=CuArray)).data ≈
              to_dressed(sys, qt_ket(sys, (2, 1); basis=:bare)).data
    end
end

@testset "dressed interaction picture takes a ket or a block ($kind)" for (kind, sys) in SYSTEMS
    drives = [(:phi_1, nport()) => drive_of(sys)]
    Hi, fr = drive_hamiltonian(sys, drives; frame=:interaction, n=36)              # default batch = false
    Hl, _ = drive_hamiltonian(sys, drives; n=36)
    B0 = qt_ket(sys, LABELS)
    @test isapprox(to_lab(fr, evolve(Hi, B0), TLIST[end]).data, evolve(Hl, B0).data; atol=1e-7)
    ψ0 = qt_ket(sys, (2, 1))
    Hib, frb = drive_hamiltonian(sys, drives; frame=:interaction, n=36, batch=true)
    @test isapprox(to_lab(frb, evolve(Hib, ψ0), TLIST[end]).data, evolve(Hl, ψ0).data; atol=1e-7)
end

const _QTX = Base.get_extension(KronFreeCircuits, :KronFreeCircuitsQuantumToolboxExt)
const P0 = QuantumToolbox.NullParameters()
# The bytes one call allocates, as the smallest of nine calls. A single `@allocated` reads a counter of the whole
# process and now and then catches a few hundred bytes to a few kB that are not the call's (17 in 53240 identical
# warm calls of one count), so a bound or an equality on one measurement fails with nothing wrong.
macro min_allocated(ex)
    return :(minimum((@allocated $(esc(ex))) for _ in 1:9))
end
const F0 = (p, t) -> 0.05 * cos(t)                                         # 0.05 GHz at t = 0
# H(t) x of a matrix-free QobjEvo, in place, as sesolve applies it
apply_at(H, x, t) = (w = similar(x); H.data(w, x, x, P0, t); w)
phase(Ω, t, M) = cis.(Ω .* t) .* M .* transpose(cis.(-Ω .* t))           # e^{iΩt} M e^{−iΩt}

@testset "drive terms are 2π f(t) O, on n < N kept states ($kind)" for (kind, sys) in SYSTEMS
    E = energies(sys); n = 10; t = 0.7
    key = (:phi_1, nport())
    P = port(sys, key...)[1:n, 1:n]
    Hd, fr = drive_hamiltonian(sys, [key => F0]; n)
    @test fr.ω === nothing && size(Hd) == (n, n)
    @test Hd(P0, t).data ≈ 2π * (Diagonal(E[1:n] .- E[1]) + F0(P0, t) * P)
    Hi, fri = drive_hamiltonian(sys, [key => F0]; n, frame=:interaction)
    @test fri.ω ≈ 2π * (E[1:n] .- E[1])
    @test Hi(P0, t).data ≈ phase(fri.ω, t, 2π * F0(P0, t) * P)
    @test size(qt_ket(sys, LABELS; n)) == (n, 3)

    # bare basis, lab and interaction picture: the same terms, applied
    H0 = dense_operator(operator(sys)) - E[1] * I
    Pf = dense_operator(port_operator(sys, key))
    x = randn(ComplexF64, 36)
    Hf, _ = drive_hamiltonian(sys, [key => F0]; basis=:bare)
    @test apply_at(Hf, x, t) ≈ 2π * (H0 + F0(P0, t) * Pf) * x
    Hfi, frf = drive_hamiltonian(sys, [key => F0]; basis=:bare, frame=:interaction)
    ωa = [(Ea = energies(sys, ch); 2π .* (Ea .- Ea[1])) for ch in sys.root.node.children]
    @test reshape(frf.ω, 6, 6) ≈ ωa[1] .+ ωa[2]'                          # the frame of the individual subsystems
    @test apply_at(Hfi, x, t) ≈ phase(frf.ω, t, 2π * (H0 + F0(P0, t) * Pf) - Diagonal(frf.ω)) * x
end

@testset "dressed interaction picture rotates the state, not the matrix ($kind)" for (kind, sys) in SYSTEMS
    # a real-character and a complex-character port at once: the real split and the complex product in one call
    extra = (:phi_1, _extra(first(sys.root.node.children[1].children).second))
    drives = [(:phi_1, nport()) => F0, extra => (p, t) -> 0.03 * sin(2t)]
    n = 36; t = 0.7
    Hi, _ = drive_hamiltonian(sys, drives; n, frame=:interaction)
    L = Hi.data
    @test !(L isa QuantumToolbox.SciMLOperators.MatrixOperator)           # H_I(t) is not formed to apply it
    M = Hi(P0, t).data                                                     # but can be, on request
    E = energies(sys); Ω = 2π * (E .- E[1])
    @test M ≈ phase(Ω, t, 2π * (F0(P0, t) * port(sys, :phi_1, nport()) + 0.03 * sin(2t) * port(sys, extra...)))
    for v in (randn(ComplexF64, n), randn(ComplexF64, n, 3), randn(ComplexF64, n))   # widths change and change back
        w = similar(v)
        L(w, v, v, P0, t)
        @test w ≈ M * v
        w0 = randn(ComplexF64, size(v)); w5 = copy(w0)
        L(w5, v, v, P0, t, 2.0, -0.5)
        @test w5 ≈ 2 * M * v - 0.5 * w0
        @test L(v, v, P0, t) ≈ M * v                                       # out of place
        @test (@min_allocated L(w, v, v, P0, t)) < 256                         # no n×m buffer per call
    end
    @test all(isconcretetype, fieldtypes(typeof(L)))
end

# The real ports with a real coefficient are added into one matrix before a wide block is multiplied, and every other
# drive has a product of its own. Each mix of ports and coefficients gives the matrix H_I(t) times the block, and so do
# the transpose, the conjugate and the adjoint.
@testset "many drives on a block in the dressed interaction picture" begin
    n = 9; t = 0.7
    real_, complex_ = (p, t) -> 0.3cos(t), (p, t) -> 0.2cis(t)
    typed, zero_ = (p, t) -> complex(0.4sin(t)), (p, t) -> 0.0             # a real value of complex type, a pulse that has ended
    A(k) = [sin(k + 3i + 5j) for i in 1:n, j in 1:n]                       # neither symmetric nor Hermitian
    C(k) = A(k) + im * A(k + 0.5)
    mixes = ["one real" => ((A(1),), (real_,), false), "real ports" => ((A(1), A(2), A(3)), (real_, typed, real_), true),
             "one of them on" => ((A(1), A(2)), (real_, zero_), false), "all off" => ((A(1), A(2)), (zero_, zero_), false),
             "complex coefficients" => ((A(1), A(2)), (complex_, complex_), false),
             "complex ports" => ((C(1), C(2)), (real_, complex_), false),
             "all kinds" => ((C(1), A(1), A(2), C(2), A(3), A(4)), (real_, real_, complex_, complex_, typed, zero_), true),
             "no drive" => ((), (), false)]
    Ω = [0.37i^2 for i in 1:n]
    H(ops, fs, t) = phase(Ω, t, sum(f(P0, t) * P for (P, f) in zip(ops, fs); init=zeros(ComplexF64, n, n)))
    @testset "$name" for (name, (ops, fs, summed)) in mixes
        L = _QTX._dressed_driven(_QTX.DressedInteraction(Ω, ops, map(_QTX.AnyDrive, fs)))
        for m in (1, 2, 40, 5, 40), s in (t, 2t)                            # the width and the time change and change back
            QuantumToolbox.SciMLOperators.update_coefficients!(L, nothing, P0, s)
            M = H(ops, fs, s)
            @test convert(AbstractMatrix, L) ≈ M
            v = randn(ComplexF64, n, m); w0 = randn(ComplexF64, n, m)
            for (F, G) in ((L, M), (transpose(L), transpose(M)), (conj(L), conj(M)), (L', M'))
                @test mul!(similar(v), F, v) ≈ G * v
                @test mul!(copy(w0), F, v, 2.0, -0.5) ≈ 2 * G * v - 0.5 * w0
            end
            w = similar(v)
            @test (@min_allocated mul!(w, L, v)) < 256
            @test (@min_allocated QuantumToolbox.SciMLOperators.update_coefficients!(L, v, P0, s)) <= 32length(fs)
            m == 1 && @test isempty(L.op.M)                                 # no n×n buffer for a ket
        end
        @test isempty(L.op.M) == !summed                                   # nor where there is nothing to add up
        N = QuantumToolbox.SciMLOperators.update_coefficients(L, nothing, P0, t)
        @test N.op.M !== L.op.M && isempty(N.op.M)                         # a new object has a buffer of its own
        @test all(isconcretetype, fieldtypes(typeof(L.op)))
    end
end

@testset "drives on a child node ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node.children[1]                                       # leaf phi_1: 6 kept of its 31 or 32
    key = (:phi_1, nport())
    El = energies(sys, node); t = 0.7
    Hd, _ = drive_hamiltonian(sys, [key => F0], node)
    @test size(Hd) == (6, 6)
    @test Hd(P0, t).data ≈ 2π * (Diagonal(El .- El[1]) + F0(P0, t) * port(sys, key..., node))
    H0 = dense_operator(operator(sys, node)) - El[1] * I
    N = size(H0, 1)
    x = randn(ComplexF64, N)
    Hf, _ = drive_hamiltonian(sys, [key => F0], node; basis=:bare)
    @test apply_at(Hf, x, t) ≈ 2π * (H0 + F0(P0, t) * dense_operator(port_operator(sys, key, node))) * x
    Hfi, fr = drive_hamiltonian(sys, [key => drive_of(sys)], node; basis=:bare, frame=:interaction)
    Hfl, _ = drive_hamiltonian(sys, [key => drive_of(sys)], node; basis=:bare)
    ψ0 = qt_ket(sys, (2,), node; basis=:bare)
    @test size(ψ0) == (N,)
    short(H) = sesolve(H, ψ0, [0.0, 2.0]; reltol=1e-10, abstol=1e-12, progress_bar=Val(false)).states[end]  # stiff leaf
    @test isapprox(to_lab(fr, short(Hfi), 2.0).data, short(Hfl).data; atol=1e-7)
end

@testset "complex-character port in the interaction picture ($kind)" for (kind, sys) in SYSTEMS
    drives = [(:phi_1, _extra(first(sys.root.node.children[1].children).second)) => drive_of(sys)]
    for kw in ((; n=36), (; basis=:bare))
        ψ0 = haskey(kw, :n) ? qt_ket(sys, (2, 1)) : qt_ket(sys, (2, 1); basis=:bare)
        Hi, fr = drive_hamiltonian(sys, drives; frame=:interaction, kw...)
        Hl, _ = drive_hamiltonian(sys, drives; kw...)
        @test isapprox(to_lab(fr, evolve(Hi, ψ0), TLIST[end]).data, evolve(Hl, ψ0).data; atol=1e-7)
    end
end

@testset "joint-port drives ($kind)" for (kind, sys) in SYSTEMS
    # n1 n2 at the root: no node stores it (joint ports are formed for ancestors), so the dressed basis projects the
    # product-basis operator onto the kept states
    J = [(:phi_1, nport()), (:phi_2, nport())]
    E = energies(sys); V = eigenvectors(sys); t = 0.7
    PJ = V' * dense_operator(port_operator(sys, J)) * V
    Hd, _ = drive_hamiltonian(sys, [J => F0]; n=36)
    @test Hd(P0, t).data ≈ 2π * (Diagonal(E .- E[1]) + F0(P0, t) * PJ)
    @test qt_operator(sys, J; n=10).data ≈ PJ[1:10, 1:10]
    ψf0 = qt_ket(sys, (2, 1); basis=:bare)
    ψd = evolve(first(drive_hamiltonian(sys, [J => drive_of(sys)]; n=36)), to_dressed(sys, ψf0))
    ψf = evolve(first(drive_hamiltonian(sys, [J => drive_of(sys)]; basis=:bare)), ψf0)
    @test isapprox(to_dressed(sys, ψf).data, ψd.data; atol=1e-7)
end

@testset "matrix-free callables on a real vector ($kind)" for (kind, sys) in SYSTEMS
    E = energies(sys)
    xr = randn(36)
    Href = 2π * (dense_operator(operator(sys)) - E[1] * I)
    F = qt_hamiltonian(sys; basis=:bare).data
    @test F(xr, xr, P0, 0.0) ≈ Href * xr                                   # out of place: a complex result
    Hi, fri = drive_hamiltonian(sys, Pair[]; basis=:bare, frame=:interaction)
    @test Hi.data(xr, xr, P0, 0.0) ≈ (Href - Diagonal(fri.ω)) * xr
    @test qt_operator(sys, (:phi_1, nport()); basis=:bare).data * xr ≈ dense_operator(port_operator(sys, (:phi_1, nport()))) * xr
end

@testset "bare-basis interaction picture is concretely typed ($kind)" for (kind, sys) in SYSTEMS
    drives = [(:phi_1, nport()) => F0, (:phi_1, _extra(first(sys.root.node.children[1].children).second)) => F0]
    A = first(drive_hamiltonian(sys, drives; basis=:bare, frame=:interaction)).data.op
    @test all(isconcretetype, fieldtypes(typeof(A)))
end

# ---- a state on the other device. `Hd` is a Hamiltonian object on the device and `Hh` the same on the host, on N
# states and on blocks of columns when `batch`. Each refuses an input or an output on the other device with the
# ArgumentError of drive_liouvillian, which names both devices, in three- and five-argument products. On the right
# device each gives what its callable gives without the check, to the bit, and allocates what the callable allocates.
_place(x) = x isa CuArray ? "the device (CuArray)" : "the host (Array)"
_devmsg(S, what, x) = "the operator is on $(_place(S)) and its $what is on $(_place(x)). Give the state on the operator's device"
# α H(t) v + β w into w by the callable alone, past the checks of mul!
function _unchecked!(H, w, v, t, α=true, β=false)
    return _QTX._apply!(_QTX._update!(H.data.op, P0, t), w, v, α, β)
end
_alloc_checked(H, w, v) = @min_allocated mul!(w, H.data, v)
# What mul! does around the callable, the flag and the checks, alone.
function _checks!(L, w, v)
    _QTX._take!(L.busy)
    try
        _QTX._check_shapes(L, w, v); _QTX._check_output(w, v, _QTX._realok(L.op)); _QTX._check_device(L.op, w, v)
    finally
        _QTX._give!(L.busy)
    end
    return nothing
end
_alloc_checks(H, w, v) = (L = H.data; @min_allocated _checks!(L, w, v))
_alloc_unchecked(H, w, v) = (A = H.data.op; @min_allocated _QTX._apply!(A, w, v, true, false))
function device_refusals(Hd, Hh, N, batch; t=0.37)
    states = Any[ComplexF64[cis(0.7i) / (1 + i % 5) for i in 1:N]]
    batch && push!(states, ComplexF64[cis(0.3i + j) / (1 + (i + j) % 4) for i in 1:N, j in 1:3])
    for x in states, (H, on) in ((Hd, CuArray), (Hh, Array))
        H === nothing && continue
        here(y) = on === CuArray ? CuArray(y) : Array(y)
        there(y) = on === CuArray ? Array(y) : CuArray(y)
        S = here(x)
        for (w, v, what) in ((here(zero(x)), there(x), "input"), (there(zero(x)), here(x), "output"), (there(zero(x)), there(x), "input"))
            for args in ((), (0.5 - 0.2im, 0.3))
                e = try H.data(w, v, v, P0, t, args...); nothing catch err; err end
                @test e isa ArgumentError && e.msg == _devmsg(S, what, what == "input" ? v : w)
            end
            e = try mul!(w, H.data, v, 0.5, 0.3); nothing catch err; err end
            @test e isa ArgumentError && e.msg == _devmsg(S, what, what == "input" ? v : w)
        end
        w1 = here(zero(x)); H.data(w1, S, S, P0, t)
        w2 = here(zero(x)); _unchecked!(H, w2, S, t)
        @test Array(w1) == Array(w2)
        y = here(reshape(ComplexF64[cis(1.1i) for i in eachindex(x)], size(x))); w1 = copy(y); w2 = copy(y)
        H.data(w1, S, S, P0, t, 0.5 - 0.2im, 0.3); _unchecked!(H, w2, S, t, 0.5 - 0.2im, 0.3)
        @test Array(w1) == Array(w2)
        # The checks add no allocation. The flag and the checks alone allocate nothing on either device. On the host a
        # call allocates the same bytes every time, so the whole call and the callable alone are compared exactly. On the
        # device the launches of the interaction frame allocate a few hundred bytes more or less from call to call, and
        # now and then a few KiB (the minimum of 9 samples differed by up to 4336 bytes between two runs of the same
        # call), with the same floor for both, so there the minima of 30 interleaved samples agree within that jitter.
        _alloc_checked(H, w1, S); _alloc_unchecked(H, w1, S); _alloc_checks(H, w1, S)
        @test _alloc_checks(H, w1, S) == 0
        if on === Array
            @test _alloc_checked(H, w1, S) == _alloc_unchecked(H, w1, S)
        else
            c = typemax(Int); u = typemax(Int)
            for _ in 1:30
                c = min(c, @allocated mul!(w1, H.data, S)); u = min(u, @allocated _QTX._apply!(H.data.op, w1, S, true, false))
            end
            @test abs(c - u) <= 8192
        end
    end
end

# A static object on one device as an observable of a state on the other, through `expect` of a ket and of a density,
# `dot` (the e_ops call of the solvers) and `sesolve` with the object in e_ops, refused with the same ArgumentError.
# `Od` is on the device and `Oh` the same on the host, on N states, and `H` a host Hamiltonian on N states for the solve.
function observable_refusals(Od, Oh, N, H)
    x = ComplexF64[cis(0.7i) / (1 + i % 5) for i in 1:N]; x ./= norm(x)
    ρ = x * x'
    for (O, on) in ((Od, CuArray), (Oh, Array))
        there(y) = on === CuArray ? Array(y) : CuArray(y)
        S = on === CuArray ? CuArray(x) : x
        for (f, y) in ((() -> expect(O, Qobj(there(x); type=Ket(), dims=N)), there(x)),
                       (() -> expect(O, Qobj(there(ρ); type=Operator(), dims=N)), there(ρ)),
                       (() -> dot(there(x), O.data, there(x)), there(x)))
            e = try f(); nothing catch err; err end
            @test e isa ArgumentError && e.msg == _devmsg(S, "input", y)
        end
        @test expect(O, Qobj(on === CuArray ? CuArray(x) : x; type=Ket(), dims=N)) ≈ expect(Oh, Qobj(x; type=Ket(), dims=N))
    end
    e = try sesolve(H, Qobj(x; type=Ket(), dims=N), [0.0, 0.1]; e_ops=[Od], progress_bar=Val(false)); nothing catch err; err end
    @test e isa ArgumentError && occursin("Give the state on the operator's device", e.msg)
    return nothing
end

@testset "Hamiltonian objects refuse a state on the other device ($kind)" for (kind, sys) in SYSTEMS
    if !CUDA.functional()
        @test_skip "no functional CUDA device"
    else
        drives = [(:phi_1, nport()) => F0]; N = 36
        for batch in (false, true)
            device_refusals(qt_hamiltonian(sys; basis=:bare, on=CuArray, batch), qt_hamiltonian(sys; basis=:bare, batch), N, batch)
            for frame in (:lab, :interaction)
                device_refusals(first(drive_hamiltonian(sys, drives; basis=:bare, frame, on=CuArray, batch)),
                                first(drive_hamiltonian(sys, drives; basis=:bare, frame, batch)), N, batch)
            end
            # in the dressed basis the interaction frame is an object of this package
            device_refusals(first(drive_hamiltonian(sys, drives; frame=:interaction, n=N, batch, on=CuArray)), first(drive_hamiltonian(sys, drives; frame=:interaction, n=N, batch)), N, true)
        end
        observable_refusals(qt_hamiltonian(sys; basis=:bare, on=CuArray), qt_hamiltonian(sys; basis=:bare), N,
                            qt_hamiltonian(sys; basis=:bare))
        observable_refusals(qt_operator(sys, (:phi_1, nport()); basis=:bare, on=CuArray),
                            qt_operator(sys, (:phi_1, nport()); basis=:bare), N, qt_hamiltonian(sys; basis=:bare))
        # sesolve with a state on the other device ends in the same refusal
        Hg, _ = drive_hamiltonian(sys, drives; basis=:bare, frame=:interaction, on=CuArray)
        Hh, _ = drive_hamiltonian(sys, drives; basis=:bare, frame=:interaction)
        solve(H, ψ) = sesolve(H, ψ, [0.0, 0.1]; progress_bar=Val(false))
        for (H, ψ) in ((Hg, qt_ket(sys, (2, 1); basis=:bare)), (Hh, qt_ket(sys, (2, 1); basis=:bare, on=CuArray)))
            e = try solve(H, ψ); nothing catch err; err end
            @test e isa ArgumentError && occursin("Give the state on the operator's device", e.msg)
        end
    end
end

# ---- more entries on the other device, on the real and the complex system. The static objects (bare, a port that is
# not Hermitian) and the driven bare Hamiltonians in both frames. Each object is on `on` and the state is on the other
# device unless said.
_refusal(e) = e isa ArgumentError && occursin("Give the state on the operator's device", e.msg)
_root(e) = e isa TaskFailedException ? _root(e.task.exception) : e isa CompositeException ? _root(first(e.exceptions)) : e
_refused(f) = (e = try f(); nothing catch err; err end; e !== nothing && _refusal(_root(e)))
_held(L) = _QTX._taken(_QTX._busy(L))
_onname(on) = on === Array ? "host" : "device"
function static_objects(sys, on)
    return [("static bare Hamiltonian", qt_hamiltonian(sys; basis=:bare, on)),
            ("bare port, not Hermitian", qt_operator(sys, (:phi_1, arithmetic(sys) === :real ? exp2pin(0.1) : expiphi(1)); basis=:bare, on))]
end
function driven_objects(sys, on)
    dr = [(:phi_1, nport()) => F0]
    return [("bare, lab frame", first(drive_hamiltonian(sys, dr; basis=:bare, on))),
            ("bare, interaction frame", first(drive_hamiltonian(sys, dr; basis=:bare, frame=:interaction, on)))]
end
# Without a functional device one case that only shows a skip.
_dev_cases(f) = CUDA.functional() ? [(kind, sys, on, name, O) for (kind, sys) in SYSTEMS for on in (Array, CuArray) for (name, O) in f(sys, on)] :
                [(:none, nothing, nothing, "no functional CUDA device", nothing)]

# dot(x, L, y) with x alone on the other device, and with y alone, is refused, and gives the flag back.
@testset "dot(x, L, y) with one vector on the other device is refused ($kind, $name, object on the $(_onname(on)))" for (kind, sys, on, name, O) in _dev_cases(static_objects)
    if O === nothing
        @test_skip "no functional CUDA device"
        continue
    end
    L = O.data; n = size(L, 1); v = ComplexF64[cis(0.7i) / (1 + i % 5) for i in 1:n]
    near = on === Array ? v : CuArray(v); far = on === Array ? CuArray(v) : v
    @test _refused(() -> dot(far, L, near))
    @test _refused(() -> dot(near, L, far))
    @test !_held(L)
    @test dot(near, L, near) ≈ dot(v, Matrix(reshape(Array(QuantumToolbox.mat2vec(L)), n, n)) * v)
end

# expect of a density under a lazy wrapper (an adjoint, a Hermitian view) on the other device is refused before any
# copy, both ways. On the right device the wrapped density gives the value of the plain one.
@testset "expect of a wrapped density on the other device is refused ($kind, $name, object on the $(_onname(on)))" for (kind, sys, on, name, O) in _dev_cases(static_objects)
    if O === nothing
        @test_skip "no functional CUDA device"
        continue
    end
    n = size(O, 1); v = normalize(ComplexF64[cis(0.7i) / (1 + i % 5) for i in 1:n]); ρ = v * v'
    here(y) = on === Array ? y : CuArray(y); there(y) = on === Array ? CuArray(y) : y
    @test _refused(() -> expect(O, Qobj(there(ρ); type=Operator(), dims=n)))
    @test _refused(() -> expect(O, Qobj(there(ρ); type=Operator(), dims=n)'))
    @test _refused(() -> expect(O, Qobj(Hermitian(there(ρ)); type=Operator(), dims=n)))
    @test !_held(O.data)
    e = expect(O, Qobj(here(ρ); type=Operator(), dims=n))
    @test expect(O, Qobj(here(ρ); type=Operator(), dims=n)') ≈ expect(O, Qobj(here(collect(ρ')); type=Operator(), dims=n))
    @test expect(O, Qobj(Hermitian(here(ρ)); type=Operator(), dims=n)) ≈ e
    # a Diagonal, a view of a larger array and a reshaped vector, judged by the array they wrap
    p = abs2.(v); big = zeros(ComplexF64, n + 1, n + 1); big[1:n, 1:n] = ρ
    wrapped(f) = (Diagonal(f(ComplexF64.(p))), view(f(big), 1:n, 1:n), Base.ReshapedArray(f(vec(ρ)), (n, n), ()))
    for (x, y) in zip(wrapped(there), (Diagonal(p), ρ, ρ))
        @test _refused(() -> expect(O, Qobj(x; type=Operator(), dims=n)))
    end
    for (x, y) in zip(wrapped(here), (Diagonal(p), ρ, ρ))
        @test expect(O, Qobj(x; type=Operator(), dims=n)) ≈ expect(O, Qobj(here(Matrix{ComplexF64}(y)); type=Operator(), dims=n))
    end
    @test !_held(O.data)
end

# mesolve with a static object on the device in e_ops and a state on the host ends in an error and not in numbers.
# QuantumToolbox forms the vector of the observable with mat2vec, which has no state to check, and its save callback
# then meets CUDA's dot of a device and a host vector, a MethodError of dotc. The Hamiltonian is dense, since mesolve
# with a bare Hamiltonian object and a density stops earlier at a DimensionMismatch. The same solve with the host
# observable runs.
@testset "mesolve with a device observable and a host state ends in an error ($kind)" for (kind, sys) in SYSTEMS
    if !CUDA.functional()
        @test_skip "no functional CUDA device"
    else
        Od = qt_hamiltonian(sys; basis=:bare, on=CuArray); Hb = qt_hamiltonian(sys; basis=:bare); n = size(Hb, 1)
        H = Qobj(Matrix(reshape(Array(QuantumToolbox.mat2vec(Hb.data)), n, n)); dims=n)
        ρ = Qobj(ComplexF64.(Matrix(Diagonal([1.0; zeros(n - 1)]))); type=Operator(), dims=n)
        solve(O) = mesolve(H, ρ, [0.0, 0.1], [Qobj(0.1 * Matrix{ComplexF64}(I, n, n); dims=n)]; e_ops=[O], progress_bar=Val(false))
        e = try solve(Od); nothing catch err; err end
        @test e isa MethodError && nameof(e.f) === :dotc
        @test !_held(Od.data)
        @test all(isfinite, solve(Hb).expect)
    end
end

# The adjoint of the dressed Hamiltonian of the interaction frame lives on the host with it and refuses a device state
# as the object itself does, in mul! and in the call of the solvers. On the host it is the
# adjoint of the matrix to rounding, at the values of the last update, and a busy object refuses its adjoint too.
@testset "the adjoint of the dressed interaction Hamiltonian refuses a device state ($kind)" for (kind, sys) in SYSTEMS
    if !CUDA.functional()
        @test_skip "no functional CUDA device"
    else
        H = first(drive_hamiltonian(sys, [(:phi_1, nport()) => F0]; frame=:interaction)); L = H.data; n = size(L, 1)
        QuantumToolbox.SciMLOperators.update_coefficients!(L, nothing, P0, 0.3)
        x = ComplexF64[cis(0.7i) / (1 + i % 5) for i in 1:n]; v = CuArray(x)
        e = try mul!(similar(v), L, v); nothing catch err; err end
        @test _refusal(e)
        for f in (() -> mul!(similar(v), L', v), () -> mul!(similar(v), L', v, 0.5, 0.2), () -> L'(similar(v), v, v, P0, 0.3),
                  () -> L'(similar(v), v, v, P0, 0.3, 0.5, 0.2))
            r = try f(); nothing catch err; err end
            @test r isa ArgumentError && r.msg == e.msg
            @test !_held(L)
        end
        for f in (() -> mul!(similar(x), L', v), () -> mul!(similar(v), L', x), () -> L' * v)
            @test _refused(f)
            @test !_held(L)
        end
        M = convert(AbstractMatrix, L)
        @test isapprox(mul!(similar(x), L', x), M' * x; rtol=1e-14)
        y = ComplexF64[cis(1.1i) for i in 1:n]
        @test isapprox(mul!(copy(y), L', x, 0.5 - 0.2im, 0.3), mul!(copy(y), M', x, 0.5 - 0.2im, 0.3); rtol=1e-14)
        _QTX._take!(L.busy)
        @test try mul!(similar(x), L', x); false catch err; err isa ArgumentError && occursin("already inside a call", err.msg) end
        _QTX._give!(L.busy)
    end
end

# The other entries that hand a state on to the object. The adjoint, views and reshapes of the state, the product with
# `*`, a scaled object, the call of the solvers, the Qobj call and the solves of QuantumToolbox. No call leaves the flag
# taken, and the object then applies as before.
@testset "Hamiltonian objects refuse a state on the other device, further entries ($kind, $name, object on the $(_onname(on)))" for (kind, sys, on, name, O) in _dev_cases((s, on) -> vcat(static_objects(s, on), driven_objects(s, on)))
    if O === nothing
        @test_skip "no functional CUDA device"
        continue
    end
    L = O.data; n = size(L, 1); v = normalize(ComplexF64[cis(0.7i) / (1 + i % 5) for i in 1:n])
    near = on === Array ? v : CuArray(v); far = on === Array ? CuArray(v) : v
    ψf = Qobj(far; type=Ket(), dims=n)
    QuantumToolbox.SciMLOperators.update_coefficients!(L, nothing, P0, 0.3); ref = Array(mul!(similar(near), L, near))
    for f in (() -> mul!(similar(far), L', far), () -> L' * far, () -> L * far, () -> mul!(similar(near), L, view(far, 1:n)),
              () -> mul!(view(similar(far, n + 1), 1:n), L, near), () -> mul!(similar(near), L, vec(reshape(far, n, 1))),
              () -> mul!(similar(far), -1im * L, far), () -> L(far, far, P0, 0.1), () -> O(ψf, P0, 0.1),
              () -> sesolve(O, ψf, [0.0, 0.1]; progress_bar=Val(false)), () -> sesolve_map(O, [ψf, ψf], [0.0, 0.1]; progress_bar=Val(false)))
        @test _refused(f)
        @test !_held(L)
    end
    QuantumToolbox.SciMLOperators.update_coefficients!(L, nothing, P0, 0.3)
    @test Array(mul!(similar(near), L, near)) == ref
end

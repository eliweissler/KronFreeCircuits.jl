# One operator object serves one task at a time. Every object of the extension that writes into buffers, coefficients
# or a time of its own carries a busy flag, taken by every call that reads or writes that state. A call that overlaps
# another throws an ArgumentError before it writes anything, the flag comes back after a call that throws for another
# reason (an error of the user's coefficient and an interrupt included), adjoints and out-of-place updates over the same
# buffers share the flag, wrappers of SciMLOperators reach it, and a copy starts free and shares no array. Then the take
# alone under many tasks, two, four and eight tasks on one object (every application either refused or right to the
# bit), tasks on objects with flags of their own, the ensemble solves of QuantumToolbox threaded against serial to the
# bit, mcsolve with an object of the package as an observable, and an ensemble whose prob_func hands every trajectory
# the same object, which ends in an error. Kinds on both devices when CUDA is functional. The models are GivenSystem
# children, no netlist. Testsets that need several threads show a skip on one thread.

using KronFreeCircuits: GivenSystem, Term, Factor, Coefficient, Port

const _OT_X = Base.get_extension(KronFreeCircuits, :KronFreeCircuitsQuantumToolboxExt)
const _OT_SMO = QuantumToolbox.SciMLOperators
const _OT_P0 = QuantumToolbox.NullParameters()
const _OT_GPU = CUDA.functional()
const _OT_ONS = _OT_GPU ? (Array, CuArray) : (Array,)
const _OT_MSG = "the operator is already inside a call, from another task or from inside its own coefficient " *
                "function, and its work buffers serve one call at a time. copy(L) gives a task its own object. In a " *
                "threaded mcsolve the observables and the constant collapse operators are shared between " *
                "trajectories, so there use ensemblealg = EnsembleSerial() or a dense operator"

_ot_cm(x) = Matrix{ComplexF64}(x)
_ot_eye(n) = Matrix{ComplexF64}(I, n, n)
_ot_embed(M, a, dims) = foldl((acc, f) -> kron(f, acc), [k == a ? _ot_cm(M) : _ot_eye(dims[k]) for k in eachindex(dims)])
_ot_herm(n, seed) = (A = [cis(0.37 * (3i + 7j + seed)) * (1 + mod(i + j + seed, 3)) / n for i in 1:n, j in 1:n]; (A + A') / 2)
_ot_rsym(n, seed) = (A = [cos(0.53 * (5i + 2j + seed)) for i in 1:n, j in 1:n]; (A + A') / 2)
_ot_low(n) = (M = zeros(ComplexF64, n, n); for l in 1:n-1; M[l, l+1] = sqrt(l) * cis(0.3l); end; M)
_ot_rates(n) = [l != s ? 0.04 * (1 + mod(l + 2s, 3)) * (l < s ? 1.0 : 0.25) : 0.0 for l in 1:n, s in 1:n]
_ot_key(m, p) = (m, Port(p, 0))

# A drive that returns a complex value for the parameters :bad, which the master equation refuses at its update,
# throws an error of the user's own for :throw, and waits on a Channel given as the parameters, a yield point inside an
# update.
struct _OtBoom <: Exception end
function _ot_f1(p, t)
    p === :bad && return complex(0.05, 0.02)
    p === :throw && throw(_OtBoom())
    p isa Channel && take!(p)
    return 0.05 * cos(3t) + 0.02
end
_ot_f2(p, t) = -0.04 * sin(2t) + 0.01

# Two given children of 4 and 3 levels, coupled, N = 12.
function _ot_model()
    a = (:a, [0.0, 1.0, 2.1, 3.3], Dict(:x => _ot_herm(4, 1), :r => _ot_rsym(4, 2), :low => _ot_low(4)))
    b = (:b, [0.0, 0.8, 1.9], Dict(:x => _ot_rsym(3, 5), :y => _ot_herm(3, 6)))
    gs = [GivenSystem(m; energies=E, operators=Dict{Symbol,Matrix{ComplexF64}}(k => _ot_cm(M) for (k, M) in ops)) for (m, E, ops) in (a, b)]
    top = Node(gs; solver=Dense(), keep=lowest(12))
    T = [Term(Coefficient("g", [:g]), [Factor(:a, Port(:x, 0)), Factor(:b, Port(:x, 0))]),
         Term(Coefficient(0.07), [Factor(:a, Port(:r, 0)), Factor(:b, Port(:y, 0))]), Term(Coefficient(0.3), [Factor(:b, Port(:x, 0))])]
    sys = materialize(top, T, (g=0.1,))
    drives = Pair[_ot_key(:a, :x) => _ot_f1, [_ot_key(:a, :r), _ot_key(:b, :y)] => _ot_f2]
    return (; sys, node=top, drives)
end
const _OT = _ot_model()

# The guarded kinds, each a builder of the QuantumToolbox object on `on`, and whether the kind exists there.
function _ot_kinds()
    m = _OT; s, nd, dr = m.sys, m.node, m.drives
    jb = (jumps=[1 => _ot_rates(4)], dephasing=[1 => [0.01 * l for l in 1:4]], c_ops=[2 => _ot_low(3)])
    jd = (jumps=_ot_rates(12), dephasing=[0.01 * l for l in 1:12])
    return [
        ("static bare Hamiltonian", on -> qt_hamiltonian(s, nd; basis=:bare, on), true),
        ("bare port, not Hermitian", on -> qt_operator(s, _ot_key(:a, :low), nd; basis=:bare, on), true),
        ("bare Hamiltonian, lab frame", on -> first(drive_hamiltonian(s, dr, nd; basis=:bare, frame=:lab, on)), true),
        ("bare Hamiltonian, interaction frame", on -> first(drive_hamiltonian(s, dr, nd; basis=:bare, frame=:interaction, on)), true),
        ("dressed Hamiltonian, interaction frame", on -> first(drive_hamiltonian(s, dr, nd; frame=:interaction)), false),
        ("dressed master equation, tables", on -> first(drive_liouvillian(s, dr, nd; on, jd...)), true),
        ("dressed master equation, c_ops", on -> first(drive_liouvillian(s, dr, nd; on, c_ops=[0.2 * _ot_low(12)], jd...)), true),
        ("bare master equation, reference kernels", on -> first(drive_liouvillian(s, dr, nd; basis=:bare, on, jb...)), true),
        ("bare master equation, fast kernels", on -> first(drive_liouvillian(s, dr, nd; basis=:bare, kernels=:fast, on, jb...)), true),
    ]
end

# The kinds with each device they exist on.
_ot_cases() = [(name, build, on) for (name, build, dev) in _ot_kinds() for on in _OT_ONS if on === Array || dev]

_ot_bits(x) = collect(reinterpret(UInt64, vec(Array(x))))
_ot_input(n, on; j=1) = (v = ComplexF64[cis(0.37 * j * k) / (1 + (j + k) % 7) for k in 1:n]; on === Array ? v : CuArray(v))
_ot_upd!(L, t; p=_OT_P0) = _OT_SMO.update_coefficients!(L, nothing, p, t)
_ot_isguard(e) = e isa ArgumentError && e.msg == _OT_MSG
_ot_guarded(f) = (e = try f(); nothing catch err; err end; _ot_isguard(e))
_ot_root(e) = e isa TaskFailedException ? _ot_root(e.task.exception) :
              e isa CompositeException ? _ot_root(first(e.exceptions)) : e
_ot_driven(L) = !(L isa _OT_X.KronFreeSciMLOperator && L.constant)
_ot_held(L) = _OT_X._taken(_OT_X._busy(L))
_ot_on(on) = on === Array ? "host" : "device"

@testset "a call on a busy object throws and writes nothing ($name, $(_ot_on(on)))" for (name, build, on) in _ot_cases()
    O = build(on); L = O.data; b = _OT_X._busy(L); n = size(L, 1)
    v = _ot_input(n, on); t = 0.37
    _ot_upd!(L, t)
    ref = mul!(similar(v), L, v)
    y0 = _ot_input(n, on; j=3)
    ref5 = mul!(copy(y0), L, v, 0.7 - 0.1im, 0.3)
    w = fill!(similar(v), NaN + 0im); w0 = _ot_bits(w)
    @test !_OT_X._taken(b)
    _OT_X._take!(b)
    @test _ot_guarded(() -> mul!(w, L, v))
    @test _ot_bits(w) == w0
    @test _ot_guarded(() -> mul!(w, L, v, 0.7 - 0.1im, 0.3))
    @test _ot_bits(w) == w0
    @test _ot_guarded(() -> _ot_upd!(L, 0.9))
    @test _ot_guarded(() -> L(w, v, v, _OT_P0, 0.9))                     # the call of the solvers, update then apply
    @test _ot_guarded(() -> L * v)
    L.op isa _OT_X.DressedInteraction ||                                 # its update makes an object with buffers of its own
        @test _ot_guarded(() -> _OT_SMO.update_coefficients(L, nothing, _OT_P0, 0.9))
    @test _ot_bits(w) == w0
    # copies taken while the flag is held start free, share nothing and give the result of the original
    for c in (copy(L), deepcopy(L), copy(O).data)
        @test !_ot_held(c) && _OT_X._busy(c) !== b
        @test _ot_bits(mul!(similar(v), c, v)) == _ot_bits(ref)
    end
    @test _OT_X._taken(b)
    _OT_X._give!(b)
    @test _ot_bits(mul!(w, L, v)) == _ot_bits(ref)
    @test _ot_bits(mul!(copy(y0), L, v, 0.7 - 0.1im, 0.3)) == _ot_bits(ref5)
    # a call that throws for another reason gives the flag back
    @test_throws DimensionMismatch mul!(similar(v, n + 1), L, v)
    @test !_OT_X._taken(b)
    if _OT_GPU
        far = on === Array ? CuArray(Array(v)) : Array(v)
        @test_throws ArgumentError mul!(w, L, far)
        @test !_OT_X._taken(b)
    end
    @test _ot_bits(mul!(w, L, v)) == _ot_bits(ref)
end

# The static bare objects as observables take the flag too, in expect of a ket and of a density, dot and mat2vec.
@testset "observables of a busy object throw ($(_ot_on(on)))" for on in _OT_ONS
    for O in (qt_hamiltonian(_OT.sys, _OT.node; basis=:bare, on),)
        n = size(O, 1); x = _ot_input(n, Array); x ./= norm(x); xs = on === Array ? x : CuArray(x)
        e0 = expect(O, Qobj(xs; type=Ket(), dims=n)); m0 = Array(QuantumToolbox.mat2vec(O.data))
        b = _OT_X._busy(O.data)
        _OT_X._take!(b)
        @test _ot_guarded(() -> expect(O, Qobj(xs; type=Ket(), dims=n)))
        @test _ot_guarded(() -> expect(O, Qobj(xs * xs'; type=Operator(), dims=n)))
        @test _ot_guarded(() -> dot(xs, O.data, xs))
        @test _ot_guarded(() -> QuantumToolbox.mat2vec(O.data))
        _OT_X._give!(b)
        @test expect(O, Qobj(xs; type=Ket(), dims=n)) == e0 && Array(QuantumToolbox.mat2vec(O.data)) == m0
        @test !_OT_X._taken(b)
    end
end

# A refused coefficient (a complex value for the master equation) gives the flag back.
@testset "a refused update gives the flag back" begin
    m = _OT
    for L in (first(drive_liouvillian(m.sys, m.drives, m.node)).data, first(drive_liouvillian(m.sys, m.drives, m.node; basis=:bare)).data,
              first(drive_liouvillian(m.sys, m.drives, m.node; basis=:bare, kernels=:fast)).data)
        e = try _ot_upd!(L, 0.2; p=:bad); nothing catch err; err end
        @test e isa ArgumentError && occursin("must be real", e.msg)
        @test !_ot_held(L)
        v = _ot_input(size(L, 1), Array); _ot_upd!(L, 0.2)
        @test mul!(similar(v), L, v) isa Vector{ComplexF64}
    end
end

# An error of the user's own inside a call gives the flag back, through every entry that evaluates the coefficients
# (the update in place, the out-of-place update, the two calls of the solvers), for every driven kind, and an
# observable refused for its size or its device gives it back too. The object then gives its usual result to the bit.
@testset "an error of the user's inside a call gives the flag back ($name, $(_ot_on(on)))" for (name, build, on) in _ot_cases()
    O = build(on); L = O.data; n = size(L, 1); v = _ot_input(n, on); w = similar(v)
    _ot_upd!(L, 0.37); ref = _ot_bits(mul!(similar(v), L, v))
    if _ot_driven(L)
        for f in (() -> _ot_upd!(L, 0.37; p=:throw), () -> _OT_SMO.update_coefficients(L, nothing, :throw, 0.37),
                  () -> L(w, v, v, :throw, 0.37), () -> L(v, v, :throw, 0.37))
            @test_throws _OtBoom f()
            @test !_ot_held(L)
        end
    else
        far = on === Array ? (_OT_GPU ? CuArray(Array(v)) : nothing) : Array(v)
        if L.hermitian || L.op isa _OT_X.KronFreeApply                    # the static objects are observables
            ψbad = Qobj(zeros(ComplexF64, n + 1); type=Ket(), dims=n + 1)
            @test_throws DimensionMismatch expect(O, ψbad)
            @test !_ot_held(L)
            @test_throws Exception dot(v, L, similar(v, n + 1))
            @test !_ot_held(L)
            if far !== nothing
                @test_throws ArgumentError dot(far, L, far)
                @test !_ot_held(L)
                @test_throws ArgumentError expect(O, Qobj(far; type=Ket(), dims=n))
                @test !_ot_held(L)
            end
        end
    end
    _ot_upd!(L, 0.37)
    @test _ot_bits(mul!(w, L, v)) == ref
end

# An InterruptException thrown into a task that waits inside an update (its coefficient takes from a channel) gives
# the flag back. While that task waits, a second call is refused.
@testset "an interrupt inside an update gives the flag back ($name)" for (name, build, _) in _ot_kinds()
    L = build(Array).data
    if !_ot_driven(L)
        @test !_ot_held(L)                  # a static object evaluates no coefficient, so nothing waits in its update
        continue
    end
    n = size(L, 1); v = _ot_input(n, Array); _ot_upd!(L, 0.3); ref = _ot_bits(mul!(similar(v), L, v))
    ch = Channel{Int}(0)
    t = @async try _ot_upd!(L, 0.3; p=ch); :done catch e; e end
    while !_ot_held(L) && !istaskdone(t)
        yield()
    end
    @test _ot_held(L)
    @test _ot_guarded(() -> mul!(similar(v), L, v))
    @test _ot_guarded(() -> _ot_upd!(L, 0.3))
    schedule(t, InterruptException(); error=true)
    @test fetch(t) isa InterruptException
    @test !_ot_held(L)
    _ot_upd!(L, 0.3)
    @test _ot_bits(mul!(similar(v), L, v)) == ref
end

# Objects over the same buffers share the flag. The adjoint of a driven bare Hamiltonian shares H0 with it,
# the out-of-place update shares every buffer, SciMLOperators' lazy wrappers apply the object itself. The adjoint of a
# static port and the mirrored dressed objects have buffers and a flag of their own.
@testset "adjoints and wrappers share the flag with what they wrap ($(_ot_on(on)))" for on in _OT_ONS
    m = _OT; s, nd, dr = m.sys, m.node, m.drives
    shared = Any[first(drive_hamiltonian(s, dr, nd; basis=:bare, frame, on)).data for frame in (:lab, :interaction)]
    for L in shared
        _ot_upd!(L, 0.4); La = L'; v = _ot_input(size(L, 1), on); w = similar(v)
        @test _OT_X._busy(La) === _OT_X._busy(L)
        r = mul!(similar(v), La, v)
        for (X, Y) in ((L, La), (La, L))
            _OT_X._take!(_OT_X._busy(X))
            @test _ot_guarded(() -> mul!(w, Y, v)) && _ot_guarded(() -> _ot_upd!(Y, 0.4))
            _OT_X._give!(_OT_X._busy(X))
        end
        @test _ot_bits(mul!(w, La, v)) == _ot_bits(r)
    end
    for L in (qt_operator(s, _ot_key(:a, :low), nd; basis=:bare, on).data,)
        La = L'; v = _ot_input(size(L, 1), on)
        @test _OT_X._busy(La) !== _OT_X._busy(L)
        _OT_X._take!(_OT_X._busy(L))
        @test mul!(similar(v), La, v) isa typeof(v)
        _OT_X._give!(_OT_X._busy(L))
    end
    for O in (first(drive_hamiltonian(s, dr, nd; basis=:bare, on)), first(drive_liouvillian(s, dr, nd; basis=:bare, on)),
              first(drive_liouvillian(s, dr, nd; on)))
        L = O.data; v = _ot_input(size(L, 1), on); w = similar(v); b = _OT_X._busy(L)
        L2 = _OT_SMO.update_coefficients(L, nothing, _OT_P0, 0.6)
        @test _OT_X._busy(L2) === b
        S = -1im * L
        _OT_X._take!(b)
        @test _ot_guarded(() -> mul!(w, L2, v))
        @test _ot_guarded(() -> mul!(w, S, v))
        @test _ot_guarded(() -> _ot_upd!(L', 0.6))
        _OT_X._give!(b)
        @test _ot_bits(mul!(w, S, v)) == _ot_bits(-1im * mul!(similar(v), L, v))
    end
    if on === Array
        # the mirrored objects and the out-of-place update of the dressed interaction object have flags of their own,
        # and the mirrors read the coefficients and phases of `L` under its flag
        L = first(drive_hamiltonian(s, dr, nd; frame=:interaction)).data; _ot_upd!(L, 0.3); v = _ot_input(12, on)
        others = (transpose(L), conj(L), _OT_SMO.update_coefficients(L, nothing, _OT_P0, 0.3))
        r = [_ot_bits(mul!(similar(v), X, v)) for X in others]
        _OT_X._take!(L.busy)
        @test [_ot_bits(mul!(similar(v), X, v)) for X in others] == r
        @test _ot_guarded(() -> convert(AbstractMatrix, L))
        @test _ot_guarded(() -> transpose(L))
        @test _ot_guarded(() -> conj(L))
        @test _ot_guarded(() -> mul!(similar(v), L', v))
        _OT_X._give!(L.busy)
        @test convert(AbstractMatrix, L) * v ≈ mul!(similar(v), L, v)
        @test _ot_bits(mul!(similar(v), transpose(L), v)) == r[1] && _ot_bits(mul!(similar(v), conj(L), v)) == r[2]
    end
end

# A deepcopy of a structure that holds an object and its adjoint, which share buffers and so the flag, keeps one flag
# for the two copies, apart from the original's. Copies taken apart share nothing.
@testset "a deepcopy keeps the flag shared between an object and its adjoint ($(_ot_on(on)))" for on in _OT_ONS
    m = _OT
    for frame in (:lab, :interaction)
        L = first(drive_hamiltonian(m.sys, m.drives, m.node; basis=:bare, frame, on)).data; La = L'
        @test _OT_X._busy(La) === _OT_X._busy(L)
        c, ca = deepcopy((L, La))
        @test _OT_X._busy(c) === _OT_X._busy(ca)
        @test _OT_X._busy(c) !== _OT_X._busy(L)
        v = _ot_input(size(L, 1), on); _ot_upd!(c, 0.3); _ot_upd!(ca, 0.3)
        _OT_X._take!(_OT_X._busy(c))
        @test _ot_guarded(() -> mul!(similar(v), ca, v))
        @test mul!(similar(v), L, v) isa typeof(v)                       # the original is free
        _OT_X._give!(_OT_X._busy(c))
        d, da = copy(L), copy(La)
        @test _OT_X._busy(d) !== _OT_X._busy(da)
    end
end

# The arrays an object holds, by identity, through structs, tuples, arrays of objects, Dicts and Refs.
function _ot_arrays!(seen::Base.IdSet{Any}, out::Base.IdSet{Any}, x)
    (x isa Union{Number,Symbol,AbstractString,Function,Type,Module,Nothing,Task,_OT_X.Busy}) && return out
    x in seen && return out
    ismutable(x) && push!(seen, x)
    if x isa AbstractArray
        p = parent(x)
        p === x || return _ot_arrays!(seen, out, p)
        if isbitstype(eltype(x))
            length(x) > 0 && ismutable(x) && push!(out, x)
        elseif x isa Array
            foreach(i -> isassigned(x, i) && _ot_arrays!(seen, out, x[i]), eachindex(x))
        end
        return out
    end
    x isa AbstractDict && (foreach(v -> _ot_arrays!(seen, out, v), values(x)); return out)
    for k in 1:nfields(x)
        isdefined(x, k) && _ot_arrays!(seen, out, getfield(x, k))
    end
    return out
end
_ot_arrays(x) = _ot_arrays!(Base.IdSet{Any}(), Base.IdSet{Any}(), x)

# A copy shares no array with the original, whatever was applied before the copy was taken (the buffers are sized by
# then), and has a flag of its own. Checked by identity, so it does not wait for a race to show.
@testset "a copy shares no array with the original ($name, $(_ot_on(on)))" for (name, build, on) in _ot_cases()
    O = build(on); L = O.data; n = size(L, 1); v = _ot_input(n, on)
    _ot_upd!(L, 0.2); mul!(similar(v), L, v)
    mine = _ot_arrays(L)
    @test !isempty(mine)
    for c in (copy(L), deepcopy(L), copy(O).data)
        shared = [summary(a) for a in _ot_arrays(c) if a in mine]
        isempty(shared) || println("arrays of a copy that are those of the original, ", name, " on the ", _ot_on(on), ", ", first(unique(shared), 8))
        @test isempty(shared)
        @test _OT_X._busy(c) !== _OT_X._busy(L)
    end
end

# With the flag held, the entries that reach the object through a wrapper of SciMLOperators or of QuantumToolbox are
# refused too. A scaled object, a sum and a product that hold the object, and for the dressed interaction object the
# norm, which forms its matrix.
@testset "wrappers of a busy object are refused ($name)" for (name, build, _) in _ot_kinds()
    O = build(Array); L = O.data; n = size(L, 1); v = _ot_input(n, Array); w = similar(v); _ot_upd!(L, 0.2)
    wrappers = Any[-1im * L, L + L, (2 * O).data, (O + O).data]
    L isa _OT_X.KronFreeSciMLOperator && L.op isa _OT_X.KronFreeApply && push!(wrappers, _OT_SMO.cache_operator((O * O).data, v))
    b = _OT_X._busy(L); _OT_X._take!(b)
    for S in wrappers
        @test _ot_guarded(() -> mul!(w, S, v))
        @test _ot_guarded(() -> S(w, v, v, _OT_P0, 0.3))
    end
    L.op isa _OT_X.DressedInteraction && @test _ot_guarded(() -> opnorm(L, 1))
    @test _OT_X._taken(b)
    _OT_X._give!(b)
    @test all(S -> mul!(w, S, v) === w, wrappers)
end

# The take is one compare-and-swap. Of several tasks released together onto a free flag exactly one takes it and the
# others get the guard's error, every time. A take made of a read and then a write lets two in now and then.
@testset "the take is atomic, exactly one of several tasks takes a free flag" begin
    if Threads.nthreads() < 3
        @test_skip "fewer than three threads"
    else
        nt = min(Threads.nthreads() - 1, 6); repeats = 30000
        b = _OT_X.Busy(); go = Threads.Atomic{Int}(0); done = Threads.Atomic{Int}(0); won = Threads.Atomic{Int}(0)
        other = Threads.Atomic{Int}(0)
        tasks = [Threads.@spawn begin
                     for r in 1:repeats
                         while go[] < r
                             GC.safepoint()
                         end
                         try
                             _OT_X._take!(b); Threads.atomic_add!(won, 1)
                         catch e
                             _ot_isguard(e) || Threads.atomic_add!(other, 1)
                         end
                         Threads.atomic_add!(done, 1)
                     end
                 end for _ in 1:nt]
        many = 0; none = 0
        for r in 1:repeats
            won[] = 0; done[] = 0
            go[] = r
            while done[] < nt
                GC.safepoint()
            end
            won[] > 1 && (many += 1)
            won[] == 0 && (none += 1)
            _OT_X._give!(b)
        end
        foreach(wait, tasks)
        @test many == 0
        @test none == 0 && other[] == 0
        @test !_OT_X._taken(b)
    end
end

# `nt` tasks on one object, `napply` calls each of f!(w, x, j, i) with inputs of their own, released together and each
# call counted against its serial result. The tasks wait for each other with a yield, so any number of tasks runs on any
# number of threads. With `until_refused` the whole run repeats (at most a thousand times) until one call has been
# refused, so it stops at the first refusal. Returns the counts of refused, wrong and other results and of runs.
function _ot_race(f!, n, nt; napply=300, until_refused=false)
    xs = [[_ot_input(n, Array; j=10j + i) for i in 1:napply] for j in 1:nt]
    ser = [[_ot_bits(f!(similar(xs[j][i]), xs[j][i], j, i)) for i in 1:napply] for j in 1:nt]
    refused = 0; wrong = 0; other = 0; runs = 0
    for _ in 1:(until_refused ? 1000 : 1)
        runs += 1
        got = [Vector{Any}(undef, napply) for _ in 1:nt]
        ready = Threads.Atomic{Int}(0)
        tasks = [Threads.@spawn begin
                     w = similar(xs[$j][1])
                     Threads.atomic_add!(ready, 1)
                     while ready[] < nt
                         yield()
                     end
                     for i in 1:napply
                         got[$j][i] = try _ot_bits(f!(w, xs[$j][i], $j, i)) catch err; err end
                     end
                 end for j in 1:nt]
        foreach(wait, tasks)
        for j in 1:nt, i in 1:napply
            r = got[j][i]
            r isa Exception ? (_ot_isguard(r) ? (refused += 1) : (other += 1)) : (r == ser[j][i] || (wrong += 1))
        end
        refused > 0 && break
    end
    return (; refused, wrong, other, runs, total=runs * nt * napply)
end

@testset "two tasks on one object ($name)" for (name, build, _) in _ot_kinds()
    if Threads.nthreads() == 1
        @test_skip "one thread"
        continue
    end
    L = build(Array).data; _ot_upd!(L, 0.45); n = size(L, 1)
    # A refusal here rests on the two tasks meeting, which the repeats make all but certain. The testsets with a flag held
    # by hand are what pin the refusal without a race.
    r = _ot_race((w, x, j, i) -> mul!(w, L, x), n, 2; until_refused=true)
    println("two tasks on one object, ", name, ", refused ", r.refused, " of ", r.total, " in ", r.runs, " runs")
    @test r.wrong == 0 && r.other == 0
    @test r.refused >= 1
    # two tasks with a copy each, nothing refused and every result the serial one
    Ls = (copy(L), copy(L))
    r = _ot_race((w, x, j, i) -> mul!(w, Ls[j], x), n, 2)
    @test r.wrong == 0 && r.other == 0 && r.refused == 0
end

# More than two tasks. With four and eight tasks on one object with fixed coefficients every application is refused or
# right to the bit. On fewer threads than tasks the tasks share threads and still overlap.
@testset "four and eight tasks on one object ($name)" for (name, build, _) in _ot_kinds()
    if Threads.nthreads() == 1
        @test_skip "one thread"
        continue
    end
    L = build(Array).data; _ot_upd!(L, 0.45); n = size(L, 1)
    for nt in (4, 8)
        r = _ot_race((w, x, j, i) -> mul!(w, L, x), n, nt; napply=200)
        @test r.wrong == 0 && r.other == 0
    end
end

# Objects with flags of their own share no scratch. A port that is not Hermitian and its adjoint, and two objects built
# apart from one system, applied from two tasks, give the serial results and nothing is refused.
@testset "objects with flags of their own do not disturb each other" begin
    if Threads.nthreads() == 1
        @test_skip "one thread"
    else
        m = _OT
        P = qt_operator(m.sys, _ot_key(:a, :low), m.node; basis=:bare).data; Pa = P'
        @test _OT_X._busy(P) !== _OT_X._busy(Pa)
        r = _ot_race((w, x, j, i) -> mul!(w, j == 1 ? P : Pa, x), 12, 2; napply=1000)
        @test r.wrong == 0 && r.other == 0 && r.refused == 0
        for (name, build, _) in _ot_kinds()
            A = build(Array).data; C = build(Array).data; _ot_upd!(A, 0.45); _ot_upd!(C, 0.45)
            r = _ot_race((w, x, j, i) -> mul!(w, j == 1 ? A : C, x), size(A, 1), 2)
            @test r.wrong == 0 && r.other == 0 && r.refused == 0
        end
    end
end

# Tasks that take turns on one device object under a lock, with no CUDA.synchronize() between them, so that a task
# enters while the kernels of the one before may still be pending on that task's stream. CUDA.jl orders the use of an
# array across streams, and every application is the serial one to the bit. The kinds that live on the device.
_ot_dev_cases() = _OT_GPU ? filter(c -> c[3] !== Array, _ot_cases()) : [("no functional CUDA device", nothing, nothing)]
@testset "tasks that take turns on a device object without a synchronize ($name)" for (name, build, on) in _ot_dev_cases()
    if on === nothing
        @test_skip "no functional CUDA device"
        continue
    end
    if Threads.nthreads() == 1
        @test_skip "one thread"
        continue
    end
    L = build(on).data; n = size(L, 1); _ot_upd!(L, 0.3)
    xs = [_ot_input(n, on; j) for j in 1:3]; ref = [_ot_bits(mul!(similar(x), L, x)) for x in xs]
    for nt in (2, 4)
        lk = ReentrantLock(); wrong = Threads.Atomic{Int}(0); other = Threads.Atomic{Int}(0)
        ts = [Threads.@spawn begin
                  w = similar(xs[1])
                  for i in 1:40
                      k = 1 + (i + $j) % 3
                      try
                          lock(lk); try mul!(w, L, xs[k]) finally unlock(lk) end
                          _ot_bits(w) == ref[k] || Threads.atomic_add!(wrong, 1)
                      catch
                          Threads.atomic_add!(other, 1)
                      end
                  end
              end for j in 1:nt]
        foreach(wait, ts)
        @test wrong[] == 0
        @test other[] == 0
    end
end

# The dressed static and lab-frame objects are QuantumToolbox's own Qobj and QobjEvo of host matrices, which write
# nothing during an application. Two tasks on one of them give the serial results, nothing refused.
@testset "two tasks on one object of QuantumToolbox's own ($name)" for (name, O) in (
        ("dressed static Hamiltonian", qt_hamiltonian(_OT.sys, _OT.node)),
        ("dressed port", qt_operator(_OT.sys, _ot_key(:a, :x), _OT.node)),
        ("dressed Hamiltonian, lab frame", first(drive_hamiltonian(_OT.sys, _OT.drives, _OT.node; frame=:lab))))
    if Threads.nthreads() == 1
        @test_skip "one thread"
        continue
    end
    L = O.data
    O isa QuantumToolbox.QuantumObjectEvolution && _OT_SMO.update_coefficients!(L, nothing, _OT_P0, 0.45)
    r = _ot_race((w, x, j, i) -> mul!(w, L, x), 12, 2)
    @test r.wrong == 0 && r.other == 0 && r.refused == 0
end

# QuantumToolbox's ensemble solves copy the operator for every trajectory, so threaded and serial give the same bits.
# This pins that copy. A Hamiltonian kind and a master-equation kind of each basis.
@testset "threaded ensemble solves equal serial ones to the bit" begin
    Threads.nthreads() == 1 && @test_skip "one thread, the threaded runs are serial"
    m = _OT; s, nd, dr = m.sys, m.node, m.drives
    tl = collect(range(0.0, 1.0; length=5)); kw = (; reltol=1e-7, abstol=1e-9, progress_bar=Val(false))
    ser, thr = QuantumToolbox.EnsembleSerial(), QuantumToolbox.EnsembleThreads()
    ket(K, i) = (v = _ot_input(K, Array; j=i); Qobj(v / norm(v); type=Ket(), dims=K))
    dens(K, i) = (v = ket(K, i).data; u = ket(K, i + 20).data; Qobj(0.6 * v * v' + 0.4 * u * u'; type=Operator(), dims=K))
    eop(K) = Qobj(_ot_cm(Hermitian([cis(0.3 * (i + 2j)) / (1 + abs(i - j)) for i in 1:K, j in 1:K])); dims=K)
    finals(sols) = [_ot_bits(x.states[end].data) for x in vec(sols)]
    expects(sols) = [_ot_bits(x.expect) for x in vec(sols)]
    Hs = [("dressed", first(drive_hamiltonian(s, dr, nd; frame=:interaction))), ("bare", first(drive_hamiltonian(s, dr, nd; basis=:bare)))]
    for (name, H) in Hs
        K = size(H, 1); ψs = [ket(K, i) for i in 1:4]
        a = sesolve_map(H, ψs, tl; e_ops=[eop(K)], ensemblealg=ser, kw...)
        b = sesolve_map(H, ψs, tl; e_ops=[eop(K)], ensemblealg=thr, kw...)
        @test finals(a) == finals(b) && expects(a) == expects(b)
        c = Qobj(0.25 * _ot_low(K); dims=K); rng() = KronFreeCircuits.Random.Xoshiro(1234)
        mc(ens) = mcsolve(H, ket(K, 1), tl, [c]; e_ops=[eop(K)], ntraj=16, rng=rng(), ensemblealg=ens,
                          keep_runs_results=Val(true), kw...)
        x = mc(ser); y = mc(thr)
        @test _ot_bits(x.expect) == _ot_bits(y.expect) && x.col_times == y.col_times
    end
    jb = (jumps=[1 => _ot_rates(4)], dephasing=[1 => [0.01 * l for l in 1:4]])
    Ls = [("dressed", first(drive_liouvillian(s, dr, nd; jumps=_ot_rates(12), c_ops=[0.2 * _ot_low(12)]))),
          ("bare, reference kernels", first(drive_liouvillian(s, dr, nd; basis=:bare, jb...))),
          ("bare, fast kernels", first(drive_liouvillian(s, dr, nd; basis=:bare, kernels=:fast, jb...)))]
    for (name, L) in Ls
        K = isqrt(size(L, 1)); ρs = [dens(K, i) for i in 1:4]
        a = mesolve_map(L, ρs, tl; e_ops=[eop(K)], ensemblealg=ser, kw...)
        b = mesolve_map(L, ρs, tl; e_ops=[eop(K)], ensemblealg=thr, kw...)
        @test finals(a) == finals(b) && expects(a) == expects(b)
    end
end

# mcsolve copies the Hamiltonian for every trajectory, so a bare driven Hamiltonian with dense observables and dense
# collapse operators runs threaded to the bit of the serial run.
@testset "threaded mcsolve with a bare Hamiltonian and dense observables equals the serial run" begin
    if Threads.nthreads() == 1
        @test_skip "one thread"
    else
        m = _OT; H = first(drive_hamiltonian(m.sys, m.drives, m.node; basis=:bare)); Hs = qt_hamiltonian(m.sys, m.node; basis=:bare); K = size(H, 1)
        Hd = Qobj(Matrix(reshape(Array(QuantumToolbox.mat2vec(Hs.data)), K, K)); dims=K)
        ψ = Qobj(normalize(_ot_input(K, Array)); type=Ket(), dims=K); c = Qobj(0.25 * _ot_low(K); dims=K)
        mc(ens) = mcsolve(H, ψ, collect(range(0.0, 2.0; length=41)), [c]; e_ops=[Hd], ntraj=64, rng=KronFreeCircuits.Random.Xoshiro(1234),
                          ensemblealg=ens, reltol=1e-7, abstol=1e-9, progress_bar=Val(false), keep_runs_results=Val(true))
        a = mc(QuantumToolbox.EnsembleSerial())
        for _ in 1:2
            @test _ot_bits(mc(QuantumToolbox.EnsembleThreads()).expect) == _ot_bits(a.expect)
        end
    end
end

# mcsolve hands its observables to every trajectory as they are, so a static bare object of the package in e_ops is one
# object for all threads. The serial run gives numbers. A threaded run either equals it to the bit or ends in the
# guard's error, never in other numbers.
@testset "threaded mcsolve with a static object of the package as an observable" begin
    m = _OT; H = first(drive_hamiltonian(m.sys, m.drives, m.node; basis=:bare)); Hs = qt_hamiltonian(m.sys, m.node; basis=:bare); K = size(H, 1)
    ψ = Qobj(normalize(_ot_input(K, Array)); type=Ket(), dims=K); c = Qobj(0.25 * _ot_low(K); dims=K)
    mc(ens) = mcsolve(H, ψ, collect(range(0.0, 2.0; length=41)), [c]; e_ops=[Hs], ntraj=64, rng=KronFreeCircuits.Random.Xoshiro(1234),
                      ensemblealg=ens, reltol=1e-7, abstol=1e-9, progress_bar=Val(false), keep_runs_results=Val(true))
    a = mc(QuantumToolbox.EnsembleSerial())
    @test all(isfinite, a.expect)
    if Threads.nthreads() == 1
        @test_skip "one thread, the trajectories cannot overlap"
    else
        same = 0; refused = 0
        for _ in 1:3
            r = try mc(QuantumToolbox.EnsembleThreads()) catch e; e end
            if r isa Exception
                @test _ot_isguard(_ot_root(r))
                refused += 1
            else
                @test _ot_bits(r.expect) == _ot_bits(a.expect)
                same += 1
            end
        end
        println("threaded mcsolve with a bare observable of the package, equal to serial ", same, ", refused ", refused, " of 3")
    end
end

# A prob_func that hands every trajectory the same object (no copy, safetycopy off) ends in an error, the guard's
# ArgumentError inside whatever the threaded ensemble wraps it in, and not in numbers.
@testset "an ensemble that shares one object ends in the guard's error" begin
    if Threads.nthreads() == 1
        @test_skip "one thread"
    else
        m = _OT; tl = collect(range(0.0, 2.0; length=5))
        L = first(drive_liouvillian(m.sys, m.drives, m.node; basis=:bare, jumps=[1 => _ot_rates(4)]))
        ρ0 = Qobj(_ot_cm(Diagonal([1.0; zeros(11)])); type=Operator(), dims=12)
        tp = QuantumToolbox.mesolveProblem(L, ρ0, tl; progress_bar=Val(false), reltol=1e-9, abstol=1e-11)
        u0s = [ComplexF64.(vec(Matrix(Diagonal([i == k ? 1.0 : 0.0 for k in 1:12])))) for i in 1:16]
        pf(prob, ctx) = QuantumToolbox.remake(prob; u0=u0s[ctx.sim_id])        # the same operator for every trajectory
        e = try
            QuantumToolbox.mesolve_map(tp, u0s, QuantumToolbox.DP5(), QuantumToolbox.EnsembleThreads();
                                       prob_func=pf, safetycopy=false, progress_bar=Val(false))
            nothing
        catch err
            err
        end
        @test e !== nothing
        r = _ot_root(e)
        @test _ot_isguard(r)
        println("an ensemble sharing one object throws ", typeof(e), " around ", typeof(r))
    end
end

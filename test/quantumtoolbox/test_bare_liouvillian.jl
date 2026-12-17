# drive_liouvillian in the bare basis without noise: the von Neumann equation on the node's product basis, applied
# matrix free, in the lab frame and in the frame of the individual subsystems. Uses SYSTEMS, P0, F0, drive_of, _extra,
# dense_operator, errmsg from test_quantumtoolbox.jl and test_density from test_liouvillian.jl.
using SparseArrays

const TL_BARE = [0.0, 0.15, 0.3]
# The kernel choices a dense right-hand-side check runs on. The default tier runs both on the calls that pass
# `kernels=_BOTH_KERNELS`, and KRONFREE_SLOW_TESTS=1 runs both on every call.
const _BOTH_KERNELS = (:reference, :fast)
const _KERNELS = get(ENV, "KRONFREE_SLOW_TESTS", "0") == "1" ? _BOTH_KERNELS : (:reference,)
_bare_me(L, ρ0, tl=TL_BARE) =
    mesolve(L, ρ0, tl; reltol=1e-11, abstol=1e-13, progress_bar=Val(false)).states[end]

# The explicit lab Hamiltonian 2π [H0 − E₀ + Σ_k f_k(t) O_k] of `node`'s product basis, as a QobjEvo for mesolve.
# Its matrices are stored sparse, which makes QuantumToolbox's superoperator sparse and the reference solve fast.
function dense_bare_hamiltonian(sys, drives, node=sys.root.node)
    N = prod(materialized(sys, node).dims)
    H0 = 2π * (sparse(Matrix{ComplexF64}(sparse(KronFreeCircuits._on_storage(operator(sys, node), Array)))) -
               minimum(energies(sys, node)) * I)
    terms = [(Qobj(sparse(2π * dense_operator(port_operator(sys, k, node))); dims=N), f) for (k, f) in drives]
    return isempty(terms) ? QobjEvo(Qobj(H0; dims=N)) : QobjEvo((Qobj(H0; dims=N), terms...))
end

# The lab-frame solution of `drive_liouvillian(...; basis=:bare, frame)` at tl[end], on the host
function bare_solution(sys, drives, node, ρ0, frame; tl=TL_BARE)
    L, fr = drive_liouvillian(sys, drives, node; basis=:bare, frame)
    return to_lab(fr, _bare_me(L, ρ0, tl), tl[end])
end

# The von Neumann check on `node`: both frames against mesolve with the dense Hamiltonian, and against each other
function check_von_neumann(sys, drives, node; tl=TL_BARE, seed=3)
    N = prod(materialized(sys, node).dims)
    ρ0 = test_density(N; seed)
    Hd = dense_bare_hamiltonian(sys, drives, node)
    ref = _bare_me(Hd, ρ0, tl)
    ρl = bare_solution(sys, drives, node, ρ0, :lab; tl)
    ρi = bare_solution(sys, drives, node, ρ0, :interaction; tl)
    @test isapprox(ρl.data, ref.data; atol=1e-8)
    @test isapprox(ρi.data, ref.data; atol=1e-8)
    @test isapprox(ρi.data, ρl.data; atol=1e-8)
    @test abs(tr(ρl.data) - 1) < 1e-12 && abs(tr(ρi.data) - 1) < 1e-12
    return ρl, ρi
end

_BARE_DRIVES(sys) = [(:phi_1, nport()) => drive_of(sys), (:phi_2, nport()) => (p, t) -> 0.02 * sin(3t) + 0.01]

@testset "bare drive_liouvillian is the von Neumann equation ($kind)" for (kind, sys) in SYSTEMS
    ρl, ρi = check_von_neumann(sys, _BARE_DRIVES(sys), sys.root.node)
    @test opnorm(ρi.data - ρi.data') < 1e-12
    L, fr = drive_liouvillian(sys, _BARE_DRIVES(sys); basis=:bare)                    # default frame = :interaction
    @test fr.density && fr.ω == QTExt._bare_frequencies(QTExt._axis_frequencies(sys, sys.root.node))
    @test size(L) == (36^2, 36^2) && issuper(L)
    _, frl = drive_liouvillian(sys, _BARE_DRIVES(sys); basis=:bare, frame=:lab)
    @test frl.ω === nothing && frl.density
end

@testset "bare drive_liouvillian matches kets ($kind)" for (kind, sys) in SYSTEMS
    drives = _BARE_DRIVES(sys)
    ψ0 = (qt_ket(sys, (2, 1); basis=:bare) + im * qt_ket(sys, (1, 2); basis=:bare)) / √2
    Hl, _ = drive_hamiltonian(sys, drives; basis=:bare)
    ψ = sesolve(Hl, ψ0, TL_BARE; reltol=1e-11, abstol=1e-13, progress_bar=Val(false)).states[end].data
    for frame in (:lab, :interaction)
        ρ = bare_solution(sys, drives, sys.root.node, ket2dm(ψ0), frame)
        @test isapprox(ρ.data, ψ * ψ'; atol=1e-8)
    end
end

# The rounding bound of one application. The result sums terms of size ‖H‖ ‖ρ‖ (the commutator) and, in the
# interaction frame, of size max|Ω| ‖ρ‖ (the frame), which nearly cancel on a weakly coupled node, so the bound is
# absolute on that scale and not relative to the result alone. Norms are Frobenius norms.
_bare_atol(H, ρ, Ω=Float64[]) = 1e-13 * (norm(H) + maximum(abs, Ω; init=0.0)) * norm(ρ)
_bare_close(a, b, H, ρ, Ω=Float64[]) = norm(Array(a) - Array(b)) <= 1e-12 * norm(b) + _bare_atol(H, ρ, Ω)
# The allocations of one block apply of O, after a first one
_alloc_mul(y, O, x) = (mul!(y, O, x); @min_allocated mul!(y, O, x))

# One application at t ≠ 0 against the dense Liouvillian, so that operator error is seen apart from solver error
@testset "bare drive_liouvillian applied once ($kind)" for (kind, sys) in SYSTEMS
    drives = [_BARE_DRIVES(sys)..., [(:phi_1, nport()), (:phi_2, nport())] => (p, t) -> 0.03 * cos(t)]   # a joint port
    Hd = dense_bare_hamiltonian(sys, drives)
    t = 0.7; N = 36
    H = Matrix(Hd(P0, t).data)
    Lref = Matrix(liouvillian(Hd(P0, t)).data)
    ρ = test_density(N; seed=5).data
    v = vec(ρ); w = similar(v)
    Ll, _ = drive_liouvillian(sys, drives; basis=:bare, frame=:lab)
    tol = _bare_atol(H, ρ)
    Ll.data(w, v, v, P0, t)
    @test norm(w - Lref * v) <= tol
    w5 = randn(ComplexF64, N^2); w0 = copy(w5)
    Ll.data(w5, v, v, P0, t, 2.0, -0.5)
    @test norm(w5 - (2 * (Lref * v) - 0.5 * w0)) <= 2tol + 4eps() * norm(w0)

    Li, fr = drive_liouvillian(sys, drives; basis=:bare)
    Ω = fr.ω; D = cis.(Ω .* t)
    tol = _bare_atol(H, ρ, Ω)
    ρI = D .* ρ .* D'                                                                   # ρ_I = D ρ D†
    vI = vec(ρI)
    Li.data(w, vI, vI, P0, t)
    ref = D .* reshape(Lref * v, N, N) .* D' + im * (Ω .* ρI - ρI .* transpose(Ω))       # d/dt of D ρ D†
    @test norm(reshape(w, N, N) - ref) <= tol
    w5 = randn(ComplexF64, N^2); w0 = copy(w5)
    Li.data(w5, vI, vI, P0, t, 0.5im, 2.0)
    @test norm(w5 - (0.5im * vec(ref) + 2 * w0)) <= tol + 4eps() * norm(w0)

    # a call allocates what its block applies of the KronFreeOperators allocate (H0 and each drive port, a real one on
    # the packed N×2N real block, a complex one on the N×N complex block), and at most 1 KiB more for the call itself
    core = 0
    for O in (operator(sys), (port_operator(sys, k) for (k, _) in drives)...)
        x = eltype(O) <: Real ? randn(N, 2N) : randn(ComplexF64, N, N)
        core += _alloc_mul(similar(x), O, x)
    end
    Ll.data(w, v, v, P0, t); Li.data(w, vI, vI, P0, t)
    @test (@min_allocated Ll.data(w, v, v, P0, t)) <= core + 1024
    @test (@min_allocated Li.data(w, vI, vI, P0, t)) <= core + 1024
end

@testset "bare drive_liouvillian on a leaf node ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node.children[1]
    check_von_neumann(sys, [(:phi_1, nport()) => F0], node; tl=[0.0, 0.05])     # a stiff leaf
end

@testset "bare drive_liouvillian on a child node with node children" begin
    # the tree of the manual page, root(pair(1, 2), 3), evolved on the pair's 36 product states
    spec3 = load_spec(fixture("three_transmons.json"))
    leaf3(i) = Node([Symbol("phi_$i") => ChargeBasis(15)]; keep=lowest(6), ports=[(Symbol("phi_$i"), nport())])
    pair = Node([leaf3(1), leaf3(2)]; solver=Dense(), keep=lowest(20), ports=[(:phi_1, nport())])
    sys3 = materialize(Node([pair, leaf3(3)]; solver=Dense(), keep=lowest(30)), spec3, three_transmons_params(g=0.3))
    Ep = energies(sys3, pair)
    drives = [(:phi_1, nport()) => (p, t) -> 0.05 * cos(2π * (Ep[2] - Ep[1]) * t), (:phi_2, nport()) => F0]
    check_von_neumann(sys3, drives, pair)
end

@testset "bare drive_liouvillian argument checks ($kind)" for (kind, sys) in SYSTEMS
    drives = [(:phi_1, nport()) => F0]
    e = try drive_liouvillian(sys, drives; basis=:bare, n=5); nothing catch err; err end
    @test e isa ArgumentError && occursin("dressed", e.msg) && occursin("n", e.msg)
    for frame in (:lab, :interaction)
        bad = [(:phi_1, _extra(kind === :real ? ChargeBasis(15) : PeriodicGrid(32))) => F0]
        @test occursin("Hermitian", errmsg(() -> drive_liouvillian(sys, bad; basis=:bare, frame)))
    end
    for kw in ((jumps=zeros(6, 6),), (dephasing=zeros(6),))
        msg = errmsg(() -> drive_liouvillian(sys, drives; basis=:bare, kw...))
        @test msg isa String && occursin("per child", msg) && occursin(string(only(keys(kw))), msg)
    end
    @test occursin("bogus", errmsg(() -> drive_liouvillian(sys, drives; basis=:bare, frame=:bogus)))
    @test_throws ArgumentError("basis must be :dressed or :bare, got :free") drive_liouvillian(sys, drives; basis=:free)
    for n in (36, 0, 100)                                                              # any n, even the full count
        msg = errmsg(() -> drive_liouvillian(sys, drives; basis=:bare, n))
        @test msg isa String && occursin("n = $n applies to the dressed basis", msg)
    end
    @test occursin("n = 5", errmsg(() -> drive_liouvillian(sys, drives; basis=:bare, n=5, c_ops=[zeros(36, 36)])))   # n is named first
    @test occursin("each drive must be", errmsg(() -> drive_liouvillian(sys, [(:phi_1, nport())]; basis=:bare)))
    @test occursin("phi_9", errmsg(() -> drive_liouvillian(sys, [(:phi_9, nport()) => F0]; basis=:bare)))
    @test occursin("phi_2", errmsg(() -> drive_liouvillian(sys, [(:phi_2, nport()) => F0], sys.root.node.children[1]; basis=:bare)))
    @test occursin("lacks port", errmsg(() -> drive_liouvillian(sys, [(:phi_1, phiport()) => F0]; basis=:bare)))
    bad = _extra(kind === :real ? ChargeBasis(15) : PeriodicGrid(32))
    @test occursin("Hermitian", errmsg(() -> drive_liouvillian(sys, [[(:phi_1, bad), (:phi_2, nport())] => F0]; basis=:bare)))
    # a density frame refuses a ket and a density of another size
    _, fr = drive_liouvillian(sys, drives; basis=:bare)
    @test_throws DimensionMismatch to_lab(fr, qt_ket(sys, (1, 1); basis=:bare), 0.3)
    @test_throws DimensionMismatch to_lab(fr, test_density(10), 0.3)
end

# A coefficient that is not a real number is named in an ArgumentError, in both bases and both frames, also from inside
# a solve. A complex value whose imaginary part is exactly zero is taken at its real part.
@testset "drive_liouvillian coefficients that are not real ($kind)" for (kind, sys) in SYSTEMS
    k2 = (:phi_2, nport())
    fc = (p, t) -> 0.02 * cis(0.7t)
    ft = (p, t) -> "0.02"
    ρ = test_density(36); v = vec(ρ.data); w = similar(v)
    for (basis, n) in ((:bare, nothing), (:dressed, 36)), frame in (:lab, :interaction)
        for (f, t) in ((fc, 0.7), (ft, 0.7))
            L, _ = drive_liouvillian(sys, [(:phi_1, nport()) => F0, k2 => f]; basis, n, frame)
            e = try L.data(w, v, v, P0, t); nothing catch err; err end
            @test e isa ArgumentError && occursin("drive 2", e.msg) && occursin("phi_2", e.msg) && occursin("must be real", e.msg)
        end
        L, _ = drive_liouvillian(sys, [(:phi_1, nport()) => F0, k2 => fc]; basis, n, frame)        # at t = 0 fc is 0.02 + 0im
        Lr, _ = drive_liouvillian(sys, [(:phi_1, nport()) => F0, k2 => (p, t) -> 0.02]; basis, n, frame)
        @test L.data(similar(v), v, v, P0, 0.0) == Lr.data(similar(v), v, v, P0, 0.0)
    end
    L, _ = drive_liouvillian(sys, [k2 => fc]; basis=:bare)
    e = try mesolve(L, ρ, [0.0, 0.1]; progress_bar=Val(false)); nothing catch err; err end
    @test e isa ArgumentError && occursin("drive 1", e.msg)
end

@testset "bare drive_liouvillian on the GPU ($kind)" for (kind, sys) in SYSTEMS
    if !CUDA.functional()
        @test_skip "no functional CUDA device"
    else
        drives = _BARE_DRIVES(sys)
        ρ0 = test_density(36)
        tl = [0.0, 0.1]
        for frame in (:lab, :interaction)
            Lc, frc = drive_liouvillian(sys, drives; basis=:bare, frame)
            Lg, frg = drive_liouvillian(sys, drives; basis=:bare, frame, on=CuArray)
            @test frg.ω == frc.ω
            ρc = _bare_me(Lc, ρ0, tl)
            ρg = _bare_me(Lg, Qobj(CuArray(ρ0.data); dims=36), tl)
            @test ρg.data isa CuArray
            @test isapprox(Array(ρg.data), ρc.data; atol=1e-8)
            lg = to_lab(frg, ρg, tl[end])
            @test lg.data isa CuArray && isapprox(Array(lg.data), to_lab(frc, ρc, tl[end]).data; atol=1e-8)
            # one application at t ≠ 0
            v = vec(test_density(36; seed=5).data); w = similar(v)
            Lc.data(w, v, v, P0, 0.7)
            vg = CuArray(v); wg = similar(vg)
            Lg.data(wg, vg, vg, P0, 0.7)
            @test isapprox(Array(wg), w; rtol=1e-12)
        end
    end
end

# ---- helpers of the structural cases below

# H(t) = 2π [H0 − E₀ + Σ_k f_k(t) O_k] on `node`'s product basis as a dense matrix
_dense_bare_H(sys, drives, node, t) = Matrix(dense_bare_hamiltonian(sys, drives, node)(P0, t).data)
# dρ/dt = −i [H, ρ] in the lab frame, and d/dt of ρ_I = D ρ D†, D = diag e^{iΩt}, given ρ_I
_lab_rhs(H, ρ) = -im * (H * ρ - ρ * H)
function _int_rhs(H, ρI, Ω, t)
    D = cis.(Ω .* t)
    return D .* _lab_rhs(H, conj.(D) .* ρI .* transpose(D)) .* D' + im * (Ω .* ρI - ρI .* transpose(Ω))
end
const _F3 = (p, t) -> 0.02 * cos(0.3t + 1)

# One structural case. One application in both frames at each t against the dense commutator, in the 5-argument form
# with complex α and β, out of place, and with w === v, on the host and (with `device`) on the device.
function check_bare_apply(sys, drives, node; ts=(0.7,), seed=5, device=false, kernels=_KERNELS)
    N = prod(materialized(sys, node).dims)
    α = 0.3 - 1.1im; β = -0.7 + 0.4im
    frames = (:lab, :interaction)
    ons = device && CUDA.functional() ? (Array, CuArray) : (Array,)
    Ω = first(drive_hamiltonian(sys, drives, node; basis=:bare, frame=:interaction)[2:2]).ω
    for kern in kernels, on in ons, frame in frames
        L, fr = drive_liouvillian(sys, drives, node; basis=:bare, kernels=kern, frame, on)
        @test size(L) == (N^2, N^2) && issuper(L) && fr.density
        @test frame === :lab ? fr.ω === nothing : fr.ω == Ω
        A = L.data.op
        for t in ts
            ρ = test_density(N; seed).data
            H = _dense_bare_H(sys, drives, node, t)
            r = vec(frame === :lab ? _lab_rhs(H, ρ) : _int_rhs(H, ρ, Ω, t))
            v = on(vec(ρ)); w = similar(v)
            L.data(w, v, v, P0, t)
            @test _bare_close(w, r, H, ρ)
            w0 = vec(test_density(N; seed=seed + 1).data) .* cis(0.3); w5 = on(w0)
            L.data(w5, v, v, P0, t, α, β)
            @test _bare_close(w5, α * r + β * w0, H, ρ)
            o = L.data(v, v, P0, t)                                                  # out of place
            @test o isa on && _bare_close(o, r, H, ρ)
            @test Array(v) == vec(ρ)                                                 # the input is not written
            x = copy(v); A(x, x, x, P0, t)                                           # w === v
            @test _bare_close(x, r, H, ρ)
            x = copy(v); A(x, x, x, P0, t, α, β)
            @test _bare_close(x, α * r + β * vec(ρ), H, ρ)
        end
    end
    return nothing
end

# ---- GAP 1: structures beyond two equal node children: three axes with every pair coupled and a three-body term,
#      the middle and the root of a tree of depth 3, unsorted kept states, one kept state, N = 1

@testset "bare drive_liouvillian applied once: three axes, depth 3, kept states" begin
    spec3 = load_spec(fixture("three_transmons.json")); θ3 = three_transmons_params(g=0.3)
    spec2 = load_spec(fixture("two_transmons.json")); θ2 = two_transmons_params(g=0.3)
    # the fixture leaves phi_3 uncoupled. Couple it, so that no axis is a spectator.
    N3(i) = Factor(Symbol("phi_$i"), nport())
    pairs3 = [Term(Coefficient(0.05), [N3(2), N3(3)]), Term(Coefficient(0.03), [N3(1), N3(3)])]
    body3 = [pairs3..., Term(Coefficient(0.01), [N3(1), N3(2), N3(3)])]
    flat = materialize(Node([_tleaf(1, lowest(3)), _tleaf(2, lowest(4)), _tleaf(3, lowest(5))]; solver=Dense(), keep=lowest(60)),
                       spec3, θ3; extra_terms=body3)
    @test length(operator(flat).terms) >= 4
    check_bare_apply(flat, [_n(1) => F0, _n(3) => _F2, [_n(2), _n(3)] => _F3], flat.root.node; ts=(0.7, -2.1), device=true,
                     kernels=_BOTH_KERNELS)

    l1 = _tleaf(1, lowest(3)); l2 = _tleaf(2, lowest(5)); l3 = _tleaf(3, lowest(4))
    mid = Node([l1, l2]; solver=Dense(), keep=lowest(9), ports=[_n(1), _n(2)])
    deep = materialize(Node([l3, mid]; solver=Dense(), keep=lowest(20)), spec3, θ3; extra_terms=pairs3)
    check_bare_apply(deep, [_n(1) => F0, _n(2) => _F2], mid)                          # the middle node, 3 × 5
    check_bare_apply(deep, [_n(3) => F0, _n(1) => _F2, _n(2) => _F3], deep.root.node) # its parent, 4 × 9

    k1 = _tleaf(1, indices([4, 1, 3])); k2 = _tleaf(2, indices([5, 2]))               # kept states out of order
    ks = materialize(Node([k1, k2]; solver=Dense(), keep=lowest(6)), spec2, θ2)
    check_bare_apply(ks, [_n(1) => F0, _n(2) => _F2], ks.root.node)
    one = materialize(Node([_tleaf(1, lowest(4)), _tleaf(2, lowest(1))]; solver=Dense(), keep=lowest(3)), spec2, θ2)
    check_bare_apply(one, [_n(1) => F0, _n(2) => _F2], one.root.node)                 # 4 × 1
    n1 = materialize(Node([_tleaf(1, lowest(1)), _tleaf(2, lowest(1))]; solver=Dense(), keep=lowest(1)), spec2, θ2)
    check_bare_apply(n1, [_n(1) => F0], n1.root.node)                                 # N = 1
end

# ---- GAP 2: raw basis axes: a coupled leaf (stored as bands), a leaf with dense single-axis terms, a node beside a
#      raw axis in both orders, a given system beside a raw axis

@testset "bare drive_liouvillian applied once: raw axes" begin
    spec2 = load_spec(fixture("two_transmons.json")); θ2 = two_transmons_params(g=0.3)
    cl = materialize(Node([:phi_1 => ChargeBasis(5), :phi_2 => ChargeBasis(4)]; solver=Dense(), keep=lowest(10)), spec2, θ2)
    @test operator(cl).bands !== nothing                                              # applied without scratch
    check_bare_apply(cl, [_n(1) => F0, _n(2) => _F2], cl.root.node; device=true)
    clc = materialize(Node([:phi_1 => PeriodicGrid(10), :phi_2 => PeriodicGrid(9)]; solver=Dense(), keep=lowest(10)), spec2, θ2)
    @test eltype(operator(clc)) <: Complex
    check_bare_apply(clc, [_n(1) => F0, _n(2) => _F2], clc.root.node; device=true)
    m1 = materialize(Node([:phi_2 => ChargeBasis(6), _tleaf(1, lowest(5))]; solver=Dense(), keep=lowest(10)), spec2, θ2)
    check_bare_apply(m1, [_n(1) => F0, _n(2) => _F2], m1.root.node)
    m2 = materialize(Node([_tleaf(1, lowest(5)), :phi_2 => ChargeBasis(6)]; solver=Dense(), keep=lowest(10)), spec2, θ2)
    check_bare_apply(m2, [_n(1) => F0, _n(2) => _F2], m2.root.node)

    specz = load_spec(fixture("zero_pi.json")); θz = zero_pi_params()
    prz = [:theta => ChargeBasis(4), :phi => FockBasis(12; phi_zpf=1.5)]
    for p in (prz, reverse(prz))
        zp = materialize(Node(p; solver=Dense(), keep=lowest(10)), specz, θz)
        check_bare_apply(zp, [(:theta, nport()) => F0, (:phi, phiport()) => _F2], zp.root.node)
    end

    spec1 = load_spec(fixture("transmon.json")); θ1 = (E_J=30.0, E_C=1.2, n_g=0.25)
    a = diagm(1 => sqrt.(1.0:3.0))
    res = GivenSystem(:res; energies=6.0 .* (0:3) .+ 1.5, operators=Dict(:x => a + a', :num => Matrix(a' * a)))
    ext = [Term(Coefficient(0.05), [Factor(:phi_1, nport()), Factor(:res, Port(:x, 0))]),
           Term(Coefficient(0.2), [Factor(:res, Port(:num, 0))]),
           Term(Coefficient(0.02), [Factor(:phi_1, nport()), Factor(:res, Port(:num, 0))])]
    gr = materialize(Node([:phi_1 => ChargeBasis(6), res]; solver=Dense(), keep=lowest(20)), spec1, θ1; extra_terms=ext)
    check_bare_apply(gr, [_n(1) => F0, (:res, Port(:x, 0)) => _F2], gr.root.node)
end

# ---- GAP 3: given children, and the operators of mixed arithmetic that only they reach: a real node with a complex
#      Hermitian port (the packed real block and the complex block in one call) and a complex node with real ports

@testset "bare drive_liouvillian applied once: given children, mixed arithmetic" begin
    a = diagm(1 => sqrt.(1.0:3.0)); b = diagm(1 => sqrt.(1.0:2.0))
    Ea = [-1.0, 0.5, 0.5, 2.0]; Eb = [0.25, 0.8, 0.8]
    ga = GivenSystem(:a; energies=Ea, operators=Dict(:x => a + a' + Diagonal([0.2, -0.1, 0.3, 0.05]), :lo => a, :hi => Matrix(a'), :y => Matrix(im * (a - a'))))
    gb = GivenSystem(:b; energies=Eb, operators=Dict(:x => b + b' + Diagonal([0.4, -0.2, 0.1]), :lo => b, :hi => Matrix(b'), :y => Matrix(im * (b - b'))))
    X(m) = (m, Port(:x, 0)); Y(m) = (m, Port(:y, 0)); c = 0.07 + 0.11im
    realterms = [Term(Coefficient(0.1), [Factor(:a, Port(:x, 0)), Factor(:b, Port(:x, 0))]),    # with a diagonal part
                 Term(Coefficient(0.3), [Factor(:b, Port(:x, 0))])]                             # single-mode, at the parent
    cterms = [realterms..., Term(Coefficient(c), [Factor(:a, Port(:lo, 0)), Factor(:b, Port(:hi, 0))]),
              Term(Coefficient(conj(c)), [Factor(:a, Port(:hi, 0)), Factor(:b, Port(:lo, 0))])]
    for children in ([ga, gb], [gb, ga])
        sr = materialize(Node(children; solver=Dense(), keep=lowest(12)), realterms, (;); constant=Coefficient(1.7))
        @test eltype(operator(sr)) <: Real && eltype(port_operator(sr, X(:a))) <: Real && eltype(port_operator(sr, Y(:b))) <: Complex
        check_bare_apply(sr, [X(:a) => F0, X(:b) => _F2], sr.root.node)
        check_bare_apply(sr, [X(:a) => F0, Y(:b) => _F2, [X(:a), Y(:b)] => _F3], sr.root.node; device=true)   # real H0, complex ports
        A = drive_liouvillian(sr, [X(:a) => F0, Y(:b) => _F2]; basis=:bare)[1].data.op
        @test A.pack && size(A.yc) == (12, 12) && size(A.xr) == (12, 24)
        sc = materialize(Node(children; solver=Dense(), keep=lowest(12)), cterms, (;); constant=Coefficient(1.7))
        @test eltype(operator(sc)) <: Complex
        check_bare_apply(sc, [X(:a) => F0, X(:b) => _F2], sc.root.node)                             # complex H0, real ports
        check_bare_apply(sc, [Y(:a) => F0, X(:b) => _F2], sc.root.node; device=true)
    end
    one = materialize(Node([ga]; solver=Dense(), keep=lowest(4)), [Term(Coefficient(0.3), [Factor(:a, Port(:x, 0))])], (;))
    check_bare_apply(one, [X(:a) => F0, Y(:a) => _F2], one.root.node)                               # a given system alone
    @test occursin("Hermitian", errmsg(() -> drive_liouvillian(one, [(:a, Port(:lo, 0)) => F0]; basis=:bare)))
end

# ---- GAP 4: coefficients. A zero coefficient skips its port (exactly zero at some times, always zero, the first or
#      the last drive), no drives at all, the same port twice, more drives than buffers, integer and Boolean values

@testset "bare drive_liouvillian with vanishing and unusual coefficients ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node; N = 36
    k1 = (:phi_1, nport()); k2 = (:phi_2, nport()); kj = [k1, k2]
    fz = (p, t) -> t < 1 ? 0.0 : 0.04 * (t - 1)                                        # exactly zero before t = 1
    f0 = (p, t) -> 0.0
    sets = [[k1 => fz, k2 => F0], [k1 => f0, k2 => f0], [k1 => f0, k2 => _F2], [k1 => _F2, k2 => f0], Pair[],
            [k1 => F0, k1 => _F2, k2 => _F3], [k1 => (p, t) -> t > 0 ? 1 : 0, k2 => (p, t) -> t > 0, kj => (p, t) -> 0.05f0],
            [(k1, k2, kj)[1 + i % 3] => ((p, t) -> 0.01 * (i + 1) * cos(i * t + 0.3)) for i in 0:6]]
    ons = CUDA.functional() ? (Array, CuArray) : (Array,)
    for d in sets, frame in (:lab, :interaction), on in ons
        L, fr = drive_liouvillian(sys, d, node; basis=:bare, frame, on)
        for t in (0.5, 1.5, 0.5, -1.0)                                                 # off, on, off again
            ρ = test_density(N; seed=7).data
            H = _dense_bare_H(sys, d, node, t)
            r = frame === :lab ? _lab_rhs(H, ρ) : _int_rhs(H, ρ, fr.ω, t)
            v = on(vec(ρ)); w = similar(v); L.data(w, v, v, P0, t)
            @test _bare_close(w, vec(r), H, ρ)
        end
    end
end

# ---- GAP 5: the forms of the application. mul! of the SciMLOperator after update_coefficients!, α and β of every
#      kind, β = 0 that does not read w, on the host and on the device, and times far from zero

@testset "bare drive_liouvillian through mul!, and at large times ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node; N = 36
    drives = [(:phi_1, nport()) => F0, (:phi_2, nport()) => _F2]
    ons = CUDA.functional() ? (Array, CuArray) : (Array,)
    for frame in (:lab, :interaction), on in ons
        L, fr = drive_liouvillian(sys, drives, node; basis=:bare, frame, on)
        F = L.data; t = 1.3
        ρ = test_density(N; seed=4).data; v = on(vec(ρ))
        H = _dense_bare_H(sys, drives, node, t)
        r = vec(frame === :lab ? _lab_rhs(H, ρ) : _int_rhs(H, ρ, fr.ω, t))
        QuantumToolbox.SciMLOperators.update_coefficients!(F, v, P0, t)
        w = similar(v); mul!(w, F, v)
        @test _bare_close(w, r, H, ρ)
        @test _bare_close(F * v, r, H, ρ)
        for (α, β) in ((2.0, 0), (0, 1), (0.0, 0.0), (1, 1), (-1im, 0.5), (0.3 - 1.1im, -0.7 + 0.4im), (true, false))
            w0 = vec(test_density(N; seed=9).data) .* cis(0.2); w = on(w0)
            mul!(w, F, v, α, β)
            @test _bare_close(w, α * r + β * w0, H, ρ)
        end
        w = on(fill(complex(NaN, NaN), N^2)); mul!(w, F, v, 2.0, 0.0)                  # β = 0 does not read w
        @test _bare_close(w, 2r, H, ρ)
        W = reshape(Array(mul!(similar(v), F, v)), N, N)
        frame === :lab && @test W == W'                                                # Z + Z† is Hermitian to the bit
        @test abs(tr(W)) <= 1e-13 * norm(H) * norm(ρ)
    end
    # e^{iΩt} at t = ±10⁴ ns: against the dense form with the same phases, the device against the host, and against
    # phases formed in extended precision, where the error is that of Ω t in double precision
    Li, fr = drive_liouvillian(sys, drives, node; basis=:bare)
    for t in (1e4, -1e4)
        ρ = test_density(N; seed=8).data; v = vec(ρ)
        H = _dense_bare_H(sys, drives, node, t)
        w = similar(v); Li.data(w, v, v, P0, t)
        @test _bare_close(w, vec(_int_rhs(H, ρ, fr.ω, t)), H, ρ)
        Db = ComplexF64.(cis.(big.(fr.ω) .* big(t)))
        rb = Db .* _lab_rhs(H, conj.(Db) .* ρ .* transpose(Db)) .* Db' + im * (fr.ω .* ρ - ρ .* transpose(fr.ω))
        @test norm(w - vec(rb)) <= 8 * eps() * maximum(abs, fr.ω) * abs(t) * norm(H) * norm(ρ)   # the rounding of Ω t
        if CUDA.functional()
            Lg, _ = drive_liouvillian(sys, drives, node; basis=:bare, on=CuArray)
            wg = CuArray(similar(v)); vg = CuArray(v); Lg.data(wg, vg, vg, P0, t)
            @test isapprox(Array(wg), w; rtol=1e-11)
        end
    end
end

# ---- GAP 6: buffers. Operators built from one system keep their own scratch: six Liouvillians and two ket
#      Hamiltonians of the same node called in turn, each call twice, give what each gives alone

@testset "bare drive_liouvillian operators of one system do not share scratch ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node; N = 36
    d1 = [(:phi_1, nport()) => F0, (:phi_2, nport()) => _F2]; d2 = [(:phi_2, nport()) => _F3]; d3 = Pair[]
    for on in (CUDA.functional() ? (Array, CuArray) : (Array,))
        Ls = [(drive_liouvillian(sys, d, node; basis=:bare, frame, on)..., d, frame) for d in (d1, d2, d3) for frame in (:lab, :interaction)]
        Hl, _ = drive_hamiltonian(sys, d1, node; basis=:bare, on)
        Hi, frh = drive_hamiltonian(sys, d1, node; basis=:bare, frame=:interaction, on)
        ψ = [cis(0.7i) / (1 + i % 5) for i in 1:N]; ψd = on(ψ); y = similar(ψd)
        for (it, t) in enumerate((0.7, 0.0, -3.3, 0.7)), (iL, (L, fr, d, frame)) in enumerate(Ls)
            ρ = test_density(N; seed=10it + iL).data
            H = _dense_bare_H(sys, d, node, t)
            r = frame === :lab ? _lab_rhs(H, ρ) : _int_rhs(H, ρ, fr.ω, t)
            v = on(vec(ρ)); w = similar(v); L.data(w, v, v, P0, t)
            @test _bare_close(w, vec(r), H, ρ)
            Hd = _dense_bare_H(sys, d1, node, t)                                       # a ket apply in between
            Hl.data(y, ψd, ψd, P0, t)
            @test _bare_close(y, Hd * ψ, Hd, ψ)
            D = cis.(frh.ω .* t)
            Hi.data(y, ψd, ψd, P0, t)
            @test _bare_close(y, (D .* (Hd - Diagonal(frh.ω)) .* D') * ψ, Hd, ψ)
            w2 = similar(v); L.data(w2, v, v, P0, t)                                   # and the same call again
            @test Array(w2) == Array(w)
        end
    end
end

# ---- GAP 7: solves. Exact propagation under constant drives from start times other than zero, the conserved
#      quantities of unitary evolution, a ket handed to mesolve, e_ops, the device

@testset "bare drive_liouvillian solves against the exact propagator" begin
    a = diagm(1 => sqrt.(1.0:3.0)); b = diagm(1 => sqrt.(1.0:2.0))
    ga = GivenSystem(:a; energies=[-1.0, 0.5, 0.5, 2.0], operators=Dict(:x => a + a' + Diagonal([0.2, -0.1, 0.3, 0.05]), :lo => a, :hi => Matrix(a'), :y => Matrix(im * (a - a'))))
    gb = GivenSystem(:b; energies=[0.25, 0.8, 0.8], operators=Dict(:x => b + b' + Diagonal([0.4, -0.2, 0.1]), :lo => b, :hi => Matrix(b')))
    c = 0.07 + 0.11im
    terms = [Term(Coefficient(0.1), [Factor(:a, Port(:x, 0)), Factor(:b, Port(:x, 0))]), Term(Coefficient(0.3), [Factor(:b, Port(:x, 0))]),
             Term(Coefficient(c), [Factor(:a, Port(:lo, 0)), Factor(:b, Port(:hi, 0))]), Term(Coefficient(conj(c)), [Factor(:a, Port(:hi, 0)), Factor(:b, Port(:lo, 0))])]
    sys = materialize(Node([ga, gb]; solver=Dense(), keep=lowest(12)), terms, (;))
    node = sys.root.node; N = 12; T = 1.5
    drives = [(:a, Port(:y, 0)) => ((p, t) -> 0.04), (:b, Port(:x, 0)) => ((p, t) -> 0.04)]
    U = exp(-im * T * _dense_bare_H(sys, drives, node, 0.0))
    ρ0 = test_density(N; seed=5).data
    ρex = U * ρ0 * U'
    for (frame, t0) in ((:lab, 0.0), (:interaction, 0.0), (:interaction, 3.0), (:interaction, -1.5))
        L, fr = drive_liouvillian(sys, drives, node; basis=:bare, frame)
        start = to_lab(fr, Qobj(ρ0; dims=N), -t0)                                      # ρ_I(t0) = D(t0) ρ D(t0)†
        ρ = to_lab(fr, _bare_me(L, start, [t0, t0 + T]), t0 + T).data
        @test isapprox(ρ, ρex; atol=1e-8)
        @test abs(tr(ρ) - 1) < 1e-12 && norm(ρ - ρ') < 1e-12
        @test abs(real(tr(ρ * ρ)) - real(tr(ρ0 * ρ0))) < 1e-9                          # purity
        @test isapprox(eigvals(Hermitian(ρ)), eigvals(Hermitian(ρ0)); atol=1e-9)       # the spectrum of ρ
    end
    # a ket as the initial state, and populations through e_ops, which are the same in both frames
    ψ0 = normalize!([cis(0.9i) / (1 + i % 3) for i in 1:N]); P2 = zeros(ComplexF64, N, N); P2[2, 2] = 1
    let frame = :interaction
        L, fr = drive_liouvillian(sys, drives, node; basis=:bare, frame)
        sol = mesolve(L, Qobj(ψ0; dims=N), [0.0, T]; e_ops=[Qobj(P2; dims=N)], reltol=1e-11, abstol=1e-13, progress_bar=Val(false))
        @test isapprox(real(sol.expect[1, end]), abs2((U * ψ0)[2]); atol=1e-8)
        ρ = to_lab(fr, _bare_me(L, Qobj(ψ0; dims=N), [0.0, T]), T).data
        @test isapprox(ρ, (U * ψ0) * (U * ψ0)'; atol=1e-8)
    end
    if CUDA.functional()
        L, fr = drive_liouvillian(sys, drives, node; basis=:bare, on=CuArray)
        ρg = to_lab(fr, _bare_me(L, Qobj(CuArray(ρ0); dims=N), [0.0, T]), T)
        @test ρg.data isa CuArray && isapprox(Array(ρg.data), ρex; atol=1e-8)
    end
end

# ---- GAP 8: a node without coupling. H0 is the frame itself, so the interaction-frame equation without drives is
#      dρ_I/dt = 0, formed as the difference of two terms of size Ω ρ

@testset "bare drive_liouvillian of an uncoupled node is zero in the interaction frame" begin
    spec3 = load_spec(fixture("three_transmons.json")); θ3 = three_transmons_params(g=0.3)   # phi_3 is uncoupled
    l1 = _tleaf(1, lowest(3)); l2 = _tleaf(2, lowest(5)); l3 = _tleaf(3, lowest(4))
    mid = Node([l1, l2]; solver=Dense(), keep=lowest(9), ports=[_n(1), _n(2)])
    deep = materialize(Node([l3, mid]; solver=Dense(), keep=lowest(20)), spec3, θ3)
    @test isempty(operator(deep).terms)
    L, fr = drive_liouvillian(deep, Pair[]; basis=:bare)
    ρ = test_density(36).data; v = vec(ρ); w = similar(v)
    for t in (0.0, 0.7, -3.3, 41.0)
        L.data(w, v, v, P0, t)
        @test norm(w) <= _bare_atol(zeros(0, 0), ρ, fr.ω)                             # zero to rounding
    end
    check_bare_apply(deep, [_n(3) => F0, _n(1) => _F2], deep.root.node)
end

# ---- GAP 9: a node whose operator is stored on the device, evolved on the host and on the device

@testset "bare drive_liouvillian of a node solved on the device" begin
    if !CUDA.functional()
        @test_skip "no functional CUDA device"
    else
        spec2 = load_spec(fixture("two_transmons.json")); θ2 = two_transmons_params(g=0.3)
        cl = materialize(Node([:phi_1 => ChargeBasis(8), :phi_2 => ChargeBasis(8)]; solver=KronFreeCircuits.Lanczos(on=CuArray), compute=6, keep=lowest(6)), spec2, θ2)
        @test operator(cl).on === CuArray
        check_bare_apply(cl, [_n(1) => F0, _n(2) => _F2], cl.root.node; device=true)
    end
end

# ---- collapse operators in the bare basis. Each form of `c_ops` against QuantumToolbox's Liouvillian of the dense
#      Hamiltonian and the dense collapse operators, one application in both frames and short solves. Uses dense_cops
#      from test_collapse_dressed.jl.

# `M` on axis `a` of a product basis of `dims`, the identity elsewhere, axis 1 fastest
_on_axis(dims, a, M) =
    foldl(kron, reverse([b == a ? Matrix{ComplexF64}(M) : Matrix{ComplexF64}(I, dims[b], dims[b]) for b in eachindex(dims)]))
# a seeded complex non-Hermitian n×n matrix of operator norm `s`
_seeded_cop(n, seed; s=0.2) = (s / 0.05) * only(dense_cops(n; count=1, seed))

# The dense N×N operator of one element of `c_ops` on `node`
function _dense_cop(sys, node, c)
    dims = materialized(sys, node).dims
    if c isa Pair
        a = c.first isa Integer ? c.first : findfirst(x -> x === c.first, node.children)
        return _on_axis(dims, a, c.second)
    end
    host(O) = dense_operator(KronFreeCircuits._on_storage(O, Array))
    return c isa Tuple ? c[2] * host(c[1]) : host(c)
end

# Within rounding of one application, whose terms are of size (‖H‖ + Σ‖L‖² + max|Ω|) ‖ρ‖
_cop_close(a, b, s, ρ, Ω) = norm(Array(a) - Array(b)) <= 1e-12 * norm(b) + 1e-13 * (s + maximum(abs, Ω; init=0.0)) * norm(ρ)

_me_tight(L, ρ0, tl, c_ops=nothing) =
    mesolve(L, ρ0, tl, c_ops; reltol=1e-12, abstol=1e-14, progress_bar=Val(false)).states[end]

# One application at each t in both frames, in the 4- and 5-argument forms, against the dense Liouvillian, and a solve
# over `tl` in each frame of `solves` against mesolve with the dense operators (a few seconds, the lab frame is stiff at
# these tolerances), or with `on` a device, against the host solve of the same operator.
function check_bare_collapse(sys, drives, node, cops; ts=(0.7,), solves=(:interaction,), tl=[0.0, 0.15], on=Array,
                             kernels=_KERNELS)
    N = prod(materialized(sys, node).dims)
    Hd = dense_bare_hamiltonian(sys, drives, node)
    Cd = [Qobj(sparse(_dense_cop(sys, node, c)); dims=N) for c in cops]
    α = 0.3 - 1.1im; β = -0.7 + 0.4im
    ρ0 = test_density(N; seed=3)
    ref = isempty(solves) || on !== Array ? nothing : _me_tight(Hd, ρ0, tl, Cd)
    for kern in kernels, frame in (:lab, :interaction)
        L, fr = drive_liouvillian(sys, drives, node; basis=:bare, kernels=kern, c_ops=cops, frame, on)
        Ω = frame === :lab ? Float64[] : fr.ω
        for t in ts
            H = Matrix(Hd(P0, t).data)
            s = norm(H) + sum(C -> norm(C.data)^2, Cd; init=0.0)
            Lref = Matrix(liouvillian(Hd(P0, t), Cd).data)
            ρ = test_density(N; seed=5).data
            r = Lref * vec(ρ)
            if frame === :interaction
                D = cis.(Ω .* t)
                ρI = D .* ρ .* D'
                r = vec(D .* reshape(r, N, N) .* D' + im * (Ω .* ρI - ρI .* transpose(Ω)))
                ρ = ρI
            end
            v = on(vec(ρ)); w = similar(v)
            L.data(w, v, v, P0, t)
            @test _cop_close(w, r, s, ρ, Ω)
            w0 = vec(test_density(N; seed=6).data) .* cis(0.3); w5 = on(w0)
            L.data(w5, v, v, P0, t, α, β)
            @test _cop_close(w5, α * r + β * w0, s, ρ, Ω)
        end
        if frame in solves
            if on === Array
                ρs = to_lab(fr, _me_tight(L, ρ0, tl), tl[end])
                @test norm(ref.data - ρ0.data) > 1e-3                                 # the evolution is seen
                @test isapprox(ρs.data, ref.data; atol=1e-8)
            else
                Lc, frc = drive_liouvillian(sys, drives, node; basis=:bare, kernels=kern, c_ops=cops, frame)
                ρc = to_lab(frc, _me_tight(Lc, ρ0, tl), tl[end])
                ρs = to_lab(fr, _me_tight(L, Qobj(on(ρ0.data); dims=N), tl), tl[end])
                @test ρs.data isa on && isapprox(Array(ρs.data), ρc.data; atol=1e-9)
            end
        end
    end
    return nothing
end

@testset "bare c_ops: local operators ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node
    M1 = _seeded_cop(6, 11); M2 = _seeded_cop(6, 23)
    @test !ishermitian(M1) && !ishermitian(M2)
    cops = [node.children[1] => M1, 2 => M2]                                           # a child by object and by axis
    check_bare_collapse(sys, _BARE_DRIVES(sys), node, cops; solves=kind === :real ? (:lab, :interaction) : (:interaction,),
                        kernels=_BOTH_KERNELS)
    # the dissipator alone, without drives, and the same operator twice
    check_bare_collapse(sys, Pair[], node, [2 => M2, 2 => M2]; solves=())

    # a call allocates what its block applies allocate, and at most 1 KiB more
    N = 36; t = 0.7
    L, _ = drive_liouvillian(sys, _BARE_DRIVES(sys); basis=:bare, c_ops=cops)
    ρ = vec(test_density(N; seed=5).data); w = similar(ρ)
    core = 0
    Ms = [KronFreeCircuits.KronFreeOperator(materialized(sys, node).dims, [KronFreeCircuits.AxisTerm(1.0, [(a, KronFreeCircuits.DenseOp(M))])]; hermitian=false)
          for (a, M) in ((1, M1), (2, M2))]
    for O in (operator(sys), (port_operator(sys, k) for (k, _) in _BARE_DRIVES(sys))..., Ms..., Ms..., Ms...)
        x = eltype(O) <: Real ? randn(N, 2N) : randn(ComplexF64, N, N)
        core += _alloc_mul(similar(x), O, x)
    end
    L.data(w, ρ, ρ, P0, t)
    @test (@min_allocated L.data(w, ρ, ρ, P0, t)) <= core + 1024
end

@testset "bare c_ops: a KronFreeOperator and a scaled one ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node
    O = port_operator(sys, (:phi_1, nport()))
    @test ishermitian(O)
    check_bare_collapse(sys, _BARE_DRIVES(sys), node, [(O, 0.05 + 0.02im)]; solves=kind === :real ? (:interaction,) : ())
    check_bare_collapse(sys, Pair[], node, [O]; solves=())
    # every form together, with a joint port and the second child's port
    Oj = port_operator(sys, [(:phi_1, nport()), (:phi_2, nport())])
    O2 = port_operator(sys, (:phi_2, nport()))
    cops = (1 => _seeded_cop(6, 5; s=0.1), (Oj, 0.03), (O2, -0.04im), (O, 0.02))
    check_bare_collapse(sys, _BARE_DRIVES(sys), node, cops; ts=(0.7, -2.1), solves=())
end

@testset "bare c_ops: a KronFreeOperator on a leaf node ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node.children[1]
    O = port_operator(sys, (:phi_1, nport()), node)
    check_bare_collapse(sys, [(:phi_1, nport()) => F0], node, [O, (O, 0.1 - 0.05im)]; solves=())
    n = materialized(sys, node).dims[1]
    msg = errmsg(() -> drive_liouvillian(sys, [(:phi_1, nport()) => F0], node; basis=:bare, c_ops=[1 => zeros(n, n)]))
    @test msg isa String && occursin("raw basis", msg) && occursin("c_ops[1]", msg)
end

@testset "bare c_ops: unequal sizes and three axes" begin
    spec3 = load_spec(fixture("three_transmons.json")); θ3 = three_transmons_params(g=0.3)
    N3(i) = Factor(Symbol("phi_$i"), nport())
    pairs3 = [Term(Coefficient(0.05), [N3(2), N3(3)]), Term(Coefficient(0.03), [N3(1), N3(3)])]
    flat = materialize(Node([_tleaf(1, lowest(3)), _tleaf(2, lowest(4)), _tleaf(3, lowest(5))]; solver=Dense(), keep=lowest(60)),
                       spec3, θ3; extra_terms=pairs3)
    fn = flat.root.node
    check_bare_collapse(flat, [_n(1) => F0, _n(3) => _F2], fn, [fn.children[2] => _seeded_cop(4, 7), (port_operator(flat, _n(3)), 0.05)];
                        solves=())

    l1 = _tleaf(1, lowest(3)); l2 = _tleaf(2, lowest(5)); l3 = _tleaf(3, lowest(4))
    mid = Node([l1, l2]; solver=Dense(), keep=lowest(9), ports=[_n(1), _n(2)])
    deep = materialize(Node([l3, mid]; solver=Dense(), keep=lowest(20)), spec3, θ3; extra_terms=pairs3)
    check_bare_collapse(deep, [_n(1) => F0, _n(2) => _F2], mid, [l2 => _seeded_cop(5, 3)]; solves=(:lab,))    # 3 × 5
    check_bare_collapse(deep, [_n(3) => F0, _n(1) => _F2], deep.root.node, [mid => _seeded_cop(9, 4), 1 => _seeded_cop(4, 8)];
                        solves=())                                                     # 4 × 9, a node child of the node

    # given systems as children, named by object, 4 × 3
    a = diagm(1 => sqrt.(1.0:3.0)); b = diagm(1 => sqrt.(1.0:2.0))
    ga = GivenSystem(:a; energies=[-1.0, 0.5, 0.5, 2.0], operators=Dict(:x => a + a'))
    gb = GivenSystem(:b; energies=[0.25, 0.8, 0.8], operators=Dict(:x => b + b'))
    gs = materialize(Node([ga, gb]; solver=Dense(), keep=lowest(12)),
                     [Term(Coefficient(0.1), [Factor(:a, Port(:x, 0)), Factor(:b, Port(:x, 0))])], (;))
    check_bare_collapse(gs, [(:a, Port(:x, 0)) => F0], gs.root.node, [gb => _seeded_cop(3, 2), ga => _seeded_cop(4, 9)];
                        solves=())
end

@testset "bare c_ops: empty and absent agree exactly ($kind)" for (kind, sys) in SYSTEMS
    drives = _BARE_DRIVES(sys); N = 36
    ρ = vec(test_density(N; seed=5).data)
    for frame in (:lab, :interaction)
        L0, f0 = drive_liouvillian(sys, drives; basis=:bare, frame)
        A0 = L0.data.op
        w0 = similar(ρ); L0.data(w0, ρ, ρ, P0, 0.7)
        for c in (Any[], (), (x for x in Int[]), QuantumObject[])
            L, fr = drive_liouvillian(sys, drives; basis=:bare, frame, c_ops=c)
            A = L.data.op
            @test typeof(A) == typeof(A0) && fr.ω == f0.ω
            @test all(f -> size(getfield(A, f)) == size(getfield(A0, f)), (:ρr, :Z, :yc, :xr, :yr))
            w = similar(ρ); L.data(w, ρ, ρ, P0, 0.7)
            @test w == w0
        end
    end
end

@testset "bare c_ops: argument checks ($kind)" for (kind, sys) in SYSTEMS
    drives = [(:phi_1, nport()) => F0]; node = sys.root.node
    call(c) = errmsg(() -> drive_liouvillian(sys, drives; basis=:bare, c_ops=c))
    M = _seeded_cop(6, 1)
    msg = call([1 => M, 2 => zeros(5, 5)])
    @test occursin("c_ops[2]", msg) && occursin("6×6", msg)
    msg = call([leaf(1, ChargeBasis(15)) => M])                                       # a node of another tree
    @test occursin("not a child", msg)
    for a in (0, 3)
        @test occursin("outside 1:2", call([a => M]))
    end
    msg = call([:phi_1 => M])
    @test msg isa String && occursin("c_ops[1]", msg)
    lie = KronFreeCircuits.KronFreeOperator([6, 6], [KronFreeCircuits.AxisTerm(1.0, [(1, KronFreeCircuits.DenseOp(M))])])
    @test ishermitian(lie)                                                             # the default flag, wrongly
    msg = call([2 => M, (lie, 0.1)])
    @test occursin("c_ops[2]", msg) && occursin("hermitian=true", msg) && occursin("not Hermitian", msg)
    msg = call([port_operator(sys, (:phi_1, nport()), node.children[1])])          # another node's operator
    @test occursin("c_ops[1]", msg) && occursin("dims", msg)
    @test occursin("c_ops[1]", call([zeros(ComplexF64, 36, 36)]))                      # a dense N×N matrix is not a form
    @test occursin("c_ops[1]", call([(port_operator(sys, (:phi_1, nport())), "0.1")]))
    @test occursin("c_ops[1]", call([(port_operator(sys, (:phi_1, nport())), NaN)]))
    @test occursin("c_ops[1]", call([1 => fill(NaN, 6, 6)]))
    @test occursin("collection", call(1 => M))
    @test occursin("vector, tuple or generator", call(Set([1 => M])))
    for kw in ((jumps=zeros(6, 6),), (dephasing=zeros(6),))                            # a dressed table, not per child
        @test occursin("per child", errmsg(() -> drive_liouvillian(sys, drives; basis=:bare, c_ops=[1 => M], kw...)))
    end
end

@testset "bare c_ops on the GPU ($kind)" for (kind, sys) in SYSTEMS
    if !CUDA.functional()
        @test_skip "no functional CUDA device"
    else
        node = sys.root.node
        O = port_operator(sys, (:phi_1, nport()))
        cops = [node.children[1] => _seeded_cop(6, 11), (O, 0.05 + 0.02im), port_operator(sys, (:phi_2, nport()); on=CuArray)]
        check_bare_collapse(sys, _BARE_DRIVES(sys), node, cops; on=CuArray, solves=(:interaction,), kernels=_BOTH_KERNELS)
        v = vec(test_density(36; seed=5).data)
        for frame in (:lab, :interaction)
            Lc, _ = drive_liouvillian(sys, _BARE_DRIVES(sys); basis=:bare, c_ops=cops, frame)
            Lg, _ = drive_liouvillian(sys, _BARE_DRIVES(sys); basis=:bare, c_ops=cops, frame, on=CuArray)
            w = similar(v); Lc.data(w, v, v, P0, 0.7)
            vg = CuArray(v); wg = similar(vg); Lg.data(wg, vg, vg, P0, 0.7)
            @test isapprox(Array(wg), w; rtol=1e-12)
        end
    end
end

# ---- helpers of the cases below. The Lindblad right-hand side written out with dense N×N operators, in the lab frame
#      and for ρ_I = D ρ D†, and one application against it without an N²×N² matrix.
const _KF = KronFreeCircuits
_lindblad(H, Cs, ρ) = -im * (H * ρ - ρ * H) + sum(C -> C * ρ * C' - (C' * C * ρ + ρ * C' * C) / 2, Cs; init=zero(ρ))
function _lindblad(H, Cs, ρI, Ω, t)
    D = cis.(Ω .* t)
    return D .* _lindblad(H, Cs, conj.(D) .* ρI .* transpose(D)) .* D' + im * (Ω .* ρI - ρI .* transpose(Ω))
end

# One application of the bare Liouvillian with `cops`, both frames, each t, on the host and (with `device`) on the
# device. `ref` lists the same operators in a form `_dense_cop` reads, for elements it does not (a Qobj, a device matrix).
function check_bare_cops_rhs(sys, drives, node, cops; ts=(0.7,), device=false, ref=cops, kernels=_KERNELS)
    N = prod(materialized(sys, node).dims)
    Cs = [_dense_cop(sys, node, c) for c in ref]
    ons = device && CUDA.functional() ? (Array, CuArray) : (Array,)
    for kern in kernels, on in ons, frame in (:lab, :interaction)
        L, fr = drive_liouvillian(sys, drives, node; basis=:bare, kernels=kern, c_ops=cops, frame, on)
        Ω = frame === :lab ? Float64[] : fr.ω
        for t in ts
            H = _dense_bare_H(sys, drives, node, t)
            s = norm(H) + sum(C -> norm(C)^2, Cs; init=0.0)
            ρ = test_density(N; seed=5).data
            r = frame === :lab ? _lindblad(H, Cs, ρ) : _lindblad(H, Cs, ρ, Ω, t)
            v = on(vec(ρ)); w = similar(v)
            L.data(w, v, v, P0, t)
            @test _cop_close(w, vec(r), s, ρ, Ω)
        end
    end
    return nothing
end
_apply_once(L, v, t=0.7; p=P0) = (w = similar(v); L.data(w, v, v, p, t); w)
# A given system of n levels with a real symmetric port :x, a complex Hermitian port :y and the number :num
function _given(name, n, seed; energies=[0.9 * k^1.1 + 0.1 * seed for k in 0:n-1])
    C = _seeded_cop(n, seed; s=1.0)
    return GivenSystem(name; energies,
                       operators=Dict(:x => real(C + C'), :y => Matrix(C + C'), :num => Matrix(Diagonal(0.0:n-1))))
end
_gx(m) = (m, Port(:x, 0)); _gy(m) = (m, Port(:y, 0))
_fx(m) = Factor(m, Port(:x, 0)); _fy(m) = Factor(m, Port(:y, 0))
_lower(n) = diagm(1 => sqrt.(1.0:n-1))
_hand(dims, terms...; hermitian=false) =
    _KF.KronFreeOperator(dims, [_KF.AxisTerm(c, [(a, _KF.DenseOp(X)) for (a, X) in fs]) for (c, fs...) in terms]; hermitian)

# ---- KronFreeOperators that are not Hermitian take three applies with the adjoint. A lowering operator built by hand
#      on one axis and on two, a port that is not Hermitian, a complex coefficient, a Hermitian operator whose flag is
#      false (the general path, equal to the fast one), an operator on a leaf, a flag that claims Hermitian wrongly.
@testset "bare c_ops: KronFreeOperators that are not Hermitian ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node; dims = materialized(sys, node).dims; dr = _BARE_DRIVES(sys)
    a1 = _hand(dims, (0.2, (1, _lower(6))))                                           # σ⁻ like, on axis 1
    a12 = _hand(dims, (0.1, (1, _lower(6)), (2, Matrix(_lower(6)'))))                 # a ⊗ b† on two axes
    ext = port_operator(sys, (:phi_1, _extra(kind === :real ? ChargeBasis(15) : PeriodicGrid(32))))
    @test !ishermitian(a1) && !ishermitian(a12) && !ishermitian(ext) && eltype(a1) <: Real
    cops = Any[a1, (a12, 0.3 - 0.4im), (ext, 0.05 + 0.02im)]
    A = drive_liouvillian(sys, dr; basis=:bare, c_ops=cops)[1].data.op
    @test all(C -> C isa QTExt.GeneralCollapse, A.cops)
    check_bare_collapse(sys, dr, node, cops; solves=kind === :real ? (:interaction,) : ())
    check_bare_cops_rhs(sys, dr, node, Any[(a1, 2.0im), node.children[2] => _seeded_cop(6, 3), (ext, -0.1)]; ts=(0.7, -2.1), device=true)

    # a Hermitian operator whose flag is false takes the general path and gives the fast path's dissipator
    B = _seeded_cop(6, 4); B = B + B'
    hf = _hand(dims, (1.0, (2, B))); ht = _hand(dims, (1.0, (2, B)); hermitian=true)
    v = vec(test_density(36; seed=5).data); ρ = reshape(v, 36, 36)
    for frame in (:lab, :interaction)
        Lf, fr = drive_liouvillian(sys, dr; basis=:bare, frame, c_ops=[(hf, 0.3)])
        Lt, _ = drive_liouvillian(sys, dr; basis=:bare, frame, c_ops=[(ht, 0.3)])
        @test Lf.data.op.cops[1] isa QTExt.GeneralCollapse && Lt.data.op.cops[1] isa QTExt.OperatorCollapse
        H = _dense_bare_H(sys, dr, node, 0.7)
        @test _cop_close(_apply_once(Lf, v), _apply_once(Lt, v), norm(H) + 0.09 * norm(B)^2 * 6, ρ, frame === :lab ? Float64[] : fr.ω)
    end

    # on a leaf node, a port that is not Hermitian and a lowering operator built by hand
    leafn = node.children[1]; nl = materialized(sys, leafn).dims
    el = port_operator(sys, (:phi_1, _extra(kind === :real ? ChargeBasis(15) : PeriodicGrid(32))), leafn)
    check_bare_cops_rhs(sys, [(:phi_1, nport()) => F0], leafn, Any[(el, 0.1im), _hand(nl, (0.1, (1, _lower(nl[1]))))]; device=true)

    # a flag that claims Hermitian for an operator that is not
    lie = _hand(dims, (0.2, (1, _lower(6))); hermitian=true)
    msg = errmsg(() -> drive_liouvillian(sys, dr; basis=:bare, c_ops=Any[a1, (lie, 0.5)]))
    @test msg isa String && occursin("c_ops[2]", msg) && occursin("hermitian=true", msg)
end

@testset "bare c_ops: a Hermitian product of factors that are not Hermitian" begin
    a = _lower(4); b = _lower(3)
    ga = GivenSystem(:a; energies=[0.0, 4.1, 8.0, 11.7], operators=Dict(:x => a + a', :ix => Matrix(im * (a + a'))))
    gb = GivenSystem(:b; energies=[0.3, 5.5, 10.2], operators=Dict(:x => b + b', :ix => Matrix(im * (b + b'))))
    gs = materialize(Node([ga, gb]; solver=Dense(), keep=lowest(12)), [Term(Coefficient(0.1), [Factor(:a, Port(:x, 0)), Factor(:b, Port(:x, 0))])], (;))
    O = port_operator(gs, [(:a, Port(:ix, 0)), (:b, Port(:ix, 0))])
    Od = dense_operator(O)
    @test !ishermitian(O) && norm(Od - Od') == 0                                       # NOTE 2 of the adversary
    check_bare_cops_rhs(gs, [(:a, Port(:x, 0)) => F0], gs.root.node, Any[(O, 0.3), 2 => 0.5b])
end

# ---- (O, c) squares c in double precision. A Float32 keeps its value, a narrow integer does not wrap, a square that
#      overflows is refused.
@testset "bare c_ops: (O, c) squares c in double precision" begin
    sys = SYSTEMS[1][2]; O = port_operator(sys, (:phi_1, nport())); v = vec(test_density(36; seed=5).data)
    w0 = _apply_once(first(drive_liouvillian(sys, Pair[]; basis=:bare, frame=:lab)), v)
    dissipator(c) = _apply_once(first(drive_liouvillian(sys, Pair[]; basis=:bare, frame=:lab, c_ops=[(O, c)])), v) - w0
    for (c, cref) in ((0.3f0, Float64(0.3f0)), (ComplexF32(0.3, 0.1), ComplexF64(ComplexF32(0.3, 0.1))), (Int8(20), 20.0),
                      (UInt8(20), 20.0))
        @test isapprox(dissipator(c), dissipator(cref); rtol=1e-12)
    end
    s(c) = drive_liouvillian(sys, Pair[]; basis=:bare, c_ops=[(O, c)])[1].data.op.cops[1].s
    @test s(Int8(20)) == 400 && s(0.3f0) == Float64(0.3f0)^2 && s(Int16(200)) == 40000
    for c in (1e160, 1e200, Inf)
        msg = errmsg(() -> drive_liouvillian(sys, Pair[]; basis=:bare, c_ops=Any[O, (O, c)]))
        @test msg isa String && occursin("c_ops[2]", msg) && occursin("not finite", msg)
    end
end

# ---- At mesolve's default tolerances a bare interaction-frame solve stays Hermitian with trace one. The output is
#      formed in Hermitian pairs and the input reads the Hermitian part, so the solver's rounding cannot seed an
#      anti-Hermitian part, and one in the start state is never amplified.
@testset "bare interaction frame: a solve at default tolerances stays Hermitian with trace one" begin
    a = _lower(4); b = _lower(3)
    ga = GivenSystem(:a; energies=[0.0, 4.1, 8.0, 11.7], operators=Dict(:num => Matrix(a' * a)))
    gb = GivenSystem(:b; energies=[0.3, 5.5, 10.2], operators=Dict(:num => Matrix(b' * b)))
    num(m) = Factor(m, Port(:num, 0))
    unc = materialize(Node([ga, gb]; solver=Dense(), keep=lowest(12)),
                      [Term(Coefficient(0.2), [num(:b)]), Term(Coefficient(0.1), [num(:a)]), Term(Coefficient(0.07), [num(:a), num(:b)])], (;))
    hermitian_start(n) = (ρ = test_density(n).data; Qobj((ρ + ρ') / 2; dims=n))
    L, _ = drive_liouvillian(unc, Pair[]; basis=:bare, c_ops=[1 => sqrt(0.8) * a, 2 => sqrt(1.04) * b])   # decay to the lowest state
    ρ = mesolve(L, hermitian_start(12), [0.0, 60.0]; progress_bar=Val(false)).states[end].data
    @test norm(ρ - ρ') == 0                                                            # 2.5e-5 before the fix
    @test minimum(eigvals(Hermitian(Matrix(ρ)))) > -1e-6 && abs(1 - real(ρ[1, 1])) < 1e-6
    sys = SYSTEMS[1][2]; node = sys.root.node; N = 36
    cops = Any[1 => 0.3 * triu(port(sys, :phi_1, nport(), node.children[1]), 1), 2 => 0.3 * triu(port(sys, :phi_2, nport(), node.children[2]), 1)]
    X = [cis(0.3i + 0.7j) / (i + j) for i in 1:N, j in 1:N]; X = X - X'; X = 1e-10 * X / (norm(X) / 2)
    for (c, δ) in ((cops, zero(X)), (nothing, X))                                     # the second starts 1e-10 away from Hermitian
        L, _ = drive_liouvillian(sys, _BARE_DRIVES(sys); basis=:bare, c_ops=c)
        ρ0 = hermitian_start(N)
        ρ = mesolve(L, Qobj(ρ0.data + δ; dims=N), [0.0, 20.0]; progress_bar=Val(false)).states[end].data
        iszero(δ) && @test norm(ρ - ρ') == 0                                           # 2.7e-4 before the fix
        @test norm(ρ - ρ') / 2 < 1e-9                                                  # 5.0e-4 before, from 1e-10
        @test abs(real(tr(ρ)) - 1) < 1e-10                                              # 4.4e-7 and 1.2e-6 before
    end
end

# ---- Axis placement. Children of sizes (2, 3, 5) and (2, 3, 5, 4), a local operator on every axis by index and by
#      object, one child named several times, twenty local operators at once, children in reversed order.
@testset "bare c_ops: every axis of unequal children, by index and by object" begin
    spec3 = load_spec(fixture("three_transmons.json")); θ3 = three_transmons_params(g=0.3)
    N3(i) = Factor(Symbol("phi_$i"), nport())
    body3 = [Term(Coefficient(0.05), [N3(2), N3(3)]), Term(Coefficient(0.03), [N3(1), N3(3)]), Term(Coefficient(0.01), [N3(1), N3(2), N3(3)])]
    flat = materialize(Node([_tleaf(1, lowest(2)), _tleaf(2, lowest(3)), _tleaf(3, lowest(5))]; solver=Dense(), keep=lowest(30)),
                       spec3, θ3; extra_terms=body3)
    fn = flat.root.node; dims = materialized(flat, fn).dims
    @test dims == [2, 3, 5]
    d3 = [_n(1) => F0, _n(3) => _F2, [_n(2), _n(3)] => _F3]
    v = vec(test_density(30; seed=5).data)
    for a in 1:3
        M = _seeded_cop(dims[a], 10 + a)
        check_bare_cops_rhs(flat, d3, fn, [a => M]; device=a == 2)
        Li = first(drive_liouvillian(flat, d3; basis=:bare, c_ops=[a => M]))
        Lo = first(drive_liouvillian(flat, d3; basis=:bare, c_ops=[fn.children[a] => M]))
        @test _apply_once(Li, v) == _apply_once(Lo, v)                                # the same object either way
    end
    twenty = [(a = 1 + k % 3; a => _seeded_cop(dims[a], 100 + k; s=0.1)) for k in 0:19]
    check_bare_cops_rhs(flat, d3, fn, Any[twenty..., fn.children[3] => _seeded_cop(5, 3), port_operator(flat, _n(2)),
                                          (port_operator(flat, [_n(1), _n(3)]), 0.3im), (operator(flat), 0.02)])

    g4 = [_given(:a, 2, 1), _given(:b, 3, 2), _given(:c, 5, 3), _given(:d, 4, 4)]
    terms = [Term(Coefficient(0.1), [_fx(:a), _fx(:b)]), Term(Coefficient(0.07), [_fx(:b), _fx(:c)]), Term(Coefficient(0.05), [_fx(:c), _fx(:d)]),
             Term(Coefficient(0.02), [_fx(:a), _fx(:b), _fx(:c), _fx(:d)]), Term(Coefficient(0.04), [_fy(:a), _fx(:c)]), Term(Coefficient(0.2), [_fy(:d)])]
    s4 = materialize(Node(g4; solver=Dense(), keep=lowest(120)), terms, (;)); n4 = s4.root.node
    dm = materialized(s4, n4).dims; dr = [_gx(:a) => F0, _gy(:c) => _F2]
    @test dm == [2, 3, 5, 4]
    check_bare_cops_rhs(s4, dr, n4, Any[g4[3] => _seeded_cop(5, 1), 2 => _seeded_cop(3, 2), g4[1] => _seeded_cop(2, 3), 4 => _seeded_cop(4, 4),
                                        port_operator(s4, _gx(:b)), (port_operator(s4, _gy(:d)), 0.3 - 0.2im), (port_operator(s4, [_gx(:a), _gy(:c)]), 0.1)];
                        ts=(0.7, -2.1), kernels=_BOTH_KERNELS)
    s4r = materialize(Node(reverse(g4); solver=Dense(), keep=lowest(120)), terms, (;))   # the children reversed, named by object
    @test materialized(s4r, s4r.root.node).dims == [4, 5, 3, 2]
    check_bare_cops_rhs(s4r, dr, s4r.root.node, Any[g4[3] => _seeded_cop(5, 1), g4[1] => _seeded_cop(2, 3), g4[4] => _seeded_cop(4, 9)])
end

# ---- The matrix M. Triangular, rank one, zero, single precision, real, integer, wrapped, sparse, a Qobj, a device
#      matrix. The identity contributes nothing. M is copied. What is not an n_c×n_c matrix is refused by position.
@testset "bare c_ops: the kinds of matrix M ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node; dr = _BARE_DRIVES(sys); B = _seeded_cop(6, 5); N = 36
    kinds = Any[triu(B, 1), tril(B, -1), B[:, 1] * B[2, :]', zeros(6, 6), Float32.(real(B)), real(B), [i == j + 1 ? 1 : 0 for i in 1:6, j in 1:6],
                Diagonal(B), B', transpose(B), sparse(triu(B, 2)), UpperTriangular(B), Qobj(B),
                (E = zeros(ComplexF64, 6, 6); E[2, 5] = 0.4 - 0.3im; E), Diagonal(cis.(0.4 .* (1:6)))]
    CUDA.functional() && push!(kinds, CuArray(B))
    # with both kernels, so the routes of kernels=:fast (Diagonal(B) and the phases are complex damping tables, the
    # single entries are jumps) meet the dense equation
    for M in kinds
        check_bare_cops_rhs(sys, dr, node, [2 => M]; ref=[2 => (M isa QuantumObject ? M.data : Array(M))], device=M isa CuArray,
                            kernels=_BOTH_KERNELS)
    end
    ρ = test_density(N; seed=5).data; v = vec(ρ); H = _dense_bare_H(sys, dr, node, 0.7)
    for frame in (:lab, :interaction)
        L0, fr = drive_liouvillian(sys, dr; basis=:bare, frame)
        LI, _ = drive_liouvillian(sys, dr; basis=:bare, frame, c_ops=[1 => Matrix(1.0I, 6, 6), 2 => cis(0.3) * Matrix(I, 6, 6)])
        Ω = frame === :lab ? Float64[] : fr.ω
        @test _cop_close(_apply_once(LI, v), _apply_once(L0, v), norm(H) + 72, ρ, Ω)   # the identity contributes nothing
    end
    M = copy(B); L = first(drive_liouvillian(sys, dr; basis=:bare, c_ops=[1 => M]))
    w = _apply_once(L, v); M .= 0
    @test _apply_once(L, v) == w                                                      # M is copied at construction
    for bad in (zeros(6, 5), zeros(5, 5), zeros(36, 36), zeros(6), zeros(6, 6, 1), fill("a", 6, 6), 1.0, nothing, Qobj(zeros(ComplexF64, 6)), fill(Inf, 6, 6))
        msg = errmsg(() -> drive_liouvillian(sys, dr; basis=:bare, c_ops=Any[1 => B, 2 => bad]))
        @test msg isa String && occursin("c_ops[2]", msg)
    end
end

# ---- KronFreeOperator forms. The node's own operator, the same object twice, coefficients of every sign and type,
#      operators built by hand (the identity, a diagonal, dense factors), an operator stored on the other device.
@testset "bare c_ops: KronFreeOperator forms ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node; dr = _BARE_DRIVES(sys); k1 = (:phi_1, nport()); k2 = (:phi_2, nport())
    O = port_operator(sys, k1); O2 = port_operator(sys, k2); Oj = port_operator(sys, [k1, k2]); H0 = operator(sys)
    check_bare_cops_rhs(sys, dr, node, Any[(H0, 0.02), O, O, (O, 0.5), (O, -0.5im)])  # energy dephasing, one object twice
    check_bare_cops_rhs(sys, dr, node, Any[O, (O2, 0.3), (Oj, 0.2im), (H0, 0.01), 1 => _seeded_cop(6, 1)]; ts=(0.7, -2.1), device=true,
                        kernels=_BOTH_KERNELS)
    for c in (-0.4, true, 1 // 3, big"0.25", 2, 0)
        check_bare_cops_rhs(sys, Pair[], node, Any[(O, c)])
    end
    v = vec(test_density(36; seed=5).data)
    for frame in (:lab, :interaction)                                                  # c = 0 adds exactly nothing
        @test _apply_once(first(drive_liouvillian(sys, dr; basis=:bare, frame, c_ops=[(O, 0)])), v) ==
              _apply_once(first(drive_liouvillian(sys, dr; basis=:bare, frame)), v)
    end
    Bh = _seeded_cop(6, 4); Bh = Bh + Bh'
    hand = [_hand([6, 6], (1.0, (2, Bh)); hermitian=true),                              # complex Hermitian on one axis
            _hand([6, 6], (1.0, (1, real(Bh))); hermitian=true),                        # real symmetric
            _hand([6, 6], (0.5, (1, real(Bh)), (2, real(Bh * Bh))); hermitian=true),    # two factors
            _hand([6, 6], (0.5, (1, Bh), (2, Matrix(Bh * Bh))); hermitian=true),
            _KF.KronFreeOperator([6, 6], _KF.AxisTerm{Float64}[]; constant=0.7),        # a multiple of the identity
            _KF.KronFreeOperator([6, 6], [_KF.AxisTerm(1.0, [(1, _KF.DiagonalOp(collect(1.0:6)))])]),   # stored as bands
            _KF.with_block_capacity(O, 5)]
    @test hand[5].bands !== nothing && hand[6].bands !== nothing && hand[1].bands === nothing
    check_bare_cops_rhs(sys, dr, node, Any[(Oh, c) for Oh in hand for c in (1, 0.3im)])
    if CUDA.functional()
        Og = port_operator(sys, k1; on=CuArray)
        L = first(drive_liouvillian(sys, dr; basis=:bare, c_ops=Any[Og, (Og, 0.2)]))             # a device operator, on = Array
        Lh = first(drive_liouvillian(sys, dr; basis=:bare, c_ops=Any[O, (O, 0.2)]))
        @test isapprox(_apply_once(L, v), _apply_once(Lh, v); rtol=1e-12)
        @test Og.on === CuArray && Og.diag isa CuArray                                           # the caller's operator stays
        Lg = first(drive_liouvillian(sys, dr; basis=:bare, c_ops=Any[O, (O, 0.2)], on=CuArray))  # a host operator, on = CuArray
        @test isapprox(Array(_apply_once(Lg, CuArray(v))), _apply_once(Lh, v); rtol=1e-12)
        @test O.on === Array
    end
end

# ---- Scratch. A collapse operator shares scratch inside one Liouvillian and never with the caller. The caller applies
#      its operator to blocks of every width between calls, and three Liouvillians built from the same objects are
#      called in turn. Every result stays what it was, to the bit.
@testset "bare c_ops: the caller's operator and Liouvillians of the same objects ($kind)" for (kind, sys) in SYSTEMS
    dr = _BARE_DRIVES(sys); k1 = (:phi_1, nport()); k2 = (:phi_2, nport())
    for on in (CUDA.functional() ? (Array, CuArray) : (Array,))
        Ou = port_operator(sys, k1; on); M = _seeded_cop(6, 3)
        Oe = port_operator(sys, (:phi_1, _extra(kind === :real ? ChargeBasis(15) : PeriodicGrid(32))); on)   # not Hermitian
        cops = Any[Ou, (Ou, 0.3), 2 => M, (port_operator(sys, k2; on), 0.2), (Oe, 0.1)]
        La = first(drive_liouvillian(sys, dr; basis=:bare, c_ops=cops, on))
        Lb = first(drive_liouvillian(sys, dr; basis=:bare, c_ops=cops, frame=:lab, on))
        Lc = first(drive_liouvillian(sys, [k2 => _F3]; basis=:bare, c_ops=Any[(Ou, 0.7), 2 => M, Oe], on))
        v = on(vec(test_density(36; seed=2).data))
        wa = Array(_apply_once(La, v)); wb = Array(_apply_once(Lb, v)); wc = Array(_apply_once(Lc, v, 1.3))
        Od = dense_operator(_KF._on_storage(Ou, Array))
        for m in (1, 36, 100)
            X = [cis(0.3i * j) / (i + j) for i in 1:36, j in 1:m]; eltype(Ou) <: Real && (X = real(X))
            Xd = on(X); Y = similar(Xd)
            mul!(Y, Ou, Xd)
            @test isapprox(Array(Y), Od * X; rtol=1e-12)
            @test Array(_apply_once(La, v)) == wa
            mul!(Y, Ou, Xd)
            @test Array(_apply_once(Lb, v)) == wb && Array(_apply_once(Lc, v, 1.3)) == wc && Array(_apply_once(La, v)) == wa
        end
        A = La.data.op
        @test all(C -> C isa QTExt.LocalCollapse || (C.O !== Ou && C.O.buf1 !== Ou.buf1 && C.O.buf1 !== Oe.buf1), A.cops)
    end
end

# ---- Frames and times. Every form at t = 0, 10³ and ±10⁵ ns against the hand-rotated right-hand side, and solves
#      from a start time other than zero against QuantumToolbox's dense mesolve, the device included.
@testset "bare c_ops: large times and a start time other than zero" begin
    let (kind, sys) = SYSTEMS[2]
        node = sys.root.node; O = port_operator(sys, (:phi_1, nport()))
        cops = Any[1 => _seeded_cop(6, 1), node.children[2] => _seeded_cop(6, 2), (O, 0.05 + 0.02im), port_operator(sys, (:phi_2, nport()))]
        check_bare_cops_rhs(sys, _BARE_DRIVES(sys), node, cops; ts=(0.0, 1e3, 1e5, -1e5), device=true)
    end
    a = _lower(4); b = _lower(3)
    ga = GivenSystem(:a; energies=[0.0, 4.1, 8.0, 11.7], operators=Dict(:x => a + a', :num => Matrix(a' * a), :y => Matrix(im * (a - a'))))
    gb = GivenSystem(:b; energies=[0.3, 5.5, 10.2], operators=Dict(:x => b + b', :num => Matrix(b' * b)))
    terms = [Term(Coefficient(0.1), [Factor(:a, Port(:x, 0)), Factor(:b, Port(:x, 0))]), Term(Coefficient(0.3), [Factor(:b, Port(:x, 0))]),
             Term(Coefficient(0.05), [Factor(:a, Port(:y, 0)), Factor(:b, Port(:num, 0))])]
    cs = materialize(Node([ga, gb]; solver=Dense(), keep=lowest(12)), terms, (;)); cn = cs.root.node; N = 12
    drives = [(:a, Port(:y, 0)) => F0, (:b, Port(:x, 0)) => _F2]
    cops = Any[ga => 0.5a, 2 => _seeded_cop(3, 2; s=0.4), (port_operator(cs, (:a, Port(:num, 0))), 0.2 + 0.1im),
               port_operator(cs, [(:a, Port(:x, 0)), (:b, Port(:x, 0))]), (port_operator(cs, (:a, Port(:y, 0))), 0.3),
               (_hand([4, 3], (0.4, (1, a), (2, Matrix(b')))), 0.5im)]                    # not Hermitian
    Hd = dense_bare_hamiltonian(cs, drives, cn); Cd = [Qobj(sparse(_dense_cop(cs, cn, c)); dims=N) for c in cops]
    ρ0 = test_density(N; seed=5)
    t0 = 3.0; tl = [t0, t0 + 1.0]
    ref = _me_tight(Hd, ρ0, tl, Cd).data
    @test norm(ref - ρ0.data) > 0.1                                                    # the evolution is seen
    for (frame, on) in ((:lab, Array), (:interaction, Array), (:interaction, CuArray))
        on === CuArray && !CUDA.functional() && continue
        L, fr = drive_liouvillian(cs, drives, cn; basis=:bare, c_ops=cops, frame, on)
        start = to_lab(fr, Qobj(on(ρ0.data); dims=N), -t0)                             # ρ_I(t0) = D(t0) ρ D(t0)†
        ρ = Array(to_lab(fr, _me_tight(L, start, tl), tl[end]).data)
        @test isapprox(ρ, ref; atol=1e-8)
        @test abs(tr(ρ) - 1) < 1e-12 && norm(ρ - ρ') < 1e-12 && minimum(eigvals(Hermitian(ρ))) > 0
    end
end

# ---- Tree shapes and keeps. A node child beside a raw axis in both orders, kept states out of order and without the
#      lowest, a node child with such a keep, a banded leaf with operators that are not banded, one kept state. And the
#      convention of M. A child's own port matrix given as child => M is the port operator of the node.
@testset "bare c_ops: raw axes, kept states, the convention of M" begin
    spec2 = load_spec(fixture("two_transmons.json")); θ2 = two_transmons_params(g=0.3)
    spec3 = load_spec(fixture("three_transmons.json")); θ3 = three_transmons_params(g=0.3)
    N3(i) = Factor(Symbol("phi_$i"), nport())
    pairs3 = [Term(Coefficient(0.05), [N3(2), N3(3)]), Term(Coefficient(0.03), [N3(1), N3(3)])]
    dr = [_n(1) => F0, _n(2) => _F2]
    for children in (Any[:phi_2 => ChargeBasis(6), _tleaf(1, lowest(5))], Any[_tleaf(1, lowest(5)), :phi_2 => ChargeBasis(6)])
        m = materialize(Node(children; solver=Dense(), keep=lowest(10)), spec2, θ2); nd = m.root.node
        a = findfirst(c -> c isa Node, nd.children); r = 3 - a; dm = materialized(m, nd).dims
        check_bare_cops_rhs(m, dr, nd, Any[a => _seeded_cop(5, 1), nd.children[a] => _seeded_cop(5, 2), port_operator(m, _n(2)), (port_operator(m, _n(1)), 0.3)])
        msg = errmsg(() -> drive_liouvillian(m, dr, nd; basis=:bare, c_ops=[a => _seeded_cop(5, 1), r => zeros(dm[r], dm[r])]))
        @test msg isa String && occursin("c_ops[2]", msg) && occursin("raw basis", msg)
        msg = errmsg(() -> drive_liouvillian(m, dr, nd; basis=:bare, c_ops=[nd.children[r] => zeros(dm[r], dm[r])]))
        @test msg isa String && occursin("c_ops[1]", msg) && occursin("Pair", msg)
    end
    k1 = _tleaf(1, indices([4, 1, 3])); k2 = _tleaf(2, indices([5, 2]))
    ks = materialize(Node([k1, k2]; solver=Dense(), keep=lowest(6)), spec2, θ2)
    check_bare_cops_rhs(ks, dr, ks.root.node, Any[k1 => _seeded_cop(3, 1), 2 => _seeded_cop(2, 2), port_operator(ks, _n(1))]; ts=(0.7, -2.1),
                        kernels=_BOTH_KERNELS)
    l1 = _tleaf(1, lowest(3)); l2 = _tleaf(2, lowest(5)); l3 = _tleaf(3, indices([3, 1]))
    mid = Node([l1, l2]; solver=Dense(), keep=indices([7, 2, 5, 1]), ports=[_n(1), _n(2)])
    deep = materialize(Node([l3, mid]; solver=Dense(), keep=lowest(8)), spec3, θ3; extra_terms=pairs3)
    check_bare_cops_rhs(deep, [_n(3) => F0, _n(1) => _F2], deep.root.node,
                        Any[mid => _seeded_cop(4, 1), 1 => _seeded_cop(2, 2), port_operator(deep, _n(2)), mid => Diagonal(cis.([0.3, 1.1, -0.4, 2.0])),
                            (E = zeros(ComplexF64, 4, 4); E[1, 3] = 0.3 - 0.2im; mid => E)]; kernels=_BOTH_KERNELS)
    check_bare_cops_rhs(deep, dr, mid, Any[l1 => _seeded_cop(3, 1), 2 => _seeded_cop(5, 2), (port_operator(deep, _n(2), mid), 0.2im), operator(deep, mid)])
    for bad in (l1, deep.root.node, materialized(deep, mid))                           # a grandchild, the node itself, a MaterializedNode
        msg = errmsg(() -> drive_liouvillian(deep, [_n(3) => F0]; basis=:bare, c_ops=[bad => zeros(3, 3)]))
        @test msg isa String && occursin("c_ops[1]", msg)
    end
    # the kept eigenbasis of a child, in the order kept. The child's own port matrix on its axis is the node's port operator.
    for (s, nd, ch, key) in ((ks, ks.root.node, k1, _n(1)), (deep, deep.root.node, mid, _n(1)), (deep, deep.root.node, l3, _n(3)),
                             (SYSTEMS[2][2], SYSTEMS[2][2].root.node, SYSTEMS[2][2].root.node.children[2], (:phi_2, nport())))
        La, fr = drive_liouvillian(s, Pair[], nd; basis=:bare, c_ops=[ch => port(s, key[1], key[2], ch)])
        Lb = first(drive_liouvillian(s, Pair[], nd; basis=:bare, c_ops=[port_operator(s, key, nd)]))
        L0 = first(drive_liouvillian(s, Pair[], nd; basis=:bare))
        ρ = test_density(prod(materialized(s, nd).dims); seed=5).data; v = vec(ρ)
        wa = _apply_once(La, v); wb = _apply_once(Lb, v); w0 = _apply_once(L0, v)
        @test norm(wb - w0) > 1e-5                                                     # the dissipator is seen
        @test _cop_close(wa, wb, norm(dense_operator(port_operator(s, key, nd)))^2, ρ, fr.ω)
    end
    cl = materialize(Node([:phi_1 => ChargeBasis(5), :phi_2 => ChargeBasis(4)]; solver=Dense(), keep=lowest(10)), spec2, θ2)
    dm = materialized(cl, cl.root.node).dims
    @test operator(cl).bands !== nothing                                              # no operator with scratch to share
    B1 = _seeded_cop(dm[1], 1); B1 = B1 + B1'; B2 = real(_seeded_cop(dm[2], 2)); B2 = B2 + B2'
    Oc = _hand(dm, (1.0, (1, B1)); hermitian=true); Or = _hand(dm, (1.0, (2, B2)); hermitian=true)
    check_bare_cops_rhs(cl, dr, cl.root.node, Any[Oc, (Or, 0.3im), port_operator(cl, _n(2)), (operator(cl), 0.01), port_operator(cl, [_n(1), _n(2)]),
                                                  (_hand(dm, (0.3, (1, _lower(dm[1])))), 0.5)])
    check_bare_cops_rhs(cl, Pair[], cl.root.node, Any[Or])
    o1 = materialize(Node([_tleaf(1, lowest(4)), _tleaf(2, lowest(1))]; solver=Dense(), keep=lowest(3)), spec2, θ2)
    check_bare_cops_rhs(o1, [_n(1) => F0], o1.root.node, Any[1 => _seeded_cop(4, 1), 2 => fill(0.3 + 0.1im, 1, 1)])
end

# ---- Physics. On a node without coupling a lowering operator on one child empties that child's levels as a damped
#      oscillator does (a binomial in e^{−γt}) and leaves the other child alone. Pure dephasing leaves every
#      population and damps a coherence at γφ (m − n)². The lowering operator is given locally and as a KronFreeOperator.
@testset "bare c_ops: decay and dephasing on a node without coupling" begin
    a = _lower(4); b = _lower(3)
    ga = GivenSystem(:a; energies=[0.0, 4.1, 8.0, 11.7], operators=Dict(:num => Matrix(a' * a)))
    gb = GivenSystem(:b; energies=[0.3, 5.5, 10.2], operators=Dict(:num => Matrix(b' * b)))
    num(m) = Factor(m, Port(:num, 0))
    sys = materialize(Node([ga, gb]; solver=Dense(), keep=lowest(12)),
                      [Term(Coefficient(0.2), [num(:b)]), Term(Coefficient(0.1), [num(:a)]), Term(Coefficient(0.07), [num(:a), num(:b)])], (;))
    node = sys.root.node; N = 12; idx(i, j) = i + 4 * (j - 1)                           # axis 1 fastest
    γ = 0.8; γφ = 0.35; T = 1.3; s = exp(-γ * T)
    final(cops, ρ0, frame, on) = ((L, fr) = drive_liouvillian(sys, Pair[], node; basis=:bare, c_ops=cops, frame, on);
                                  Array(to_lab(fr, _me_tight(L, Qobj(on(ρ0); dims=N), [0.0, T]), T).data))
    pa(ρ) = [sum(real(ρ[idx(i, j), idx(i, j)]) for j in 1:3) for i in 1:4]; pb(ρ) = [sum(real(ρ[idx(i, j), idx(i, j)]) for i in 1:4) for j in 1:3]
    for (frame, on) in ((:lab, Array), (:interaction, Array), (:interaction, CuArray))
        on === CuArray && !CUDA.functional() && continue
        ρ0 = zeros(ComplexF64, N, N); ρ0[idx(4, 2), idx(4, 2)] = 1                     # the top level of a
        for cop in (ga => sqrt(γ) * a, _hand([4, 3], (sqrt(γ), (1, a))))
            ρ = final([cop], ρ0, frame, on)
            @test isapprox(pa(ρ), [binomial(3, k) * s^k * (1 - s)^(3 - k) for k in 0:3]; atol=1e-9)
            @test isapprox(pb(ρ), [0, 1, 0]; atol=1e-12)
        end
        ρ0 = zeros(ComplexF64, N, N); ρ0[idx(2, 3), idx(2, 3)] = 1                     # the top level of b
        ρ = final([2 => sqrt(γ) * b], ρ0, frame, on)
        @test isapprox(pb(ρ), [binomial(2, k) * s^k * (1 - s)^(2 - k) for k in 0:2]; atol=1e-9)
        @test isapprox(pa(ρ), [0, 1, 0, 0]; atol=1e-12)
        ψ = zeros(ComplexF64, N); ψ[idx(1, 1)] = 0.6; ψ[idx(3, 1)] = 0.5im; ψ[idx(2, 3)] = sqrt(1 - 0.36 - 0.25); ρ0 = ψ * ψ'
        for cops in (Any[1 => sqrt(2γφ) * Matrix(a' * a)], Any[(port_operator(sys, (:a, Port(:num, 0))), sqrt(2γφ) * cis(0.4))])
            ρ = final(cops, ρ0, frame, on)
            @test isapprox(diag(ρ), diag(ρ0); atol=1e-12)                              # populations stay
            @test isapprox(abs(ρ[idx(1, 1), idx(3, 1)]), abs(ρ0[idx(1, 1), idx(3, 1)]) * exp(-4γφ * T); atol=1e-9)
            @test isapprox(abs(ρ[idx(1, 1), idx(2, 3)]), abs(ρ0[idx(1, 1), idx(2, 3)]) * exp(-γφ * T); atol=1e-9)
        end
    end
end

# ---- Both bases. Where the root keeps every state the bare equation with c_ops and the dressed equation with the same
#      operators transformed, V† C V, give the same density after the same transformation.
@testset "bare c_ops agree with the dressed basis ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node; N = 36; V = eigenvectors(sys); tl = [0.0, 0.4]
    cops = Any[node.children[1] => _seeded_cop(6, 11; s=0.3), (port_operator(sys, (:phi_1, nport())), 0.05 + 0.02im),
               2 => 0.2 * triu(port(sys, :phi_2, nport(), node.children[2]), 1),
               (port_operator(sys, (:phi_1, _extra(kind === :real ? ChargeBasis(15) : PeriodicGrid(32)))), 0.04)]
    Cb = [_dense_cop(sys, node, c) for c in cops]
    ρ0 = test_density(N; seed=3)
    Lb, frb = drive_liouvillian(sys, _BARE_DRIVES(sys); basis=:bare, c_ops=cops)
    ρb = to_lab(frb, _me_tight(Lb, ρ0, tl), tl[end]).data
    Ld, frd = drive_liouvillian(sys, _BARE_DRIVES(sys); n=N, c_ops=[V' * C * V for C in Cb])
    ρd = to_lab(frd, _me_tight(Ld, Qobj(V' * ρ0.data * V; dims=N), tl), tl[end]).data
    @test norm(ρb - ρ0.data) > 0.1
    @test isapprox(V' * ρb * V, ρd; atol=1e-8)
    @test abs(tr(ρb) - 1) < 1e-12 && norm(ρb - ρb') < 1e-12 && minimum(eigvals(Hermitian(ρb))) > 0
end

# ---- Input checks. Containers that are refused, the position named for an element of a tuple and of a generator,
#      forms that are nearly right, a child named by something else, the dressed path given a bare form. A non-empty
#      generator builds the operator of the same vector.
@testset "bare c_ops: containers and elements that are refused" begin
    sys = SYSTEMS[1][2]; k1 = (:phi_1, nport()); dr = [k1 => F0]; M = _seeded_cop(6, 1); O = port_operator(sys, k1)
    call(c; kw...) = errmsg(() -> drive_liouvillian(sys, dr; basis=:bare, c_ops=c, kw...))
    for c in (Dict(1 => M), "decay", 0.1, (a=1 => M,), zip([1, 2], [M, M]))
        @test occursin("vector, tuple or generator", call(c))
    end
    for c in (O, M, Qobj(M))
        @test occursin("wrap it in [ ]", call(c))
    end
    @test call((1 => M, O, (O, 0.1))) === nothing === call((a => M for a in 1:2))      # a tuple and a generator build
    v = vec(test_density(36; seed=5).data)
    Lg = first(drive_liouvillian(sys, dr; basis=:bare, c_ops=(a => a * M for a in 1:2)))
    Lv = first(drive_liouvillian(sys, dr; basis=:bare, c_ops=[1 => M, 2 => 2M]))
    @test _apply_once(Lg, v) == _apply_once(Lv, v)
    @test occursin("c_ops[3]", call((a => M for a in 1:3)))
    @test occursin("c_ops[4]", call(Any[1 => M, O, (O, 0.2), :oops]))
    for c in (Any[(1, M)], Any[[1 => M]], Any[(0.1, O)], Any[(O, 0.1, 0.2)], Any[(O,)], Any[(1 => M, 0.5)], Any[Qobj(zeros(ComplexF64, 36, 36))], Any[nothing],
              Any[(O, missing)], Any[(O, O)])
        msg = call(c)
        @test msg isa String && occursin("c_ops[1] must be child => M", msg)
    end
    for child in (1.0, "phi_1", k1, O)
        msg = call(Any[child => M])
        @test msg isa String && occursin("c_ops[1] names a child by", msg)
    end
    for a in (-1, typemax(Int), big(7))
        @test occursin("outside 1:2", call(Any[a => M]))
    end
    other = SYSTEMS[2][2].root.node.children[1]                                        # a child of another system
    @test occursin("not a child", call([other => M]))
    @test occursin("c_ops[2]", call(Any[1 => M, (O, Inf)])) && occursin("c_ops[1]", call(Any[(O, complex(NaN, 0))]))
    @test occursin("n = 5", call([7 => M]; n=5))                                       # n is named before a bad element
    for basis_form in (Any[1 => M], Any[(O, 0.1)], Any[O])                             # the dressed path names the element
        @test occursin("c_ops[1]", errmsg(() -> drive_liouvillian(sys, dr; c_ops=basis_form)))
    end
end

# ---- Cost. A call with KronFreeOperator forms allocates what its block applies allocate (two for a Hermitian operator,
#      three for another) and at most 1 KiB more. Twenty local operators do not add buffers of the size of ρ, and the
#      call stays inferred.
@testset "bare c_ops: allocations and buffers ($kind)" for (kind, sys) in SYSTEMS
    N = 36; t = 0.7; dr = _BARE_DRIVES(sys); k1 = (:phi_1, nport()); k2 = (:phi_2, nport())
    O = port_operator(sys, k1); Oj = port_operator(sys, [k1, k2])
    Oe = port_operator(sys, (:phi_1, _extra(kind === :real ? ChargeBasis(15) : PeriodicGrid(32))))
    L = first(drive_liouvillian(sys, dr; basis=:bare, c_ops=Any[O, (Oj, 0.3), (Oe, 0.2)]))
    v = vec(test_density(N; seed=5).data); w = similar(v)
    core = 0
    for X in (operator(sys), (port_operator(sys, k) for (k, _) in dr)..., O, O, Oj, Oj, Oe, Oe, Oe')
        x = eltype(X) <: Real ? randn(N, 2N) : randn(ComplexF64, N, N)
        core += _alloc_mul(similar(x), X, x)
    end
    L.data(w, v, v, P0, t)
    @test (@min_allocated L.data(w, v, v, P0, t)) <= core + 1024
    if kind === :real                                                                  # on 12 × 12 given children, N = 144
        g = materialize(Node([_given(:a, 12, 1), _given(:b, 12, 2)]; solver=Dense(), keep=lowest(144)), [Term(Coefficient(0.1), [_fx(:a), _fx(:b)])], (;))
        size_of(n) = Base.summarysize(first(drive_liouvillian(g, [_gx(:a) => F0]; basis=:bare, c_ops=[(1 + k % 2) => _seeded_cop(12, k + 1) for k in 0:n-1])).data.op)
        @test size_of(20) - size_of(1) <= 19 * (144^2 * 16) ÷ 10                       # each further operator adds under a tenth of one ρ
    end
    L20 = first(drive_liouvillian(sys, dr; basis=:bare, c_ops=Any[[(1 + k % 2) => _seeded_cop(6, k + 1) for k in 0:19]..., (Oe, 0.1)]))
    A = L20.data.op
    @test (@inferred QTExt._apply!(A, w, v, true, false)) === w
end

# ---- Fix round 2 of the collapse operators. The probe of a hermitian=true flag, single precision, the Hermitian part
#      of the input in both frames, the caller's operators, and what one application, a solve and a copy guarantee
#      with operators that are not Hermitian.
_DEVICES = CUDA.functional() ? (Array, CuArray) : (Array,)
_handop(dims, terms...; hermitian=false, kw...) =
    _KF.KronFreeOperator(dims, [_KF.AxisTerm(c, Tuple{Int,_KF.LocalOp}[(a, X isa _KF.LocalOp ? X : _KF.DenseOp(X)) for (a, X) in fs]) for (c, fs...) in terms]; hermitian, kw...)
_rhs(L, v, t) = (w = similar(v); L.data(w, v, v, P0, t); w)
_herm(N; seed) = (ρ = test_density(N; seed).data; (ρ + ρ') / 2)
_antiherm(N, size; seed) = (Z = randn(MersenneTwister(seed), ComplexF64, N, N); Z = (Z - Z') / 2; size * Z / norm(Z))

# An operator far from Hermitian whose anti-Hermitian part is orthogonal to the functional x†(O − O†)y of the probe of
# the previous round (its two vectors written out here) passed that probe. The block comparison with the adjoint
# refuses it, and twelve mistakes a caller would make, on the host and the device.
@testset "bare c_ops: the probe refuses an operator built against the old probe, and natural wrong flags" begin
    sys = SYSTEMS[1][2]; dims = [6, 6]; N = 36; dr = _BARE_DRIVES(sys); lo = _lower
    old_entry(::Type{<:Real}, i, j) = sin(1.3i + 2.9j^2) + 0.1j
    old_entry(::Type{<:Complex}, i, j) = cis(0.7i * (i + j) + 1.1j) * (1 + 0.5sin(1.7i + j))
    ip(A, B) = real(tr(A' * B))
    for T in (Float64, ComplexF64)
        rng = MersenneTwister(5)
        X = T[old_entry(T, i, j) for i in 1:N, j in 1:2]
        F = reshape(X[:, 2], 6, 6) * reshape(X[:, 1], 6, 6)'                 # x†(K ⊗ 1)y = tr(K F)
        if T <: Real
            K = (R = randn(rng, 6, 6); R - R'); G = (F - F') / 2; K -= ip(G, K) / ip(G, G) * G
            Hp = Matrix(Symmetric(randn(rng, 6, 6)))
        else
            P = (R = randn(rng, ComplexF64, 6, 6); R + R')
            B1 = (F + F') / 2; B2 = (F - F') / 2im; B2 -= ip(B1, B2) / ip(B1, B1) * B1
            P -= ip(B1, P) / ip(B1, B1) * B1; P -= ip(B2, P) / ip(B2, B2) * B2
            K = im * P; Hp = (R = randn(rng, ComplexF64, 6, 6); R + R')
        end
        @test norm(K) > 0.5 * norm(Hp) && abs(tr(K * F)) < 1e-12 * norm(K) * norm(F)
        m = errmsg(() -> drive_liouvillian(sys, dr; basis=:bare, c_ops=[_handop(dims, (1.0, (1, Hp + K)); hermitian=true)], frame=:lab))
        @test m isa String && occursin("c_ops[1]", m) && occursin("hermitian=false", m)
    end
    rng = MersenneTwister(13)
    S6 = Matrix(Symmetric(randn(rng, 6, 6))); A6 = (R = randn(rng, 6, 6); R - R'); Cs = (R = randn(rng, ComplexF64, 6, 6); Matrix(R + transpose(R)))
    E = port_operator(sys, (:phi_1, exp2pin(0.1)))
    wrong = Any[_handop(dims, (0.2, (1, lo(6))); hermitian=true), _handop(dims, (0.2, (2, lo(6))); hermitian=true),
                _handop(dims, (0.2, (1, lo(6)), (2, Matrix(lo(6)'))); hermitian=true), _handop(dims, (0.2, (1, lo(6)), (2, lo(6))); hermitian=true),
                _handop(dims, (1.0, (1, _KF.ShiftOp(6, 1, 1.0))); hermitian=true), _handop(dims, (1.0, (2, _KF.ShiftOp(6, -2, 1.0))); hermitian=true),
                _handop(dims, (1.0im, (1, S6)); hermitian=true), _handop(dims, (1.0, (1, S6), (2, A6)); hermitian=true), _handop(dims, (1.0, (1, Cs)); hermitian=true),
                _handop(dims, (1.0, (1, S6)); hermitian=true, constant=0.3im), _handop(dims, (1.0, (1, S6 + 1e-6 * A6)); hermitian=true),
                _KF.KronFreeOperator(E.dims, E.diag, E.terms, E.buf1, E.buf2, E.on, E.inds, E.blockinds, E.diagterms, true, E.bands, E.sparse, E.gershgorin, E.separable, E.lowerbound)]
    for O in wrong, on in _DEVICES
        m = errmsg(() -> drive_liouvillian(sys, dr; basis=:bare, c_ops=[port_operator(sys, (:phi_2, nport())), (O, 0.5)], on))
        @test m isa String && occursin("c_ops[2]", m) && occursin("hermitian=false", m)
    end
    # Hermitian operators of extreme size take the fast path, and the zero operator and no terms add exactly nothing
    fine = Any[_handop(dims, (0.0, (1, S6)); hermitian=true), _KF.KronFreeOperator(dims, _KF.AxisTerm[]), _handop(dims, (1e150, (1, S6)); hermitian=true),
               _handop(dims, (1e-170, (1, S6)); hermitian=true), _handop(dims, (1e-310, (1, S6)); hermitian=true),
               _handop(dims, (1.0, (1, S6)); hermitian=true, constant=1e15), operator(sys)]
    @test all(O -> only(drive_liouvillian(sys, dr; basis=:bare, c_ops=[O])[1].data.op.cops) isa QTExt.OperatorCollapse, fine)
    v = vec(_herm(N; seed=7)); w0 = _rhs(drive_liouvillian(sys, dr; basis=:bare)[1], v, 0.7)
    @test all(O -> _rhs(drive_liouvillian(sys, dr; basis=:bare, c_ops=[O])[1], v, 0.7) == w0, fine[1:2])
    # an operator with an entry that is not finite is refused for that reason
    m = errmsg(() -> drive_liouvillian(sys, dr; basis=:bare, c_ops=[_handop(dims, (1.0, (1, [S6[1:5, :]; fill(NaN, 1, 6)])); hermitian=true)]))
    @test m isa String && occursin("c_ops[1]", m) && occursin("not finite", m)
end

# A single-precision KronFreeOperator is rebuilt in double precision at build, with banded, dense and diagonal factors,
# real and complex, flag true and false. The probe's tolerance follows the precision the operator was built in, so a
# Float32 operator Hermitian to its own rounding keeps the fast path, and the same anti-Hermitian part in double
# precision is refused. A single-precision local matrix M is taken at its value.
@testset "bare c_ops: single-precision operators" begin
    sys = SYSTEMS[1][2]; node = sys.root.node; dims = [6, 6]; N = 36; dr = _BARE_DRIVES(sys)
    rng = MersenneTwister(21); lo = _lower(6)
    for T in (Float32, ComplexF32)
        R = real(T)
        Sd = (X = randn(rng, T, 6, 6); X + X')                                        # Hermitian dense
        up = T[sqrt(k) / 3 for k in 1:5]
        cases = [(true, [(R(1), [(1, _KF.BandedOp(6, [-1, 1], [T[0; conj.(up)], T[up; 0]]))])]),                      # Hermitian bands
                 (true, [(R(0.5), [(2, _KF.DenseOp(Sd))])]),                                                         # Hermitian dense
                 (true, [(R(0.7), [(1, _KF.DiagonalOp(T.(real.(randn(rng, T, 6)))))])]),                             # Hermitian diagonal
                 (false, [(R(1), [(1, _KF.BandedOp(6, [1], [T[up; 0]]))])]),                                          # lowering, bands
                 (false, [(R(1), [(1, _KF.DenseOp(Matrix{T}(lo)))])]),                                               # lowering, dense on axis 1
                 (false, [(R(1), [(2, _KF.DenseOp(Matrix{T}(randn(rng, T, 6, 6))))])]),                              # dense on the last axis
                 (false, [(R(0.3), [(1, _KF.DiagonalOp(randn(rng, T, 6))), (2, _KF.DenseOp(Matrix{T}(lo')))])])]     # diagonal ⊗ dense
        for (h, ts) in cases
            terms = [_KF.AxisTerm(c, Tuple{Int,_KF.LocalOp}[f for f in fs]) for (c, fs) in ts]
            O = _KF.KronFreeOperator(dims, terms; constant=R(0), hermitian=h)
            @test eltype(O) == T
            C = _kron_ref(dims, terms, 0)
            for on in _DEVICES, frame in (:lab, :interaction)
                L, fr = drive_liouvillian(sys, dr; basis=:bare, c_ops=[(O, 0.8)], frame, on)
                c = only(L.data.op.cops)
                @test c isa (h ? QTExt.OperatorCollapse : QTExt.GeneralCollapse) && eltype(c.O) == (T <: Real ? Float64 : ComplexF64)
                ρ = test_density(N; seed=5).data; t = 0.7
                H = _dense_bare_H(sys, dr, node, t); Ω = frame === :lab ? Float64[] : fr.ω
                r = frame === :lab ? _lindblad(H, [0.8C], ρ) : _lindblad(H, [0.8C], ρ, Ω, t)
                @test _cop_close(_rhs(L, on(vec(ρ)), t), vec(r), norm(H) + 0.64norm(C)^2, ρ, Ω)
            end
        end
    end
    # the tolerance follows the precision: a part of 1e-6 that is not Hermitian passes in single precision, on the general
    # path since only double rounding takes the two applies, and is refused in double
    S6 = Matrix(Symmetric(randn(rng, 6, 6))); A6 = (X = randn(rng, 6, 6); X - X')
    for (T, ok) in ((Float32, true), (Float64, false))
        O = _handop(dims, (one(T), (1, Matrix{T}(S6 + 1e-6 * A6))); hermitian=true, constant=zero(T))
        m = errmsg(() -> drive_liouvillian(sys, dr; basis=:bare, c_ops=[O]))
        @test ok ? m === nothing : (m isa String && occursin("hermitian=false", m))
        ok && @test only(first(drive_liouvillian(sys, dr; basis=:bare, c_ops=[O])).data.op.cops) isa QTExt.GeneralCollapse
    end
    # a single-precision local matrix is taken at its value
    M = _seeded_cop(6, 9)
    v = vec(test_density(N; seed=5).data)
    for (a, M32) in ((1, Matrix{Float32}(real(M))), (2, Matrix{ComplexF32}(M)))
        w32 = _rhs(drive_liouvillian(sys, dr; basis=:bare, c_ops=[a => M32])[1], v, 0.7)
        w64 = _rhs(drive_liouvillian(sys, dr; basis=:bare, c_ops=[a => Matrix{eltype(M32) <: Real ? Float64 : ComplexF64}(M32)])[1], v, 0.7)
        @test w32 == w64
    end
end

# The three outcomes of a flag hermitian=true besides the fast path. An operator Hermitian only to the tolerance with
# which port_operator flags a factor (rtol 1e-10) takes the general path with no error, and its right-hand side is that
# of the same operator flagged false. One further from Hermitian is refused, with advice. The general path refuses an
# entry that is not finite as the fast path does.
@testset "bare c_ops: a flag true within port_operator's tolerance and beyond it, and the general path's entries" begin
    sys = SYSTEMS[1][2]; dims = [6, 6]; N = 36; dr = _BARE_DRIVES(sys)
    rng = MersenneTwister(31)
    S6 = Matrix(Symmetric(randn(rng, 6, 6))); A6 = (X = randn(rng, 6, 6); X - X'); A6 .*= norm(S6) / norm(A6)
    v = vec(_herm(N; seed=8))
    near(h) = _handop(dims, (1.0, (1, S6 + 5e-12 * A6)); hermitian=h)               # about 1e-11 from Hermitian
    far = _handop(dims, (1.0, (1, S6 + 1e-8 * A6)); hermitian=true)
    for on in _DEVICES, frame in (:lab, :interaction)
        L = first(drive_liouvillian(sys, dr; basis=:bare, c_ops=[(near(true), 0.4)], frame, on))
        @test only(L.data.op.cops) isa QTExt.GeneralCollapse
        Lf = first(drive_liouvillian(sys, dr; basis=:bare, c_ops=[(near(false), 0.4)], frame, on))
        @test isapprox(Array(_rhs(L, on(v), 0.7)), Array(_rhs(Lf, on(v), 0.7)); rtol=1e-14)
        m = errmsg(() -> drive_liouvillian(sys, dr; basis=:bare, c_ops=[(far, 0.4)], frame, on))
        @test m isa String && occursin("c_ops[1]", m) && occursin("1e-10", m) && occursin("hermitian=false", m)
    end
    for bad in (NaN, Inf), h in (false, true)
        O = _handop(dims, (1.0, (2, [Matrix(_lower(6))[1:5, :]; fill(bad, 1, 6)])); hermitian=h)
        m = errmsg(() -> drive_liouvillian(sys, dr; basis=:bare, c_ops=[port_operator(sys, (:phi_1, nport())), O]))
        @test m isa String && occursin("c_ops[2]", m) && occursin("not finite", m)
    end
end

# The manual's sum operator. The collective charge n₁ + n₂, built from AxisTerms in the children's kept eigenbases as a
# KronFreeOperator, is a collapse operator, against the dense Lindblad equation of kron by hand (axis 1 last).
@testset "bare c_ops: a sum operator built from AxisTerms ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node; c1, c2 = node.children; dr = _BARE_DRIVES(sys); t = 0.7
    n1 = Matrix(port(sys, :phi_1, nport(), c1)); n2 = Matrix(port(sys, :phi_2, nport(), c2))
    dims = materialized(sys, node).dims; d1, d2 = dims
    O = _KF.KronFreeOperator(dims, [_KF.AxisTerm(1.0, [(1, _KF.DenseOp(n1))]), _KF.AxisTerm(1.0, [(2, _KF.DenseOp(n2))])])
    C = 0.05 * (kron(Matrix(I, d2, d2), n1) + kron(n2, Matrix(I, d1, d1)))
    ρ = test_density(prod(dims); seed=6).data
    H = _dense_bare_H(sys, dr, node, t)
    for on in _DEVICES, frame in (:lab, :interaction)
        L, fr = drive_liouvillian(sys, dr; basis=:bare, c_ops=[(O, 0.05)], frame, on)
        Ω = frame === :lab ? Float64[] : fr.ω
        r = frame === :lab ? _lindblad(H, [C], ρ) : _lindblad(H, [C], ρ, Ω, t)
        @test _cop_close(_rhs(L, on(vec(ρ)), t), vec(r), norm(H) + norm(C)^2, ρ, Ω)
    end
end

# Building a Liouvillian, applying it and solving with it leave the caller's operators untouched, their scratch
# included, with every form and both flags.
@testset "bare c_ops: the caller's operators are not applied" begin
    sys = SYSTEMS[1][2]; dims = [6, 6]; dr = _BARE_DRIVES(sys)
    B = (X = randn(MersenneTwister(4), 6, 6); X + X')
    for on in _DEVICES
        ops = [_handop(dims, (1.0, (2, B)); hermitian=true, on), _handop(dims, (0.2, (1, _lower(6))); on),
               port_operator(sys, (:phi_1, nport()); on), port_operator(sys, (:phi_1, exp2pin(0.1)); on),
               _handop(dims, (1.0, (1, _KF.ShiftOp(6, 1, 1.0))); on), _KF.with_block_capacity(_handop(dims, (1.0, (2, B)); hermitian=true, on), 3)]
        for O in ops; fill!(O.buf1, 7); fill!(O.buf2, 7); end
        bufs = [(O.buf1, O.buf2, size(O.buf1)) for O in ops]
        L = drive_liouvillian(sys, dr; basis=:bare, c_ops=Any[ops[1], (ops[2], 0.3), ops[3], (ops[4], 0.2im), ops[5], ops[6]], on)[1]
        v = on(vec(_herm(36; seed=3))); _rhs(L, v, 0.7)
        mesolve(L, Qobj(reshape(v, 36, 36); dims=36), [0.0, 0.05]; progress_bar=Val(false))
        @test all(((O, (b1, b2, s)),) -> O.buf1 === b1 && O.buf2 === b2 && size(O.buf1) == s && all(==(7), Array(O.buf1)) && all(==(7), Array(O.buf2)), zip(ops, bufs))
        # an operator stored as global bands applies without scratch and may be kept as it is
        @test all(C -> all(O -> O.bands !== nothing || (C.O !== O && C.O.buf1 !== O.buf1), ops), L.data.op.cops)
    end
end

# The adjoint of the package's own operators, on roots, banded leaves, a joint port and a raw leaf with a real port
# that is not Hermitian, host and device.
@testset "bare c_ops: the adjoint of operator(sys, node) and port_operator" begin
    ops = Any[]
    for (kind, sys) in SYSTEMS
        b = kind === :real ? ChargeBasis(15) : PeriodicGrid(32); root = sys.root.node
        push!(ops, operator(sys, root), port_operator(sys, [(:phi_1, _extra(b)), (:phi_2, _extra(b))]),
              operator(sys, root.children[1]), port_operator(sys, (:phi_1, _extra(b)), root.children[1]))
    end
    zp = materialize(Node([:theta => ChargeBasis(4), :phi => FockBasis(8; phi_zpf=1.5)]; solver=Dense(), keep=lowest(10)), load_spec(fixture("zero_pi.json")), zero_pi_params())
    ez = port_operator(zp, (:theta, expiphi(1)))
    @test eltype(ez) == Float64 && !ishermitian(ez)
    push!(ops, operator(zp), ez)
    for O in ops, on in _DEVICES
        Od = _KF._on_storage(O, on); A = Od'; M = dense_operator(_KF._on_storage(O, Array)); s = opnorm(M, 1)
        X = randn(MersenneTwister(3), eltype(O), size(O, 1), 3)
        @test eltype(A) == eltype(O) && ishermitian(A) == ishermitian(O) && A.on === on
        @test norm(Array(A * on(X)) - M' * X) <= 1e-13 * s * norm(X) && norm(Array(A' * on(X)) - M * X) <= 1e-13 * s * norm(X)
    end
end

# One application with operators that are not Hermitian. The output of a Hermitian ρ is Hermitian to the bit with
# zero trace in the 5-argument call, in mul! after update_coefficients! and in the 7-argument call with real α and β of
# real and complex type, in both frames, host and device, at t = 0.7 and 1e5.
function _check_general(sys, drives, node, cops; ts=(0.7, 1e5), kernels=_KERNELS)
    N = prod(materialized(sys, node).dims); Cs = [_dense_cop(sys, node, c) for c in cops]
    for kern in kernels, on in _DEVICES, frame in (:lab, :interaction)
        L, fr = drive_liouvillian(sys, drives, node; basis=:bare, kernels=kern, c_ops=cops, frame, on)
        Ω = frame === :lab ? Float64[] : fr.ω
        for t in ts
            ρ = _herm(N; seed=7); H = _dense_bare_H(sys, drives, node, t)
            r = frame === :lab ? _lindblad(H, Cs, ρ) : _lindblad(H, Cs, ρ, Ω, t)
            s = norm(H) + sum(C -> norm(C)^2, Cs; init=0.0)
            tol = 1e-12 * s * norm(ρ) * (1 + (isempty(Ω) ? 0.0 : eps() * maximum(abs, Ω) * abs(t) / 1e-13))   # rounding of Ω t
            v = on(vec(ρ)); W = reshape(Array(_rhs(L, v, t)), N, N)
            @test norm(W - r) <= tol && W == W' && abs(tr(W)) <= 1e-13 * s * norm(ρ)
            w2 = similar(v); QuantumToolbox.SciMLOperators.update_coefficients!(L.data, v, P0, t); mul!(w2, L.data, v)
            @test Array(w2) == vec(W)
            w0 = _herm(N; seed=8)
            for (α, β) in ((0.3, -0.7), (0.3 + 0.0im, -0.7 + 0.0im))
                w7 = on(vec(w0)); L.data(w7, v, v, P0, t, α, β); W7 = reshape(Array(w7), N, N)
                @test W7 == W7' && norm(W7 - (0.3 * r - 0.7 * w0)) <= tol + 1e-13 * norm(w0)
            end
        end
    end
end
@testset "bare c_ops that are not Hermitian: Hermitian output to the bit, zero trace ($kind)" for (kind, sys) in SYSTEMS
    rng = MersenneTwister(11); dims = [6, 6]; lo = _lower
    ext2 = port_operator(sys, [(:phi_1, _extra(kind === :real ? ChargeBasis(15) : PeriodicGrid(32))), (:phi_2, nport())])
    cplx = _handop(dims, (0.1 + 0.2im, (1, randn(rng, ComplexF64, 6, 6))), (0.3, (2, _KF.DiagonalOp(randn(rng, ComplexF64, 6)))); constant=0.2 - 0.1im)
    shb = _handop(dims, (0.4, (1, _KF.ShiftOp(6, 1, 1.0)), (2, _KF.BandedOp(6, [-1, 0, 2], [randn(rng, 6) for _ in 1:3]))))     # real, bands
    shc = _handop(dims, (0.4im, (1, _KF.ShiftOp(6, -2, 1.0 + 0.5im))); constant=0.1im)                                          # complex, bands
    cap8 = _handop(dims, (0.2, (1, lo(6)), (2, randn(rng, 6, 6))); block_capacity=8)
    @test shb.bands !== nothing && shc.bands !== nothing && cplx.bands === nothing
    _check_general(sys, _BARE_DRIVES(sys), sys.root.node, Any[ext2, cplx, shb, (shc, 2), cap8, 1 => lo(6), port_operator(sys, (:phi_2, nport()))];
                   kernels=_BOTH_KERNELS)
end
@testset "bare c_ops that are not Hermitian on a raw leaf" begin
    zp = materialize(Node([:theta => ChargeBasis(4), :phi => FockBasis(8; phi_zpf=1.5)]; solver=Dense(), keep=lowest(10)), load_spec(fixture("zero_pi.json")), zero_pi_params())
    dz = materialized(zp, zp.root.node).dims
    _check_general(zp, [(:theta, nport()) => F0], zp.root.node,
                   Any[_handop(dz, (0.3, (1, _KF.ShiftOp(dz[1], 1, 1.0)))), (port_operator(zp, (:theta, expiphi(1))), 0.2), (port_operator(zp, (:phi, phiport())), 0.1)]; ts=(0.7,))
end

# (O, c) for every kind of number, on the fast and on the general path, and the numbers that are refused.
@testset "bare c_ops: (O, c) for every kind of number" begin
    sys = SYSTEMS[1][2]; dr = _BARE_DRIVES(sys)
    n1 = port_operator(sys, (:phi_1, nport())); a1 = _handop([6, 6], (0.2, (1, _lower(6))))
    sval(c, O) = only(drive_liouvillian(sys, dr; basis=:bare, c_ops=[(O, c)])[1].data.op.cops).s
    for c in Any[true, false, 0, Int8(-128), typemin(Int), typemax(Int), UInt8(200), big(2)^70, 1 // 3, big"0.1", π, ℯ, Float16(0.1), 1 + 2im,
                 Complex{Int8}(100, 100), Complex{Bool}(true, true), (1 // 2) + (1 // 3) * im, Complex(big"0.1", big"0.2"), 1e154,
                 prevfloat(sqrt(floatmax())), 1e-162, 5e-324, -0.0, 0.0im]
        want = Float64(abs2(Complex{BigFloat}(c)))
        @test sval(c, n1) === sval(c, a1) && isfinite(sval(c, n1)) && abs(sval(c, n1) - want) <= 4eps(want)
    end
    for c in Any[NaN, -Inf, Inf32, Complex(Inf, 0.0), Complex(0.0, NaN), Complex(1e200, 1e200), 1.4e154, nextfloat(sqrt(floatmax())), floatmax(),
                 3 // 0, BigFloat(2)^600, big(10)^400], O in (n1, a1)
        m = errmsg(() -> drive_liouvillian(sys, dr; basis=:bare, c_ops=[n1, (O, c)]))
        @test m isa String && occursin("c_ops[2]", m) && occursin("not finite", m)
    end
end

# A solve at mesolve's default tolerances in the bare interaction frame with operators that are not Hermitian stays
# Hermitian to the bit with trace one, in fewer than 30000 right-hand sides (18063 on this machine, 73557 on a like
# case before the Hermitian pairs), on the host and the device.
@testset "bare interaction frame at default tolerances with operators that are not Hermitian" begin
    sys = SYSTEMS[1][2]; N = 36; ncall = Ref(0)
    E = energies(sys); ωd = 2π * (E[2] - E[1])
    dr = [(:phi_1, nport()) => (p, t) -> (ncall[] += 1; 0.05 * cos(ωd * t)), (:phi_2, nport()) => (p, t) -> 0.02 * sin(3t) + 0.01]
    cops = Any[_handop([6, 6], (0.1, (1, _lower(6)))), (port_operator(sys, (:phi_1, exp2pin(0.1))), 0.05), (port_operator(sys, (:phi_2, nport())), 0.03)]
    ρ0 = Qobj(_herm(N; seed=3); dims=N)
    L, _ = drive_liouvillian(sys, dr; basis=:bare, c_ops=cops)
    ρ = mesolve(L, ρ0, [0.0, 20.0]; progress_bar=Val(false)).states[end].data
    @test ρ == ρ' && abs(tr(ρ) - 1) < 1e-12 && minimum(real, eigvals(Hermitian(Matrix(ρ)))) > -1e-3
    @test ncall[] < 30000
    if CUDA.functional()
        Ld, _ = drive_liouvillian(sys, dr; basis=:bare, c_ops=cops, on=CuArray)
        ρd = Array(mesolve(Ld, Qobj(CuArray(ρ0.data); dims=N), [0.0, 2.0]; progress_bar=Val(false)).states[end].data)
        @test ρd == ρd' && abs(tr(ρd) - 1) < 1e-12
    end
end

# Both frames act on the Hermitian part of their input. An anti-Hermitian input gives exactly zero, L(ρ + δ) = L(ρ) to
# rounding, and a start state with an anti-Hermitian part δ keeps δ as it is while its Hermitian part follows the
# Hermitian solve, so δ never reaches the trace (in the lab frame it did, 1.8e-3 in 20 ns from 1e-6). Neither frame is
# the Liouvillian of an input that is not Hermitian.
@testset "bare drive_liouvillian on an input that is not Hermitian ($kind)" for (kind, sys) in SYSTEMS
    N = 36; ρ = _herm(N; seed=7); δ = _antiherm(N, 1e-3; seed=31)
    cops = Any[2 => 0.2 * _lower(6), port_operator(sys, (:phi_2, nport())), _handop([6, 6], (0.1, (1, _lower(6))))]
    for cp in (nothing, cops), on in _DEVICES, frame in (:lab, :interaction)
        L = drive_liouvillian(sys, _BARE_DRIVES(sys); basis=:bare, c_ops=cp, frame, on)[1]
        ap(X) = reshape(Array(_rhs(L, on(vec(X)), 0.7)), N, N)
        @test all(iszero, ap(δ))
        @test norm(ap(ρ + δ) - ap(ρ)) <= 1e-12 * norm(ap(ρ)) && ap(ρ + δ) == ap(ρ + δ)'
    end
    kind === :real || return
    ρ0 = _herm(N; seed=3); δ = _antiherm(N, 1e-6; seed=5)
    for frame in (:lab, :interaction)
        L = drive_liouvillian(sys, _BARE_DRIVES(sys); basis=:bare, c_ops=cops, frame)[1]
        ρδ = mesolve(L, Qobj(ρ0 + δ; dims=N), [0.0, 2.0]; progress_bar=Val(false)).states[end].data
        ρh = mesolve(L, Qobj(ρ0; dims=N), [0.0, 2.0]; progress_bar=Val(false)).states[end].data
        @test isapprox((ρδ - ρδ') / 2, δ; rtol=1e-6) && norm((ρδ + ρδ') / 2 - ρh) <= 1e-9 && abs(real(tr(ρδ)) - 1) < 1e-12
    end
end

# Copies, aliasing and ensembles with operators that are not Hermitian. A deepcopy gives the same bits and keeps O and
# O† on one scratch inside the copy, apart from the original. The output may alias the input. mesolve_map of four
# starts equals the single solves to the bit.
@testset "bare c_ops that are not Hermitian: copies, aliasing, mesolve_map ($frame on $on)" for frame in (:lab, :interaction), on in _DEVICES
    sys = SYSTEMS[1][2]; N = 36; ρ = _herm(N; seed=7)
    cops = Any[_handop([6, 6], (0.1, (1, _lower(6)), (2, Matrix(_lower(6)')))), (port_operator(sys, (:phi_1, exp2pin(0.1))), 0.3 + 0.1im), 2 => 0.2 * _lower(6), port_operator(sys, (:phi_2, nport()))]
    L = drive_liouvillian(sys, _BARE_DRIVES(sys); basis=:bare, c_ops=cops, frame, on)[1]
    L2 = deepcopy(L); v = on(vec(ρ))
    w1 = Array(_rhs(L, v, 0.7))
    @test w1 == Array(_rhs(L2, v, 0.7)) == Array(_rhs(L, v, 0.7))
    c1 = L.data.op.cops[1]; c2 = L2.data.op.cops[1]
    @test c2 isa QTExt.GeneralCollapse && c2.O.buf1 === c2.Oa.buf1 && c2.O.buf1 !== c1.O.buf1
    va = on(vec(ρ)); L.data(va, va, va, P0, 0.7)
    @test Array(va) == w1
    v7 = on(vec(ρ)); L.data(v7, v7, v7, P0, 0.7, 0.3, -0.7); w7 = on(vec(ρ)); L.data(w7, v, v, P0, 0.7, 0.3, -0.7)
    @test Array(v7) == Array(w7)
    if on === Array
        tl = [0.0, 0.2]; ρs = [Qobj(_herm(N; seed=k); dims=N) for k in 1:4]
        single = [mesolve(L, r, tl; progress_bar=Val(false)).states[end].data for r in ρs]
        m = mesolve_map(L, ρs, tl; progress_bar=Val(false))
        @test all(k -> m[k].states[end].data == single[k], 1:4)
    end
end

# ---- Per-subsystem tables in the bare basis. `jumps = [child => R, ...]` and `dephasing = [child => g, ...]` stand
#      for the local collapse operators √R[l, s] |l⟩⟨s| and √(2 g[l]) |l⟩⟨l| on that child's axis, in the child's kept
#      order. Each case against the same operators given as local c_ops and against the dense Lindblad equation.

# Rates of an n-state child in 1/ns, large enough to be seen in one application
_rates(n, seed) = ((R, g) = test_rates(n; seed); (20R, 20g))
# The tables as local c_ops `child => M`
function _table_cops(jumps, dephasing)
    cops = Pair[]
    unit(n, l, s) = (M = zeros(n, n); M[l, s] = 1; M)
    for (ch, R) in something(jumps, Pair[]), s in axes(R, 2), l in axes(R, 1)
        l != s && R[l, s] > 0 && push!(cops, ch => sqrt(R[l, s]) * unit(size(R, 1), l, s))
    end
    for (ch, g) in something(dephasing, Pair[]), l in eachindex(g)
        g[l] > 0 && push!(cops, ch => sqrt(2g[l]) * unit(length(g), l, l))
    end
    return cops
end

# One application in both frames at each t, with the tables (and `cops`) against the same noise as local c_ops and
# against the dense Lindblad equation, on the host and (with `device`) on the device. The output of a Hermitian ρ is
# Hermitian to the bit with zero trace, and an anti-Hermitian input gives zero. With `solve`, a short solve in the
# interaction frame against mesolve with the dense operators.
function check_bare_tables(sys, drives, node, jumps, dephasing; cops=Any[], ts=(0.7,), solve=false, device=false,
                           kernels=_KERNELS)
    N = prod(materialized(sys, node).dims)
    loc = Any[cops..., _table_cops(jumps, dephasing)...]
    Cs = [_dense_cop(sys, node, c) for c in loc]
    cp = isempty(cops) ? nothing : cops
    ρ = _herm(N; seed=7); δ = _antiherm(N, 1e-3; seed=31)
    for kern in kernels, on in (device ? _DEVICES : (Array,)), frame in (:lab, :interaction)
        L, fr = drive_liouvillian(sys, drives, node; basis=:bare, kernels=kern, c_ops=cp, jumps, dephasing, frame, on)
        Lc = first(drive_liouvillian(sys, drives, node; basis=:bare, kernels=kern, c_ops=loc, frame))
        Ω = frame === :lab ? Float64[] : fr.ω
        for t in ts
            H = _dense_bare_H(sys, drives, node, t)
            s = norm(H) + sum(C -> norm(C)^2, Cs; init=0.0)
            lind(Cs) = frame === :lab ? _lindblad(H, Cs, ρ) : _lindblad(H, Cs, ρ, Ω, t)
            r = lind(Cs)
            @test norm(r - lind(Cs[1:length(cops)])) > 1e-5 * norm(r)                 # the tables are seen
            W = reshape(Array(_rhs(L, on(vec(ρ)), t)), N, N)
            Wc = reshape(_rhs(Lc, vec(ρ), t), N, N)
            @test _cop_close(W, r, s, ρ, Ω) && _cop_close(W, Wc, s, ρ, Ω)
            @test W == W' && abs(tr(W)) <= 1e-13 * s * norm(ρ)
            @test all(iszero, Array(_rhs(L, on(vec(δ)), t)))
        end
    end
    if solve
        ρ0 = test_density(N; seed=3); tl = [0.0, 0.15]
        ref = _me_tight(dense_bare_hamiltonian(sys, drives, node), ρ0, tl, [Qobj(sparse(C); dims=N) for C in Cs])
        for kern in kernels
            L, fr = drive_liouvillian(sys, drives, node; basis=:bare, kernels=kern, c_ops=cp, jumps, dephasing)
            ρs = to_lab(fr, _me_tight(L, ρ0, tl), tl[end]).data
            @test norm(ref.data - ρ0.data) > 1e-3 && isapprox(ρs, ref.data; atol=1e-8)
            @test abs(tr(ρs) - 1) < 1e-12
        end
    end
    return nothing
end

@testset "bare tables equal local operators ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node; dr = _BARE_DRIVES(sys)
    R1, g1 = _rates(6, 1); R2, g2 = _rates(6, 4)
    jumps = [node.children[1] => R1, 2 => R2]; deph = [node.children[1] => g1, 2 => g2]
    check_bare_tables(sys, dr, node, jumps, deph; ts=(0.7, -2.1), solve=kind === :real)
    # a Dict, a tuple and a vector of pairs, a child by object or by axis, in any order, build the same operator
    v = vec(_herm(36; seed=7))
    w = _rhs(first(drive_liouvillian(sys, dr; basis=:bare, jumps, dephasing=deph)), v, 0.7)
    for (j, d) in ((Dict(jumps), Dict(deph)), ([2 => R2, 1 => R1], (2 => g2, node.children[1] => g1)))
        @test _rhs(first(drive_liouvillian(sys, dr; basis=:bare, jumps=j, dephasing=d)), v, 0.7) == w
    end
end

@testset "bare tables: one child only, and tables plus c_ops add ($kind)" for (kind, sys) in SYSTEMS
    node = sys.root.node; dr = _BARE_DRIVES(sys)
    R2, g2 = _rates(6, 2); _, g1 = _rates(6, 5)
    check_bare_tables(sys, dr, node, [2 => R2], nothing)
    check_bare_tables(sys, dr, node, nothing, [node.children[1] => g1])
    check_bare_tables(sys, dr, node, [2 => R2], [1 => g1])                             # each on its own child
    cops = Any[1 => _seeded_cop(6, 11), (port_operator(sys, (:phi_2, nport())), 0.05)]
    check_bare_tables(sys, dr, node, [node.children[2] => R2], [2 => g2]; cops, kernels=_BOTH_KERNELS)
    check_bare_tables(sys, Pair[], node, [1 => R2], nothing)                           # without drives
end

@testset "bare tables: unequal sizes, three axes, kept order, node children, raw axes" begin
    spec2 = load_spec(fixture("two_transmons.json")); θ2 = two_transmons_params(g=0.3)
    spec3 = load_spec(fixture("three_transmons.json")); θ3 = three_transmons_params(g=0.3)
    N3(i) = Factor(Symbol("phi_$i"), nport())
    pairs3 = [Term(Coefficient(0.05), [N3(2), N3(3)]), Term(Coefficient(0.03), [N3(1), N3(3)])]
    dr = [_n(1) => F0, _n(2) => _F2]
    flat = materialize(Node([_tleaf(1, lowest(3)), _tleaf(2, lowest(4)), _tleaf(3, lowest(5))]; solver=Dense(), keep=lowest(60)),
                       spec3, θ3; extra_terms=pairs3)
    fn = flat.root.node
    R1, g1 = _rates(3, 1); R, g = _rates(4, 3); R3, g3 = _rates(5, 2)
    check_bare_tables(flat, [_n(1) => F0, _n(3) => _F2], fn, [fn.children[2] => R], [2 => g])          # the second axis
    check_bare_tables(flat, [_n(2) => F0], fn, [1 => R1, 2 => R, 3 => R3], [3 => g3, 1 => g1])
    # kept states out of order, 3 × 2
    k1 = _tleaf(1, indices([4, 1, 3])); k2 = _tleaf(2, indices([5, 2]))
    ks = materialize(Node([k1, k2]; solver=Dense(), keep=lowest(6)), spec2, θ2)
    Rk, gk = _rates(3, 6)
    check_bare_tables(ks, dr, ks.root.node, [k1 => Rk], [k1 => gk, 2 => [0.0, 0.07]]; ts=(0.7, -2.1))
    # the root of a tree of depth 3, whose second child is a node keeping its states out of order, 2 × 4
    l1 = _tleaf(1, lowest(3)); l2 = _tleaf(2, lowest(5)); l3 = _tleaf(3, indices([3, 1]))
    mid = Node([l1, l2]; solver=Dense(), keep=indices([7, 2, 5, 1]), ports=[_n(1), _n(2)])
    deep = materialize(Node([l3, mid]; solver=Dense(), keep=lowest(8)), spec3, θ3; extra_terms=pairs3)
    Rm, gm = _rates(4, 7)
    check_bare_tables(deep, [_n(3) => F0, _n(1) => _F2], deep.root.node, [mid => Rm, 1 => [0 0.1; 0.05 0]], [mid => gm];
                      solve=true)
    # a raw basis axis next to a kept child, whose table leaves the raw axis alone
    m = materialize(Node([:phi_2 => ChargeBasis(6), _tleaf(1, lowest(5))]; solver=Dense(), keep=lowest(10)), spec2, θ2)
    R5, g5 = _rates(5, 8)
    check_bare_tables(m, dr, m.root.node, [2 => R5], [m.root.node.children[2] => g5])
    # given systems, 4 × 3
    a = diagm(1 => sqrt.(1.0:3.0)); b = diagm(1 => sqrt.(1.0:2.0))
    ga = GivenSystem(:a; energies=[-1.0, 0.5, 0.5, 2.0], operators=Dict(:x => a + a'))
    gb = GivenSystem(:b; energies=[0.25, 0.8, 0.8], operators=Dict(:x => b + b'))
    gs = materialize(Node([ga, gb]; solver=Dense(), keep=lowest(12)),
                     [Term(Coefficient(0.1), [Factor(:a, Port(:x, 0)), Factor(:b, Port(:x, 0))])], (;))
    check_bare_tables(gs, [(:a, Port(:x, 0)) => F0], gs.root.node, [gb => _rates(3, 1)[1]], [ga => _rates(4, 2)[2], gb => _rates(3, 5)[2]])
end

@testset "bare tables: argument checks" begin
    sys = SYSTEMS[1][2]; node = sys.root.node; dr = [(:phi_1, nport()) => F0]
    call(; kw...) = errmsg(() -> drive_liouvillian(sys, dr; basis=:bare, kw...))
    R, g = _rates(6, 1)
    for (kw, name) in (((jumps=R,), "jumps"), ((dephasing=g,), "dephasing"), ((jumps=1 => R,), "jumps"), ((dephasing=Set([1 => g]),), "dephasing"))
        msg = call(; kw...)
        @test msg isa String && occursin("per child", msg) && occursin(name, msg)
    end
    spec2 = load_spec(fixture("two_transmons.json")); θ2 = two_transmons_params(g=0.3)
    m = materialize(Node([:phi_2 => ChargeBasis(6), _tleaf(1, lowest(5))]; solver=Dense(), keep=lowest(10)), spec2, θ2)
    for kw in ((jumps=[1 => zeros(6, 6)],), (dephasing=Dict(1 => zeros(6)),))
        msg = errmsg(() -> drive_liouvillian(m, [_n(1) => F0]; basis=:bare, kw...))
        @test msg isa String && occursin("raw basis", msg) && occursin(string(first(keys(kw))), msg)
    end
    Rn = copy(R); Rn[2, 1] = -0.1
    @test occursin("negative", call(jumps=[1 => Rn])) && occursin("negative", call(dephasing=[2 => -g]))
    @test occursin("6×6", call(jumps=[1 => zeros(5, 5)])) && occursin("6", call(dephasing=[2 => zeros(5)]))
    @test occursin("twice", call(jumps=[1 => R, node.children[1] => R])) && occursin("twice", call(dephasing=Any[2 => g, 2 => g]))
    @test call(jumps=[1 => R], dephasing=[1 => g]) === nothing                         # one child in both tables
    @test occursin("not a child", call(jumps=[SYSTEMS[2][2].root.node.children[1] => R]))
    @test occursin("outside 1:2", call(dephasing=[3 => g]))
    @test occursin("matrix", call(jumps=[1 => g])) && occursin("vector", call(dephasing=[1 => R]))
    @test occursin("jumps[2]", call(jumps=Any[1 => R, :oops]))
end

@testset "bare tables: empty tables, buffers, allocations, copies ($kind)" for (kind, sys) in SYSTEMS
    N = 36; dr = _BARE_DRIVES(sys); v = vec(_herm(N; seed=7)); R, g = _rates(6, 1); t = 0.7
    fields = (:ρr, :Z, :yc, :xr, :yr, :cx, :cxr)
    for frame in (:lab, :interaction)
        L0 = first(drive_liouvillian(sys, dr; basis=:bare, frame)); A0 = L0.data.op; w0 = _rhs(L0, v, t)
        for (j, d) in ((Pair[], nothing), (nothing, Dict()), (Any[], ()), (Dict(), Pair[]))
            L = first(drive_liouvillian(sys, dr; basis=:bare, frame, jumps=j, dephasing=d)); A = L.data.op
            @test typeof(A) == typeof(A0) && A.cops === () && all(f -> size(getfield(A, f)) == size(getfield(A0, f)), fields)
            @test _rhs(L, v, t) == w0
        end
        L = first(drive_liouvillian(sys, dr; basis=:bare, frame, jumps=[1 => R, 2 => R], dephasing=[1 => g, 2 => g])); A = L.data.op
        @test all(f -> size(getfield(A, f)) == size(getfield(A0, f)), fields)        # no buffers of the size of ρ
        @test Base.summarysize(A.cops) <= 16 * 2 * 2 * 6^2 + 4 * 2 * N + 1024             # two tables per axis, the axis indices
        w = similar(v); L.data(w, v, v, P0, t); L0.data(w, v, v, P0, t)
        @test (@min_allocated L.data(w, v, v, P0, t)) <= (@min_allocated L0.data(w, v, v, P0, t)) + 1024
        @test (@inferred QTExt._apply!(A, w, v, true, false)) === w
        L2 = QuantumToolbox.SciMLOperators.update_coefficients(L.data, v, P0, t)         # the copy shares the tables
        w2 = similar(v); mul!(w2, L2, v)
        @test w2 == _rhs(L, v, t)
    end
end

@testset "bare tables on the GPU ($kind)" for (kind, sys) in SYSTEMS
    if !CUDA.functional()
        @test_skip "no functional CUDA device"
    else
        node = sys.root.node; dr = _BARE_DRIVES(sys)
        R1, g1 = _rates(6, 1); R2, g2 = _rates(6, 4)
        jumps = [1 => R1, node.children[2] => R2]; deph = [1 => g1, 2 => g2]
        cops = Any[(port_operator(sys, (:phi_1, nport())), 0.05)]
        check_bare_tables(sys, dr, node, jumps, deph; cops, device=true)
        v = vec(_herm(36; seed=7))
        for frame in (:lab, :interaction)
            Lc = first(drive_liouvillian(sys, dr; basis=:bare, c_ops=cops, jumps, dephasing=deph, frame))
            Lg = first(drive_liouvillian(sys, dr; basis=:bare, c_ops=cops, jumps, dephasing=deph, frame, on=CuArray))
            @test isapprox(Array(_rhs(Lg, CuArray(v), 0.7)), _rhs(Lc, v, 0.7); rtol=1e-12)
        end
        if kind === :real                                                              # a short solve on the device
            ρ0 = test_density(36; seed=3); tl = [0.0, 0.15]
            Lc, fc = drive_liouvillian(sys, dr; basis=:bare, jumps, dephasing=deph)
            Lg, fg = drive_liouvillian(sys, dr; basis=:bare, jumps, dephasing=deph, on=CuArray)
            ρc = to_lab(fc, _me_tight(Lc, ρ0, tl), tl[end]).data
            ρg = to_lab(fg, _me_tight(Lg, Qobj(CuArray(ρ0.data); dims=36), tl), tl[end]).data
            @test ρg isa CuArray && isapprox(Array(ρg), ρc; atol=1e-9)
        end
    end
end

# ---- Fix round 1 of the tables. Rates that are not finite, the diagonal of R, complex rates, per-child tables in the
#      dressed basis, the messages, and the gaps the adversary found (closed forms, every axis, every form of c_ops,
#      kept order and tree shape, input forms, the wrapper, solves at default tolerances and from a start time, and
#      what the bare tables are against the dressed ones).

# Given systems coupled x⊗x between neighbours (g = 0 gives a node without coupling), with the ports of `_given`, and
# the children's energies when given
function _gnode(ns; g=0.07, seed=0, energies=nothing)
    names = [Symbol("m", k) for k in eachindex(ns)]
    ch = [energies === nothing ? _given(names[k], ns[k], seed + k) : _given(names[k], ns[k], seed + k; energies=energies[k])
          for k in eachindex(ns)]
    terms = g == 0 ? [Term(Coefficient(0.01 * k), [Factor(names[k], Port(:num, 0))]) for k in eachindex(ns)] :
                     [Term(Coefficient(g * (1 + 0.3k)), [_fx(names[k]), _fx(names[k+1])]) for k in 1:length(ns)-1]
    length(ns) >= 3 && g != 0 && push!(terms, Term(Coefficient(0.5g), [_fy(names[1]), _fx(names[end])]))
    return materialize(Node(ch; solver=Dense(), keep=lowest(prod(ns))), terms, (;)), names, ch
end
_randR(n, seed; s=0.05) = (R = s .* rand(MersenneTwister(seed), n, n); R[diagind(R)] .= 0; R)
_randg(n, seed; s=0.03) = s .* rand(MersenneTwister(seed + 100), n)
_single(n, l, s, r) = (R = zeros(n, n); R[l, s] = r; R)
_ladder(n; dn=0.02, up=0.002) = (R = zeros(n, n); for l in 1:n-1; R[l, l+1] = dn * l; R[l+1, l] = up * l; end; R)
_tables_dense(sys, node, J, G) = [_dense_cop(sys, node, c) for c in _table_cops(J, G)]

# One application in both frames at each t on each device against the dense Lindblad equation of the tables (one
# operator per entry) and `cops`. The output of a Hermitian ρ is Hermitian to the bit in the 5- and 7-argument calls
# with zero trace, an anti-Hermitian input gives zero, only the Hermitian part of a general input is read, and the
# device equals the host.
function _check_tables(sys, drives, node, J, G; cops=Any[], ts=(0.7,), ons=(Array,), kernels=_KERNELS)
    N = prod(materialized(sys, node).dims)
    Cs = [[_dense_cop(sys, node, c) for c in cops]..., _tables_dense(sys, node, J, G)...]
    host = Dict{Any,Any}()
    for kern in kernels, on in ons, frame in (:lab, :interaction)
        L, fr = drive_liouvillian(sys, drives, node; basis=:bare, kernels=kern, c_ops=isempty(cops) ? nothing : cops,
                                  jumps=J, dephasing=G, frame, on)
        Ω = frame === :lab ? Float64[] : fr.ω
        for t in ts
            ρ = _herm(N; seed=7); H = _dense_bare_H(sys, drives, node, t)
            r = frame === :lab ? _lindblad(H, Cs, ρ) : _lindblad(H, Cs, ρ, Ω, t)
            s = (norm(H) + sum(C -> norm(C)^2, Cs; init=0.0) + maximum(abs, Ω; init=0.0)) * norm(ρ)
            tol = 1e-13 * s + 4eps() * maximum(abs, Ω; init=0.0) * abs(t) * s          # the rounding of Ω t at large t
            v = on(vec(ρ)); W = reshape(Array(_rhs(L, v, t)), N, N)
            @test norm(W - r) <= tol && W == W' && abs(tr(W)) <= 1e-13 * s
            @test all(iszero, Array(_rhs(L, on(vec(_antiherm(N, 1.0; seed=31))), t)))
            X = ρ + _antiherm(N, 0.3; seed=32)
            @test Array(_rhs(L, on(vec(X)), t)) == Array(_rhs(L, on(vec((X + X') / 2)), t))
            w0 = _herm(N; seed=8); w7 = on(vec(w0)); L.data(w7, v, v, P0, t, 0.3, -0.7); W7 = reshape(Array(w7), N, N)
            @test W7 == W7' && norm(W7 - (0.3 * r - 0.7 * w0)) <= tol + 1e-13 * norm(w0)
            on === Array ? (host[(frame, t)] = W) : @test norm(W - host[(frame, t)]) <= 1e-13 * s
        end
    end
    return nothing
end

@testset "tables in both bases: rates that are not finite, the diagonal, complex rates, per-child dressed tables" begin
    sys, nm, ch = _gnode([3, 4]); dr = [_gx(nm[1]) => F0]; v = vec(_herm(12; seed=7))
    call(; kw...) = errmsg(() -> drive_liouvillian(sys, dr; basis=:bare, kw...))
    dcall(; kw...) = errmsg(() -> drive_liouvillian(sys, dr; n=12, kw...))
    Ri = _randR(3, 1); Ri[2, 1] = Inf; Ro = _randR(3, 1); Ro[2, 1] = Ro[3, 1] = 1e308; Rn = _randR(3, 1); Rn[2, 1] = NaN
    for (kw, has) in (((jumps=[1 => Ri],), "axis 1"), ((dephasing=[2 => [0.1, Inf, 0, 0]],), "axis 2"), ((jumps=[1 => Ro],), "axis 1"),
                      ((jumps=[ch[1] => Rn],), ":m1"))
        m = call(; kw...)
        @test m isa String && occursin("not finite", m) && occursin(has, m) && !occursin("negative", m)
    end
    Ri12 = _randR(12, 1); Ri12[2, 1] = Inf; R12 = _randR(12, 1); R12[3, 1] = R12[4, 1] = 1e308
    for kw in ((jumps=Ri12,), (dephasing=[NaN; zeros(11)],), (jumps=R12,))                 # the dressed basis, the same checks
        m = dcall(; kw...)
        @test m isa String && occursin("not finite", m) && !occursin("negative", m)
    end
    # the diagonal of R is ignored, whatever it is, so the generator of the rate equation is taken as it is
    R = _randR(4, 2); Q = R - Diagonal(vec(sum(R; dims=1))); Rd = copy(R); Rd[diagind(Rd)] .= [NaN, -1.0, Inf, 7.0]
    w = _rhs(first(drive_liouvillian(sys, dr; basis=:bare, jumps=[2 => R])), v, 0.7)
    @test _rhs(first(drive_liouvillian(sys, dr; basis=:bare, jumps=[2 => Q])), v, 0.7) == w
    @test _rhs(first(drive_liouvillian(sys, dr; basis=:bare, jumps=[2 => Rd])), v, 0.7) == w
    Rq = _randR(12, 3); Q12 = Rq - Diagonal(vec(sum(Rq; dims=1)))
    @test _rhs(first(drive_liouvillian(sys, dr; n=12, jumps=Q12)), v, 0.7) == _rhs(first(drive_liouvillian(sys, dr; n=12, jumps=Rq)), v, 0.7)
    # complex rates. An imaginary part is refused as not real, a complex table with none is its real part.
    for (kw, has) in (((jumps=[1 => _randR(3, 1) .+ 0.1im],), ("jumps", "axis 1", "real")), ((dephasing=Dict(ch[2] => _randg(4, 1) .+ 1im),), ("dephasing", "axis 2", ":m2", "real")))
        m = call(; kw...)
        @test m isa String && all(h -> occursin(h, m), has)
    end
    @test occursin("real", dcall(jumps=_randR(12, 1) .+ 0.1im)) && occursin("real", dcall(dephasing=_randg(12, 1) .+ 1im))
    @test _rhs(first(drive_liouvillian(sys, dr; basis=:bare, jumps=[2 => complex.(R)])), v, 0.7) == w
    @test _rhs(first(drive_liouvillian(sys, dr; n=12, jumps=complex.(Rq))), v, 0.7) == _rhs(first(drive_liouvillian(sys, dr; n=12, jumps=Rq)), v, 0.7)
    # the dressed basis refuses per-child tables and says where they belong
    for kw in ((jumps=[1 => _randR(3, 1)],), (dephasing=Dict(1 => _randg(3, 1)),), (jumps=(ch[1] => _randR(3, 1),),), (dephasing=Any[2 => _randg(4, 1)],))
        m = dcall(; kw...)
        @test m isa String && occursin("dressed", m) && occursin("basis=:bare", m) && occursin(string(first(keys(kw))), m)
    end
    # a Dict entry is named by its child, not by its position. A vector of numbers of any element type is a dressed table.
    m = call(jumps=Dict(ch[2] => zeros(3, 3)))
    @test occursin("axis 2", m) && occursin(":m2", m) && !occursin("jumps[", m)
    m = call(dephasing=Dict(5 => zeros(3)))
    @test occursin("outside 1:2", m) && !occursin("dephasing[", m)
    @test occursin("jumps[2]", call(jumps=Any[1 => _randR(3, 1), 5 => R]))
    for x in (Any[0.1, 0.2, 0.3], Real[1, 0.5, 0], Float64[])
        @test occursin("per child", call(dephasing=x))
    end
    # tables on a node whose every axis is a raw basis are refused
    lf = SYSTEMS[1][2]; leafnode = lf.root.node.children[1]; n = materialized(lf, leafnode).dims[1]
    for kw in ((jumps=[1 => zeros(n, n)],), (dephasing=[1 => zeros(n)],))
        m = errmsg(() -> drive_liouvillian(lf, [(:phi_1, nport()) => F0], leafnode; basis=:bare, kw...))
        @test m isa String && occursin("raw basis", m) && occursin("no kept eigenstates", m) && occursin(string(first(keys(kw))), m)
    end
end

# The conventions in closed form on a node without coupling. R[l, s] takes the population of s to l and nothing else,
# the destination does not decay, a coherence decays at Σ_a (g_a[i_a] + g_a[j_a]) over the axes where its states
# differ, the caller's table is neither written nor kept, and a decay ladder follows exp(Q t) of the rate equation.
@testset "bare tables: conventions in closed form" begin
    sys, nm, ch = _gnode([3, 4, 2]; g=0.0); node = sys.root.node; LI = LinearIndices((3, 4, 2)); N = 24
    E = real(diag(_KF._on_storage(operator(sys), Array) * Matrix{Float64}(I, N, N)))
    gs = [[0.1, 0.0, 0.35], [0.02, 0.5, 0.0, 0.11], [0.0, 0.9]]
    for (frame, on) in ((:lab, Array), (:interaction, Array), (:interaction, last(_DEVICES)))
        L = first(drive_liouvillian(sys, Pair[], node; basis=:bare, jumps=[2 => _single(4, 2, 4, 0.37)], frame, on))
        isrc = LI[3, 4, 2]; idst = LI[3, 2, 2]
        ρ = zeros(ComplexF64, N, N); ρ[isrc, isrc] = 1
        W = reshape(Array(_rhs(L, on(vec(ρ)), 0.7)), N, N)
        @test W[isrc, isrc] == -0.37 && W[idst, idst] == 0.37 && count(!iszero, W) == 2
        ρ = zeros(ComplexF64, N, N); ρ[idst, idst] = 1
        @test all(iszero, Array(_rhs(L, on(vec(ρ)), 0.7)))
        L, fr = drive_liouvillian(sys, Pair[], node; basis=:bare, dephasing=[a => gs[a] for a in 1:3], frame, on)
        for (I1, I2) in (((1, 1, 1), (3, 1, 1)), ((1, 2, 1), (1, 4, 1)), ((2, 2, 1), (3, 4, 2)), ((3, 3, 2), (1, 2, 1)))
            i = LI[I1...]; j = LI[I2...]
            ρ = zeros(ComplexF64, N, N); ρ[i, j] = 1; ρ[j, i] = 1
            W = reshape(Array(_rhs(L, on(vec(ρ)), 0.7)), N, N)
            rate = sum(I1[a] != I2[a] ? gs[a][I1[a]] + gs[a][I2[a]] : 0.0 for a in 1:3)
            ω = 2π * (E[i] - E[j]) - (frame === :lab ? 0.0 : fr.ω[i] - fr.ω[j])
            @test abs(W[i, j] - (-rate - im * ω)) <= 1e-12 * (1 + abs(ω))
        end
    end
    sysc, nmc, _ = _gnode([2, 3, 5]); dr = [_gx(nmc[1]) => F0]; v = vec(_herm(30; seed=7))
    R = _randR(3, 5); Rm = copy(R); gm = _randg(3, 2); Rm0 = copy(Rm)
    Lm = first(drive_liouvillian(sysc, dr; basis=:bare, jumps=[2 => Rm], dephasing=[2 => gm])); wm = _rhs(Lm, v, 0.7)
    @test Rm == Rm0
    Rm .= 99; gm .= 99
    @test _rhs(Lm, v, 0.7) == wm                                                       # the operator holds a copy
    s8, nm8, _ = _gnode(fill(2, 8))                                                    # eight axes, N = 256
    _check_tables(s8, [_gx(nm8[3]) => F0], s8.root.node, [a => _randR(2, a) for a in 1:8], [a => _randg(2, a) for a in (1, 4, 8)])
    R = _ladder(4; dn=0.05, up=0.004); Q = R - Diagonal(vec(sum(R; dims=1)))
    L, fr = drive_liouvillian(sys, Pair[], node; basis=:bare, jumps=[2 => R])
    ρ0 = zeros(ComplexF64, N, N); ρ0[LI[2, 4, 1], LI[2, 4, 1]] = 1
    ρT = to_lab(fr, mesolve(L, Qobj(ρ0; dims=N), [0.0, 20.0]; reltol=1e-11, abstol=1e-13, progress_bar=Val(false)).states[end], 20.0).data
    @test isapprox([real(ρT[LI[2, l, 1], LI[2, l, 1]]) for l in 1:4], exp(20.0 * Q)[:, 4]; atol=1e-9) && abs(tr(ρT) - 1) < 1e-12
end

# Every axis of unequal children and of four children, the middle axes too, rates far from the diagonal, a large
# dephasing rate beside zeros, rates of 1e6 beside 1e-12, at times up to 1e5, and tables with every form of c_ops, the
# operators that are not Hermitian among them, with and without drives. One case of each on the device.
@testset "bare tables: every axis, every form of c_ops" begin
    sys, nm, ch = _gnode([2, 3, 5]); node = sys.root.node; dims = [2, 3, 5]
    dr = [_gx(nm[1]) => F0, _gy(nm[3]) => _F2]
    for a in 1:3
        n = dims[a]; g0 = zeros(n); g0[end] = 1e3
        _check_tables(sys, dr, node, [ch[a] => _single(n, n, 1, 0.3)], [a => g0]; ts=(0.7, 1e5))
    end
    _check_tables(sys, Pair[], node, Dict(a => _randR(dims[a], a) for a in 1:3), [a => _randg(dims[a], a) for a in 3:-1:1]; ts=(0.0, -2.1), ons=_DEVICES,
                  kernels=_BOTH_KERNELS)
    _check_tables(sys, dr, node, [2 => [0 1e6 0; 1e-12 0 0; 0 3.0 0]], [3 => [1e-9, 0, 1e4, 0, 1.0]])
    s4, nm4, ch4 = _gnode([2, 3, 2, 3])
    _check_tables(s4, [_gx(nm4[2]) => F0, _gy(nm4[4]) => _F2], s4.root.node, Dict(2 => _randR(3, 2), ch4[3] => _randR(2, 3)),
                  [3 => _randg(2, 3), 2 => _randg(3, 2)]; ts=(0.7, 1e5))
    Ox = port_operator(sys, _gx(nm[2])); Oy = port_operator(sys, _gy(nm[1]))
    Og = _hand(dims, (0.1, (1, _lower(2)), (3, Matrix(_lower(5)'))))                    # not Hermitian
    J = [1 => _randR(2, 1), 2 => _randR(3, 2), 3 => _randR(5, 3)]; G = [1 => _randg(2, 1), 3 => _randg(5, 3)]
    for (cops, drv) in ((Any[Og], dr), (Any[(Og, 0.5 - 0.2im)], Pair[]), (Any[3 => _seeded_cop(5, 3), Ox, (Oy, 0.2), Og, 1 => _lower(2)], dr))
        _check_tables(sys, drv, node, J, G; cops, ts=(0.7, 1e5))
    end
    _check_tables(sys, dr, node, [2 => _randR(3, 2)], nothing; cops=Any[Og, (Oy, 0.2)], ons=_DEVICES, kernels=_BOTH_KERNELS)
    s2 = SYSTEMS[2][2]; n2 = s2.root.node                                              # a port that is not Hermitian on the complex fixture
    _check_tables(s2, _BARE_DRIVES(s2), n2, [1 => _randR(6, 1), n2.children[2] => _single(6, 1, 6, 0.4)], [2 => _randg(6, 2)];
                  cops=Any[port_operator(s2, (:phi_1, expiphi(1))), 1 => _seeded_cop(6, 11)], ts=(0.7, 1e5))
end

# Kept order and tree shape. A child's axis is its kept eigenvectors in kept order, so a jump from kept index 1 to kept
# index 2 of a child kept as indices([4, 1, 3]) changes the energy by E₂ − E₁ of that order. Tables at a node that is
# a child of the root, on a node with one child, on a child with one kept state (adds exactly nothing), and on a node
# child beside a given child. A child of another node of the same tree is refused.
@testset "bare tables: kept order and tree shape" begin
    spec2 = load_spec(fixture("two_transmons.json")); θ2 = two_transmons_params(g=0.3)
    spec3 = load_spec(fixture("three_transmons.json")); θ3 = three_transmons_params(g=0.3)
    spec1 = load_spec(fixture("transmon.json")); θ1 = (E_J=30.0, E_C=1.2, n_g=0.25)
    N3(i) = Factor(Symbol("phi_$i"), nport())
    pairs3 = [Term(Coefficient(0.05), [N3(2), N3(3)]), Term(Coefficient(0.03), [N3(1), N3(3)])]
    hd(O) = dense_operator(_KF._on_storage(O, Array))
    k1 = _tleaf(1, indices([4, 1, 3])); k2 = _tleaf(2, indices([5, 2]))
    ks = materialize(Node([k1, k2]; solver=Dense(), keep=lowest(6)), spec2, θ2); kn = ks.root.node
    V = eigenvectors(ks, k1)
    @test !issorted(energies(ks, k1))
    @test norm(hd(port_operator(ks, _n(1), kn)) - _on_axis([3, 2], 1, V' * hd(port_operator(ks, _n(1), k1)) * V)) < 1e-12 * norm(hd(port_operator(ks, _n(1), kn)))
    L = first(drive_liouvillian(ks, Pair[], kn; basis=:bare, jumps=[k1 => _single(3, 2, 1, 1.0)], frame=:lab))
    E1 = real(diag(V' * hd(operator(ks, k1)) * V))
    ρ = zeros(ComplexF64, 6, 6); ρ[1, 1] = 1
    W = reshape(_rhs(L, vec(ρ), 0.0), 6, 6)
    @test isapprox(sum(real(W[i, i]) * E1[mod1(i, 3)] for i in 1:6), E1[2] - E1[1]; rtol=1e-12) && E1[2] < E1[1]

    l1 = _tleaf(1, lowest(3)); l2 = _tleaf(2, lowest(5)); l3 = _tleaf(3, indices([3, 1]))
    mid = Node([l1, l2]; solver=Dense(), keep=indices([7, 2, 5, 1]), ports=[_n(1), _n(2)])
    deep = materialize(Node([l3, mid]; solver=Dense(), keep=lowest(8)), spec3, θ3; extra_terms=pairs3); dn = deep.root.node
    _check_tables(deep, [_n(1) => F0, _n(2) => _F2], mid, [l1 => _randR(3, 1), 2 => _randR(5, 2)], [1 => _randg(3, 1), l2 => _randg(5, 2)]; ts=(0.7, -2.1))
    for (nd, c) in ((dn, l1), (mid, l3), (mid, mid))
        m = errmsg(() -> drive_liouvillian(deep, Pair[], nd; basis=:bare, jumps=[c => zeros(2, 2)]))
        @test m isa String && occursin("jumps[1]", m) && occursin("not a child", m)
    end
    sc = materialize(Node([_tleaf(1, lowest(5))]; solver=Dense(), keep=lowest(5)), spec1, θ1)
    _check_tables(sc, [_n(1) => F0], sc.root.node, [1 => _randR(5, 1)], [sc.root.node.children[1] => _randg(5, 1)]; ts=(0.7, 1e5))
    ws = materialize(Node([_tleaf(1, within(40.0); compute=12), _tleaf(2, lowest(1))]; solver=Dense(), keep=lowest(3)), spec2, θ2)
    nw = materialized(ws, ws.root.node).dims; dr = [_n(1) => F0, _n(2) => _F2]
    @test nw[2] == 1 && nw[1] > 1
    v = vec(_herm(prod(nw); seed=7))
    @test _rhs(first(drive_liouvillian(ws, dr; basis=:bare)), v, 0.7) ==
          _rhs(first(drive_liouvillian(ws, dr; basis=:bare, jumps=[2 => fill(5.0, 1, 1)], dephasing=[2 => [0.3]])), v, 0.7)
    a4 = _lower(4); res = GivenSystem(:res; energies=6.0 .* (0:3) .+ 1.5, operators=Dict(:x => a4 + a4', :num => Matrix(a4' * a4)))
    ext = [Term(Coefficient(0.05), [Factor(:phi_1, nport()), Factor(:res, Port(:x, 0))]), Term(Coefficient(0.2), [Factor(:res, Port(:num, 0))])]
    tl = _tleaf(1, indices([2, 4, 1]))
    gr = materialize(Node([tl, res]; solver=Dense(), keep=lowest(12)), spec1, θ1; extra_terms=ext)
    _check_tables(gr, [_n(1) => F0, (:res, Port(:x, 0)) => _F2], gr.root.node, [tl => _randR(3, 1), res => _randR(4, 2)], [1 => _randg(3, 1), 2 => _randg(4, 2)])
end

# Input forms that build the right operator, and refusals that name the table and the child or the position.
@testset "bare tables: input forms" begin
    sys, nm, ch = _gnode([3, 4]); node = sys.root.node; N = 12; dr = [_gx(nm[1]) => F0]
    R1 = _randR(3, 1); R2 = _randR(4, 2); g1 = _randg(3, 1); g2 = _randg(4, 2); ρ = _herm(N; seed=7); H = _dense_bare_H(sys, dr, node, 0.7)
    function right(J, G; on=Array, kw...)
        Cs = _tables_dense(sys, node, J, G)
        W = reshape(Array(_rhs(first(drive_liouvillian(sys, dr; basis=:bare, frame=:lab, on, kw...)), on(vec(ρ)), 0.7)), N, N)
        return norm(W - _lindblad(H, Cs, ρ)) <= 1e-13 * (norm(H) + sum(C -> norm(C)^2, Cs; init=0.0)) * norm(ρ)
    end
    J0 = [1 => R1, 2 => R2]; G0 = [1 => g1, 2 => g2]
    @test right(J0, G0; jumps=Dict{Any,Any}(1 => R1, ch[2] => R2), dephasing=Dict{Any,Any}(ch[1] => g1, 2 => g2))
    @test right(J0, G0; jumps=pairs([R1, R2]), dephasing=pairs([g1, g2]))
    @test right(J0, [1 => g1]; jumps=[Int8(1) => R1, UInt(2) => R2], dephasing=[big(1) => g1])
    @test right(Pair[], nothing; jumps=[1 => nothing], dephasing=[2 => nothing])
    @test right([1 => R1], nothing; jumps=[1 => sparse(R1)]) && right([1 => Float64.(Float32.(R1))], nothing; jumps=[1 => Float32.(R1)])
    @test right([1 => [0 1 2; 3 0 1; 0 2 0]], nothing; jumps=[1 => [0 1 2; 3 0 1; 0 2 0]])
    @test right([1 => Matrix(R1'), 2 => Matrix(transpose(R2))], nothing; jumps=[1 => R1', 2 => transpose(R2)])
    @test right([1 => R2[1:3, 2:4], 2 => Matrix(UpperTriangular(R2))], nothing; jumps=[1 => view(R2, 1:3, 2:4), 2 => UpperTriangular(R2)])
    @test right(Pair[], nothing; jumps=[1 => Diagonal([1.0, 2.0, 3.0])])
    @test right(nothing, [1 => [0.0, 0.5, 1.0], 2 => [1, 0, 2, 0]]; dephasing=[1 => 0:0.5:1, 2 => [1, 0, 2, 0]])
    @test right(nothing, [1 => g2[2:4], 2 => g2]; dephasing=[1 => view(g2, 2:4), 2 => sparsevec(g2)])
    if CUDA.functional()
        cj = [1 => CuArray(R1), 2 => CuArray(R2)]; cg = [1 => CuArray(g1), 2 => CuArray(g2)]
        @test right(J0, G0; jumps=cj, dephasing=cg) && right(J0, G0; on=CuArray, jumps=cj, dephasing=cg)
        m = errmsg(() -> drive_liouvillian(sys, dr; basis=:bare, on=CuArray, jumps=[1 => CuArray(-R1)]))
        @test m isa String && occursin("negative", m) && occursin("axis 1", m)
    end
    call(; kw...) = errmsg(() -> drive_liouvillian(sys, dr; basis=:bare, kw...))
    for x in ((a => (R1, R2)[a] for a in 1:2), (a=1 => R1, b=2 => R2), zip([1, 2], [R1, R2]), [1 => R1 2 => R2], "decay", 0.1)
        m = call(jumps=x)
        @test m isa String && occursin("per child", m) && occursin("jumps", m)
    end
    for (kw, has) in (((jumps=[(1, R1)],), ("jumps[1]", "child => R")), ((dephasing=Any[1 => g1, g2],), ("dephasing[2]", "child => g")),
                      ((jumps=[nm[1] => R1],), ("jumps[1]", "Symbol")), ((jumps=[0 => R1],), ("jumps[1]", "outside 1:2")),
                      ((jumps=[_given(nm[1], 3, 1) => R1],), ("jumps[1]", "not a child")), ((jumps=[node => R1],), ("jumps[1]", "not a child")),
                      ((jumps=[1 => R1, 2 => zeros(3, 4)],), ("jumps", "axis 2", "4×4", "(3, 4)")), ((jumps=[1 => zeros(9)],), ("jumps", "axis 1", "matrix")),
                      ((jumps=[1 => Qobj(R1)],), ("jumps", "axis 1", "matrix")), ((dephasing=[1 => reshape(g1, 3, 1)],), ("dephasing", "axis 1", "vector")),
                      ((dephasing=[2 => (0.1, 0.2, 0.3, 0.4)],), ("dephasing", "axis 2", "vector")), ((dephasing=[2 => g1],), ("dephasing", "axis 2", "4", "3")),
                      ((dephasing=[1 => g1, 2 => -g2],), ("dephasing", "axis 2", "negative")), ((jumps=Any[1 => R1, true => R1],), ("jumps", "axis 1", "twice")),
                      ((dephasing=(ch[2] => g2, 2 => g2),), ("dephasing", "axis 2", ":m2", "twice")), ((jumps=J0, n=12), ("n = 12", "dressed")))
        m = call(; kw...)
        @test m isa String && all(h -> occursin(h, m), has)
    end
end

# The SciMLOperator with tables beside c_ops and a drive that reads params. Two operators from the out-of-place update
# are held and applied in turn and share the tables, a deepcopy does not, mul! with the output aliasing the input, the
# 5-argument mul!, and mesolve_map with params against single solves.
_tp(p, t) = p[1] * cos(p[2] * t)
@testset "bare tables: the wrapper ($frame on $on)" for frame in (:lab, :interaction), on in _DEVICES
    sys = SYSTEMS[1][2]; N = 36; node = sys.root.node; k1 = (:phi_1, nport()); k2 = (:phi_2, nport())
    J = Dict(1 => _randR(6, 1), node.children[2] => _randR(6, 2)); G = [2 => _randg(6, 2)]
    cops = Any[1 => _seeded_cop(6, 1), (port_operator(sys, k2), 0.2)]
    ρ = _herm(N; seed=7); v = on(vec(ρ))
    L, fr = drive_liouvillian(sys, [k1 => _tp, k2 => _F2]; basis=:bare, jumps=J, dephasing=G, c_ops=cops, frame, on); F = L.data
    p1 = (0.05, 2.0); p2 = (0.03, 1.0)
    out(p, t) = (w = similar(v); F(w, v, v, p, t); Array(w))
    r1 = out(p1, 0.7); r2 = out(p2, -2.1)
    Cs = [[_dense_cop(sys, node, c) for c in cops]..., _tables_dense(sys, node, J, G)...]
    H = _dense_bare_H(sys, [k1 => (p, t) -> _tp(p1, t), k2 => _F2], node, 0.7); Ω = frame === :lab ? Float64[] : fr.ω
    s = (norm(H) + sum(C -> norm(C)^2, Cs) + maximum(abs, Ω; init=0.0)) * norm(ρ)
    @test norm(r1 - vec(frame === :lab ? _lindblad(H, Cs, ρ) : _lindblad(H, Cs, ρ, Ω, 0.7))) <= 1e-13 * s
    SM = QuantumToolbox.SciMLOperators
    A1 = SM.update_coefficients(F, v, p1, 0.7); A2 = SM.update_coefficients(F, v, p2, -2.1)
    w = similar(v)
    @test Array(mul!(w, A1, v)) == r1 && Array(mul!(w, A2, v)) == r2 && Array(mul!(w, A1, v)) == r1 && Array(A1 * v) == r1
    @test A1.op.cops[end] isa QTExt.TableCollapse && A1.op.cops[end].dtab === F.op.cops[end].dtab
    SM.update_coefficients!(F, v, p2, -2.1)
    @test Array(mul!(w, F, v)) == r2
    w0 = on(vec(_herm(N; seed=8))); w7 = copy(w0); mul!(w7, F, v, 0.3, -0.7); W7 = reshape(Array(w7), N, N)
    @test W7 == W7' && norm(Array(w7) - (0.3 * r2 - 0.7 * Array(w0))) <= 1e-13 * (s + 1)
    L2 = deepcopy(L); w2 = similar(v); L2.data(w2, v, v, p1, 0.7)
    @test Array(w2) == r1 && L2.data.op.cops[end].dtab !== L.data.op.cops[end].dtab
    va = copy(v); F(va, va, va, p1, 0.7)
    @test Array(va) == r1
    vm = copy(v); SM.update_coefficients!(F, v, p1, 0.7); mul!(vm, F, vm)
    @test Array(vm) == r1 && Array(v) == vec(ρ)
    if frame === :interaction && on === Array
        as = [0.05, 0.03]; kw = (; reltol=1e-11, abstol=1e-13, progress_bar=Val(false)); tl = [0.0, 0.05]
        make(f) = first(drive_liouvillian(sys, [k1 => f]; basis=:bare, jumps=[1 => _ladder(6; dn=0.5)], dephasing=[2 => 0.2 .* (0:5)], frame))
        ρs = [Qobj(test_density(36; seed=q).data; dims=36) for q in 1:2]
        sols = mesolve_map(make(_tp), ρs, tl; params=(as, [2.0]), kw...)
        @test all(isapprox(sols[i, j, 1].states[end].data, mesolve(make((p, t) -> _tp((as[j], 2.0), t)), ρs[i], tl; kw...).states[end].data; atol=1e-10)
                  for i in 1:2, j in 1:2)
    end
end

# Solves. At mesolve's default tolerances over 20 ns a solve with tables stays Hermitian to the bit with trace one
# and agrees with a tight solve. From a start time of 3 ns, with tables and c_ops (one not Hermitian), both frames and
# the device against mesolve with the dense operators.
@testset "bare tables: solves at default tolerances and from a start time" begin
    sys = SYSTEMS[1][2]; N = 36; node = sys.root.node
    J = [1 => _ladder(6), node.children[2] => _ladder(6; dn=0.03, up=0.001)]; G = [1 => 0.01 .* (0:5), 2 => 0.02 .* (0:5)]
    ρ0 = Qobj(_herm(N; seed=3); dims=N)
    L, _ = drive_liouvillian(sys, _BARE_DRIVES(sys); basis=:bare, jumps=J, dephasing=G)
    ρ = mesolve(L, ρ0, [0.0, 20.0]; progress_bar=Val(false)).states[end].data
    ρt = mesolve(L, ρ0, [0.0, 20.0]; reltol=1e-10, abstol=1e-12, progress_bar=Val(false)).states[end].data
    @test ρ == ρ' && ρt == ρt' && abs(tr(ρ) - 1) < 1e-10 && minimum(eigvals(Hermitian(ρ))) > -1e-5
    @test norm(ρ - ρt) < 1e-4 && norm(ρt - ρ0.data) > 0.1

    gsys, nm, ch = _gnode([4, 3]); gn = gsys.root.node; Ng = 12
    dr = [_gy(nm[1]) => F0, _gx(nm[2]) => _F2]
    Jg = [1 => _randR(4, 1; s=0.8), ch[2] => _single(3, 1, 3, 0.6)]; Gg = Dict(2 => [0.0, 0.4, 0.1])
    cops = Any[(port_operator(gsys, _gx(nm[1])), 0.2 + 0.1im), _hand([4, 3], (0.4, (1, _lower(4)), (2, Matrix(_lower(3)'))))]
    Cd = [Qobj(sparse(C); dims=Ng) for C in [[_dense_cop(gsys, gn, c) for c in cops]..., _tables_dense(gsys, gn, Jg, Gg)...]]
    g0 = test_density(Ng; seed=5); t0 = 3.0; tl = [t0, t0 + 1.0]
    ref = _me_tight(dense_bare_hamiltonian(gsys, dr, gn), g0, tl, Cd).data
    noiseless = _me_tight(dense_bare_hamiltonian(gsys, dr, gn), g0, tl, Cd[1:2]).data
    @test norm(ref - g0.data) > 0.1 && norm(ref - noiseless) > 0.05
    for (frame, on) in ((:lab, Array), (:interaction, Array), (:interaction, CuArray))
        on === CuArray && !CUDA.functional() && continue
        Lg, fr = drive_liouvillian(gsys, dr, gn; basis=:bare, c_ops=cops, jumps=Jg, dephasing=Gg, frame, on)
        start = to_lab(fr, Qobj(on(g0.data); dims=Ng), -t0)                           # ρ_I(t0) = D(t0) ρ D(t0)†
        ρs = Array(to_lab(fr, _me_tight(Lg, start, tl), tl[end]).data)
        @test isapprox(ρs, ref; atol=1e-8) && abs(tr(ρs) - 1) < 1e-12 && norm(ρs - ρs') < 1e-12
    end
end

# Per-child tables are not the dressed tables. On a node with one child they are the same table. On two children
# without coupling the per-child jump tables and the dressed table that lifts them, R_d[(l, i₂), (s, i₂)] = R₁[l, s]
# for every spectator state, give the same populations, but a coherence of the spectator is carried along by the bare
# table and lost by the dressed one.
@testset "bare tables against dressed tables" begin
    sc = materialize(Node([_tleaf(1, lowest(5))]; solver=Dense(), keep=lowest(5)), load_spec(fixture("transmon.json")), (E_J=30.0, E_C=1.2, n_g=0.25))
    V = eigenvectors(sc); R = _randR(5, 1); g = _randg(5, 1); ρ = _herm(5; seed=7)
    for frame in (:lab, :interaction)
        wb = reshape(_rhs(first(drive_liouvillian(sc, [_n(1) => F0]; basis=:bare, jumps=[1 => R], dephasing=[1 => g], frame)), vec(ρ), 0.7), 5, 5)
        wd = reshape(_rhs(first(drive_liouvillian(sc, [_n(1) => F0]; n=5, jumps=R, dephasing=g, frame)), vec(V' * ρ * V), 0.7), 5, 5)
        @test norm(V' * wb * V - wd) <= 1e-12 * norm(wd)
    end
    unc = materialize(top(ChargeBasis(15)), spec, two_transmons_params(g=0.0))
    Vu = eigenvectors(unc); R1 = _ladder(6); R2 = _ladder(6; dn=0.03, up=0.001); Rd = zeros(36, 36); LI = LinearIndices((6, 6))
    for i2 in 1:6, l in 1:6, s in 1:6
        l == s && continue
        Rd[dressed_index(unc, (l, i2)), dressed_index(unc, (s, i2))] += R1[l, s]
        Rd[dressed_index(unc, (i2, l)), dressed_index(unc, (i2, s))] += R2[l, s]
    end
    kw = (; reltol=1e-11, abstol=1e-13, progress_bar=Val(false)); T = 20.0
    Lb, fb = drive_liouvillian(unc, Pair[]; basis=:bare, jumps=[1 => R1, 2 => R2])
    Ld, fd = drive_liouvillian(unc, Pair[]; n=36, jumps=Rd)
    ψ = zeros(ComplexF64, 36); ψ[LI[3, 1]] = ψ[LI[3, 2]] = 1 / √2; ρ0 = ψ * ψ'
    ρb = Vu' * to_lab(fb, mesolve(Lb, Qobj(ρ0; dims=36), [0.0, T]; kw...).states[end], T).data * Vu
    ρd = to_lab(fd, mesolve(Ld, Qobj(Vu' * ρ0 * Vu; dims=36), [0.0, T]; kw...).states[end], T).data
    @test isapprox(real(diag(ρb)), real(diag(ρd)); atol=1e-9) && norm(ρb - ρd) > 0.1      # populations agree, coherences do not
end

# ---- the device type of `on`, a real output vector, and `to_lab` of a Hermitian density (A, B, C)

# A. `on` is a device type given without element type or dimension. A type with either fixed is refused by every
# builder that takes `on`, with one message, and the forms that work are taken.
@testset "on, a device type without element type or dimension, in every builder" begin
    sys, nm, ch = _gnode([3, 4]); dr = [_gx(nm[1]) => F0, _gy(nm[2]) => _F2]
    msg(g) = try g(); "ACCEPTED" catch e; sprint(showerror, e) end
    builders = Any[on -> qt_hamiltonian(sys; basis=:bare, on), on -> qt_operator(sys, _gx(nm[1]); basis=:bare, on),
                   on -> qt_ket(sys, (1, 2); basis=:bare, on), on -> qt_ket(sys, [(1, 2), (3, 1)]; basis=:bare, on),
                   on -> drive_hamiltonian(sys, dr; basis=:bare, on),
                   on -> drive_hamiltonian(sys, dr; basis=:bare, frame=:interaction, on),
                   on -> drive_liouvillian(sys, dr; basis=:bare, on), on -> drive_liouvillian(sys, dr; basis=:bare, frame=:lab, on),
                   on -> drive_liouvillian(sys, dr; basis=:bare, on, kernels=:fast), on -> drive_liouvillian(sys, dr; on),
                   on -> drive_liouvillian(sys, dr; on, frame=:lab)]
    bad = Any[Vector, Array{ComplexF64}, :gpu]
    good = Any[Array]
    if CuArray in _DEVICES
        append!(bad, Any[CuArray{Float64}, CuArray{Float32}, CuArray{ComplexF64}, CuArray{ComplexF32}, CuVector, CuArray{Float64,1},
                         CuArray{T,1} where T, CuArray{T,2} where T, CuArray{Int}])
        append!(good, Any[CuArray, CuArray{T,N,CUDA.DeviceMemory} where {T,N}, CuArray{T,N,CUDA.UnifiedMemory} where {T,N}])
    end
    for b in builders
        for on in bad
            m = msg(() -> b(on))
            @test startswith(m, "ArgumentError: on must be Array for the host or a device array type") &&
                  occursin("given without element type or dimension", m)
        end
        @test all(on -> msg(() -> b(on)) == "ACCEPTED", good)
    end
    if CuArray in _DEVICES                                  # a form taken gives the bits of on=CuArray
        v = CuArray(vec(_herm(12; seed=7)))
        w = Array(_rhs(first(drive_liouvillian(sys, dr; basis=:bare, on=CuArray)), v, 0.7))
        for on in good[2:end]
            @test Array(_rhs(first(drive_liouvillian(sys, dr; basis=:bare, on)), v, 0.7)) == w
        end
    end
end

# B. Every object writes complex output, so a real output vector is refused with an ArgumentError before any kernel
# runs. A real input and a ComplexF32 output are taken, and the object gives the same bits afterwards. A static real
# operator on the host applied to a real vector may write a real output.
@testset "a real output vector is refused before any kernel runs" begin
    sys, nm, ch = _gnode([3, 4]); dr = [_gx(nm[1]) => F0, _gy(nm[2]) => _F2]
    kwb = (; c_ops=Any[2 => _seeded_cop(4, 3; s=0.3)], jumps=[1 => _randR(3, 1)])
    kwd = (; c_ops=Any[0.1 * randn(MersenneTwister(2), ComplexF64, 12, 12)], jumps=_randR(12, 1))
    for on in _DEVICES
        objs = Any[(qt_hamiltonian(sys; basis=:bare, on).data, 12, on), (qt_operator(sys, _gy(nm[2]); basis=:bare, on).data, 12, on),
                   (first(drive_hamiltonian(sys, dr; basis=:bare, on)).data, 12, on),
                   (first(drive_hamiltonian(sys, dr; basis=:bare, frame=:interaction, on)).data, 12, on)]
        on === Array && push!(objs, (first(drive_hamiltonian(sys, dr; frame=:interaction)).data, 12, Array))   # DressedInteraction
        for frame in (:lab, :interaction)
            for kern in (:reference, :fast), kw in ((;), kwb)
                push!(objs, (first(drive_liouvillian(sys, dr; basis=:bare, frame, on, kernels=kern, kw...)).data, 144, on))
            end
            for kw in ((;), kwd)
                push!(objs, (first(drive_liouvillian(sys, dr; frame, on, kw...)).data, 144, on))
            end
        end
        for (A, n, dev) in objs
            SciMLOperators = QuantumToolbox.SciMLOperators
            A isa SciMLOperators.AbstractSciMLOperator && SciMLOperators.isconstant(A) || SciMLOperators.update_coefficients!(A, nothing, P0, 0.7)
            vc = dev(randn(MersenneTwister(5), ComplexF64, n)); vr = dev(randn(MersenneTwister(6), n))
            w0 = Array(mul!(dev(zeros(ComplexF64, n)), A, vc))
            for v in (vc, vr), T in (Float64, Float32)
                e = try mul!(dev(zeros(T, n)), A, v); nothing catch err; err end
                if dev === Array && v === vr && A isa QTExt.KronFreeSciMLOperator && A.op isa QTExt.KronFreeApply && eltype(A.op.H) <: Real
                    @test e === nothing                      # a static real operator, real in and out on the host
                else
                    @test e isa ArgumentError && occursin("the output has element type $T", e.msg) && occursin("must be complex", e.msg)
                end
            end
            @test Array(mul!(dev(zeros(ComplexF64, n)), A, vc)) == w0
            wr = Array(mul!(dev(zeros(ComplexF64, n)), A, vr)); wc = Array(mul!(dev(zeros(ComplexF64, n)), A, dev(ComplexF64.(Array(vr)))))
            @test norm(wr - wc) <= 1e-14 * norm(wc)
            @test norm(Array(mul!(dev(zeros(ComplexF32, n)), A, vc)) - w0) <= 1e-6 * norm(w0)
        end
    end
    # the static real operator writes the real part of its complex output
    Hq = qt_hamiltonian(sys; basis=:bare).data; vr = randn(MersenneTwister(6), 12)
    @test mul!(zeros(12), Hq, vr) == real(mul!(zeros(ComplexF64, 12), Hq, vr))
end

# C. `to_lab` of a Hermitian density is Hermitian to the bit on the host, since both sides take conjugate phases formed
# alike. It agrees with the earlier association to 1e-15, the ket path is unchanged, and a solve in the interaction
# frame started from to_lab(frame, ρ, −t0) stays Hermitian to the bit. On the device the broadcast's complex products
# are contracted to fused multiply-adds, so the phases of (i, j) and (j, i) are not exact conjugates and the result is
# Hermitian to rounding (about 2e-17), which is accepted as documented and not symmetrised.
@testset "to_lab keeps a density Hermitian to the bit" begin
    sys, nm, ch = _gnode([3, 4]); dr = [_gx(nm[1]) => F0, _gy(nm[2]) => _F2]
    ρ = _herm(12; seed=7); ψ = randn(MersenneTwister(3), ComplexF64, 12); B = randn(MersenneTwister(4), ComplexF64, 12, 3)
    for basis in (:bare, :dressed), on in _DEVICES
        fr = last(drive_liouvillian(sys, dr; basis, on))
        frk = last(drive_hamiltonian(sys, dr; basis, frame=:interaction, (basis === :bare ? (; on) : (;))...))
        for t in (0.7, -0.7, 3.3e6, -4.4e5)
            R = Array(to_lab(fr, Qobj(on(ρ); dims=12), t).data)
            old = cis.(-fr.ω .* t) .* ρ .* transpose(cis.(fr.ω .* t))
            @test norm(R - old) <= 1e-15 * norm(old)
            on === Array && @test R == R'                   # the device is Hermitian to rounding by decision (Eli, 2026-12-16)
            @test norm(R - R') <= 1e-15 * norm(R)
            w = on(frk.ω)                                   # the ket path, as before
            @test Array(to_lab(frk, on(ψ), t)) == Array(cis.(-w .* t) .* on(ψ))
            @test Array(to_lab(frk, on(B), t; density=false)) == Array(cis.(-w .* t) .* on(B))
        end
    end
    p = [0.05, 1.3]; f1 = (p, t) -> p[1] * cos(p[2] * t); f2 = (p, t) -> p[1] * 0.4 * sin(t) + 0.01
    for on in _DEVICES, kern in (:reference, :fast), t0 in (2.5, -1.5)
        L, fr = drive_liouvillian(sys, [_gx(nm[1]) => f1, _gy(nm[2]) => f2]; basis=:bare, on, kernels=kern, c_ops=Any[2 => _seeded_cop(4, 3; s=0.3)])
        ρ0 = to_lab(fr, Qobj(on(ρ); dims=12), -t0)
        sol = mesolve(L, ρ0, [t0, t0 + 1.0]; params=p, reltol=1e-10, abstol=1e-12, progress_bar=Val(false))
        X0 = Array(ρ0.data); X = Array(sol.states[end].data)
        if on === Array
            @test X0 == X0' && X == X'
        else                                                # Hermitian to rounding on the device, by decision
            @test norm(X0 - X0') <= 1e-15 * norm(X0) && norm(X - X') <= 1e-15 * norm(X)
        end
    end
end

# drive_liouvillian in the bare basis without noise: the von Neumann equation on the node's product basis, applied
# matrix free, in the lab frame and in the frame of the individual subsystems. Uses SYSTEMS, P0, F0, drive_of, _extra,
# dense_operator, errmsg from test_quantumtoolbox.jl and test_density from test_liouvillian.jl.
using SparseArrays

const TL_BARE = [0.0, 0.15, 0.3]
_bare_me(L, ρ0, tl=TL_BARE) =
    mesolve(L, ρ0, tl; reltol=1e-11, abstol=1e-13, progress_bar=Val(false)).states[end]

# The explicit lab Hamiltonian 2π [H0 − E₀ + Σ_k f_k(t) O_k] of `node`'s product basis, as a QobjEvo for mesolve.
# Its matrices are stored sparse, which makes QuantumToolbox's superoperator sparse and the reference solve fast.
function dense_bare_hamiltonian(sys, drives, node=sys.root.node)
    N = prod(materialized(sys, node).dims)
    H0 = 2π * (sparse(Matrix{ComplexF64}(sparse(KronFreeCircuits._on_storage(operator(sys, node), Array)))) -
               energies(sys, node)[1] * I)
    terms = [(Qobj(sparse(2π * dense_operator(port_operator(sys, k, node))); dims=N), f) for (k, f) in drives]
    return QobjEvo((Qobj(H0; dims=N), terms...))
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

# One application at t ≠ 0 against the dense Liouvillian, so that operator error is seen apart from solver error
@testset "bare drive_liouvillian applied once ($kind)" for (kind, sys) in SYSTEMS
    drives = [_BARE_DRIVES(sys)..., [(:phi_1, nport()), (:phi_2, nport())] => (p, t) -> 0.03 * cos(t)]   # a joint port
    Hd = dense_bare_hamiltonian(sys, drives)
    t = 0.7; N = 36
    Lref = Matrix(liouvillian(Hd(P0, t)).data)
    ρ = test_density(N; seed=5).data
    v = vec(ρ); w = similar(v)
    Ll, _ = drive_liouvillian(sys, drives; basis=:bare, frame=:lab)
    Ll.data(w, v, v, P0, t)
    @test isapprox(w, Lref * v; rtol=1e-12)
    w5 = randn(ComplexF64, N^2); w0 = copy(w5)
    Ll.data(w5, v, v, P0, t, 2.0, -0.5)
    @test isapprox(w5, 2 * (Lref * v) - 0.5 * w0; rtol=1e-12)

    Li, fr = drive_liouvillian(sys, drives; basis=:bare)
    Ω = fr.ω; D = cis.(Ω .* t)
    ρI = D .* ρ .* D'                                                                   # ρ_I = D ρ D†
    vI = vec(ρI)
    Li.data(w, vI, vI, P0, t)
    ref = D .* reshape(Lref * v, N, N) .* D' + im * (Ω .* ρI - ρI .* transpose(Ω))       # d/dt of D ρ D†
    @test isapprox(reshape(w, N, N), ref; rtol=1e-12)
    w5 = randn(ComplexF64, N^2); w0 = copy(w5)
    Li.data(w5, vI, vI, P0, t, 0.5im, 2.0)
    @test isapprox(w5, 0.5im * vec(ref) + 2 * w0; rtol=1e-12)

    # a call allocates nothing beyond what the block applies of the operators allocate themselves
    A = Li.data.op
    @test A isa QTExt.BareLiouvillian
    blockapply(O) = eltype(O) <: Real ? mul!(A.yr, O, A.xr) : mul!(A.yc, O, A.ρr)
    applies() = (blockapply(A.H0); foreach(blockapply, A.ops))
    applies(); Ll.data(w, v, v, P0, t); Li.data(w, vI, vI, P0, t)
    inner = @allocated applies()
    @test (@allocated Ll.data(w, v, v, P0, t)) <= inner + 1024
    @test (@allocated Li.data(w, vI, vI, P0, t)) <= inner + 1024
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
    for kw in ((c_ops=[zeros(36, 36)],), (jumps=zeros(6, 6),), (dephasing=zeros(6),))
        msg = errmsg(() -> drive_liouvillian(sys, drives; basis=:bare, kw...))
        @test msg isa String && occursin("not available yet", msg) && occursin(string(only(keys(kw))), msg)
    end
    @test occursin("bogus", errmsg(() -> drive_liouvillian(sys, drives; basis=:bare, frame=:bogus)))
    @test_throws ArgumentError("basis must be :dressed or :bare, got :free") drive_liouvillian(sys, drives; basis=:free)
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

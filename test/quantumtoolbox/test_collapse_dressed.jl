# drive_liouvillian with general collapse operators in the dressed basis, against QuantumToolbox's own mesolve.
# Uses SYSTEMS, P0, drive_of, errmsg from test_quantumtoolbox.jl and test_rates, collapse_ops, test_density, me, TL_ME
# from test_liouvillian.jl.

# `count` dense complex non-Hermitian n×n matrices of operator norm 0.05, from a fixed formula (no RNG dependency).
function dense_cops(n; count=3, seed=11)
    return map(1:count) do k
        C = [cis(0.37 * i * j + 1.3 * k * i - 0.4 * j + seed) * (0.3 + abs(sin(0.9i + 1.7j * k + seed))) for i in 1:n, j in 1:n]
        0.05 * C / opnorm(C)
    end
end

collapse_drives(sys) = [(:phi_1, nport()) => drive_of(sys), (:phi_2, nport()) => (p, t) -> 0.02 * sin(3t)]
qobjs(Cs, n) = [Qobj(C; dims=n) for C in Cs]
final(L, fr, ρ0) = to_lab(fr, me(L, ρ0), TL_ME[end])

# The interaction frame is a different ODE from QuantumToolbox's lab-frame reference, and at `me`'s tolerances the two
# solutions differ by about 1.5e-8 (the table path alike). These comparisons with the reference solve both tighter, which
# leaves about 2e-10.
me_tight(L, ρ0; c_ops=nothing) =
    mesolve(L, ρ0, TL_ME, c_ops; reltol=1e-12, abstol=1e-14, progress_bar=Val(false)).states[end]
final_tight(L, fr, ρ0) = to_lab(fr, me_tight(L, ρ0), TL_ME[end])

@testset "c_ops against QuantumToolbox with explicit collapse operators ($kind)" for (kind, sys) in SYSTEMS
    n = 10
    drives = collapse_drives(sys)
    Cs = dense_cops(n)
    @test all(C -> !ishermitian(C) && eltype(C) <: Complex, Cs)
    ρ0 = test_density(n)
    H, _ = drive_hamiltonian(sys, drives; n)
    ref = me_tight(H, ρ0; c_ops=qobjs(Cs, n))
    for frame in (:lab, :interaction)
        L, fr = drive_liouvillian(sys, drives; c_ops=Cs, n, frame)
        @test isapprox(final_tight(L, fr, ρ0).data, ref.data; atol=1e-8)
    end

    # one RHS at a fixed t against QuantumToolbox's Liouvillian, with the five-argument form, both frames
    t = 0.7
    Lref = liouvillian(H(P0, t), qobjs(Cs, n)).data
    v = vec(ρ0.data)
    Ll, _ = drive_liouvillian(sys, drives; c_ops=Cs, n, frame=:lab)
    w = randn(ComplexF64, n^2); w0 = copy(w)
    Ll.data(w, v, v, P0, t, 2.0, -0.5)
    @test w ≈ 2 * (Lref * v) - 0.5 * w0
    Li, fri = drive_liouvillian(sys, drives; c_ops=Cs, n)
    Ω = fri.ω; ρm = ρ0.data
    D = cis.(Ω .* t)                                                                   # ρ_I = D ρ D†
    vI = vec(D .* ρm .* D'); Li.data(w, vI, vI, P0, t)
    noH0 = reshape(Lref * v, n, n) + im * (Ω .* ρm - ρm .* transpose(Ω))                # H_I leaves out H0
    @test reshape(w, n, n) ≈ D .* noH0 .* D'
end

@testset "c_ops general equals tables ($kind)" for (kind, sys) in SYSTEMS
    n = 10
    drives = collapse_drives(sys)
    R, g = test_rates(n)
    ρ0 = test_density(n)
    for frame in (:lab, :interaction)
        Lt, frt = drive_liouvillian(sys, drives; jumps=R, dephasing=g, n, frame)
        Lc, frc = drive_liouvillian(sys, drives; c_ops=[C.data for C in collapse_ops(R, g)], n, frame)
        @test isapprox(final(Lc, frc, ρ0).data, final(Lt, frt, ρ0).data; atol=1e-9)
    end
end

@testset "c_ops inputs add ($kind)" for (kind, sys) in SYSTEMS
    n = 10
    drives = collapse_drives(sys)
    R, g = test_rates(n)
    Cs = dense_cops(n)
    ρ0 = test_density(n)
    H, _ = drive_hamiltonian(sys, drives; n)
    ref = me_tight(H, ρ0; c_ops=vcat(qobjs(Cs, n), collapse_ops(R, g)))
    for frame in (:lab, :interaction)
        L, fr = drive_liouvillian(sys, drives; c_ops=Cs, jumps=R, dephasing=g, n, frame)
        @test isapprox(final_tight(L, fr, ρ0).data, ref.data; atol=1e-8)
    end
end

@testset "c_ops accepts Qobj and matrices, empty is no noise ($kind)" for (kind, sys) in SYSTEMS
    n = 10
    drives = collapse_drives(sys)
    R, g = test_rates(n)
    Cs = dense_cops(n)
    ρ0 = test_density(n)
    for frame in (:lab, :interaction)
        Lm, frm = drive_liouvillian(sys, drives; c_ops=Cs, n, frame)
        Lq, frq = drive_liouvillian(sys, drives; c_ops=qobjs(Cs, n), n, frame)
        Lx, frx = drive_liouvillian(sys, drives; c_ops=Any[Cs[1], Qobj(Cs[2]; dims=n), Cs[3]], n, frame)   # mixed
        ρm = final(Lm, frm, ρ0).data
        @test final(Lq, frq, ρ0).data == ρm
        @test final(Lx, frx, ρ0).data == ρm

        # an empty collection is today's table-only operator, the same type and the same solution
        L0, fr0 = drive_liouvillian(sys, drives; jumps=R, dephasing=g, n, frame)
        for empty in ([], Matrix{ComplexF64}[], QuantumObject[], ())
            Le, fre = drive_liouvillian(sys, drives; c_ops=empty, jumps=R, dephasing=g, n, frame)
            @test typeof(Le.data) == typeof(L0.data)
            @test final(Le, fre, ρ0).data == final(L0, fr0, ρ0).data
        end
    end
end

@testset "c_ops trace ($kind)" for (kind, sys) in SYSTEMS
    n = 10
    drives = collapse_drives(sys)
    R, g = test_rates(n)
    ρ0 = test_density(n)
    for frame in (:lab, :interaction)
        L, fr = drive_liouvillian(sys, drives; c_ops=dense_cops(n), jumps=R, dephasing=g, n, frame)
        ρ = final(L, fr, ρ0).data
        @test abs(tr(ρ) - 1) < 1e-12
    end
end

@testset "c_ops argument checks" begin
    sys = SYSTEMS[1][2]
    drives = collapse_drives(sys)
    n = 10
    for bad in ([zeros(ComplexF64, 9, 9)], [zeros(ComplexF64, 10, 9)], [Qobj(zeros(ComplexF64, 9, 9))],
                [qt_ket(sys, (1, 1); n)], [0.1], zeros(ComplexF64, 10, 10), Qobj(zeros(ComplexF64, 10, 10)))
        e = try drive_liouvillian(sys, drives; c_ops=bad, n); nothing catch err; err end
        @test e isa ArgumentError && occursin("c_ops", e.msg)
    end
    @test occursin("c_ops[2]", errmsg(() -> drive_liouvillian(sys, drives; c_ops=[zeros(10, 10), zeros(9, 9)], n)))
    @test occursin("dressed basis", errmsg(() -> drive_liouvillian(sys, drives; basis=:bare, n)))
    @test_throws ArgumentError("basis must be :dressed or :bare, got :free") drive_liouvillian(sys, drives; basis=:free, n)
end

@testset "c_ops on the GPU ($kind)" for (kind, sys) in SYSTEMS
    if !CUDA.functional()
        @test_skip "no functional CUDA device"
    else
        n = 10
        R, g = test_rates(n)
        drives = collapse_drives(sys)
        Cs = dense_cops(n)
        ρ0 = test_density(n)
        ρg0 = Qobj(CuArray(ρ0.data); dims=n)
        for frame in (:lab, :interaction)
            Lc, frc = drive_liouvillian(sys, drives; c_ops=Cs, jumps=R, dephasing=g, n, frame)
            Lg, frg = drive_liouvillian(sys, drives; c_ops=Cs, jumps=R, dephasing=g, n, frame, on=CuArray)
            # to t = 1 as the table GPU test, a device step costs launches, not flops, at n = 10
            ρc = to_lab(frc, mesolve(Lc, ρ0, [0.0, 1.0]; reltol=1e-10, abstol=1e-12, progress_bar=Val(false)).states[end], 1.0)
            ρg = to_lab(frg, mesolve(Lg, ρg0, [0.0, 1.0]; reltol=1e-10, abstol=1e-12, progress_bar=Val(false)).states[end], 1.0)
            @test ρg.data isa CuArray
            @test isapprox(Array(ρg.data), ρc.data; atol=1e-8)
        end
    end
end

# ---- coverage added after the adversarial review of task 1 (GAP 1 to 9, NOTE 1 and 4)


# One right-hand side of `L` at time `t` for the density `ρ` (a matrix, in the frame of `L`), in place.
rhs(L, ρ, t) = (v = vec(copy(ρ)); w = similar(v); L.data(w, v, v, P0, t); reshape(w, size(ρ)))
# The same from QuantumToolbox's dense Liouvillian of `H(t)` and `cq`, in the lab frame (`fr.ω === nothing`) or in the
# interaction picture of `fr`, where the input is ρ_I = D ρ D† and H_I leaves out H0.
function rhs_ref(H, cq, fr, ρ, t)
    n = size(ρ, 1)
    Lref = liouvillian(H(P0, t), cq).data
    fr.ω === nothing && return reshape(Lref * vec(ρ), n, n)
    Ω = fr.ω; D = cis.(Ω .* t)
    ρl = conj.(D) .* ρ .* transpose(D)
    return D .* (reshape(Lref * vec(ρl), n, n) + im * (Ω .* ρl - ρl .* transpose(Ω))) .* D'
end
# A Hermitian matrix that is not a state (no unit trace, indefinite), from a fixed formula.
hermitian_input(n; seed=1) = (A = [cis(0.9i * j + seed) * (1 + mod(3i + j + seed, 5)) for i in 1:n, j in 1:n]; (A + A') / 2)

@testset "c_ops element types and containers ($kind)" for (kind, sys) in SYSTEMS
    n = 10
    drives = collapse_drives(sys)
    Cs = dense_cops(n)
    H, _ = drive_hamiltonian(sys, drives; n)
    low = diagm(1 => sqrt.(0.01 .* (1:n-1)))                      # real, nilpotent
    shift = [i == j + 1 ? 1 : 0 for i in 1:n, j in 1:n]           # Int
    herm = (Cs[1] + Cs[1]') / 2
    # (what is given, the same operators as dense complex matrices)
    cases = [(sparse(low), low), (Diagonal(collect(0.01:0.01:0.1)), Matrix(Diagonal(collect(0.01:0.01:0.1)))),
             (Cs[1]', Matrix(Cs[1]')), (transpose(Cs[2]), Matrix(transpose(Cs[2]))), (shift, float.(shift)),
             (Float32.(real.(Cs[1])), Float64.(Float32.(real.(Cs[1])))), (Hermitian(herm), herm),
             (im * real.(Cs[3]), im * real.(Cs[3])), (1e3 * Cs[1], 1e3 * Cs[1]), (1e-8 * Cs[1], 1e-8 * Cs[1]),
             (view(dense_cops(12)[1], 2:11, 3:12), dense_cops(12)[1][2:11, 3:12]), (Qobj(sparse(low); dims=n), low),
             (Qobj(Cs[2]; dims=(2, 5)), Cs[2]), (0.1 * destroy(n), 0.1 * Matrix(destroy(n).data))]
    ρ = hermitian_input(n); t = 0.7
    for frame in (:lab, :interaction), (given, dense) in cases
        L, fr = drive_liouvillian(sys, drives; c_ops=[given], n, frame)
        @test rhs(L, ρ, t) ≈ rhs_ref(H, qobjs([dense], n), fr, ρ, t) rtol = 1e-10
    end
    # a tuple, a generator and a mixed Vector{Any} are collections like a vector
    for frame in (:lab, :interaction)
        Lv, fr = drive_liouvillian(sys, drives; c_ops=Cs, n, frame)
        want = rhs(Lv, ρ, t)
        @test want ≈ rhs_ref(H, qobjs(Cs, n), fr, ρ, t) rtol = 1e-10
        for coll in ((Cs[1], Cs[2], Cs[3]), (C for C in Cs), Any[sparse(Cs[1]), Qobj(Cs[2]; dims=n), Cs[3]])
            @test rhs(first(drive_liouvillian(sys, drives; c_ops=coll, n, frame)), ρ, t) ≈ want rtol = 1e-13
        end
        # the identity and the zero matrix add nothing
        L0, _ = drive_liouvillian(sys, drives; n, frame)
        for C in (Matrix{ComplexF64}(I, n, n), zeros(n, n), 3.0 * I(n))
            @test rhs(first(drive_liouvillian(sys, drives; c_ops=[C], n, frame)), ρ, t) ≈ rhs(L0, ρ, t) rtol = 1e-13
        end
    end
end

@testset "c_ops for small n, all kept states, a child node, no drives ($kind)" for (kind, sys) in SYSTEMS
    t = 0.7
    for frame in (:lab, :interaction)
        # n = 2 and n = 3 take LinearAlgebra's fixed-size products, n = 36 is every kept state (n = nothing)
        for n in (2, 3, 4, nothing)
            m = n === nothing ? 36 : n
            drives = collapse_drives(sys)
            Cs = dense_cops(m); R, g = test_rates(m)
            H, _ = drive_hamiltonian(sys, drives; n)
            L, fr = drive_liouvillian(sys, drives; c_ops=Cs, jumps=R, dephasing=g, n, frame)
            ρ = hermitian_input(m)
            @test rhs(L, ρ, t) ≈ rhs_ref(H, vcat(qobjs(Cs, m), collapse_ops(R, g)), fr, ρ, t) rtol = 1e-10
        end
        # one state: nothing can happen
        L1, _ = drive_liouvillian(sys, [(:phi_1, nport()) => F0]; c_ops=[fill(0.3 + 0.2im, 1, 1)], n=1, frame)
        @test abs(only(rhs(L1, fill(1.0 + 0im, 1, 1), t))) < 1e-15
        # no drives at all
        n = 10; Cs = dense_cops(n)
        E = energies(sys)
        H0 = QobjEvo(Qobj(2π * Diagonal(ComplexF64.(E[1:n] .- E[1])); dims=n))
        Ln, frn = drive_liouvillian(sys, []; c_ops=Cs, n, frame)
        @test rhs(Ln, hermitian_input(n), t) ≈ rhs_ref(H0, qobjs(Cs, n), frn, hermitian_input(n), t) rtol = 1e-10
        # a child node
        node = sys.root.node.children[1]
        for n in (2, 6)
            Cs = dense_cops(n); R, g = test_rates(n; seed=2)
            Hc, _ = drive_hamiltonian(sys, [(:phi_1, nport()) => F0], node; n)
            Lc, frc = drive_liouvillian(sys, [(:phi_1, nport()) => F0], node; c_ops=Cs, jumps=R, dephasing=g, n, frame)
            @test rhs(Lc, hermitian_input(n), t) ≈
                  rhs_ref(Hc, vcat(qobjs(Cs, n), collapse_ops(R, g)), frc, hermitian_input(n), t) rtol = 1e-10
        end
    end
end

@testset "c_ops application: five arguments, no state between calls, aliasing ($kind)" for (kind, sys) in SYSTEMS
    n = 10
    drives = collapse_drives(sys)
    Cs = dense_cops(n); R, g = test_rates(n)
    H, _ = drive_hamiltonian(sys, drives; n)
    cq = vcat(qobjs(Cs, n), collapse_ops(R, g))
    ρ1 = hermitian_input(n); ρ2 = hermitian_input(n; seed=4)
    for frame in (:lab, :interaction)
        L, fr = drive_liouvillian(sys, drives; c_ops=Cs, jumps=R, dephasing=g, n, frame)
        F = L.data
        for t in (0.7, -3.1, 137.3)
            want = vec(rhs_ref(H, cq, fr, ρ1, t))
            v = vec(copy(ρ1))
            @test vec(rhs(L, ρ1, t)) ≈ want rtol = 1e-10
            α = 0.3 - 1.7im; β = -0.4 + 0.9im                                  # complex α and β, both frames
            w = [cis(1.0k) for k in 1:n^2]; w0 = copy(w)
            F(w, v, v, P0, t, α, β)
            @test w ≈ α * want + β * w0 rtol = 1e-10
            @test F(v, v, P0, t) ≈ want rtol = 1e-10                           # out of place
            F(w, v, v, P0, t, 0.0, 1.0)                                        # α = 0 leaves w alone
            @test w ≈ α * want + β * w0 rtol = 1e-10
            @test v == vec(ρ1)                                                 # the input is not written
        end
        # no state is carried from one call to the next: other vectors, times, NaNs and a 5-arg call in between
        a = rhs(L, ρ1, 0.7)
        rhs(L, ρ2, 3.3); rhs(L, fill(NaN + NaN * im, n, n), 0.2)
        F(zeros(ComplexF64, n^2), vec(copy(ρ2)), vec(copy(ρ2)), P0, 1.1, 0.3im, 0.0)
        @test rhs(L, ρ1, 0.7) == a
        @test rhs(first(drive_liouvillian(sys, drives; c_ops=Cs, jumps=R, dephasing=g, n, frame)), ρ1, 0.7) == a
        # the output may be the input
        v = vec(copy(ρ1)); F(v, v, v, P0, 0.7)
        @test v == vec(a)
        # a Hermitian input gives a Hermitian, traceless right-hand side
        @test opnorm(a - a') <= 1e-15 * opnorm(a)
        @test abs(tr(a)) <= 1e-13 * opnorm(a)
    end
end

@testset "c_ops are copied at construction ($kind)" for (kind, sys) in SYSTEMS
    n = 10
    drives = collapse_drives(sys)
    Cm = dense_cops(n); Qm = qobjs(dense_cops(n), n)
    ρ = hermitian_input(n)
    Lm, _ = drive_liouvillian(sys, drives; c_ops=Cm, n)
    Lq, _ = drive_liouvillian(sys, drives; c_ops=Qm, n)
    am = rhs(Lm, ρ, 0.7); aq = rhs(Lq, ρ, 0.7)
    @test am == aq
    Cm[1] .= 7.0; Cm[2][3, 4] = NaN; empty!(Cm)                    # the caller's arrays change afterwards
    Qm[1].data .= 9.0
    @test rhs(Lm, ρ, 0.7) == am
    @test rhs(Lq, ρ, 0.7) == aq
end

@testset "c_ops with a start time t0 ≠ 0 ($kind)" for (kind, sys) in SYSTEMS
    n = 8
    drives = collapse_drives(sys)
    Cs = 4 .* dense_cops(n)                                        # norm 0.2, the state moves by O(1)
    R, g = test_rates(n)
    ρ0 = test_density(n)
    t0 = 2.3; tl = [t0, t0 + 1.5, t0 + 4.0]
    tight(L, ρ; c_ops=nothing) = mesolve(L, ρ, tl, c_ops; reltol=1e-12, abstol=1e-14, progress_bar=Val(false)).states
    H, _ = drive_hamiltonian(sys, drives; n)
    ref = tight(H, ρ0; c_ops=vcat(qobjs(Cs, n), collapse_ops(R, g)))
    @test norm(ref[end].data - ρ0.data) > 0.1
    Ll, _ = drive_liouvillian(sys, drives; c_ops=Cs, jumps=R, dephasing=g, n, frame=:lab)
    Li, fri = drive_liouvillian(sys, drives; c_ops=Cs, jumps=R, dephasing=g, n)
    sl = tight(Ll, ρ0)
    si = tight(Li, to_lab(fri, ρ0, -t0))                            # ρ_I(t0) = e^{iΩt0} ρ0 e^{−iΩt0}
    for k in 2:3
        @test isapprox(sl[k].data, ref[k].data; atol=1e-9)
        @test isapprox(to_lab(fri, si[k], tl[k]).data, ref[k].data; atol=1e-9)
    end
    @test tight(Li, to_lab(fri, ρ0, -t0))[end].data == si[end].data  # the same L again
end

@testset "c_ops keep a state a state over a long solve ($kind)" for (kind, sys) in SYSTEMS
    n = 6
    drives = collapse_drives(sys)
    low = Matrix{ComplexF64}(diagm(1 => sqrt.(0.5 .* (1:n-1))))
    Cl = [low, 6 * dense_cops(n)[1]]
    ψ = normalize(ComplexF64.(1:n)); ρ0 = Qobj(ψ * ψ'; dims=n)       # pure, so positivity starts at the edge
    tl = collect(range(0, 40; length=11))                           # long against the rates (up to 2.5/ns)
    for frame in (:lab, :interaction)
        L, _ = drive_liouvillian(sys, drives; c_ops=Cl, n, frame)
        ρs = mesolve(L, ρ0, tl; reltol=1e-9, abstol=1e-12, progress_bar=Val(false)).states
        @test maximum(abs(tr(ρ.data) - 1) for ρ in ρs) < 1e-11
        @test maximum(opnorm(ρ.data - ρ.data') for ρ in ρs) < 1e-13
        @test minimum(minimum(eigvals(Hermitian(ρ.data))) for ρ in ρs) > -1e-9
    end
    # a lowering operator alone empties everything into the lowest state
    L, _ = drive_liouvillian(sys, []; c_ops=[low], n)
    ρT = mesolve(L, ρ0, [0.0, 40.0]; reltol=1e-10, abstol=1e-13, progress_bar=Val(false)).states[end]
    @test abs(1 - real(ρT.data[1, 1])) < 1e-8
end

@testset "c_ops argument checks, more" begin
    sys = SYSTEMS[1][2]
    drives = collapse_drives(sys)
    n = 10
    Cs = dense_cops(n)
    bad = copy(Cs[2]); bad[2, 3] = NaN
    @test_throws ArgumentError("c_ops[2] has a non-finite entry") drive_liouvillian(sys, drives; c_ops=[Cs[1], bad], n)
    bad[2, 3] = Inf * im
    @test_throws ArgumentError("c_ops[1] has a non-finite entry") drive_liouvillian(sys, drives; c_ops=[bad], n)
    @test_throws ArgumentError("c_ops[1] must be 10×10 for n = 10 kept states, got (11, 11)") drive_liouvillian(sys, drives; c_ops=[zeros(11, 11)], n)
    @test_throws ArgumentError("c_ops[1] must be 36×36 for n = 36 kept states, got (10, 10)") drive_liouvillian(sys, drives; c_ops=Cs)
    # a superoperator of the right size (4×4 on two states) is still not an operator on four states
    @test occursin("c_ops[1] must be an Operator", errmsg(() -> drive_liouvillian(sys, drives; c_ops=[spre(sigmax())], n=4)))
    @test occursin("c_ops[1]", errmsg(() -> drive_liouvillian(sys, drives; c_ops=[Cs], n)))                    # nested
    @test occursin("c_ops[1]", errmsg(() -> drive_liouvillian(sys, drives; c_ops=[Cs[1] => 0.1], n)))           # op => rate
    @test occursin("c_ops[1]", errmsg(() -> drive_liouvillian(sys, drives; c_ops=[QobjEvo(Qobj(Cs[1]; dims=n))], n)))
    @test occursin("c_ops", errmsg(() -> drive_liouvillian(sys, drives; c_ops=sparse(Cs[1]), n)))               # unwrapped
    @test occursin("c_ops", errmsg(() -> drive_liouvillian(sys, drives; c_ops=[zeros(9, 9)], n, on=CuArray)))   # before the device
end

@testset "c_ops cost per call on the host ($kind)" for (kind, sys) in SYSTEMS
    n = 36                                                         # one n×n complex buffer is 20 kB
    drives = collapse_drives(sys)
    R, g = test_rates(n)
    v = vec(test_density(n).data); w = similar(v)
    apply!(F, w, v, t) = F(w, v, v, P0, t)
    for frame in (:lab, :interaction)
        bytes = map(((; jumps=R, dephasing=g), (; c_ops=dense_cops(n), jumps=R, dephasing=g),
                     (; c_ops=dense_cops(n; count=10), jumps=R, dephasing=g))) do kw
            F = first(drive_liouvillian(sys, drives; n, frame, kw...)).data
            apply!(F, w, v, 0.7)
            @min_allocated apply!(F, w, v, 0.7)
        end
        @test all(<(1024), bytes)                                   # no n×n temporary, with headroom
        @test bytes[3] == bytes[2]                                  # independent of the number of operators
    end
end

@testset "c_ops on the GPU, one right-hand side ($kind)" for (kind, sys) in SYSTEMS
    if !CUDA.functional()
        @test_skip "no functional CUDA device"
    else
        drives = collapse_drives(sys)
        for n in (2, 3, 10, 36), frame in (:lab, :interaction)
            Cs = dense_cops(n); R, g = test_rates(n)
            Lh, _ = drive_liouvillian(sys, drives; c_ops=Cs, jumps=R, dephasing=g, n, frame)
            givens = n == 10 ? (Cs, CuArray.(Cs), [Qobj(CuArray(C); dims=n) for C in Cs], sparse.(Cs),
                                Any[Cs[1], CuArray(Cs[2]), Qobj(Cs[3]; dims=n)]) : (Cs,)
            ρ = hermitian_input(n); v = vec(copy(ρ)); vg = CuArray(v)
            for given in givens
                Lg, _ = drive_liouvillian(sys, drives; c_ops=given, jumps=R, dephasing=g, n, frame, on=CuArray)
                for t in (0.7, -3.1)
                    wh = similar(v); Lh.data(wh, v, v, P0, t)
                    wg = similar(vg); Lg.data(wg, vg, vg, P0, t)
                    @test wg isa CuArray
                    @test Array(wg) ≈ wh rtol = 1e-12
                    α = 0.3 - 1.7im; β = -0.4 + 0.9im
                    w0 = [cis(1.0k) for k in 1:n^2]; w5 = copy(w0); w5g = CuArray(w0)
                    Lh.data(w5, v, v, P0, t, α, β); Lg.data(w5g, vg, vg, P0, t, α, β)
                    @test Array(w5g) ≈ w5 rtol = 1e-12
                    Lg.data(similar(vg), CuArray(vec(hermitian_input(n; seed=4))), vg, P0, 9.9)     # another call in between
                    wg2 = similar(vg); Lg.data(wg2, vg, vg, P0, t)
                    @test Array(wg2) == Array(wg)
                end
            end
            # device arrays as c_ops for a host operator
            if n == 10
                Lc, _ = drive_liouvillian(sys, drives; c_ops=CuArray.(Cs), jumps=R, dephasing=g, n, frame)
                wh = similar(v); Lh.data(wh, v, v, P0, 0.7); wc = similar(v); Lc.data(wc, v, v, P0, 0.7)
                @test wc == wh
            end
        end
    end
end

# NOTE 1. A port block that is tiny on the kept states is judged on the scale of the whole port, a truly
# non-Hermitian port is still rejected at every n
@testset "port Hermiticity on few kept states" begin
    sys = SYSTEMS[2][2]                                           # the periodic grid, where this block is 1.7e-6
    @test norm(qt_operator(sys, (:phi_2, nport()); n=1).data) < 1e-4
    for n in (1, 2)
        L, _ = drive_liouvillian(sys, [(:phi_2, nport()) => F0]; n)
        H, _ = drive_hamiltonian(sys, [(:phi_2, nport()) => F0]; n)
        ρ = hermitian_input(n)
        fr = Frame(2π .* (energies(sys)[1:n] .- energies(sys)[1]), true)
        @test isapprox(rhs(L, ρ, 0.7), rhs_ref(H, QuantumObject[], fr, ρ, 0.7); rtol=1e-10, atol=1e-14)   # n = 1 is 0
    end
    # the extra port of each system, exp2pin on the charge basis and expiphi on the grid, is not Hermitian. On one
    # state the grid's block is real to 5e-15 (a Hermitian 1×1 block, accepted before and after), the charge one is not.
    for ((kind, s), q) in zip(SYSTEMS, (exp2pin(0.1), expiphi(1))), n in (kind === :real ? (1, 4, 36) : (4, 36))
        @test occursin("Hermitian", errmsg(() -> drive_liouvillian(s, [(:phi_1, q) => F0]; n)))
    end
end

# NOTE 4. Anything that is not a collection of matrices or Qobjs is an ArgumentError naming c_ops
@testset "c_ops that are not collections of operators" begin
    sys = SYSTEMS[1][2]
    drives = collapse_drives(sys)
    n = 4
    for bad in (:relax, t -> zeros(n, n), 0.1, 1 + 2im, "", "abc", Dict(), Dict(1 => zeros(n, n)), zeros(n, n, 2),
                [fill("a", n, n)], [Matrix{Union{Missing,Float64}}(missing, n, n)], [zeros(n, n, 1)])
        e = try drive_liouvillian(sys, drives; c_ops=bad, n); nothing catch err; err end
        @test e isa ArgumentError && occursin("c_ops", e.msg)
    end
    L0, _ = drive_liouvillian(sys, drives; n)
    for none in (nothing, [], (), Matrix{ComplexF64}[], (C for C in Matrix{ComplexF64}[]))
        @test typeof(first(drive_liouvillian(sys, drives; c_ops=none, n)).data) == typeof(L0.data)
    end
end

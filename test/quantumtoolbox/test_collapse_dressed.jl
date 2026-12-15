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
    @test occursin("not available yet", errmsg(() -> drive_liouvillian(sys, drives; basis=:bare, n)))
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

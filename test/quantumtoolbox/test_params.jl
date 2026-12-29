# The solver's `params` reach the drive coefficients f_k(p, t) of every object of the extension, in both bases and
# both frames, on the host and the device, whatever their type, and the map solvers run. Uses SYSTEMS, P0, test_density
# and errmsg from the files before it.

using Random

struct _DriveParams
    a::Float64
    w::Float64
end
# The amplitude and the frequency from each kind of `params`, a map solver's tuple included
_aw(p::NamedTuple) = (p.a, p.w)
_aw(p::Union{AbstractVector,Tuple}) = (p[1], p[2])
_aw(p::_DriveParams) = (p.a, p.w)
const _FP = (p, t) -> ((a, w) = _aw(p); a * cos(w * t))                  # reads the parameters
_baked(a, w) = (p, t) -> a * cos(w * t)                                  # the same with the values in the closure
const _PARAMS = ((a=0.05, w=2.0), [0.05, 2.0], _DriveParams(0.05, 2.0))
const _TL_P = [0.0, 0.05]
_solve(Q, x0; kw...) =
    (issuper(Q) ? mesolve : sesolve)(Q, x0, _TL_P; reltol=1e-11, abstol=1e-13, progress_bar=Val(false), kw...).states[end].data

# Each entry point as a function of its drive coefficient, with a state it acts on (a ket, a block or vec(ρ))
function _param_cases(sys; on=Array)
    k1 = (:phi_1, nport()); k2 = (:phi_2, nport()); n = 36
    ψ = on(qt_ket(sys, (2, 1); basis=:bare).data + im * qt_ket(sys, (1, 2); basis=:bare).data)
    B = on([cis(0.3i + j) / (1 + (i + j) % 4) for i in 1:36, j in 1:3])
    ρ = on(vec(test_density(36).data))
    cases = Any[
        ("drive_hamiltonian bare lab", f -> first(drive_hamiltonian(sys, [k1 => f, k2 => F0]; basis=:bare, on)), ψ),
        ("drive_hamiltonian bare lab batch", f -> first(drive_hamiltonian(sys, [k1 => f]; basis=:bare, on, batch=true)), B),
        ("drive_hamiltonian bare interaction", f -> first(drive_hamiltonian(sys, [k1 => f]; basis=:bare, frame=:interaction, on)), ψ),
        ("drive_hamiltonian bare interaction batch",
         f -> first(drive_hamiltonian(sys, [k1 => f]; basis=:bare, frame=:interaction, on, batch=true)), B),
        ("drive_liouvillian bare lab", f -> first(drive_liouvillian(sys, [k1 => f, k2 => F0]; basis=:bare, frame=:lab, on)), ρ),
        ("drive_liouvillian bare interaction", f -> first(drive_liouvillian(sys, [k1 => f]; basis=:bare, on)), ρ)]
    on === Array && append!(cases, Any[
        ("drive_hamiltonian dressed lab", f -> first(drive_hamiltonian(sys, [k1 => f]; n)), ψ),
        ("drive_hamiltonian dressed interaction", f -> first(drive_hamiltonian(sys, [k1 => f]; n, frame=:interaction)), ψ),
        ("drive_liouvillian dressed lab", f -> first(drive_liouvillian(sys, [k1 => f]; n, frame=:lab)), ρ),
        ("drive_liouvillian dressed interaction", f -> first(drive_liouvillian(sys, [k1 => f, k2 => F0]; n)), ρ),
        ("drive_liouvillian dressed c_ops",
         f -> first(drive_liouvillian(sys, [k1 => f]; n, c_ops=[0.1 * diagm(1 => ones(35))])), ρ)])
    return cases
end

# One application with params of each type equals that of the closure with the values in it. This is the call the
# solver makes, update_coefficients! with its own `p` and then the product.
@testset "params reach the drive coefficients ($kind)" for (kind, sys) in SYSTEMS
    cases = Any[(Array, c) for c in _param_cases(sys)]                      # Any, so append! does not convert
    CUDA.functional() && append!(cases, [(CuArray, c) for c in _param_cases(sys; on=CuArray) if c[1] in
                                         ("drive_hamiltonian bare lab", "drive_hamiltonian bare interaction batch",
                                          "drive_liouvillian bare interaction")])
    for (on, (name, make, x)) in cases
        Q = make(_FP); R = make(_baked(0.05, 2.0))
        ref = similar(x, ComplexF64); R.data(ref, x, x, P0, 0.7)
        for p in _PARAMS
            w = similar(x, ComplexF64); Q.data(w, x, x, p, 0.7)
            @test Array(w) == Array(ref)
        end
    end
end

# The solvers pass params through, one solve per kind of object and of params
@testset "params in sesolve and mesolve" begin
    sys = SYSTEMS[1][2]; k1 = (:phi_1, nport())
    ψ = qt_ket(sys, (2, 1); basis=:bare); ρ = test_density(36)
    for (make, x0, p) in ((f -> first(drive_hamiltonian(sys, [k1 => f]; basis=:bare, frame=:interaction)), ψ, _PARAMS[1]),
                          (f -> first(drive_liouvillian(sys, [k1 => f]; basis=:bare, frame=:lab)), ρ, _PARAMS[3]),
                          (f -> first(drive_liouvillian(sys, [k1 => f]; n=36)), ρ, _PARAMS[2]))
        @test isapprox(_solve(make(_FP), x0; params=p), _solve(make(_baked(0.05, 2.0)), x0); atol=1e-10)
    end
    if CUDA.functional()
        L = drive_liouvillian(sys, [k1 => _FP]; basis=:bare, on=CuArray)[1]
        ρg = Qobj(CuArray(ρ.data); dims=36)
        @test isapprox(Array(_solve(L, ρg; params=_PARAMS[1])),
                       _solve(first(drive_liouvillian(sys, [k1 => _baked(0.05, 2.0)]; basis=:bare)), ρ); atol=1e-10)
    end
end

@testset "params with the static bare objects ($kind)" for (kind, sys) in SYSTEMS
    x = qt_ket(sys, (2, 1); basis=:bare).data; B = [cis(0.3i + j) for i in 1:36, j in 1:2]
    for (Q, y) in ((qt_hamiltonian(sys; basis=:bare), x), (qt_operator(sys, (:phi_1, nport()); basis=:bare), x),
                   (qt_hamiltonian(sys; basis=:bare, batch=true), B))
        ref = similar(y, ComplexF64); Q.data(ref, y, y, P0, 0.7)
        for p in _PARAMS
            w = similar(y, ComplexF64); Q.data(w, y, y, p, 0.7)
            @test w == ref
        end
    end
    kind === :real && @test isapprox(_solve(qt_hamiltonian(sys; basis=:bare), qt_ket(sys, (2, 1); basis=:bare); params=_PARAMS[3]),
                                     _solve(qt_hamiltonian(sys; basis=:bare), qt_ket(sys, (2, 1); basis=:bare)); atol=1e-12)
end

# sesolve_map and mesolve_map hand the operator a tuple of parameters, (a, w) here, or (NullParameters(),) without them
@testset "map solvers" begin
    sys = SYSTEMS[1][2]
    as = [0.05, 0.03]; ws = [2.0]
    k1 = (:phi_1, nport())
    ψs = [qt_ket(sys, (2, 1); basis=:bare), qt_ket(sys, (1, 2); basis=:bare)]
    ρs = [test_density(36; seed=s) for s in 1:2]
    kw = (; reltol=1e-11, abstol=1e-13, progress_bar=Val(false))
    for (map_solve, make, x0s) in (
            (sesolve_map, f -> first(drive_hamiltonian(sys, [k1 => f]; basis=:bare)), ψs),
            (mesolve_map, f -> first(drive_liouvillian(sys, [k1 => f]; basis=:bare)), ρs),
            (mesolve_map, f -> first(drive_liouvillian(sys, [k1 => f]; n=36, frame=:lab)), ρs))
        sols = map_solve(make(_FP), x0s, _TL_P; params=(as, ws), kw...)
        @test size(sols) == (2, 2, 1)
        for i in 1:2, j in 1:2
            @test isapprox(sols[i, j, 1].states[end].data, _solve(make(_baked(as[j], ws[1])), x0s[i]); atol=1e-10)
        end
        nop = map_solve(make(_baked(0.05, 2.0)), x0s, _TL_P; kw...)                 # no parameters at all
        @test all(isapprox(nop[i].states[end].data, _solve(make(_baked(0.05, 2.0)), x0s[i]); atol=1e-10) for i in 1:2)
    end
end

# ---- the operator objects under every way SciMLOperators and QuantumToolbox call them
const _SMO = QuantumToolbox.SciMLOperators
# The bare cases that also run on the device, as in "params reach the drive coefficients"
_device_cases(sys) = CUDA.functional() ? Any[(CuArray, c) for c in _param_cases(sys; on=CuArray) if c[1] in
    ("drive_hamiltonian bare lab", "drive_hamiltonian bare interaction batch", "drive_liouvillian bare interaction")] : Any[]
_all_cases(sys) = vcat(Any[(Array, c) for c in _param_cases(sys)], _device_cases(sys))
# The product of the object with the values (a, w) in its coefficient, at t
_ref_at(make, x, a, w, t) = (r = similar(x, ComplexF64); make(_baked(a, w)).data(r, x, x, P0, t); r)

# The out-of-place update returns an operator of its own and leaves the one it was given as it was
@testset "the out-of-place update leaves its operator alone" begin
    sys = SYSTEMS[1][2]
    for (on, (name, make, x)) in _all_cases(sys)
        F = make(_FP).data; p = _PARAMS[1]
        _SMO.update_coefficients!(F, x, p, 0.7)
        L2 = _SMO.update_coefficients(F, x, p, -2.1)
        @test Array(L2 * x) ≈ Array(_ref_at(make, x, 0.05, 2.0, -2.1)) rtol = 1e-10
        y = similar(x, ComplexF64); mul!(y, F, x)
        @test Array(y) == Array(_ref_at(make, x, 0.05, 2.0, 0.7))              # F still holds t = 0.7
        L1 = _SMO.update_coefficients(F, x, p, 0.7); _SMO.update_coefficients(F, x, p, 1.3)
        @test Array(L1 * x) ≈ Array(_ref_at(make, x, 0.05, 2.0, 0.7)) rtol = 1e-10   # two updated operators held at once
    end
end

# Before its first update an object holds zero coefficients at t = 0, the drives off. QobjEvo * ket and expect do not
# update, so they see this state. Pinned here as the same object built with zero coefficients
@testset "before the first update the drives are off ($kind)" for (kind, sys) in SYSTEMS
    for (name, make, x) in _param_cases(sys)
        y = similar(x, ComplexF64); mul!(y, make(_baked(0.05, 2.0)).data, x)
        z = similar(x, ComplexF64); mul!(z, make((p, t) -> 0.0).data, x)
        @test y == z
    end
end

# The transpose and the conjugate of the dressed interaction Hamiltonian are the transposed and the conjugated operator
@testset "transpose and conj of the dressed interaction Hamiltonian" begin
    sys = SYSTEMS[1][2]; k1 = (:phi_1, nport()); k2 = (:phi_1, exp2pin(0.1))      # a real port and a complex one
    E = energies(sys); n = 36; t = 0.7
    x = [cis(0.37i) / (1 + i % 5) for i in 1:n]
    function dense_HI(fs, p)
        H, fr = drive_hamiltonian(sys, [k1 => fs[1], k2 => fs[2]]; frame=:interaction, n)
        M0 = 2π * (Diagonal(E[1:n] .- E[1]) + fs[1](p, t) * Matrix(port(sys, k1...)) + fs[2](p, t) * Matrix(port(sys, k2...)))
        D = cis.(fr.ω .* t)
        return H, D .* (M0 - Diagonal(fr.ω)) .* D'
    end
    apply(Q, p) = (w = similar(x); Q.data(w, x, x, p, t); w)
    H, M = dense_HI((_baked(0.05, 2.0), F0), P0)
    @test apply(H, P0) ≈ M * x
    @test apply(H', P0) ≈ M' * x
    @test apply(transpose(H), P0) ≈ transpose(M) * x
    @test apply(conj(H), P0) ≈ conj(M) * x
    @test Matrix(QuantumToolbox.SciMLOperators.concretize(H.data')) ≈ M'
    # a complex coefficient that reads params
    fc = (p, t) -> ((a, w) = _aw(p); a * cis(w * t))
    H, M = dense_HI((fc, F0), _PARAMS[1])
    @test apply(conj(H), _PARAMS[1]) ≈ conj(M) * x
    @test apply(transpose(H), _PARAMS[2]) ≈ transpose(M) * x
    @test apply(H', _PARAMS[2]) ≈ M' * x
    # without an update they hold the values of the last update of H
    H.data(similar(x), x, x, _PARAMS[3], t)
    @test conj(H).data * x ≈ conj(M) * x
end

# The REPL display is short, division is refused with a clear error, copy gives an independent operator, and the
# adjoint of a Hermitian object is the object
@testset "display, division, copy and adjoint" begin
    sys = SYSTEMS[1][2]; k1 = (:phi_1, nport())
    for Q in (qt_hamiltonian(sys; basis=:bare), first(drive_hamiltonian(sys, [k1 => F0]; basis=:bare)),
              first(drive_hamiltonian(sys, [k1 => F0]; basis=:bare, frame=:interaction)),
              first(drive_hamiltonian(sys, [k1 => F0]; n=36, frame=:interaction)),
              first(drive_liouvillian(sys, [k1 => F0]; basis=:bare)), first(drive_liouvillian(sys, [k1 => F0]; n=36)))
        s = sprint(io -> show(IOContext(io, :limit => true, :displaysize => (24, 100)), MIME"text/plain"(), Q))
        @test length(s) < 600
        x = zeros(ComplexF64, size(Q, 1))
        @test_throws ArgumentError Q.data \ x
        @test_throws ArgumentError ldiv!(Q.data, copy(x))
        @test_throws ArgumentError ldiv!(similar(x), Q.data, x)
        C = copy(Q.data)
        @test C !== Q.data
        _SMO.update_coefficients!(C, x, P0, 0.3)
        y = x .+ 1; @test C * y == (Q.data(similar(y), y, y, P0, 0.3); Q.data * y)
    end
    ψ = qt_ket(sys, (2, 1); basis=:bare)
    for H in (qt_hamiltonian(sys; basis=:bare), first(drive_hamiltonian(sys, Pair[]; basis=:bare)),
              first(drive_hamiltonian(sys, Pair[]; basis=:bare, frame=:interaction)))
        H.data(similar(ψ.data), ψ.data, ψ.data, P0, 0.4)
        @test ishermitian(H.data) && H.data' === H.data && H.data' * ψ.data == H.data * ψ.data
    end
    # an object with drives is not flagged Hermitian, since a coefficient may be complex, as the dressed one. The adjoint
    # of a driven bare H is the driven H of the adjoint ports and the conjugate coefficients in the same frame, here
    # against the dense solve of H(t)† with a port that is not Hermitian and a complex coefficient. A driven H is no
    # observable, in expect and in the e_ops of every solver, and the refusal names H(ψ, p, t)
    @test !ishermitian(first(drive_hamiltonian(sys, [k1 => F0]; n=36, frame=:interaction)).data)
    Lb = first(drive_liouvillian(sys, [k1 => F0]; basis=:bare)); ρ = test_density(36)
    kx = (:phi_1, exp2pin(0.1)); fc = (p, t) -> 0.03 * cis(0.7t); tol = (; reltol=1e-11, abstol=1e-13, progress_bar=Val(false))
    H0d = 2π * (dense_operator(operator(sys)) - minimum(energies(sys)) * I)
    Hdag = QobjEvo((Qobj(H0d; dims=36), (Qobj(2π * dense_operator(port_operator(sys, k1)); dims=36), F0),
                    (Qobj(2π * Matrix(dense_operator(port_operator(sys, kx))'); dims=36), (p, t) -> conj(fc(p, t)))))
    ref = sesolve(Hdag, ψ, _TL_P; tol...).states[end].data
    for frame in (:lab, :interaction)
        H, fr = drive_hamiltonian(sys, [k1 => F0, kx => fc]; basis=:bare, frame)
        @test !ishermitian(H.data) && H.data' isa QTExt.KronFreeSciMLOperator && H.data'' isa QTExt.KronFreeSciMLOperator
        @test norm(to_lab(fr, sesolve(H', ψ, _TL_P; tol...).states[end], _TL_P[end]).data - ref) <= 1e-9
        for g in (() -> mesolve(Lb, ρ, _TL_P; e_ops=[H], progress_bar=Val(false)), () -> expect(H', ψ),
                  () -> sesolve(H, ψ, _TL_P; e_ops=[H], progress_bar=Val(false)),
                  () -> mcsolve(H, ψ, _TL_P, [Qobj(0.1 * diagm(1 => ones(ComplexF64, 35)); dims=36)]; e_ops=[H], ntraj=2,
                                ensemblealg=QuantumToolbox.SciMLBase.EnsembleSerial(), progress_bar=Val(false)))
            m = errmsg(g)
            @test m isa String && occursin("depends on time", m) && occursin("H(ψ, p, t)", m)
        end
        # the normal use, H as the Hamiltonian of sesolve, is not refused
        @test sesolve(H, ψ, _TL_P; progress_bar=Val(false)).states[end] isa QuantumObject
    end
    # the adjoint of a static object that is not Hermitian is the static object of the adjoint operator
    k2 = (:phi_1, exp2pin(0.1)); O = qt_operator(sys, k2; basis=:bare); P = dense_operator(port_operator(sys, k2))
    @test !ishermitian(O.data) && !ishermitian(P)
    Oa = O.data'
    @test Oa isa QTExt.KronFreeSciMLOperator && !ishermitian(Oa) && size(Oa) == size(O.data)
    @test Oa * ψ.data ≈ P' * ψ.data rtol = 1e-13
    @test Oa' * ψ.data ≈ P * ψ.data rtol = 1e-13
    B = [cis(0.3i + j) for i in 1:36, j in 1:2]
    @test qt_operator(sys, k2; basis=:bare, batch=true).data' * B ≈ P' * B rtol = 1e-13
end

# No calling form keeps a stale coefficient. Times and params (values and types) change from call to call
@testset "every calling form at changing t and params" begin
    sys = SYSTEMS[1][2]
    α = 0.3 - 1.1im; β = -0.7 + 0.4im
    steps = (((a=0.05, w=2.0), 0.7, 0.05, 2.0), ([0.03, 1.3], -2.1, 0.03, 1.3), (_DriveParams(0.05, 2.0), 0.7, 0.05, 2.0),
             ((0.07, 0.4), 5, 0.07, 0.4))
    for (on, (name, make, x)) in _all_cases(sys)
        Q = make(_FP); F = Q.data; U = (-1im * Q).data                         # U as sesolve forms it
        w0 = x .* cis(0.3); y = similar(x, ComplexF64)
        for (p, t, a, w) in steps
            R = make(_baked(a, w)).data
            ref = similar(x, ComplexF64); R(ref, x, x, P0, t)
            ref7 = copy(w0); R(ref7, x, x, P0, t, α, β)
            _SMO.update_coefficients!(F, x, p, t); mul!(y, F, x)
            @test Array(y) == Array(ref)
            y7 = copy(w0); mul!(y7, F, x, α, β)                                # the kept values, no update in between
            @test Array(y7) ≈ Array(ref7) rtol = 1e-12                         # a sum of operators adds in another order
            y7 = copy(w0); F(y7, x, x, p, t, α, β)
            @test Array(y7) == Array(ref7)
            @test Array(F(x, x, p, t)) ≈ Array(ref) rtol = 1e-12               # out of place
            fill!(y, 0); F(y, x, nothing, p, t)                                # u = nothing, as QobjEvo's call passes
            @test Array(y) == Array(ref)
            fill!(y, 0); U(y, x, x, p, t)
            @test Array(y) ≈ -im * Array(ref) rtol = 1e-12
            # the values are kept, not p, and another object's call does not reach F
            make(_FP).data(similar(x, ComplexF64), x, x, (a=0.2, w=7.0), t + 0.3)
            fill!(y, 0); mul!(y, F, x)
            @test Array(y) == Array(ref)
        end
        pv = [0.05, 2.0]                                                       # a p changed after the update
        _SMO.update_coefficients!(F, x, pv, 0.7); pv .= (0.5, 9.0); mul!(y, F, x)
        @test Array(y) == Array(_ref_at(make, x, 0.05, 2.0, 0.7))
        F(y, x, x, pv, 0.7)                                                    # the next call reads the changed p
        @test Array(y) == Array(_ref_at(make, x, 0.5, 9.0, 0.7))
    end
end

# One object solved again and again with other params, of other types, and with a p changed in place. The solve with
# params takes the steps of the solve of the closure with the values in it, so it has the same bits
@testset "one object solved with params after params" begin
    sys = SYSTEMS[1][2]; k1 = (:phi_1, nport())
    ψ = qt_ket(sys, (2, 1); basis=:bare); ρ = test_density(36)
    for (make, x0) in ((f -> first(drive_hamiltonian(sys, [k1 => f]; basis=:bare)), ψ),
                       (f -> first(drive_hamiltonian(sys, [k1 => f]; basis=:bare, frame=:interaction)), ψ),
                       (f -> first(drive_liouvillian(sys, [k1 => f]; basis=:bare)), ρ),
                       (f -> first(drive_liouvillian(sys, [k1 => f]; n=36, c_ops=[0.1 * diagm(1 => ones(35))])), ρ))
        Q = make(_FP)
        for (p, a, w) in (((a=0.05, w=2.0), 0.05, 2.0), ([0.03, 1.3], 0.03, 1.3), (_DriveParams(0.07, 0.4), 0.07, 0.4))
            @test _solve(Q, x0; params=p) == _solve(make(_baked(a, w)), x0)
        end
        pv = [0.05, 2.0]; _solve(Q, x0; params=pv); pv .= (0.03, 1.3)
        @test _solve(Q, x0; params=pv) == _solve(make(_baked(0.03, 1.3)), x0)
    end
end

# The solver options with params. Out of place, a start time other than zero, e_ops with saveat
@testset "solver options with params" begin
    sys = SYSTEMS[1][2]; k1 = (:phi_1, nport()); p = _PARAMS[1]
    ψ = qt_ket(sys, (2, 1); basis=:bare); ρ = test_density(36)
    e = Qobj(Matrix{ComplexF64}(Diagonal(1.0:36)); dims=36)
    kw = (; reltol=1e-11, abstol=1e-13, progress_bar=Val(false))
    for (make, x0) in ((f -> first(drive_hamiltonian(sys, [k1 => f]; basis=:bare, frame=:interaction)), ψ),
                       (f -> first(drive_liouvillian(sys, [k1 => f]; basis=:bare, frame=:lab)), ρ))
        solve = x0 === ρ ? mesolve : sesolve
        ref = _solve(make(_baked(0.05, 2.0)), x0)
        @test isapprox(solve(make(_FP), x0, _TL_P; params=p, inplace=Val(false), kw...).states[end].data, ref; atol=1e-10)
        tl = [-0.3, -0.28, -0.25]                                              # t0 != 0 and negative
        @test solve(make(_FP), x0, tl; params=p, kw...).states[end].data == solve(make(_baked(0.05, 2.0)), x0, tl; kw...).states[end].data
        ts = collect(range(0, 0.05; length=4))
        sol = solve(make(_FP), x0, ts; params=p, e_ops=[e], saveat=ts, kw...)
        @test size(sol.expect) == (1, 4) && length(sol.states) == 4
        @test sol.expect[1, :] ≈ [expect(e, s) for s in sol.states]
        @test isapprox(sol.states[end].data, ref; atol=1e-10)
    end
end

# The map solvers, serial and threaded, over states and a parameter axis, with e_ops, and on the device. Each
# trajectory has the bits of its own solve. EnsembleThreads only runs trajectories at once when the suite runs with
# several threads (julia -t 4), with one thread it is serial
@testset "map solvers: ensembles, e_ops, the device" begin
    sys = SYSTEMS[1][2]; k1 = (:phi_1, nport())
    _SCIML = QuantumToolbox.SciMLBase                                          # QuantumToolbox does not export EnsembleSerial
    as = [0.05, 0.03]; ws = [2.0]
    e = Qobj(Matrix{ComplexF64}(Diagonal(1.0:36)); dims=36)
    kw = (; reltol=1e-11, abstol=1e-13, progress_bar=Val(false))
    cases = Any[(sesolve_map, sesolve, Array, f -> first(drive_hamiltonian(sys, [k1 => f]; basis=:bare, frame=:interaction))),
                (mesolve_map, mesolve, Array, f -> first(drive_liouvillian(sys, [k1 => f]; n=36, c_ops=[0.1 * diagm(1 => ones(35))])))]
    CUDA.functional() && push!(cases, (mesolve_map, mesolve, CuArray, f -> first(drive_liouvillian(sys, [k1 => f]; basis=:bare, on=CuArray))))
    for (map_solve, solve, on, make) in cases
        x0s = map_solve === sesolve_map ? [Qobj(on(qt_ket(sys, l; basis=:bare).data); type=Ket(), dims=36) for l in ((2, 1), (1, 2))] :
              [Qobj(on(test_density(36; seed=s).data); dims=36) for s in 1:2]
        for ens in (_SCIML.EnsembleSerial(), _SCIML.EnsembleThreads())
            Q = make(_FP)
            eo = on === Array ? [e] : nothing                                  # a host e_op does not act on a device state
            sols = map_solve(Q, x0s, _TL_P; params=(as, ws), ensemblealg=ens, e_ops=eo, saveat=_TL_P, kw...)
            @test size(sols) == (2, 2, 1)
            for i in 1:2, j in 1:2
                one = solve(make(_FP), x0s[i], _TL_P; params=(as[j], ws[1]), e_ops=eo, saveat=_TL_P, kw...)
                @test sols[i, j, 1].states[end].data isa on
                @test Array(sols[i, j, 1].states[end].data) == Array(one.states[end].data)
                on === Array && @test sols[i, j, 1].expect == one.expect
            end
            # the object handed to the map solver is not left in a trajectory's state
            again = solve(Q, x0s[1], _TL_P; params=(as[2], ws[1]), kw...)
            @test Array(again.states[end].data) == Array(solve(make(_baked(as[2], ws[1])), x0s[1], _TL_P; kw...).states[end].data)
        end
    end
end

# mcsolve and ssesolve take a matrix-free Hamiltonian with params
@testset "mcsolve and ssesolve with a bare Hamiltonian" begin
    sys = SYSTEMS[1][2]; k1 = (:phi_1, nport()); p = _PARAMS[1]
    ψ = qt_ket(sys, (2, 1); basis=:bare); e = Qobj(Matrix{ComplexF64}(Diagonal(1.0:36)); dims=36)
    cq = [Qobj(0.1 * diagm(1 => ones(ComplexF64, 35)); dims=36)]
    H0 = 2π * (dense_operator(operator(sys)) - energies(sys)[1] * I)
    Hd = QobjEvo((Qobj(H0; dims=36), (Qobj(2π * dense_operator(port_operator(sys, k1)); dims=36), _FP)))
    for batch in (false, true)
        H = first(drive_hamiltonian(sys, [k1 => _FP]; basis=:bare, batch))
        for (solve, kw) in ((mcsolve, (; reltol=1e-9, abstol=1e-11)), (ssesolve, (; dt=1e-3)))
            run(h) = solve(h, ψ, [0.0, 0.05, 0.1], cq; params=p, ntraj=4, rng=Random.MersenneTwister(7), e_ops=[e],
                           progress_bar=Val(false), kw...).expect
            @test run(H) ≈ run(Hd) rtol = 1e-8
        end
    end
end

# What a coefficient of drive_liouvillian may return. Every Real that converts to Float64 is taken at its value, and so
# is a complex number whose imaginary part is exactly zero. Anything else is the ArgumentError that names the drive, a
# complex number with any other imaginary part however small, missing, nothing and an array. A coefficient that throws
# is not caught
@testset "coefficient values of drive_liouvillian ($basis, $frame)" for basis in (:bare, :dressed), frame in (:lab, :interaction)
    sys = SYSTEMS[1][2]; k1 = (:phi_1, nport()); k2 = (:phi_2, nport())
    ρ = vec(test_density(36).data)
    apply(v) = (w = similar(ρ); first(drive_liouvillian(sys, [k1 => F0, k2 => (p, t) -> v]; basis, frame)).data(w, ρ, ρ, P0, 0.7); w)
    for (v, same) in ((0.5f0, 0.5), (1, 1.0), (true, 1.0), (big"0.04", 0.04), (π, Float64(π)), (1 // 25, 0.04),
                      (0.04 + 0.0im, 0.04), (complex(0.04, -0.0), 0.04), (complex(0.5f0), 0.5), (1 + 0im, 1.0))
        @test apply(v) == apply(same)
    end
    for v in (0.04 + 1e-300im, complex(0.04, NaN), 0.04im, missing, nothing, [0.04])
        msg = errmsg(() -> apply(v))
        @test msg isa String && occursin("the coefficient of drive 2, (:phi_2", msg) && occursin("of type $(typeof(v))", msg) &&
              occursin("The coefficients of drive_liouvillian must be real", msg) && endswith(msg, "exactly zero")
    end
    L = first(drive_liouvillian(sys, [k1 => F0, k2 => (p, t) -> error("boom")]; basis, frame))
    @test_throws ErrorException("boom") mesolve(L, test_density(36), _TL_P; progress_bar=Val(false))
end

# The update is inferred, whatever the type of p, with two drives and with eight. The operators hold the functions of the drives
# without their types, so each call puts p and t on the heap, which takes 32 bytes for these p, and nothing else. More plain
# numbers than two in p cost more, since they are copied once per call. An array does not.
@testset "update_coefficients! is inferred and allocates for the calls of the drives alone ($kind)" for (kind, sys) in SYSTEMS
    k1 = (:phi_1, nport()); k2 = (:phi_2, nport())
    more = [k2 => (p, t) -> 0.01, k1 => (p, t) -> 0.01 * t, k2 => (p, t) -> _aw(p)[1] * sin(t), k1 => (p, t) -> 0.02 * cos(3t),
            k2 => (p, t) -> 0.001, k1 => (p, t) -> 0.002, k2 => _FP, k1 => (p, t) -> complex(0.01 * t)]   # the last complex, real valued
    ψ = qt_ket(sys, (2, 1); basis=:bare).data; ρ = vec(test_density(36).data)
    allocs(F, x, p) = (_SMO.update_coefficients!(F, x, p, 0.7); @min_allocated _SMO.update_coefficients!(F, x, p, 0.7))
    for extra in ([], more), (make, x) in ((d -> drive_hamiltonian(sys, d; basis=:bare), ψ),
                                            (d -> drive_hamiltonian(sys, d; basis=:bare, frame=:interaction), ψ),
                                            (d -> drive_hamiltonian(sys, d; n=36, frame=:interaction), ψ),
                                            (d -> drive_liouvillian(sys, d; basis=:bare), ρ), (d -> drive_liouvillian(sys, d; n=36), ρ),
                                            (d -> drive_liouvillian(sys, d; n=36, c_ops=[0.1 * diagm(1 => ones(35))]), ρ))
        F = first(make([k1 => _FP, extra...])).data; w = similar(x)
        for p in (_PARAMS..., (0.05, 2.0))
            @test allocs(F, x, p) <= 32 * (1 + length(extra))
            @test (@inferred _SMO.update_coefficients!(F, x, p, 0.7)) === nothing
            @test (@inferred F(w, x, x, p, 0.7)) === w
            @test (@inferred F(w, x, x, p, 0.7, 0.3 - 1.1im, -0.7 + 0.4im)) === w
        end
    end
end

# A solver is compiled for the type of the operator, which is the same for every function. The compile time is that of a solve with
# parameters of a new type, first with one function and then with another.
struct _NewParams{K} end
@testset "a new function as the drive compiles no solver again" begin
    sys = SYSTEMS[1][2]; f, g = (_, t) -> 0.05cos(2t), (_, t) -> 0.04sin(3t)
    @testset "$name" for (name, make, _) in _param_cases(sys)
        a, b = make(f), make(g)
        @test typeof(a) === typeof(b)
        occursin("drive_hamiltonian", name) && @test typeof(a.data') === typeof(b.data')
    end
    seconds(run, f, p) = (@timed run(f, p)).compile_time
    loss(ψ) = (y = zero(ψ); y[1] = 2ψ[1]; (abs2(ψ[1]), y))
    gradient(f, p; basis) = evolution_gradient(loss, sys, [(:phi_1, nport()) => f], qt_ket(sys, (2, 1); basis), 0.5; basis, params=p)
    master(f, p) = mesolve(first(drive_liouvillian(sys, [(:phi_1, nport()) => f]; n=36)), test_density(36), _TL_P; params=p, progress_bar=Val(false))
    for (k, run) in enumerate(((f, p) -> gradient(f, p; basis=:dressed), (f, p) -> gradient(f, p; basis=:bare), master))
        first_time = seconds(run, f, _NewParams{k}())
        @test seconds(run, g, _NewParams{k}()) < first_time / 3
    end
end

# A deepcopy (what the map solvers make for each trajectory) has coefficients, time and buffers of its own
@testset "deepcopy is independent" begin
    sys = SYSTEMS[1][2]
    for (on, (name, make, x)) in _all_cases(sys)
        Q = make(_FP); C = deepcopy(Q)
        _SMO.update_coefficients!(Q.data, x, (a=0.05, w=2.0), 0.7); _SMO.update_coefficients!(C.data, x, (a=0.5, w=9.0), -3.0)
        y = similar(x, ComplexF64); mul!(y, Q.data, x); z = similar(x, ComplexF64); mul!(z, C.data, x)
        @test Array(y) == Array(_ref_at(make, x, 0.05, 2.0, 0.7)) && Array(z) == Array(_ref_at(make, x, 0.5, 9.0, -3.0))
        mul!(y, Q.data, x)                                                     # the copy's product did not touch Q's buffers
        @test Array(y) == Array(_ref_at(make, x, 0.05, 2.0, 0.7))
    end
end

# The shapes the wrapper takes
@testset "shapes" begin
    sys = SYSTEMS[1][2]; k1 = (:phi_1, nport())
    Hk = first(drive_hamiltonian(sys, [k1 => F0]; basis=:bare, frame=:interaction)).data
    Hb = first(drive_hamiltonian(sys, [k1 => F0]; basis=:bare, frame=:interaction, batch=true)).data
    L = first(drive_liouvillian(sys, [k1 => F0]; basis=:bare)).data
    z(d...) = zeros(ComplexF64, d...)
    @test_throws DimensionMismatch("this operator acts on vectors of length 36, got input (36, 1) and output (36, 1)") mul!(z(36, 1), Hk, z(36, 1))
    @test_throws DimensionMismatch mul!(z(35), Hk, z(35))
    @test_throws DimensionMismatch("this operator acts on blocks of 36 rows, got input (36, 3) and output (36, 2)") mul!(z(36, 2), Hb, z(36, 3))
    @test_throws DimensionMismatch mul!(z(36, 36), L, z(36, 36))               # a density must come as vec(ρ)
    @test_throws DimensionMismatch L(z(36), z(36), nothing, P0, 0.1)           # the call form checks too
    X = [cis(0.3i + j) for i in 1:36, j in 1:3]; W = z(36, 3)
    _SMO.update_coefficients!(Hb, X, P0, 0.7); mul!(view(W, :, 1:2), Hb, view(X, :, 2:3))     # views of a wider block
    @test W[:, 1:2] == mul!(z(36, 2), Hb, X[:, 2:3]) && iszero(W[:, 3])
    @test eltype(Hk * real.(X[:, 1])) == ComplexF64                            # a real vector gives a complex result
end

# ---- c_ops in the bare basis through the SciMLOperator. Params reach the coefficients, two operators from the
#      out-of-place update are held and applied in turn, a deepcopy is independent and keeps the sharing inside it,
#      mul! with the output aliasing the input, and mesolve_map with params. Uses the helpers of test_bare_liouvillian.jl.
@testset "bare c_ops through the SciMLOperator ($kind, $frame)" for (kind, sys) in SYSTEMS, frame in (:lab, :interaction)
    node = sys.root.node; k1 = (:phi_1, nport()); k2 = (:phi_2, nport()); N = 36
    Oe = port_operator(sys, (:phi_1, _extra(kind === :real ? ChargeBasis(15) : PeriodicGrid(32))))   # not Hermitian
    cops = Any[1 => _seeded_cop(6, 1), (port_operator(sys, k1), 0.3 + 0.1im), port_operator(sys, k2), node.children[2] => _seeded_cop(6, 2), (Oe, 0.1)]
    Cs = [_dense_cop(sys, node, c) for c in cops]
    ρ = test_density(N; seed=4).data
    for on in (CUDA.functional() ? (Array, CuArray) : (Array,))
        L, fr = drive_liouvillian(sys, [k1 => _FP, k2 => _F2]; basis=:bare, c_ops=cops, frame, on); F = L.data
        Ω = frame === :lab ? Float64[] : fr.ω
        H(a, w, t) = _dense_bare_H(sys, [k1 => _baked(a, w), k2 => _F2], node, t)
        ref(a, w, t) = vec(frame === :lab ? _lindblad(H(a, w, t), Cs, ρ) : _lindblad(H(a, w, t), Cs, ρ, Ω, t))
        s = norm(H(0.05, 2.0, 0.9)) + sum(C -> norm(C)^2, Cs)
        close(w, r) = _cop_close(w, r, s, ρ, Ω)
        v = on(vec(ρ))
        for p in _PARAMS                                                               # (a = 0.05, w = 2.0) in three types
            @test close(_apply_once(L, v, 0.9; p), ref(0.05, 2.0, 0.9))
        end
        p1 = (a=0.05, w=2.0); p2 = (a=0.11, w=0.7)
        _SMO.update_coefficients!(F, v, p1, 0.2)
        F1 = _SMO.update_coefficients(F, v, p1, 1.1); F2 = _SMO.update_coefficients(F, v, p2, -0.6)
        for _ in 1:2
            @test close(mul!(similar(v), F1, v), ref(0.05, 2.0, 1.1))
            @test close(mul!(similar(v), F2, v), ref(0.11, 0.7, -0.6))
            @test close(mul!(similar(v), F, v), ref(0.05, 2.0, 0.2))
        end
        G = deepcopy(F); A = F.op; B = G.op
        @test B.ρr !== A.ρr && B.Z !== A.Z && B.c !== A.c && B.cops[1].M.buf1 !== A.cops[1].M.buf1
        @test B.cops[1].M.buf1 === B.cops[1].K.buf1                                    # the sharing inside the copy
        _SMO.update_coefficients!(G, v, p2, 2.2)
        @test close(mul!(similar(v), G, v), ref(0.11, 0.7, 2.2)) && close(mul!(similar(v), F, v), ref(0.05, 2.0, 0.2))
        α = 0.3 - 1.1im; β = -0.7 + 0.4im
        _SMO.update_coefficients!(F, v, p1, 0.9); r = ref(0.05, 2.0, 0.9)
        x = copy(v); mul!(x, F, x)
        @test close(x, r)                                                              # the output is the input
        x = copy(v); mul!(x, F, x, α, β)
        @test _cop_close(x, α * r + β * vec(ρ), 2s, ρ, Ω)
        x = copy(v); F(x, x, x, p2, 0.4, α, β)
        @test _cop_close(x, α * ref(0.11, 0.7, 0.4) + β * vec(ρ), 2s, ρ, Ω)
        w = on(fill(complex(NaN, NaN), N^2)); mul!(w, F, v, 2.0, 0.0)                  # β = 0 does not read w
        @test _cop_close(w, 2 * ref(0.11, 0.7, 0.4), 2s, ρ, Ω)
    end
    if frame === :interaction
        kw = (; reltol=1e-11, abstol=1e-13, progress_bar=Val(false)); as = [0.05, 0.03]; ws = [2.0]
        mk(f) = first(drive_liouvillian(sys, [k1 => f]; basis=:bare, c_ops=cops))
        ρs = [test_density(N; seed=i) for i in 1:2]
        sols = mesolve_map(mk(_FP), ρs, _TL_P; params=(as, ws), kw...)
        @test size(sols) == (2, 2, 1)
        @test all(isapprox(sols[i, j, 1].states[end].data, mesolve(mk(_baked(as[j], ws[1])), ρs[i], _TL_P; kw...).states[end].data; atol=1e-10) for i in 1:2, j in 1:2)
    end
end

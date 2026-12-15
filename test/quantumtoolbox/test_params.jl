# The solver's `params` reach the drive coefficients f_k(p, t) of every object of the extension, in both bases and
# both frames, on the host and the device, whatever their type, and the map solvers run. Uses SYSTEMS, P0, test_density
# and errmsg from the files before it.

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

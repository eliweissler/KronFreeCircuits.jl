# Tests folded in from the adversary of the final fix wave. The driven bare Hamiltonian of both frames against kron
# by hand for several drive layouts and every 5-argument product, QuantumToolbox's arithmetic on the lab-frame object,
# the adjoint of a static bare operator that is complex and not Hermitian, a driven H as an e_op of sesolve, and a
# single-precision collapse operator off Hermitian. Every reference is built here, from `energies`, the leaves' `port`
# matrices and `kron` (axis 1 last), or is QuantumToolbox's own dense QobjEvo and solver. Host only. Self-contained
# apart from `fixture` and `two_transmons_params` of test/helpers.jl.

const _BH_KF = KronFreeCircuits
const _BH_QTExt = Base.get_extension(KronFreeCircuits, :KronFreeCircuitsQuantumToolboxExt)
const _BH_SMO = QuantumToolbox.SciMLOperators
const _BH_P0 = QuantumToolbox.NullParameters()
const _BH_KW = (; reltol=1e-11, abstol=1e-13, progress_bar=Val(false))
_bh_errmsg(f) = try f(); nothing catch e; e isa ArgumentError ? e.msg : e end
_bh_thrown(f) = try f(); nothing catch e; typeof(e) end

# ---- systems, from the fixtures. Two leaves of 4 and 3 kept states under a root that keeps every product state
_bh_n(i) = (Symbol("phi_$i"), nport())
_bh_extra(b) = b isa ChargeBasis ? exp2pin(0.1) : expiphi(1)               # a port that is not Hermitian
_bh_x(i, b) = (Symbol("phi_$i"), _bh_extra(b))
_bh_leaf(i, k, b) = Node([Symbol("phi_$i") => b]; solver=Dense(), keep=lowest(k), ports=[_bh_n(i), _bh_x(i, b)])
function _bh_two(b)
    l1 = _bh_leaf(1, 4, b); l2 = _bh_leaf(2, 3, b)
    sys = materialize(Node([l1, l2]; solver=Dense(), keep=lowest(12), ports=[_bh_n(1)]), load_spec(fixture("two_transmons.json")),
                      two_transmons_params(g=0.3))
    return sys, l1, l2
end
_bh_cm(x) = Matrix{ComplexF64}(x)
_bh_eye(n) = Matrix{ComplexF64}(I, n, n)
# a matrix of child `a` on the product basis of `dims`, axis 1 fastest, so axis 1 is last in kron
_bh_embed(M, a, dims) = foldl((acc, f) -> kron(f, acc), [k == a ? _bh_cm(M) : _bh_eye(dims[k]) for k in eachindex(dims)])
# H0 of the two-transmon root by hand, E1 ⊕ E2 + g n1 n2 + c. The constant c of the spec sits at the root, and its
# value is checked through the spectrum
function _bh_h0(sys, l1, l2; g=0.3, c=0.3)
    n1 = _bh_cm(port(sys, :phi_1, nport(), l1)); n2 = _bh_cm(port(sys, :phi_2, nport(), l2)); d = [4, 3]
    H0 = _bh_embed(Diagonal(energies(sys, l1)), 1, d) + _bh_embed(Diagonal(energies(sys, l2)), 2, d) + g * _bh_embed(n1, 1, d) * _bh_embed(n2, 2, d) + c * I
    @assert maximum(abs, eigvals(Hermitian(H0)) - sort(energies(sys))) < 1e-9
    return H0
end
_bh_ket(N) = (v = [cis(0.7i) / (1 + i % 5) for i in 1:N]; v / norm(v))
_bh_block(N, m) = [cis(0.3i + j) / (1 + (i + j) % 4) for i in 1:N, j in 1:m]
_bh_dens(N; seed=3) = (Z = [cis(0.7 * (i * j + seed)) * (1 + mod(i + 2j + seed, 4)) for i in 1:N, j in 1:2]; ρ = Z * Z' + 0.1I; ρ / tr(ρ))
function _bh_lindblad(H, Ls, ρ)
    out = -im * (H * ρ - ρ * H)
    for L in Ls
        out += L * ρ * L' - (L' * L * ρ + ρ * L' * L) / 2
    end
    return out
end
_bh_apply(H, x, t; p=_BH_P0) = (w = fill!(similar(x, ComplexF64), NaN); H.data(w, x, x, p, t); w)
_bh_rhs(L, ρ, t; p=_BH_P0) = (v = vec(_bh_cm(ρ)); w = similar(v); L.data(w, v, v, p, t); reshape(w, size(ρ)))
_bh_qk(v) = Qobj(Vector{ComplexF64}(v); type=Ket(), dims=length(v))
_bh_qo(M) = Qobj(Matrix{ComplexF64}(M); dims=size(M, 1))
_bh_qb(M) = Qobj(Matrix{ComplexF64}(M); type=Operator(), dims=((size(M, 1),), (size(M, 2),)))
# the dense lab Hamiltonian 2π [H0 − E₀ + Σ _bh_k O_k], as QuantumToolbox's own QobjEvo and as a matrix at (p, t)
_bh_evo(H0, E0, terms) = isempty(terms) ? QobjEvo(_bh_qo(2π * (H0 - E0 * I))) :
                       QobjEvo((_bh_qo(2π * (H0 - E0 * I)), ((_bh_qo(2π * O), f) for (O, f) in terms)...))
_bh_at(H0, E0, terms, p, t) = 2π * (H0 - E0 * I + sum((f(p, t) * O for (O, f) in terms); init=zero(H0)))
# the same matrix in the frame Ω, D [H − diag Ω] D† with D = diag e^{iΩt}
_bh_rot(M, Ω, t) = (D = Diagonal(cis.(Ω .* t)); D * (M - Diagonal(Ω)) * D')

const _BH_FR1 = (p, t) -> 0.05 * cos(3t) + 0.02
const _BH_FR2 = (p, t) -> -0.04 * sin(2t)
const _BH_FC = (p, t) -> 0.03 * cis(0.7t)
const _BH_FPAR = (p, t) -> p.a * cos(p.w * t)
const _BH_FZ = (p, t) -> t < 0.5 ? 0.0 : 0.04                               # exactly zero early, so its apply is skipped
const _BH_PAR = (a=0.05, w=2.0)
const _BH_REAL = _bh_two(ChargeBasis(8)); const _BH_CPLX = _bh_two(PeriodicGrid(16))

# The drive layouts of one two-leaf system as (key, matrix by hand, coefficient)
function _bh_sets(sys, l1, l2, b)
    d = [4, 3]
    N1 = _bh_embed(port(sys, :phi_1, nport(), l1), 1, d); N2 = _bh_embed(port(sys, :phi_2, nport(), l2), 2, d)
    X1 = _bh_embed(port(sys, :phi_1, _bh_extra(b), l1), 1, d); X2 = _bh_embed(port(sys, :phi_2, _bh_extra(b), l2), 2, d)
    return ["one port twice and another child, complex coefficient" => [(_bh_n(1), N1, _BH_FR1), (_bh_n(1), N1, _BH_FR2), (_bh_n(2), N2, _BH_FC)],
            "joint port, a port that is not Hermitian, a joint of two such" =>
                [([_bh_n(1), _bh_n(2)], N1 * N2, _BH_FR1), (_bh_x(1, b), X1, _BH_FC), ([_bh_x(1, b), _bh_x(2, b)], X1 * X2, _BH_FR2)],
            "joint port in the other key order" => [([_bh_n(2), _bh_x(1, b)], X1 * N2, _BH_FC)],
            "a coefficient exactly zero, then on" => [(_bh_n(1), N1, _BH_FZ), (_bh_n(2), N2, _BH_FR2)],
            "params" => [(_bh_n(1), N1, _BH_FPAR), (_bh_n(2), N2, _BH_FC)]]
end
_bh_drives(set) = Pair[k => f for (k, _, f) in set]
_bh_terms(set) = [(O, f) for (_, O, f) in set]

# Children given by hand with complex operators, Hermitian and not
function _bh_given()
    E1 = [0.0, 1.0, 2.5]; X1 = ComplexF64[0.2 1im 0; -1im -0.1 √2; 0 √2 0.3]; A1 = ComplexF64[0 1 0; 0 0 √2im; 0 0 0]
    E2 = [0.0, 0.8]; X2 = ComplexF64[0.4 1; 1 -0.2]
    g1 = GivenSystem(:a; energies=E1, operators=Dict(:x => X1, :low => A1)); g2 = GivenSystem(:b; energies=E2, operators=Dict(:x => X2))
    top = Node([g1, g2]; solver=Dense(), keep=lowest(6), ports=[(:a, Port(:x, 0))])
    sys = materialize(top, [Term(Coefficient(0.1), [Factor(:a, Port(:x, 0)), Factor(:b, Port(:x, 0))]), Term(Coefficient(0.3), [Factor(:b, Port(:x, 0))])], (;))
    d = [3, 2]
    H0 = _bh_embed(Diagonal(E1), 1, d) + _bh_embed(Diagonal(E2), 2, d) + 0.1 * _bh_embed(X1, 1, d) * _bh_embed(X2, 2, d) + 0.3 * _bh_embed(X2, 2, d)
    @assert maximum(abs, eigvals(Hermitian(H0)) - energies(sys)) < 1e-11
    ports = Dict(:x1 => ((:a, Port(:x, 0)), _bh_embed(X1, 1, d)), :low => ((:a, Port(:low, 0)), _bh_embed(A1, 1, d)), :x2 => ((:b, Port(:x, 0)), _bh_embed(X2, 2, d)),
                 :lowx => ([(:a, Port(:low, 0)), (:b, Port(:x, 0))], _bh_embed(A1, 1, d) * _bh_embed(X2, 2, d)),
                 :xlow => ([(:b, Port(:x, 0)), (:a, Port(:low, 0))], _bh_embed(A1, 1, d) * _bh_embed(X2, 2, d)))
    Ω = 2π .* [E1[i] + E2[j] for j in 1:2 for i in 1:3]
    return sys, H0, ports, Ω
end
const _BH_GIVEN = _bh_given()

# The driven bare Hamiltonian of both frames against the matrix by hand, for several drive layouts. Every 5-argument
# product, β = 0 on an output of NaN, a block, a ket after a block, and the batch=false
# refusal of a block.
@testset "bare driven H by hand, drive layouts and 5-arg products ($kind)" for (kind, (sys, l1, l2), b) in
                                                                                  ((:real, _BH_REAL, ChargeBasis(8)), (:complex, _BH_CPLX, PeriodicGrid(16)))
    H0 = _bh_h0(sys, l1, l2); E0 = minimum(energies(sys)); N = 12; x = _bh_ket(N); X = _bh_block(N, 3); t = 0.7
    α = 0.3 - 1.1im; β = -0.7 + 0.4im
    ωa = [2π .* (energies(sys, l) .- minimum(energies(sys, l))) for l in (l1, l2)]
    Ω = [ωa[1][i] + ωa[2][j] for j in 1:3 for i in 1:4]
    for (name, set) in _bh_sets(sys, l1, l2, b), frame in (:lab, :interaction), batch in (false, true)
        Rl(p, t) = _bh_at(H0, E0, _bh_terms(set), p, t)
        R(p, t) = frame === :lab ? Rl(p, t) : _bh_rot(Rl(p, t), Ω, t)
        M = R(_BH_PAR, t); s = 1e-12 * (norm(Rl(_BH_PAR, t)) + maximum(Ω))
        H, fr = drive_hamiltonian(sys, _bh_drives(set); basis=:bare, frame, batch)
        @test frame === :lab ? fr.ω === nothing : isapprox(fr.ω, Ω; atol=1e-9)
        # before its first update the drives are off and the time is zero
        w = fill(NaN + 0im, N); mul!(w, H.data, x)
        @test norm(w - (frame === :lab ? _bh_at(H0, E0, [], _BH_PAR, 0.0) : _bh_rot(_bh_at(H0, E0, [], _BH_PAR, 0.0), Ω, 0.0)) * x) <= s
        @test norm(_bh_apply(H, x, t; p=_BH_PAR) - M * x) <= s
        for β0 in (false, 0.0, 0.0 + 0.0im)                                    # β = 0 does not read the output
            w = fill(NaN + 0im, N); mul!(w, H.data, x, α, β0)
            @test norm(w - α * M * x) <= 2s
        end
        y = [cis(1.3i) for i in 1:N]; w = copy(y); mul!(w, H.data, x, α, β)
        @test norm(w - (α * M * x + β * y)) <= 2s
        w = copy(y); mul!(w, H.data, x, 0, 1)
        @test norm(w - y) <= s
        @test norm(H.data * x - M * x) <= s && norm(H.data(x, x, _BH_PAR, t) - M * x) <= s
        if batch
            Y = [cis(0.2i * j) for i in 1:N, j in 1:3]; W = copy(Y); mul!(W, H.data, X, α, β)
            @test norm(W - (α * M * X + β * Y)) <= 4s
            @test norm(_bh_apply(H, x, t; p=_BH_PAR) - M * x) <= s               # a ket after a block
            X7 = _bh_block(N, 7)
            @test norm(_bh_apply(H, X7, t; p=_BH_PAR) - M * X7) <= 4s            # a wider block
        else
            @test_throws DimensionMismatch _bh_apply(H, X, t; p=_BH_PAR)
        end
        # the out-of-place update leaves the object as it was
        H2 = _BH_SMO.update_coefficients(H.data, x, (a=-0.11, w=0.4), -1.9)
        @test norm(H2 * x - R((a=-0.11, w=0.4), -1.9) * x) <= s && norm(H.data * x - M * x) <= s
    end
end

# QuantumToolbox's arithmetic on the bare lab-frame object, solved, against the same arithmetic on dense matrices
@testset "QuantumToolbox arithmetic on a driven bare lab H, in sesolve" begin
    sys, l1, l2 = _BH_REAL; b = ChargeBasis(8); H0 = _bh_h0(sys, l1, l2); E0 = minimum(energies(sys)); N = 12
    x = _bh_ket(N); tl = [0.0, 0.2, 0.4]; sets = _bh_sets(sys, l1, l2, b)
    sA = sets[1].second; sB = sets[2].second
    HA, _ = drive_hamiltonian(sys, _bh_drives(sA); basis=:bare); HB, _ = drive_hamiltonian(sys, _bh_drives(sB); basis=:bare)
    A(p, t) = _bh_at(H0, E0, _bh_terms(sA), p, t); B(p, t) = _bh_at(H0, E0, _bh_terms(sB), p, t)
    G = _bh_cm(Diagonal(0.1 .* (1:N)))
    dense(Mf) = QobjEvo(_BH_SMO.MatrixOperator(zeros(ComplexF64, N, N); update_func! = (M, u, p, t) -> (M .= Mf(p, t))); type=Operator(), dims=N)
    last(H) = sesolve(H, _bh_qk(x), tl; params=_BH_PAR, _BH_KW...).states[end].data
    λ = 1 + 0.002im
    for (name, Q, Mf) in (("H/2", HA / 2, (p, t) -> A(p, t) / 2), ("HA-HB", HA - HB, (p, t) -> A(p, t) - B(p, t)),
                          ("H+dense", HA + _bh_qo(G), (p, t) -> A(p, t) + G), ("complex scalar", λ * HA, (p, t) -> λ * A(p, t)))
        @test norm(last(Q) - last(dense(Mf))) <= 1e-8
    end
end

# The adjoint of a static bare operator with complex entries that is not Hermitian, and of a joint port in both key
# orders. Also the adjoint of the adjoint, the 5-argument product, the batch setting, what mesolve takes of it, and the
# expectation of O and O† in mesolve and sesolve against tr(P ρ) and ψ† P ψ of the solver's own states.
@testset "adjoint of a static bare operator, complex and not Hermitian" begin
    sys, H0, ports, Ω = _BH_GIVEN; E0 = minimum(energies(sys)); N = 6; x = _bh_ket(N); X = _bh_block(N, 3); ρ0 = _bh_dens(N); tl = [0.0, 0.15, 0.3]
    α = 0.3 - 1.1im; β = -0.7 + 0.4im
    dr = Pair[ports[:x1][1] => _BH_FR1]
    Lb, _ = drive_liouvillian(sys, dr; basis=:bare, frame=:lab, c_ops=[1 => ComplexF64[0 0.3 0; 0 0 0.2im; 0 0 0]])
    Hb, _ = drive_hamiltonian(sys, dr; basis=:bare)
    for name in (:low, :lowx, :xlow, :x1), batch in (false, true)
        key, P = ports[name]; s = 1e-13 * norm(P)
        O = qt_operator(sys, key; basis=:bare, batch); Oa = O.data'
        @test ishermitian(O.data) == (name === :x1) && (Oa === O.data) == (name === :x1)
        @test Oa isa _BH_QTExt.KronFreeSciMLOperator && Oa.batch == batch && ishermitian(Oa) == ishermitian(O.data)
        @test norm(Oa * x - P' * x) <= s && norm(Oa' * x - P * x) <= s && norm((Oa')' * x - P' * x) <= s
        w = fill(NaN + 0im, N); mul!(w, Oa, x, α, false)
        @test norm(w - α * P' * x) <= 2s
        y = [cis(1.3i) for i in 1:N]; w = copy(y); mul!(w, Oa, x, α, β)
        @test norm(w - (α * P' * x + β * y)) <= 2s
        batch && @test norm(Oa * X - P' * X) <= 4s
        @test norm(QuantumToolbox.mat2vec(Oa) - vec(_bh_cm(P'))) <= s
        Oq = O'                                                             # QuantumToolbox's adjoint of the QobjEvo
        @test abs(expect(Oq, _bh_qk(x)) - x' * P' * x) <= s && abs(expect(Oq, _bh_qo(ρ0)) - tr(P' * ρ0)) <= s
        sm = mesolve(Lb, _bh_qo(ρ0), tl; e_ops=[O, Oq], saveat=tl, _BH_KW...)
        ss = sesolve(Hb, _bh_qk(x), tl; e_ops=[O, Oq], saveat=tl, _BH_KW...)
        for j in eachindex(tl)
            ρ = sm.states[j].data; φ = ss.states[j].data
            @test abs(sm.expect[1, j] - tr(P * ρ)) <= 1e-10 && abs(sm.expect[2, j] - tr(P' * ρ)) <= 1e-10
            @test abs(ss.expect[1, j] - φ' * P * φ) <= 1e-10 && abs(ss.expect[2, j] - φ' * P' * φ) <= 1e-10
        end
        name === :low && @test maximum(abs, imag.(sm.expect[1, :])) > 1e-3   # a conjugate would show
    end
    # a static operator with a complex constant, under the wrapper's scale and shift
    Kd = ComplexF64[0.1 0.7im; 0.2 -0.3]
    K = _BH_KF.KronFreeOperator([3, 2], [_BH_KF.AxisTerm(0.5 + 0.2im, [(2, _BH_KF.DenseOp(Kd))])]; constant=0.3 - 0.4im, hermitian=false)
    W = _BH_QTExt.KronFreeSciMLOperator(_BH_QTExt.KronFreeApply(K, 2.0, 0.1), N, false; hermitian=false)
    Pw = 2.0 * ((0.5 + 0.2im) * _bh_embed(Kd, 2, [3, 2]) + (0.3 - 0.4im - 0.1) * I)
    @test norm(W * x - Pw * x) <= 1e-13 * norm(Pw) && norm(W' * x - Pw' * x) <= 1e-13 * norm(Pw) && norm((W')' * x - Pw * x) <= 1e-13 * norm(Pw)
end

# A driven bare Hamiltonian as an e_op of sesolve is refused, with the solved object itself and with a second one.
# Unrefused, the three-argument dot sesolve takes would read ⟨H⟩ at the coefficients the object last held.
@testset "a driven bare H as an e_op of sesolve is refused" begin
    sys, l1, l2 = _BH_REAL; x = _bh_ket(12); tl = [0.3, 0.45, 0.6]
    for frame in (:lab, :interaction), batch in (false, true)
        H, _ = drive_hamiltonian(sys, Pair[_bh_n(1) => _BH_FR1]; basis=:bare, frame, batch)
        H2, _ = drive_hamiltonian(sys, Pair[_bh_n(1) => _BH_FR1]; basis=:bare, frame, batch)
        @test _bh_thrown(() -> sesolve(H, _bh_qk(x), tl; e_ops=[H], _BH_KW...)) === ArgumentError
        @test _bh_thrown(() -> sesolve(H, _bh_qk(x), tl; e_ops=[H2], _BH_KW...)) === ArgumentError
    end
end

# A single-precision operator flagged Hermitian with a part that is not Hermitian of 1e-6 or 1e-4 of its size. Only an
# operator Hermitian to double rounding takes the two-apply path, so this one is served right by the general path or
# refused, against the dense Lindblad equation of the operator as given.
@testset "a single-precision operator off Hermitian by more than double rounding is refused or right" begin
    sys, l1, l2 = _BH_REAL; H0 = _bh_h0(sys, l1, l2); E0 = minimum(energies(sys)); d = [4, 3]; N = 12; ρ = _bh_dens(N); t = 0.7
    n1 = real.(_bh_cm(port(sys, :phi_1, nport(), l1))); n2 = real.(_bh_cm(port(sys, :phi_2, nport(), l2)))
    N1 = _bh_embed(n1, 1, d); Ht = _bh_at(H0, E0, [(N1, _BH_FR1)], _BH_P0, t)
    K = triu(ones(4, 4), 1); K ./= norm(K)
    for T in (Float32, ComplexF32), δ in (1e-6, 1e-4)
        M1 = Matrix{T}(n1 + δ * norm(n1) * K); M2 = Matrix{T}(n2)
        O = _BH_KF.KronFreeOperator(d, [_BH_KF.AxisTerm(one(real(T)), [(1, _BH_KF.DenseOp(M1))]), _BH_KF.AxisTerm(one(real(T)), [(2, _BH_KF.DenseOp(M2))])];
                                  constant=zero(real(T)), hermitian=true)
        @test eltype(O) == T
        P = _bh_embed(M1, 1, d) + _bh_embed(M2, 2, d)
        r = try
            L, _ = drive_liouvillian(sys, Pair[_bh_n(1) => _BH_FR1]; basis=:bare, frame=:lab, c_ops=[O])
            norm(_bh_rhs(L, ρ, t) - _bh_lindblad(Ht, [P], ρ)) / norm(_bh_lindblad(zero(Ht), [P], ρ))
        catch e
            e isa ArgumentError ? :refused : rethrow()
        end
        @test r === :refused || r <= 1e-10
    end
end

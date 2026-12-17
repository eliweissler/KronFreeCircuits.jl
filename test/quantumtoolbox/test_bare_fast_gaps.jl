# ---- kernels=:fast of the bare drive_liouvillian, the nine GAP testsets of the adversary of the merged snapshot a45c3dd
#      (approach-c-merged-adversary.md), adopted with a drive that rides on a term (item 4) added to them. The oracle
#      is built here by hand and not from the suite's helpers (prefix mt_), the Lindblad right-hand side
#      −i[H, ρ] + Σ (L ρ L† − ½{L†L, ρ}) with H and each L made with `kron` (axis 1 fastest) from the children's energies
#      and matrices, the tables on the 2k-index array of ρ, the interaction frame by rotating with the frame's
#      frequencies. Reduced forms run in the default tier, the full ones with KRONFREE_SLOW_TESTS=1 (`_SLOW_FAST` of
#      test_bare_fast.jl). Run after test_bare_fast.jl.
const MT_KF = KronFreeCircuits
const MT_QTExt = Base.get_extension(KronFreeCircuits, :KronFreeCircuitsQuantumToolboxExt)
const MT_P0 = nothing
const MT_F0 = (p, t) -> 0.05 * cos(1.3t)
const MT_F2 = (p, t) -> 0.03 * sin(2t) + 0.01
const MT_F3 = (p, t) -> 0.02 * cos(0.3t + 1)
const MT_GPU = CuArray in _DEVICES
const MT_DEVICES = _DEVICES
const MT_WORST = Ref(0.0)                                                  # the largest ‖fast − oracle‖ / (size of the terms)

# ---- systems. Given systems as `_gnode` of test_bare_liouvillian.jl, with the terms as data so that the oracle is
#      written from the same list: terms = [(coefficient, [(axis, port), ...]), ...]
mt_seeded(n, seed; s=1.0) = (M = randn(MersenneTwister(1000 + seed), ComplexF64, n, n); s * M / opnorm(M))
mt_energies(n, seed) = [0.9 * k^1.1 + 0.1 * seed for k in 0:n-1]
function mt_given(name, n, seed; energies=mt_energies(n, seed), extra=Dict{Symbol,Any}())
    C = mt_seeded(n, seed)
    ops = Dict{Symbol,Any}(:x => real(C + C'), :y => Matrix(C + C'), :num => Matrix(Diagonal(0.0:n-1)))
    return GivenSystem(name; energies, operators=merge!(ops, extra))
end
function mt_terms(ns; g=0.07)                                             # the terms of `_gnode`
    terms = Any[(g * (1 + 0.3k), [(k, :x), (k + 1, :x)]) for k in 1:length(ns)-1]
    length(ns) >= 3 && push!(terms, (0.5g, [(1, :y), (length(ns), :x)]))
    length(ns) == 1 && push!(terms, (0.01, [(1, :num)]))
    return terms
end
mt_zero_terms(ns) = Any[(0.0, [(k, :num)]) for k in eachindex(ns)]         # a node needs a term on every mode
function mt_mknode(ch, terms)
    nm = [c.mode for c in ch]
    T = [Term(Coefficient(c), [Factor(nm[a], Port(k, 0)) for (a, k) in fs]) for (c, fs) in terms]
    return materialize(Node(ch; solver=Dense(), keep=lowest(prod(length(c.energies) for c in ch))), T, (;))
end
function mt_gnode(ns; seed=0, energies=nothing, terms=mt_terms(ns), extra=nothing)
    ch = [mt_given(Symbol("m", k), ns[k], seed + k; energies=energies === nothing ? mt_energies(ns[k], seed + k) : energies[k],
                    extra=extra === nothing ? Dict{Symbol,Any}() : extra[k]) for k in eachindex(ns)]
    return mt_mknode(ch, terms), ch, terms
end

# ---- the oracle by hand. `M` on axis `a` of `dims`, axis 1 fastest
mt_onaxis(dims, a, M) =
    foldl(kron, reverse([b == a ? Matrix{ComplexF64}(M) : Matrix{ComplexF64}(I, dims[b], dims[b]) for b in eachindex(dims)]))
mt_dims(ch) = [length(c.energies) for c in ch]
function mt_H0(ch, terms)                                                 # GHz
    dims = mt_dims(ch)
    H = sum(mt_onaxis(dims, a, Diagonal(ch[a].energies)) for a in eachindex(ch))
    for (c, fs) in terms
        H += c * prod(mt_onaxis(dims, a, ch[a].operators[k]) for (a, k) in fs)
    end
    return H
end
# the drives as [(axis, port) => f]. The Hamiltonian in rad/ns at t, and the same drives for drive_liouvillian
function mt_H(ch, terms, hd, t; p=MT_P0)
    dims = mt_dims(ch); H = mt_H0(ch, terms)
    for (key, f) in hd                                                     # key (axis, port), or [(axis, port), ...] for a joint drive
        fs = key isa Tuple ? [key] : key
        H += f(p, t) * prod(mt_onaxis(dims, a, ch[a].operators[k]) for (a, k) in fs)
    end
    return 2π * H
end
mt_key(ch, key::Tuple) = (ch[key[1]].mode, Port(key[2], 0))
mt_key(ch, key::Vector) = Tuple{Symbol,Port}[(ch[a].mode, Port(k, 0)) for (a, k) in key]
mt_drives(ch, hd) = Pair[mt_key(ch, key) => f for (key, f) in hd]
mt_nofun(ρ) = zero(ρ)
mt_lind(H, Ls, ρ; tab=mt_nofun) =
    -im * (H * ρ - ρ * H) + sum(L -> L * ρ * L' - (L' * L * ρ + ρ * L' * L) / 2, Ls; init=zeros(eltype(ρ), size(ρ))) + tab(ρ)
function mt_lind(H, Ls, ρI, Ω, t; tab=mt_nofun)                          # d/dt of ρ_I = D ρ D†, D = diag e^{iΩt}
    D = cis.(Ω .* t)
    return D .* mt_lind(H, Ls, conj.(D) .* ρI .* transpose(D); tab) .* D' + im * (Ω .* ρI - ρI .* transpose(Ω))
end
mt_Ω(ch) = foldl((Ω, c) -> vec(Ω .+ transpose(2π .* (c.energies .- minimum(c.energies)))), ch; init=[0.0])
mt_dense(O) = Array(MT_KF._on_storage(O, Array) * Matrix{ComplexF64}(I, size(O)...))
mt_E(n, l, s, c=1.0) = (M = zeros(ComplexF64, n, n); M[l, s] = c; M)
# the dense collapse operators of c_ops (child => matrix, a KronFreeOperator, or (operator, coefficient))
function mt_cops(dims, kw)
    Ls = Matrix{ComplexF64}[]
    for c in something(get(kw, :c_ops, nothing), ())
        push!(Ls, c isa Pair ? mt_onaxis(dims, c.first, Matrix{ComplexF64}(Array(c.second))) : c isa Tuple ? c[2] * mt_dense(c[1]) : mt_dense(c))
    end
    return Ls
end
# The tables on the 2k-index array of ρ: for child a the collapse operators √R[l, s] |l⟩⟨s| and √(2 g[l]) |l⟩⟨l|.
# Returns the function ρ -> Σ (L ρ L† − ½{L†L, ρ}) and the size Σ ‖L‖².
function mt_tables(dims, kw)
    J = collect(something(get(kw, :jumps, nothing), ())); G = collect(something(get(kw, :dephasing, nothing), ()))
    k = length(dims); N = prod(dims)
    size_ = sum(sum(R) - sum(diag(R)) for (a, R) in J; init=0.0) + sum(2 * sum(g) for (a, g) in G; init=0.0)
    function f(ρ)
        T = reshape(ρ, dims..., dims...); out = zeros(eltype(ρ), size(T))
        row(X, a, l) = selectdim(X, a, l); col(X, a, l) = selectdim(X, k + a, l)
        for (a, R) in J, s in axes(R, 2), l in axes(R, 1)
            (l == s || R[l, s] == 0) && continue
            row(col(out, a, l), a, l) .+= R[l, s] .* row(col(T, a, s), a, s)
            row(out, a, s) .-= (R[l, s] / 2) .* row(T, a, s)
            col(out, a, s) .-= (R[l, s] / 2) .* col(T, a, s)
        end
        for (a, g) in G, l in eachindex(g)
            g[l] == 0 && continue
            row(col(out, a, l), a, l) .+= 2g[l] .* row(col(T, a, l), a, l)
            row(out, a, l) .-= g[l] .* row(T, a, l)
            col(out, a, l) .-= g[l] .* col(T, a, l)
        end
        return reshape(out, N, N)
    end
    return f, size_
end
mt_herm(N; seed=7) = (Z = randn(MersenneTwister(seed), ComplexF64, N, N); ρ = Z * Z' + 0.1I; ρ = ρ / tr(ρ); (ρ + ρ') / 2)
mt_rhs(L, v, t; p=MT_P0) = (w = similar(v); L.data(w, v, v, p, t); w)
mt_randR(n, seed; s=0.05) = (R = s .* rand(MersenneTwister(seed), n, n); R[diagind(R)] .= 0; R)
mt_randg(n, seed; s=0.03) = s .* rand(MersenneTwister(seed + 100), n)
mt_lower(n) = diagm(1 => sqrt.(1.0:n-1))
mt_size(H, Ls, Ω, ρ; tabsize=0.0) = (opnorm(H) + sum(L -> opnorm(L)^2, Ls; init=0.0) + tabsize + maximum(abs, Ω; init=0.0)) * norm(ρ)
# the same size without a singular value decomposition of a large matrix: ‖H‖₂ of a Hermitian H from its eigenvalues,
# and ‖M on one axis‖₂ = ‖M‖₂
mt_normH(H) = maximum(abs, eigvals(Hermitian(H)))
mt_normsq(kw) = sum(c -> c isa Pair ? opnorm(Matrix{ComplexF64}(Array(c.second)))^2 : c isa Tuple ? abs2(c[2]) * opnorm(mt_dense(c[1]))^2 : opnorm(mt_dense(c))^2,
                     something(get(kw, :c_ops, nothing), ()); init=0.0)
# the tolerance of one comparison, with the rounding of Ω t at large t as `_fast_tol` of test_bare_fast.jl
mt_tol(s, Ω, t) = 1e-13 * s + 4eps() * maximum(abs, Ω; init=0.0) * abs(t) * s
mt_relerr(x, y) = norm(x - y) / norm(y)
mt_msg(f) = try f(); "ACCEPTED" catch e; String(first(split(sprint(showerror, e), '\n'))) end
# the steps of the fast object as text: L n a left product, r n and c n a real and a complex factor, † the adjoint pass
function mt_steps(prog)
    prog === nothing && return "ref"
    return join((s.kind == 2 ? "†" : s.left ? "L$(s.n)" : (isempty(s.Gr) ? "c" : "r") * "$(s.n)" for s in prog), ",")
end
mt_fast(L) = L.data.op::MT_QTExt.BareFast

# One node of given systems: :fast against the oracle and :reference in both frames at each t on each device, the
# output Hermitian to the bit with zero trace, no local or table collapse operator left to the reference path.
function mt_check(sys, ch, terms, hd, kw; ts=(0.7, 1e5), ons=MT_DEVICES, ref=true, frames=(:lab, :interaction))
    dims = mt_dims(ch); N = prod(dims); dr = mt_drives(ch, hd)
    Ls = mt_cops(dims, kw); tab, tabsize = mt_tables(dims, kw); ρ = mt_herm(N)
    Hs = [mt_H(ch, terms, hd, t) for t in ts]; ok = true
    nL = mt_normsq(kw) + tabsize; nH = [mt_normH(H) for H in Hs]                    # the size of the terms, once
    for on in ons, frame in frames
        Lr = ref ? first(drive_liouvillian(sys, dr; basis=:bare, frame, on, kw...)) : nothing
        Lf, fr = drive_liouvillian(sys, dr; basis=:bare, frame, on, kernels=:fast, kw...)
        ok &= !any(C -> C isa Union{MT_QTExt.LocalCollapse,MT_QTExt.TableCollapse}, mt_fast(Lf).ref.cops)
        frame === :interaction && (ok &= maximum(abs, fr.ω - mt_Ω(ch)) <= 1e-12 * max(1.0, maximum(abs, fr.ω)))
        Ω = frame === :interaction ? fr.ω : Float64[]
        for (H, h, t) in zip(Hs, nH, ts)
            r = frame === :lab ? mt_lind(H, Ls, ρ; tab) : mt_lind(H, Ls, ρ, Ω, t; tab)
            s = (h + nL + maximum(abs, Ω; init=0.0)) * norm(ρ); tol = mt_tol(s, Ω, t)
            v = on(vec(ρ)); W = reshape(Array(mt_rhs(Lf, v, t)), N, N)
            s > 0 && (MT_WORST[] = max(MT_WORST[], norm(W - r) / s))
            ok &= norm(W - r) <= tol && W == W' && abs(tr(W)) <= 1e-13 * s
            ref && (ok &= norm(W - reshape(Array(mt_rhs(Lr, v, t)), N, N)) <= tol)
        end
    end
    return ok
end

# ---- more helpers of these tests
mt_out(L, on, ρ, N; t=0.3) = reshape(Array(mt_rhs(L, on(vec(ComplexF64.(ρ))), t)), N, N)
mt_sym(rng, N) = (R = randn(rng, N, N); R = (R + R') / 2; R ./ norm(R))
mt_extras(ns, a, d) = [k == a ? d : Dict{Symbol,Any}() for k in eachindex(ns)]
mt_zeroE(ns) = [zeros(n) for n in ns]
mt_few_rates(n) = (R = zeros(n, n); n >= 2 && (R[1, n] = 0.04; R[n, 1] = 0.01); n >= 3 && (R[2, 3] = 0.03); R)
# imag of L R L† − ½{L†L, R} for L = La + i Lb on axis a (Mr, Mi real) and R real symmetric, from real products only
function mt_imag_exact(ns, a, Mr, Mi, R)
    La = real(mt_onaxis(ns, a, Mr)); Lb = real(mt_onaxis(ns, a, Mi)); X = La' * Lb - Lb' * La
    return (Lb * R * La' - La * R * Lb') - (X * R + R * X) / 2
end

# ---- GAP 1. A complex factor with a tiny imaginary or a tiny real part. With ρ = R real symmetric the two parts of
# the answer separate, −i c [S + iεK, R] = −i c [S, R] + c ε [K, R], and the small part is a product of real matrices
# that a plain complex product forms without cancellation. `:fast` gives the small part to rounding of its own size on
# both devices at 4, 64 and 65 levels on the first, middle and last axis, as a drive port alone, as a drive port that
# rides on a coupling term x ⊗ G (item 4), and as a dense collapse operator. So does `:reference` on the host.
# `:reference` on the device does not at 48 levels and more (BREAK 1 of the adversary, at rounding of the size of the
# terms, pinned at that measure in test_bare_fast.jl), so it is compared here below 48 levels only.
const MT_GAP1_DRIVE = _SLOW_FAST ? [([3, 4], 2), ([4, 3], 1), ([3, 64], 2), ([64, 3], 1), ([2, 65, 2], 2), ([3, 65], 2), ([2, 64, 2], 2)] :
                                   [([4, 3], 1), ([2, 64, 2], 2), ([3, 65], 2)]
const MT_GAP1_COP = _SLOW_FAST ? [([3, 4], 2), ([3, 64], 2), ([65, 2], 1), ([2, 64, 2], 2)] : [([3, 4], 2), ([65, 2], 1)]
@testset "GAP 1: a complex factor with a tiny imaginary or real part keeps the small part of the answer" begin
    for (ns, a) in MT_GAP1_DRIVE, kind in (:tinyimag, :tinyreal), ε in (_SLOW_FAST ? (1e-8, 1e-25) : (1e-25,)), ride in (false, true)
        n = ns[a]; N = prod(ns); rng = MersenneTwister(n + 7); b = a == 1 ? 2 : 1
        S = randn(rng, n, n); S = (S + S') / 2; S ./= maximum(abs, S)
        K = randn(rng, n, n); K = (K - K') / 2; K ./= maximum(abs, K)
        G = kind === :tinyimag ? S + im * ε * K : ε * S + im * K
        g = ride ? 0.03 : 0.0
        terms = ride ? Any[mt_zero_terms(ns)..., (g, [(min(a, b), min(a, b) == a ? :v : :x), (max(a, b), max(a, b) == a ? :v : :x)])] : mt_zero_terms(ns)
        sys, ch, terms = mt_gnode(ns; terms, energies=mt_zeroE(ns), extra=mt_extras(ns, a, Dict{Symbol,Any}(:v => G)))
        hd = Any[(a, :v) => (p, t) -> 0.05]
        # the operator multiplying G's factor on axis a, c + 2π g x_b, real
        C = 2π * 0.05 * I + 2π * g * real(mt_onaxis(ns, b, ch[b].operators[:x]))
        R = mt_sym(rng, N); Sf = C * real(mt_onaxis(ns, a, S)); Kf = C * real(mt_onaxis(ns, a, K))
        exact = kind === :tinyimag ? ε * (Kf * R - R * Kf) : -ε * (Sf * R - R * Sf)
        part = kind === :tinyimag ? real : imag
        err(kern, on) = mt_relerr(part(mt_out(first(drive_liouvillian(sys, mt_drives(ch, hd); basis=:bare, frame=:lab, on, kernels=kern)), on, R, N)), exact)
        for on in MT_DEVICES
            @test err(:fast, on) <= 1e-13
            F = mt_fast(first(drive_liouvillian(sys, mt_drives(ch, hd); basis=:bare, frame=:lab, on, kernels=:fast)))
            i = ride ? findfirst(s -> !isempty(s.ks), F.H0) : nothing                         # the step the drive rides on,
            prog = ride ? [F.H0[findlast(s -> s.src == 0, F.H0[1:i])]] : F.drives[1]          # its term's product from ρr
            @test isempty(F.drives[1]) == ride && !isempty(prog) && all(s -> isempty(s.Gr), prog)   # the factor is complex
        end
        @test err(:reference, Array) <= 1e-13
        MT_GPU && n < 48 && @test err(:reference, CuArray) <= 1e-13
    end
    # the same through a dense collapse operator A + iεB and εA + iB, the imaginary part of the answer
    for (ns, a) in MT_GAP1_COP, kind in (:tinyimag, :tinyreal), ε in (_SLOW_FAST ? (1e-8, 1e-25) : (1e-25,))
        n = ns[a]; N = prod(ns); rng = MersenneTwister(n + 17)
        A = randn(rng, n, n); A ./= maximum(abs, A); B = randn(rng, n, n); B ./= maximum(abs, B)
        Mr, Mi = kind === :tinyimag ? (A, ε * B) : (ε * A, B)
        sys, ch, terms = mt_gnode(ns; terms=mt_zero_terms(ns), energies=mt_zeroE(ns))
        R = mt_sym(rng, N); exact = mt_imag_exact(ns, a, Mr, Mi, R)
        err(kern, on) = mt_relerr(imag(mt_out(first(drive_liouvillian(sys, Pair[]; basis=:bare, frame=:lab, on, kernels=kern, c_ops=Any[a => Mr + im * Mi])), on, R, N)), exact)
        for on in MT_DEVICES
            @test err(:fast, on) <= 1e-13
        end
        @test err(:reference, Array) <= 1e-13
        MT_GPU && n < 48 && @test err(:reference, CuArray) <= 1e-13
    end
    # The same operator as a KronFreeOperator in c_ops (the port's operator, with and without a coefficient) is applied
    # as :reference does. Both kernels keep the small part on the host, and on the device below 48 levels.
    for (ns, a) in (_SLOW_FAST ? (([3, 4], 2), ([3, 64], 2), ([65, 2], 1)) : (([3, 4], 2), ([65, 2], 1))), ε in (_SLOW_FAST ? (1e-10, 1e-20) : (1e-20,))
        n = ns[a]; N = prod(ns); rng = MersenneTwister(n + 7)
        S = randn(rng, n, n); S = (S + S') / 2; S ./= maximum(abs, S)
        K = randn(rng, n, n); K = (K - K') / 2; K ./= maximum(abs, K)
        sys, ch, terms = mt_gnode(ns; terms=mt_zero_terms(ns), energies=mt_zeroE(ns), extra=mt_extras(ns, a, Dict{Symbol,Any}(:v => S + im * ε * K)))
        R = mt_sym(rng, N); exact = mt_imag_exact(ns, a, S, ε * K, R)
        for on in MT_DEVICES, (c, form) in ((1.0, O -> O), (0.5, O -> (O, 0.5)))
            O = port_operator(sys, (ch[a].mode, Port(:v, 0)); on)
            err(kern, cops) = mt_relerr(imag(mt_out(first(drive_liouvillian(sys, Pair[]; basis=:bare, frame=:lab, on, kernels=kern, c_ops=cops)), on, R, N)), c^2 * exact)
            c == 1.0 && @test err(:fast, Any[a => S + im * ε * K]) <= 1e-13
            if on === Array || n < 48
                @test err(:fast, Any[form(O)]) <= 1e-13
                @test err(:reference, Any[form(O)]) <= 1e-13
            end
        end
    end
end

# ---- GAP 2. The real-factor rule by route. Every local M passes the eps² rule as given (review M1 of the merge), so
# imaginary parts of 1e-40 on a diagonal M are dropped and its damping table is real, as they are on a dense M, and
# the object is the one of real(M) to the bit. Imaginary parts of 1e-20 are kept on either route and the imaginary
# part of the answer is right to rounding of its own size.
@testset "GAP 2: tiny imaginary parts of a local M by route, kept over the threshold, dropped under it" begin
    for (ns, a) in (([3, 4], 2), ([3, 64], 2)), ε in (1e-20, 1e-40)
        n = ns[a]; N = prod(ns); rng = MersenneTwister(n + 27)
        d = 0.5 .+ rand(rng, n); e = randn(rng, n); R = mt_sym(rng, N)
        sys, ch, terms = mt_gnode(ns; terms=mt_zero_terms(ns), energies=mt_zeroE(ns))
        Md = Matrix(Diagonal(d .+ im .* ε .* e)); Mx = copy(Md); Mx[1, 2] = 1e-3
        out(M, on) = mt_out(first(drive_liouvillian(sys, Pair[]; basis=:bare, frame=:lab, on, kernels=:fast, c_ops=Any[a => M])), on, R, N)
        for on in MT_DEVICES
            kept = ε > eps()^2 * maximum(abs, Md)
            F = mt_fast(first(drive_liouvillian(sys, Pair[]; basis=:bare, frame=:lab, on, kernels=:fast, c_ops=Any[a => Md])))
            @test F.ndense == 0 && eltype(F.tab.dtab) == (kept ? ComplexF64 : Float64)
            if kept
                @test mt_relerr(imag(out(Md, on)), mt_imag_exact(ns, a, Diagonal(d), Diagonal(ε .* e), R)) <= 1e-13
            else
                @test out(Md, on) == out(real(Md), on)
            end
            Fx = mt_fast(first(drive_liouvillian(sys, Pair[]; basis=:bare, frame=:lab, on, kernels=:fast, c_ops=Any[a => Mx])))
            @test Fx.ndense == 1 && isempty(first(Fx.noise).Gr) == (ε > eps()^2 * maximum(abs, Mx))
            if ε > eps()^2 * maximum(abs, Mx)
                @test mt_relerr(imag(out(Mx, on)), mt_imag_exact(ns, a, real(Mx), imag(Mx), R)) <= 1e-13
            else
                @test out(Mx, on) == out(real(Mx), on)
            end
        end
    end
end

# ---- GAP 3. Where the rule bites (documented, pinned from both sides). c|1⟩⟨1| + iB as a collapse operator on a state
# with no weight on level 1. The exact answer is the dissipator of B. While c eps² is under the smallest imaginary
# entry of B the answer is exact (the suite goes to c = 1e25), once it is over the largest one B is dropped whole and
# the answer is zero where `:reference` is exact. The boundary depends on the entries of B, not on c alone.
@testset "GAP 3: one entry far larger than the imaginary parts, both sides of the documented threshold" begin
    for n in (3, 34), on in MT_DEVICES
        ns = [2, n]; N = 2n; rng = MersenneTwister(77)
        P = mt_onaxis(ns, 2, Diagonal([0.0; ones(n - 1)])); ρ = P * mt_herm(N) * P; ρ = (ρ + ρ') / 2
        B = zeros(ComplexF64, n, n); B[2:end, 2:end] .= im .* (0.1 .+ 0.2 .* rand(rng, n - 1, n - 1))      # imaginary parts in [0.1, 0.3]
        LB = mt_onaxis(ns, 2, B); exact = LB * ρ * LB' - (LB' * LB * ρ + ρ * LB' * LB) / 2
        sys, ch, terms = mt_gnode(ns; terms=mt_zero_terms(ns), energies=mt_zeroE(ns))
        res(c, kern) = (M = copy(B); M[1, 1] = c; mt_out(first(drive_liouvillian(sys, Pair[]; basis=:bare, frame=:lab, on, kernels=kern, c_ops=Any[2 => M])), on, ρ, N))
        cbelow = 0.09 / eps()^2; cabove = 0.31 / eps()^2                                 # 1.8e30 and 6.3e30
        @test mt_relerr(res(cbelow, :fast), exact) <= 1e-13 && mt_relerr(res(cbelow, :reference), exact) <= 1e-13
        @test mt_relerr(res(cabove, :reference), exact) <= 1e-13
        @test norm(res(cabove, :fast)) <= 1e-13 * norm(exact)                            # the documented loss: B is dropped, the answer is zero
    end
end

# ---- GAP 4. Child sizes and arrangements the suite does not reach in either tier: very unequal children, a prime
# axis, a one-level child between others, seven children, 127 levels in front. Coherent and with a dense complex and a
# dense real operator on the largest child, a diagonal one in the middle, dense ones on the first and last child, a
# rate table and dephasing, three drives, the one on axis 1 riding on the coupling term x ⊗ x. Against the oracle and
# `:reference`, both frames, both devices. [5, 1, 3] in the default tier.
@testset "GAP 4: awkward child sizes on both devices" begin
    for ns in (_SLOW_FAST ? ([2, 200], [5, 1, 3], [2, 37, 2], [3, 2, 5, 2], [2, 2, 2, 2, 2, 2, 2], [127, 3]) : ([5, 1, 3],))
        sys, ch, terms = mt_gnode(ns); n = length(ns); big = argmax(ns); rng = MersenneTwister(sum(ns)); mid = (n + 1) ÷ 2
        hd = Any[(1, :x) => MT_F0, (n, :y) => MT_F2, (mid, :y) => MT_F3]
        cl = Any[big => 0.05 * randn(rng, ComplexF64, ns[big], ns[big]), big => 0.05 * randn(rng, ns[big], ns[big]),
                 mid => Matrix(Diagonal(0.2 .* randn(rng, ComplexF64, ns[mid]))), 1 => 0.1 * randn(rng, ComplexF64, ns[1], ns[1]),
                 n => 0.1 * randn(rng, ComplexF64, ns[n], ns[n])]
        kw = (; c_ops=cl, jumps=[big => mt_few_rates(ns[big])], dephasing=[n => mt_randg(ns[n], 21)])
        prod(ns) <= 150 && @test mt_check(sys, ch, terms, hd, (;); ts=(0.7,))
        @test mt_check(sys, ch, terms, hd, kw; ts=(0.7,))
        @test isempty(mt_fast(first(drive_liouvillian(sys, mt_drives(ch, hd); basis=:bare, kernels=:fast))).drives[1])   # rides
    end
end

# ---- GAP 5. The mode product on the device over the branches of the work-group rule, run and not only counted. The
# suite's default tier runs three shapes and checks the rule by arithmetic. Here n = 1 to 127 (primes, 31, 33, 64, 65),
# P = 1, 7, 8, 9, a prime under 256, 256, a prime above it, 1021, and Q = 1 to 1000, a real and a complex factor
# (a third of the shapes in the default tier).
# One NaN or Inf in X reaches only its own fiber, and X of size 1e-310 or 1e290 gives the dense product.
function mt_mode_ref(Y0, X, G, P, n, Q, α, β)
    T = reshape(reshape(permutedims(reshape(X, P, n, Q), (1, 3, 2)), P * Q, n) * G, P, Q, n)
    return reshape(α .* permutedims(T, (1, 3, 2)) .+ β .* reshape(Y0, P, n, Q), size(X))
end
@testset "GAP 5: the mode product at awkward (P, n, Q) on the device, and non-finite entries" begin
    rng = MersenneTwister(1); worst = 0.0; count_ = 0
    for n in (1, 2, 3, 31, 33, 64, 65, 127), P in (1, 7, 8, 9, 251, 256, 257, 1021), Q in (1, 3, 64, 65, 1000)
        P * n * Q <= 150_000 || continue
        _SLOW_FAST || (n + P + Q) % 3 == 0 || continue
        X = randn(rng, ComplexF64, P * n, Q); Y0 = randn(rng, ComplexF64, P * n, Q)
        for (G, α, β) in ((randn(rng, n, n), 0.3 - 0.7im, 1.0), (randn(rng, ComplexF64, n, n), -0.5, 0.25 - 0.5im))
            ref = mt_mode_ref(Y0, X, G, P, n, Q, α, β); scale = abs(α) * norm(X) * norm(G) + abs(β) * norm(Y0)
            for on in MT_DEVICES
                Y = on(copy(Y0)); MT_KF._bare_mode!(Y, on(X), on === Array ? complex.(G) : on(G), P, n, Q, α, β)
                e = norm(Array(Y) - ref) / scale; worst = max(worst, e); count_ += 1
                e <= 1e-13 || @test (P, n, Q, eltype(G), on) === nothing            # names the failing case
            end
        end
    end
    @test worst <= 1e-13 && count_ > (_SLOW_FAST ? 200 : 60)
    for on in MT_DEVICES, (P, n, Q) in ((3, 5, 7), (2, 64, 9), (257, 3, 2)), bad in (complex(NaN, 0.0), complex(0.0, -Inf))
        X = randn(rng, ComplexF64, P * n, Q); G = randn(rng, ComplexF64, n, n); Xb = copy(X); reshape(Xb, P, n, Q)[P, max(1, n ÷ 2), Q] = bad
        Y = on(zeros(ComplexF64, P * n, Q)); MT_KF._bare_mode!(Y, on(Xb), on(G), P, n, Q, 1.0, 0.0); Y3 = reshape(Array(Y), P, n, Q)
        c3 = reshape(mt_mode_ref(zeros(ComplexF64, P * n, Q), X, G, P, n, Q, 1.0, 0.0), P, n, Q)
        mask = trues(P, n, Q); mask[P, :, Q] .= false
        @test all(isfinite, Y3[mask]) && norm(Y3[mask] - c3[mask]) <= 1e-13 * norm(X) * norm(G) && !any(isfinite, Y3[P, :, Q])
    end
    if MT_GPU
        for (P, n, Q) in ((8, 33, 4), (1, 128, 3)), sc in (1e-310, 1e290)
            X = sc .* randn(rng, ComplexF64, P * n, Q); G = randn(rng, ComplexF64, n, n); Z0 = zeros(ComplexF64, P * n, Q)
            Y = CuArray(Z0); MT_KF._bare_mode!(Y, CuArray(X), CuArray(G), P, n, Q, 1.0, 0.0); ref = mt_mode_ref(Z0, X, G, P, n, Q, 1.0, 0.0)
            @test all(isfinite, Array(Y)) && norm(Array(Y) - ref) <= 1e-13 * norm(ref) + 100 * floatmin() * eps()
        end
    end
end

# ---- GAP 6. Terms and drives the fast tests do not have: a joint drive (a key of two and of three ports, one of them
# diagonal), a purely imaginary port in a term and as a drive, and a term with a complex coefficient (i times a real
# antisymmetric port times a real symmetric one is Hermitian). The drive on the imaginary port rides on its one-factor
# term (item 4).
@testset "GAP 6: joint drives, an imaginary port, a complex coefficient" begin
    ns = [3, 4, 2]; rng = MersenneTwister(6)
    Kp(n) = (K = randn(rng, n, n); im * (K - K') / 2); Ra = randn(rng, 3, 3); Ra = (Ra - Ra') / 2
    extra = [Dict{Symbol,Any}(:k => Kp(3)), Dict{Symbol,Any}(:k => Kp(4)), Dict{Symbol,Any}(:k => Kp(2))]
    terms = vcat(mt_terms(ns), Any[(0.03, [(1, :k), (2, :x)]), (0.02, [(2, :k)]), (0.011, [(1, :num), (2, :k), (3, :y)])])
    sys, ch, _ = mt_gnode(ns; terms, extra)
    hd = Any[[(1, :x), (2, :y)] => MT_F0, [(1, :y), (2, :num), (3, :k)] => MT_F2, (2, :k) => MT_F3, [(2, :x), (3, :x)] => (p, t) -> 0.0]
    kw = (; c_ops=Any[2 => 0.2 * randn(rng, ComplexF64, 4, 4), 1 => Matrix(Diagonal(0.3 .* randn(rng, ComplexF64, 3)))], jumps=[3 => mt_randR(2, 4)])
    @test mt_check(sys, ch, terms, hd, (;); ts=(0.7, -2.1)) && mt_check(sys, ch, terms, hd, kw; ts=(0.7,))
    for on in MT_DEVICES
        F = mt_fast(first(drive_liouvillian(sys, mt_drives(ch, hd); basis=:bare, on, kernels=:fast)))
        @test all(!isnothing, F.drives) && length(F.drives[2]) >= 3              # every drive has a fast program, the joint ones too
        @test isempty(F.drives[3]) && any(s -> !isempty(s.ks), F.H0)            # (2, :k) rides on the term 0.02 k
    end
    # a complex coefficient
    ch2 = [mt_given(:m1, 3, 1; extra=Dict{Symbol,Any}(:ra => Ra)), mt_given(:m2, 4, 2)]
    T = [Term(Coefficient(0.01), [Factor(:m1, Port(:num, 0))]), Term(Coefficient(0.01), [Factor(:m2, Port(:num, 0))]),
         Term(Coefficient(0.07im), [Factor(:m1, Port(:ra, 0)), Factor(:m2, Port(:x, 0))])]
    sys2 = materialize(Node(ch2; solver=Dense(), keep=lowest(12)), T, (;)); d2 = [3, 4]
    H = 2π * (mt_onaxis(d2, 1, Diagonal(ch2[1].energies)) + mt_onaxis(d2, 2, Diagonal(ch2[2].energies)) + 0.01 * mt_onaxis(d2, 1, ch2[1].operators[:num]) +
              0.01 * mt_onaxis(d2, 2, ch2[2].operators[:num]) + 0.07im * mt_onaxis(d2, 1, Ra) * mt_onaxis(d2, 2, ch2[2].operators[:x]))
    ρ = mt_herm(12); exact = -im * (H * ρ - ρ * H)
    for on in MT_DEVICES, kern in (:fast, :reference)
        @test mt_relerr(mt_out(first(drive_liouvillian(sys2, Pair[]; basis=:bare, frame=:lab, on, kernels=kern)), on, ρ, 12), exact) <= 1e-13
    end
end

# ---- GAP 7. State between calls. Objects of the same and of different dims, on the host and on the device, :fast and
# :reference, applied in a random order with different (p, t): every application gives the bits of its first. The
# suite applies one object at a time (copies of one object apart). A host object used right after a device object of
# the same dims is in the list. Then four distinct objects, and four deep copies of one, applied from four tasks. The
# drive x on axis 1 rides on the term x ⊗ x wherever there are two children. Fewer objects and calls in the default tier.
mt_noisy(ns, rng) = (n = length(ns); (; c_ops=Any[n => 0.2 * randn(rng, ComplexF64, ns[n], ns[n]), 1 => Matrix(Diagonal(0.2 .* randn(rng, ComplexF64, ns[1]))),
                                                   1 => 0.2 * randn(rng, ns[1], ns[1]), n => mt_E(ns[n], 1, 2, 0.3 - 0.1im)],
                                      jumps=[n => mt_few_rates(ns[n])], dephasing=[1 => mt_randg(ns[1], 3)]))
mt_pdrv(n) = Any[(1, :x) => (p, t) -> p[1] * cos(p[2] * t), (n, :y) => (p, t) -> p[1] * 0.4 * sin(t) + 0.01]
mt_call(L, v, t, p) = (w = similar(v); L.data(w, v, v, p, t); Array(w))
@testset "GAP 7: objects interleaved on both devices, and on tasks, repeat their bits" begin
    rng = MersenneTwister(1); objs = Any[]
    specs = Any[([3, 4], Array, :lab, :fast), ([3, 4], CuArray, :interaction, :fast), ([4, 3], Array, :interaction, :fast), ([3, 33], CuArray, :interaction, :fast),
                ([3, 33], Array, :lab, :fast), ([3, 4], Array, :interaction, :reference), ([3, 4], CuArray, :lab, :fast), ([12], CuArray, :interaction, :fast),
                ([2, 3, 2], CuArray, :lab, :fast), ([3, 4], CuArray, :interaction, :fast), ([3, 4], Array, :interaction, :fast)]
    ts = (0.7, -2.1, 5.0); ps = ([0.05, 1.3], [0.2, 0.4], [0.0, 1.0])
    _SLOW_FAST || (specs = specs[[1, 2, 4, 6, 7, 9]])
    for (k, (ns, on, frame, kern)) in enumerate(specs)
        on === CuArray && !MT_GPU && continue
        sys, ch, terms = mt_gnode(ns; seed=k); N = prod(ns)
        L = first(drive_liouvillian(sys, mt_drives(ch, mt_pdrv(length(ns))); basis=:bare, frame, on, kernels=kern, mt_noisy(ns, MersenneTwister(k))...))
        v = on(vec(mt_herm(N; seed=k)))
        kern === :fast && length(ns) > 1 && @test isempty(mt_fast(L).drives[1])
        push!(objs, (L, v, [mt_call(L, v, t, p) for (t, p) in zip(ts, ps)]))
    end
    bad = 0
    for it in 1:(_SLOW_FAST ? 300 : 100)
        L, v, firsts = rand(rng, objs); j = rand(rng, 1:3)
        mt_call(L, v, ts[j], ps[j]) == firsts[j] || (bad += 1)
        it == 50 && (GC.gc(); MT_GPU && CUDA.reclaim())
    end
    @test bad == 0
    # the same dims and the same data on the host and the device agree to rounding, whichever ran last
    if MT_GPU
        sys, ch, terms = mt_gnode([3, 33]); kw = mt_noisy([3, 33], MersenneTwister(5)); ρ = mt_herm(99); dr = mt_drives(ch, mt_pdrv(2))
        Ld = first(drive_liouvillian(sys, dr; basis=:bare, frame=:interaction, on=CuArray, kernels=:fast, kw...))
        Lh = first(drive_liouvillian(sys, dr; basis=:bare, frame=:interaction, kernels=:fast, kw...))
        d1 = mt_call(Ld, CuArray(vec(ρ)), 0.7, ps[1]); h1 = mt_call(Lh, vec(ρ), 0.7, ps[1]); d2 = mt_call(Ld, CuArray(vec(ρ)), 0.7, ps[1]); h2 = mt_call(Lh, vec(ρ), 0.7, ps[1])
        @test d1 == d2 && h1 == h2 && norm(d1 - h1) <= 1e-13 * norm(h1)
    end
    for on in MT_DEVICES
        ns = [3, 33]; sys, ch, terms = mt_gnode(ns); N = prod(ns)
        Ls = [first(drive_liouvillian(sys, mt_drives(ch, mt_pdrv(2)); basis=:bare, frame=:interaction, on, kernels=:fast, mt_noisy(ns, MersenneTwister(9))...)) for _ in 1:4]
        vs = [on(vec(mt_herm(N; seed=k))) for k in 1:4]; serial = [mt_call(Ls[k], vs[k], 0.7, ps[1]) for k in 1:4]
        bad = Threads.Atomic{Int}(0)
        @sync for k in 1:4
            Threads.@spawn for it in 1:(_SLOW_FAST ? 40 : 10)
                mt_call(Ls[k], vs[k], 0.7, ps[1]) == serial[k] || Threads.atomic_add!(bad, 1)
            end
        end
        @test bad[] == 0
        Lc = [deepcopy(Ls[1]) for _ in 1:4]
        @sync for k in 1:4
            Threads.@spawn for it in 1:(_SLOW_FAST ? 40 : 10)
                mt_call(Lc[k], vs[1], 0.7, ps[1]) == serial[1] || Threads.atomic_add!(bad, 1)
            end
        end
        @test bad[] == 0
    end
end

# ---- GAP 8. Densities far from size one. The equation is linear, so the result for c ρ is c times the result for ρ
# (to rounding) for c from 1e-300 to 1e290, Hermitian to the bit. A NaN or an Inf in ρ shows in the output of both
# kernels on both devices (it is not masked), and the object gives the bits of before on the next clean input.
@testset "GAP 8: tiny, huge and non-finite densities" begin
    for ns in (_SLOW_FAST ? ([3, 4, 2], [3, 33]) : ([3, 4, 2],)), frame in (:lab, :interaction), on in MT_DEVICES
        sys, ch, terms = mt_gnode(ns); N = prod(ns); n = length(ns); ρ = mt_herm(N)
        L = first(drive_liouvillian(sys, mt_drives(ch, Any[(1, :x) => MT_F0, (n, :y) => MT_F2]); basis=:bare, frame, on, kernels=:fast, mt_noisy(ns, MersenneTwister(3))...))
        W1 = mt_out(L, on, ρ, N; t=0.7)
        for c in (1e-300, 1e-150, 1e150, 1e290)
            Wc = mt_out(L, on, c .* ρ, N; t=0.7)
            @test Wc == Wc' && all(isfinite, Wc) && norm(Wc ./ c - W1) <= 1e-13 * norm(W1)
        end
        for (bad, at) in ((NaN, (2, 3)), (Inf, (2, 2)))
            ρb = copy(ρ); ρb[at...] = bad; ρb[reverse(at)...] = bad
            @test any(!isfinite, mt_out(L, on, ρb, N; t=0.7))
            @test mt_out(L, on, ρ, N; t=0.7) == W1
        end
    end
end

# ---- GAP 9. A solve from start to end in the default tier against a Liouvillian written here as one dense matrix per
# coefficient (spre, spost and the dissipators by `kron`, nothing of the package), coherent and with every kind of
# noise, both frames, both devices, :fast and :reference. The suite has such a solve for :fast in the slow tier only
# (the default tier compares :fast with :reference over one short interval). Pinned: the lab state against the dense
# solve, the solver's states Hermitian to the bit for :fast, the trace. The drive x on axis 1 rides on x ⊗ x. In the
# default tier the noisy [3, 4] with :fast, and :reference on the host.
mt_spre(A) = kron(Matrix{ComplexF64}(I, size(A)...), A)
mt_spost(B) = kron(transpose(B), Matrix{ComplexF64}(I, size(B)...))
mt_superH(H) = -im * (mt_spre(H) - mt_spost(H))
mt_superD(L) = kron(conj(L), L) - (mt_spre(L' * L) + mt_spost(L' * L)) / 2
mt_sop(S, N) = Qobj(sparse(S); type=SuperOperator(), dims=MT_QTExt._liouville_dims(N))
mt_tight(L, ρ0, tl; kw...) = mesolve(L, ρ0, tl; reltol=1e-11, abstol=1e-13, progress_bar=Val(false), kw...)
@testset "GAP 9: mesolve against a dense Liouvillian built here" begin
    for ns in ([3, 4], [2, 3, 2]), noise in (false, true)
        _SLOW_FAST || (ns == [3, 4] && noise) || continue
        sys, ch, terms = mt_gnode(ns); N = prod(ns); n = length(ns); rng = MersenneTwister(N)
        hd = Any[(1, :x) => MT_F0, (n, :y) => MT_F2]; nz = mt_noisy(ns, rng)
        kw = noise ? merge(nz, (; c_ops=Any[nz.c_ops..., (port_operator(sys, (ch[1].mode, Port(:y, 0))), 0.2)])) : (;)
        Ls = mt_cops(ns, kw)
        for (a, R) in something(get(kw, :jumps, nothing), ()), s in 1:ns[a], l in 1:ns[a]
            (l == s || R[l, s] == 0) || push!(Ls, mt_onaxis(ns, a, mt_E(ns[a], l, s, sqrt(R[l, s]))))
        end
        for (a, g) in something(get(kw, :dephasing, nothing), ()), l in 1:ns[a]
            g[l] == 0 || push!(Ls, mt_onaxis(ns, a, mt_E(ns[a], l, l, sqrt(2g[l]))))
        end
        S0 = mt_superH(2π * mt_H0(ch, terms)) + sum(mt_superD, Ls; init=zeros(ComplexF64, N^2, N^2))
        Ld = QobjEvo((mt_sop(S0, N), (mt_sop(mt_superH(2π * mt_onaxis(ns, 1, ch[1].operators[:x])), N), MT_F0),
                      (mt_sop(mt_superH(2π * mt_onaxis(ns, n, ch[n].operators[:y])), N), MT_F2)))
        ρ0 = mt_herm(N; seed=3); tl = [0.0, 1.0, 2.5]
        refs = [Array(s.data) for s in mt_tight(Ld, Qobj(ρ0; dims=N), tl).states]
        @test norm(refs[end] - refs[1]) > 0.1                                           # the state moves
        for frame in (:lab, :interaction), on in MT_DEVICES, kern in (:fast, :reference)
            ns == [2, 3, 2] && kern === :reference && continue
            _SLOW_FAST || kern === :fast || on === Array || continue
            L, fr = drive_liouvillian(sys, mt_drives(ch, hd); basis=:bare, frame, on, kernels=kern, kw...)
            kern === :fast && @test isempty(mt_fast(L).drives[1])
            sol = mt_tight(L, Qobj(on(ρ0); dims=N), tl)
            labs = [Array(to_lab(fr, sol.states[k], tl[k]).data) for k in eachindex(tl)]
            @test maximum(k -> norm(labs[k] - refs[k]), eachindex(tl)) <= 1e-8
            @test maximum(X -> abs(tr(X) - 1), labs) <= 1e-10
            kern === :fast && @test all(s -> (X = Array(s.data); X == X'), sol.states)
        end
    end
end
println("kernels=:fast, the adopted GAP testsets, the largest ‖fast − oracle‖ / (size of the terms) in mt_check: ", MT_WORST[])

# ---- kernels=:fast of the bare drive_liouvillian against an oracle of its own, with a drive that rides on a term of
#      H0 in most testsets and the riding drives in every form at the end. The oracle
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
#      written from the same list, terms = [(coefficient, [(axis, port), ...]), ...]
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
# The tables on the 2k-index array of ρ, for child a the collapse operators √R[l, s] |l⟩⟨s| and √(2 g[l]) |l⟩⟨l|.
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
# the same size without a singular value decomposition of a large matrix, ‖H‖₂ of a Hermitian H from its eigenvalues,
# and ‖M on one axis‖₂ = ‖M‖₂
mt_normH(H) = maximum(abs, eigvals(Hermitian(H)))
mt_normsq(kw) = sum(c -> c isa Pair ? opnorm(Matrix{ComplexF64}(Array(c.second)))^2 : c isa Tuple ? abs2(c[2]) * opnorm(mt_dense(c[1]))^2 : opnorm(mt_dense(c))^2,
                     something(get(kw, :c_ops, nothing), ()); init=0.0)
# the tolerance of one comparison, with the rounding of Ω t at large t as `_fast_tol` of test_bare_fast.jl
mt_tol(s, Ω, t) = 1e-13 * s + 4eps() * maximum(abs, Ω; init=0.0) * abs(t) * s
mt_relerr(x, y) = norm(x - y) / norm(y)
mt_msg(f) = try f(); "ACCEPTED" catch e; String(first(split(sprint(showerror, e), '\n'))) end
# the steps of the fast object as text, L n a left product, r n and c n a real and a complex factor, † the adjoint pass
function mt_steps(prog)
    prog === nothing && return "ref"
    return join((s.kind == 2 ? "†" : s.left ? "L$(s.n)" : (isempty(s.Gr) ? "c" : "r") * "$(s.n)" for s in prog), ",")
end
mt_fast(L) = L.data.op::MT_QTExt.BareFast
# the rides of a fast object as (form, the drives) per ridden step in the order of H0, the drives with a program of
# their own, and an object built from the keys of `hd`
mt_rides(F) = [(s.fold ? :fold : :join, copy(s.ks)) for s in something(F.H0, []) if !isempty(s.ks)]
mt_own(F) = [k for k in eachindex(F.drives) if F.drives[k] !== nothing && !isempty(F.drives[k])]
mt_build(sys, ch, hd, on; kernels=:fast, frame=:lab, kw...) = first(drive_liouvillian(sys, mt_drives(ch, hd); basis=:bare, frame, on, kernels, kw...))

# One node of given systems, :fast against the oracle and :reference in both frames at each t on each device, the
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

# ---- A complex factor with a tiny imaginary or a tiny real part. With ρ = R real symmetric the two parts of
# the answer separate, −i c [S + iεK, R] = −i c [S, R] + c ε [K, R], and the small part is a product of real matrices
# that a plain complex product forms without cancellation. `:fast` gives the small part to rounding of its own size on
# both devices at 4, 64 and 65 levels on the first, middle and last axis, as a drive port alone, as a drive port that
# rides on a coupling term x ⊗ G, and as a dense collapse operator. So does `:reference` on the host.
# `:reference` on the device does not at 48 levels and more (the reference path on the device, at rounding of the size of the
# terms, pinned at that measure in test_bare_fast.jl), so it is compared here below 48 levels only.
const MT_SMALL_DRIVE = _SLOW_FAST ? [([3, 4], 2), ([4, 3], 1), ([3, 64], 2), ([64, 3], 1), ([2, 65, 2], 2), ([3, 65], 2), ([2, 64, 2], 2)] :
                                   [([4, 3], 1), ([2, 64, 2], 2), ([3, 65], 2)]
const MT_SMALL_COP = _SLOW_FAST ? [([3, 4], 2), ([3, 64], 2), ([65, 2], 1), ([2, 64, 2], 2)] : [([3, 4], 2), ([65, 2], 1)]
@testset "bare kernels=:fast, own oracle, a complex factor with a tiny imaginary or real part keeps the small part of the answer" begin
    for (ns, a) in MT_SMALL_DRIVE, kind in (:tinyimag, :tinyreal), ε in (_SLOW_FAST ? (1e-8, 1e-25) : (1e-25,)), ride in (false, true)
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
    for (ns, a) in MT_SMALL_COP, kind in (:tinyimag, :tinyreal), ε in (_SLOW_FAST ? (1e-8, 1e-25) : (1e-25,))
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

# ---- The real-factor rule by route. Every local M passes the eps² rule as given, so
# imaginary parts of 1e-40 on a diagonal M are dropped and its damping table is real, as they are on a dense M, and
# the object is the one of real(M) to the bit. Imaginary parts of 1e-20 are kept on either route and the imaginary
# part of the answer is right to rounding of its own size. The storage and the bits are pinned again with a drive that
# folds into a coupling x ⊗ x. Its commutator is imaginary on a real R, so the small imaginary part is checked without.
@testset "bare kernels=:fast, own oracle, tiny imaginary parts of a local M by route, kept over the threshold, dropped under it" begin
    for (ns, a) in (([3, 4], 2), ([3, 64], 2)), ε in (1e-20, 1e-40)
        n = ns[a]; N = prod(ns); rng = MersenneTwister(n + 27)
        d = 0.5 .+ rand(rng, n); e = randn(rng, n); R = mt_sym(rng, N)
        sys, ch, terms = mt_gnode(ns; terms=mt_zero_terms(ns), energies=mt_zeroE(ns))
        Md = Matrix(Diagonal(d .+ im .* ε .* e)); Mx = copy(Md); Mx[1, 2] = 1e-3
        out(M, on) = mt_out(first(drive_liouvillian(sys, Pair[]; basis=:bare, frame=:lab, on, kernels=:fast, c_ops=Any[a => M])), on, R, N)
        rterms = Any[mt_zero_terms(ns)..., (0.07, [(1, :x), (2, :x)])]; rsys, rch, _ = mt_gnode(ns; terms=rterms, energies=mt_zeroE(ns))
        rbuild(M, on) = mt_build(rsys, rch, Any[(2, :x) => MT_F0], on; c_ops=Any[a => M])
        rout(M, on) = mt_out(rbuild(M, on), on, R, N)
        for on in MT_DEVICES
            kept = ε > eps()^2 * maximum(abs, Md)
            F = mt_fast(first(drive_liouvillian(sys, Pair[]; basis=:bare, frame=:lab, on, kernels=:fast, c_ops=Any[a => Md])))
            @test F.ndense == 0 && eltype(F.tab.dtab) == (kept ? ComplexF64 : Float64)
            if kept
                @test mt_relerr(imag(out(Md, on)), mt_imag_exact(ns, a, Diagonal(d), Diagonal(ε .* e), R)) <= 1e-13
            else
                @test out(Md, on) == out(real(Md), on)
            end
            Fr = mt_fast(rbuild(Md, on))
            @test mt_rides(Fr) == [(:fold, [1])] && Fr.ndense == 0 && eltype(Fr.tab.dtab) == (kept ? ComplexF64 : Float64)
            kept || @test rout(Md, on) == rout(real(Md), on)
            Fx = mt_fast(first(drive_liouvillian(sys, Pair[]; basis=:bare, frame=:lab, on, kernels=:fast, c_ops=Any[a => Mx])))
            @test Fx.ndense == 0 && Fx.nbanded == 1 && (eltype(Fx.banded.W) === ComplexF64) == (ε > eps()^2 * maximum(abs, Mx))
            if ε > eps()^2 * maximum(abs, Mx)
                @test mt_relerr(imag(out(Mx, on)), mt_imag_exact(ns, a, real(Mx), imag(Mx), R)) <= 1e-13
            else
                @test out(Mx, on) == out(real(Mx), on)
            end
        end
    end
end

# ---- Where the rule bites (documented, pinned from both sides). c|1⟩⟨1| + iB as a collapse operator on a state
# with no weight on level 1. The exact answer is the dissipator of B. While c eps² is under the smallest imaginary
# entry of B the answer is exact (the suite goes to c = 1e25), once it is over the largest one B is dropped whole and
# the answer is zero where `:reference` is exact. The boundary depends on the entries of B, not on c alone. Then again
# with a drive that folds into a coupling x ⊗ x, where the loss leaves the commutator alone.
@testset "bare kernels=:fast, own oracle, one entry far larger than the imaginary parts, both sides of the documented threshold" begin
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
        @test norm(res(cabove, :fast)) <= 1e-13 * norm(exact)                            # the documented loss, B is dropped, the answer is zero
        rterms = Any[mt_zero_terms(ns)..., (0.07, [(1, :x), (2, :x)])]; rsys, rch, _ = mt_gnode(ns; terms=rterms, energies=mt_zeroE(ns))
        hd = Any[(2, :x) => MT_F0]; H = mt_H(rch, rterms, hd, 0.3)
        comm = mt_lind(H, Matrix{ComplexF64}[], ρ); full = mt_lind(H, [LB], ρ)
        rres(c, kern) = (M = copy(B); M[1, 1] = c; mt_out(mt_build(rsys, rch, hd, on; kernels=kern, c_ops=Any[2 => M]), on, ρ, N))
        @test mt_rides(mt_fast(mt_build(rsys, rch, hd, on))) == [(:fold, [1])]
        @test mt_relerr(rres(cbelow, :fast), full) <= 1e-13 && mt_relerr(rres(cabove, :reference), full) <= 1e-13
        @test mt_relerr(rres(cabove, :fast), comm) <= 1e-13                              # B dropped, the commutator kept
    end
end

# ---- Child sizes and arrangements the suite does not reach in either tier, very unequal children, a prime
# axis, a one-level child between others, seven children, 127 levels in front. Coherent and with a dense complex and a
# dense real operator on the largest child, a diagonal one in the middle, dense ones on the first and last child, a
# rate table and dephasing, three drives, the one on axis 1 riding on the coupling term x ⊗ x. Against the oracle and
# `:reference`, both frames, both devices. [5, 1, 3] in the default tier.
@testset "bare kernels=:fast, own oracle, awkward child sizes on both devices" begin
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

# ---- The mode product on the device over the branches of the work-group rule, run and not only counted. The
# suite's default tier runs three shapes and checks the rule by arithmetic. Here n = 1 to 127 (primes, 31, 33, 64, 65),
# P = 1, 7, 8, 9, a prime under 256, 256, a prime above it, 1021, and Q = 1 to 1000, a real and a complex factor
# (a third of the shapes in the default tier), and on the device the share τ X of a riding drive, real and complex.
# One NaN or Inf in X reaches only its own fiber, and X of size 1e-310 or 1e290 gives the dense product.
function mt_mode_ref(Y0, X, G, P, n, Q, α, β)
    T = reshape(reshape(permutedims(reshape(X, P, n, Q), (1, 3, 2)), P * Q, n) * G, P, Q, n)
    return reshape(α .* permutedims(T, (1, 3, 2)) .+ β .* reshape(Y0, P, n, Q), size(X))
end
@testset "bare kernels=:fast, own oracle, the mode product at awkward (P, n, Q) on the device, and non-finite entries" begin
    rng = MersenneTwister(1); worst = 0.0; count_ = 0
    for n in (1, 2, 3, 31, 33, 64, 65, 127), P in (1, 7, 8, 9, 251, 256, 257, 1021), Q in (1, 3, 64, 65, 1000)
        P * n * Q <= 150_000 || continue
        _SLOW_FAST || (n + P + Q) % 3 == 0 || continue
        X = randn(rng, ComplexF64, P * n, Q); Y0 = randn(rng, ComplexF64, P * n, Q)
        for (G, α, β) in ((randn(rng, n, n), 0.3 - 0.7im, 1.0), (randn(rng, ComplexF64, n, n), -0.5, 0.25 - 0.5im))
            for on in MT_DEVICES, τ in (on === Array ? (0.0,) : (0.0, 0.4, 0.3 - 0.2im))
                ref = mt_mode_ref(Y0, X, G, P, n, Q, α, β) + τ * X; scale = abs(α) * norm(X) * norm(G) + abs(τ) * norm(X) + abs(β) * norm(Y0)
                Y = on(copy(Y0)); MT_KF._bare_mode!(Y, on(X), on === Array ? complex.(G) : on(G), P, n, Q, α, β, τ)
                e = norm(Array(Y) - ref) / scale; worst = max(worst, e); count_ += 1
                e <= 1e-13 || @test (P, n, Q, eltype(G), on, τ) === nothing         # names the failing case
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

# ---- Terms and drives the fast tests do not have, a joint drive (a key of two and of three ports, one of them
# diagonal), a purely imaginary port in a term and as a drive, and a term with a complex coefficient (i times a real
# antisymmetric port times a real symmetric one is Hermitian). The drive on the imaginary port rides on its one-factor
# term.
@testset "bare kernels=:fast, own oracle, joint drives, an imaginary port, a complex coefficient" begin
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

# ---- State between calls. Objects of the same and of different dims, on the host and on the device, :fast and
# :reference, applied in a random order with different (p, t), and every application gives the bits of its first. The
# suite applies one object at a time (copies of one object apart). A host object used right after a device object of
# the same dims is in the list. Then four distinct objects, and four deep copies of one, applied from four tasks. The
# drive x on axis 1 rides on the term x ⊗ x wherever there are two children. Fewer objects and calls in the default tier.
mt_noisy(ns, rng) = (n = length(ns); (; c_ops=Any[n => 0.2 * randn(rng, ComplexF64, ns[n], ns[n]), 1 => Matrix(Diagonal(0.2 .* randn(rng, ComplexF64, ns[1]))),
                                                   1 => 0.2 * randn(rng, ns[1], ns[1]), n => mt_E(ns[n], 1, 2, 0.3 - 0.1im)],
                                      jumps=[n => mt_few_rates(ns[n])], dephasing=[1 => mt_randg(ns[1], 3)]))
mt_pdrv(n) = Any[(1, :x) => (p, t) -> p[1] * cos(p[2] * t), (n, :y) => (p, t) -> p[1] * 0.4 * sin(t) + 0.01]
mt_call(L, v, t, p) = (w = similar(v); L.data(w, v, v, p, t); Array(w))
@testset "bare kernels=:fast, own oracle, objects interleaved on both devices, and on tasks, repeat their bits" begin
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

# ---- Densities far from size one. The equation is linear, so the result for c ρ is c times the result for ρ
# (to rounding) for c from 1e-300 to 1e290, Hermitian to the bit. A NaN or an Inf in ρ shows in the output of both
# kernels on both devices (it is not masked), and the object gives the bits of before on the next clean input.
@testset "bare kernels=:fast, own oracle, tiny, huge and non-finite densities" begin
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

# ---- A solve from start to end in the default tier against a Liouvillian written here as one dense matrix per
# coefficient (spre, spost and the dissipators by `kron`, nothing of the package), coherent and with every kind of
# noise, both frames, both devices, :fast and :reference. The suite has such a solve for :fast in the slow tier only
# (the default tier compares :fast with :reference over one short interval). Pinned are the lab state against the dense
# solve, the solver's states Hermitian to the bit for :fast, the trace. The drive x on axis 1 rides on x ⊗ x. In the
# default tier the noisy [3, 4] with :fast, and :reference on the host.
mt_spre(A) = kron(Matrix{ComplexF64}(I, size(A)...), A)
mt_spost(B) = kron(transpose(B), Matrix{ComplexF64}(I, size(B)...))
mt_superH(H) = -im * (mt_spre(H) - mt_spost(H))
mt_superD(L) = kron(conj(L), L) - (mt_spre(L' * L) + mt_spost(L' * L)) / 2
mt_sop(S, N) = Qobj(sparse(S); type=SuperOperator(), dims=MT_QTExt._liouville_dims(N))
mt_tight(L, ρ0, tl; kw...) = mesolve(L, ρ0, tl; reltol=1e-11, abstol=1e-13, progress_bar=Val(false), kw...)
@testset "bare kernels=:fast, own oracle, mesolve against a dense Liouvillian built here" begin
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
# ---- Riding drives against the oracle of this file. The shapes of a ride for a coefficient c of the hosting term
#      (the terms, the riding drive and its form).
const MT_RIDE_SHAPES = (("a fold, the factor on axis 2", [3, 4], c -> Any[(c, [(1, :x), (2, :x)])], (2, :x), :fold),
                        ("a fold, the factor on axis 1", [3, 4], c -> Any[(c, [(1, :x), (2, :x)])], (1, :x), :fold),
                        ("a fold on axes 2 and 3", [2, 3, 4], c -> Any[(0.0, [(1, :num)]), (c, [(2, :x), (3, :x)])], (3, :x), :fold),
                        ("a fold into a complex partner", [3, 4], c -> Any[(c, [(1, :y), (2, :x)])], (2, :x), :fold),
                        ("a join", [3, 4], c -> Any[(0.0, [(1, :num)]), (c, [(2, :x)])], (2, :x), :join))

# The coefficient of the term that hosts a ride and the value of the riding drive at the ends of the range. A fold
# applies κ' S ×mid A + τ S with τ = Σ α_k f_k and divides by nothing. A hosting coefficient from 1e-300 to 1e300 on
# a partner of size one (0.07 in the default tier, where the drive's share is of the size of the term), a subnormal
# one down to 5e-324 (with the drive off and on, on a fresh object too) and one drive whose product with 2π stays
# finite (f = 1e150 on c = 1e-200, f = 2e307 on c = 0.07, the density scaled to keep the answer finite) give the answer
# to rounding of the size of the terms, in every form on both devices. Several drives, and partners far from size
# one, are in the testsets of the top of the range further down.
@testset "bare kernels=:fast, riding drives, the hosting coefficient from 5e-324 to 1e300 and drive values to 2e307" begin
    for (label, ns, mk, port, form) in MT_RIDE_SHAPES, c in (_SLOW_FAST ? (1e-300, 1e-200, 1e-30, 0.07, 1e30, 1e200, 1e300) : (0.07, 1e300))
        terms = mk(c); sys, ch, _ = mt_gnode(ns; terms); hd = Any[port => MT_F0]
        @test mt_check(sys, ch, terms, hd, (;); ts=(0.0, 0.7), frames=_SLOW_FAST ? (:lab, :interaction) : (:lab,))
        for on in MT_DEVICES
            @test mt_rides(mt_fast(mt_build(sys, ch, hd, on))) == [(form, [1])]
        end
    end
    for (label, ns, mk, port, form) in MT_RIDE_SHAPES, c in (_SLOW_FAST ? (1e-310, 5e-324) : (5e-324,)), fv in (0.0, 0.05), on in MT_DEVICES
        terms = mk(c); sys, ch, _ = mt_gnode(ns; terms); N = prod(ns); ρ = mt_herm(N); hd = Any[port => (p, t) -> fv]
        H = mt_H(ch, terms, hd, 0.3); exact = mt_lind(H, Matrix{ComplexF64}[], ρ); tol = 1e-13 * mt_normH(H) * norm(ρ)
        @test norm(mt_out(mt_build(sys, ch, hd, on; kernels=:reference), on, ρ, N) - exact) <= tol
        Lf = mt_build(sys, ch, hd, on); v = on(vec(ρ))
        @test mt_rides(mt_fast(Lf)) == [(form, [1])]
        @test all(isfinite, Array(mul!(similar(v), Lf.data, v)))                      # a fresh object, the drives off
        W = mt_out(Lf, on, ρ, N)
        @test norm(W - exact) <= tol && W == W'
    end
    for (c, fv, sc) in ((1e-200, 1e150, 1e-150), (0.07, 2e307, 1e-300)), (label, ns, mk, port, form) in MT_RIDE_SHAPES[[1, 2, 4, 5]], on in MT_DEVICES
        terms = mk(c); sys, ch, _ = mt_gnode(ns; terms); N = prod(ns); ρ = sc .* mt_herm(N); hd = Any[port => (p, t) -> fv]
        H = mt_H(ch, terms, hd, 0.3); exact = mt_lind(H, Matrix{ComplexF64}[], ρ); tol = 1e-13 * mt_normH(H) * norm(ρ)
        @test norm(mt_out(mt_build(sys, ch, hd, on; kernels=:reference), on, ρ, N) - exact) <= tol
        W = mt_out(mt_build(sys, ch, hd, on), on, ρ, N)
        @test norm(W - exact) <= tol && W == W'
    end
end

# Equal as stored, over the element types and wrappers a port may come in. A term factor in Float64 hosts the drive on
# the same numbers given as Int, Float32, BigFloat, Rational, Complex{Int}, ComplexF64 with a zero of either sign in
# the imaginary part, sparse, Symmetric, Hermitian, an adjoint or a transpose wrapper, and with imaginary parts of
# 1e-40. One entry 0.0 against -0.0 is not equal (the drive keeps its own product). Every case against the oracle and
# :reference.
@testset "bare kernels=:fast, riding drives, ports equal as stored in other element types and wrappers" begin
    Xi = rand(MersenneTwister(1), -3:3, 4, 4); Xi = Xi + Xi'; Xi[1, 2] = Xi[2, 1] = 0; Xf = Float64.(Xi)
    Xm = copy(Xf); Xm[1, 2] = -0.0
    variants = Any[(Xi, true), (Float32.(Xi), true), (BigFloat.(Xi), true), (Rational{Int}.(Xi), true), (Complex{Int}.(Xi), true), (complex.(Xf, -0.0), true),
                   (sparse(Xf), true), (Symmetric(Xf), true), (Hermitian(ComplexF64.(Xi)), true), (Xf', true), (transpose(Xf), true),
                   (Xf + 1e-40im * (triu(ones(4, 4), 1) - tril(ones(4, 4), -1)), true), (Xm, false)]
    for (hostM, hostlabel) in ((Xf, "Float64"), (ComplexF64.(Xi), "ComplexF64")), (drvM, rides) in (_SLOW_FAST || hostlabel == "Float64" ? variants : variants[[1, 13]])
        terms = Any[(0.07, [(1, :x), (2, :host)])]; hd = Any[(2, :drv) => MT_F0]
        sys, ch, _ = mt_gnode([3, 4]; terms, extra=[Dict{Symbol,Any}(), Dict{Symbol,Any}(:host => hostM, :drv => drvM)])
        @test mt_check(sys, ch, terms, hd, (;); ts=(0.7,))
        for on in MT_DEVICES
            F = mt_fast(mt_build(sys, ch, hd, on))
            @test (mt_rides(F) == [(:fold, [1])]) == rides && isempty(mt_own(F)) == rides
        end
    end
end

# The same matrix on two and on three axes. A drive rides only on a factor of its own axis, a term hosts the first
# factor asked for and the drive on its other factor keeps its product, and with a one-factor term and a two-factor
# term of the same matrix each drive takes the first term of its axis in the order of H0.
@testset "bare kernels=:fast, riding drives, the same matrix on several axes" begin
    S = randn(MersenneTwister(2), 3, 3); S = (S + S') / 2
    cases = (([3, 3], Any[(0.07, [(1, :s), (2, :s)])], Any[(1, :s) => MT_F0], [(:fold, [1])], Int[]),
             ([3, 3], Any[(0.07, [(1, :s), (2, :s)])], Any[(2, :s) => MT_F0], [(:fold, [1])], Int[]),
             ([3, 3], Any[(0.07, [(1, :s), (2, :s)])], Any[(1, :s) => MT_F0, (2, :s) => MT_F2], [(:fold, [1])], [2]),
             ([3, 3], Any[(0.07, [(1, :s), (2, :s)])], Any[(2, :s) => MT_F0, (1, :s) => MT_F2], [(:fold, [1])], [2]),
             ([3, 3, 3], Any[(0.07, [(1, :s), (3, :s)]), (0.0, [(2, :num)])], Any[(2, :s) => MT_F0], Tuple{Symbol,Vector{Int}}[], [1]),
             ([3, 3, 3], Any[(0.07, [(1, :s), (3, :s)]), (0.0, [(2, :num)])], Any[(3, :s) => MT_F0, (2, :s) => MT_F2, (1, :s) => MT_F3], [(:fold, [1])], [2, 3]),
             ([3, 3, 3], Any[(0.07, [(2, :s)]), (0.05, [(1, :s), (3, :s)])], Any[(1, :s) => MT_F0, (2, :s) => MT_F2, (3, :s) => MT_F3], [(:join, [2]), (:fold, [1])], [3]),
             ([3, 3, 3], Any[(0.07, [(2, :s)]), (0.05, [(1, :s), (3, :s)])], Any[(3, :s) => MT_F0, (3, :s) => MT_F2], [(:fold, [1, 2])], Int[]))
    for (ns, terms, hd, rides, own) in cases
        sys, ch, _ = mt_gnode(ns; terms, extra=[Dict{Symbol,Any}(:s => S) for _ in ns])
        @test mt_check(sys, ch, terms, hd, (;); ts=(0.0, 0.7))
        for on in MT_DEVICES
            F = mt_fast(mt_build(sys, ch, hd, on))
            @test mt_rides(F) == rides && mt_own(F) == own
        end
    end
end

# Random structures. Seeded random nodes of one to four children (one level to five, now and then 33), one to six terms
# of one to three factors drawn from real, complex, imaginary, diagonal, identity and zero-diagonal ports, a second key
# with the same matrix, real antisymmetric and general factors in Hermitian combinations (i c K ⊗ B, K ⊗ K,
# z G ⊗ B + z̄ G† ⊗ B, z T ⊗ B + z̄ Tᵀ ⊗ B with complex z), coefficients from 1e-200 to 30, up to five drives most of
# them on a factor of a term, and random noise. Each against the oracle and :reference on both devices in both frames,
# and folds and joins must occur on each device. 10 nodes in the default tier, 120 in the slow one.
function mt_pool(n, rng)
    sym(A) = (A + A') / 2
    X = sym(randn(rng, n, n)); Y = sym(randn(rng, ComplexF64, n, n)); K = randn(rng, n, n); K = (K - K') / 2
    Z = sym(randn(rng, n, n)); Z[diagind(Z)] .= 0.0; T = randn(rng, n, n); G = randn(rng, ComplexF64, n, n)
    return Dict{Symbol,Any}(:x => X, :y => Y, :num => Matrix(Diagonal(0.0:n-1)), :k => im * K, :ra => K, :id => Matrix(1.0I, n, n), :z => Z, :x2 => copy(X),
                            :xe => X + 1e-40im * K, :t => T, :tt => Matrix(T'), :g => G, :gd => Matrix(G'))
end
const MT_HERM = (:x, :y, :num, :k, :id, :z, :x2, :xe)
const MT_RANDOM_MIN = _SLOW_FAST ? 5 : 1
function mt_random_case(rng)
    na = rand(rng, 1:4); ns = [rand(rng) < 0.12 ? 1 : rand(rng, 2:5) for _ in 1:na]
    rand(rng) < 0.08 && (ns[rand(rng, 1:na)] = 33)
    prod(ns) > 400 && (ns = min.(ns, 4))
    terms = Any[(0.0, [(k, :num)]) for k in 1:na]
    for _ in 1:rand(rng, 1:6)
        nf = min(na, rand(rng, (1, 2, 2, 2, 2, 3))); axs = sort(randperm(rng, na)[1:nf]); c = rand(rng, (0.07, -0.05, 1e-9, 30.0, 0.0, 1e-200, 0.3)); kind = rand(rng, 1:10)
        if kind <= 6 || nf == 1
            push!(terms, (c, [(a, rand(rng, MT_HERM)) for a in axs]))
        elseif kind == 7
            push!(terms, (im * c, [(a, i == 1 ? :ra : rand(rng, MT_HERM)) for (i, a) in enumerate(axs)]))
        elseif kind == 8
            push!(terms, (c, [(a, i <= 2 ? :ra : rand(rng, MT_HERM)) for (i, a) in enumerate(axs)]))
        else
            z = c * cis(rand(rng) * 2π); hs = [rand(rng, (:x, :z, :x2, :xe, :id)) for _ in axs]; j = rand(rng, 1:nf); (g, gd) = kind == 9 ? (:g, :gd) : (:t, :tt)
            push!(terms, (z, [(a, i == j ? g : hs[i]) for (i, a) in enumerate(axs)])); push!(terms, (conj(z), [(a, i == j ? gd : hs[i]) for (i, a) in enumerate(axs)]))
        end
    end
    hd = Any[]
    for k in 1:rand(rng, 0:5)
        a = rand(rng, 1:na); port = rand(rng, MT_HERM); w = randn(rng); amp = rand(rng, (0.05, -0.3, 0.0, 1e-9, 20.0, 1.0))
        cand = [(b, q) for (_, fs) in terms for (b, q) in fs if q in MT_HERM && q !== :num]
        rand(rng) < 0.75 && !isempty(cand) && ((a, port) = rand(rng, cand))
        push!(hd, (a, port) => rand(rng, ((p, t) -> amp * cos(w * t), (p, t) -> amp, (p, t) -> amp * sin(w * t), (p, t) -> complex(amp * (1 + t), 0.0))))
    end
    cops = Any[]
    for _ in 1:rand(rng, 0:3)
        a = rand(rng, 1:na); n = ns[a]; r = rand(rng, 1:4)
        push!(cops, a => (r == 1 ? 0.2 * randn(rng, ComplexF64, n, n) : r == 2 ? 0.2 * randn(rng, n, n) : r == 3 ? Matrix(Diagonal(0.3 .* randn(rng, ComplexF64, n))) :
                          mt_E(n, rand(rng, 1:n), rand(rng, 1:n), 0.3 - 0.1im)))
    end
    kw = isempty(cops) ? (;) : (; c_ops=cops)
    rand(rng) < 0.3 && (a = rand(rng, 1:na); kw = merge(kw, (; jumps=[a => mt_randR(ns[a], 3)])))
    rand(rng) < 0.3 && (a = rand(rng, 1:na); kw = merge(kw, (; dephasing=[a => mt_randg(ns[a], 4)])))
    return ns, [mt_pool(n, rng) for n in ns], terms, hd, kw
end
@testset "bare kernels=:fast, riding drives, random terms, drives and noise" begin
    rng = MersenneTwister(20261217); seen = Dict{Any,Int}(); bad = Int[]
    for c in 1:(_SLOW_FAST ? 120 : 10)
        ns, extra, terms, hd, kw = mt_random_case(rng)
        sys, ch, _ = mt_gnode(ns; seed=c, terms, extra)
        mt_check(sys, ch, terms, hd, kw; ts=(0.0, 0.7)) || push!(bad, c)
        for on in MT_DEVICES, (form, _) in mt_rides(mt_fast(mt_build(sys, ch, hd, on; kw...)))
            seen[(on, form)] = get(seen, (on, form), 0) + 1
        end
    end
    @test isempty(bad)                                                         # names the failing cases
    @test all(on -> get(seen, (on, :fold), 0) >= MT_RANDOM_MIN && get(seen, (on, :join), 0) >= MT_RANDOM_MIN, MT_DEVICES)
end

# The host buffer of a fold between objects. Out-of-place updates of one object, five of them with different
# coefficients applied 200 times in a random order, give the bits of five objects built alone, and so do updates of a
# deep copy. With the slow tests also deep
# copies with eight different (p, t) on eight tasks repeat their serial bits, and mesolve_map over a sweep of
# parameters gives the bits of the single solves, on both devices.
@testset "bare kernels=:fast, riding drives, a folded step shared by out-of-place copies" begin
    SMO = QuantumToolbox.SciMLOperators
    for (label, ns, mk, port, form) in MT_RIDE_SHAPES[_SLOW_FAST ? (1:4) : (1:2)], on in MT_DEVICES
        terms = mk(0.07); N = prod(ns); sys, ch, _ = mt_gnode(ns; terms); hd = Any[port => (p, t) -> p[1]]
        L = mt_build(sys, ch, hd, on); v = on(vec(mt_herm(N))); ps = [[0.05], [-0.4], [0.0], [3.0], [1e-9]]
        Ls = [SMO.update_coefficients(L.data, v, p, 0.3) for p in ps]
        solo = [Array(mt_rhs(mt_build(sys, ch, hd, on), v, 0.3; p)) for p in ps]
        rng = MersenneTwister(5)
        @test all(k -> Array(mul!(similar(v), Ls[k], v)) == solo[k], rand(rng, 1:5, 200))
        Ld = deepcopy(L.data)                                                  # a deep copy gives the same bits too
        @test all(k -> Array(mul!(similar(v), SMO.update_coefficients(Ld, v, ps[k], 0.3), v)) == solo[k], rand(rng, 1:5, 20))
    end
    for on in (_SLOW_FAST ? MT_DEVICES : ())
        ns = [3, 33]; terms = Any[(0.07, [(1, :x), (2, :x)]), (0.03, [(1, :y), (2, :y)])]; sys, ch, _ = mt_gnode(ns; terms); N = 99
        hd = Any[(1, :x) => (p, t) -> p[1] * cos(p[2] * t), (2, :y) => (p, t) -> p[1] * 0.4]
        L = mt_build(sys, ch, hd, on; frame=:interaction, c_ops=Any[2 => 0.1 * randn(MersenneTwister(1), ComplexF64, 33, 33)])
        @test mt_rides(mt_fast(L)) == [(:fold, [1]), (:fold, [2])]
        ps = [[0.05, 1.3], [-0.2, 0.4], [0.0, 1.0], [1.0, 0.1], [0.3, 2.0], [1e-9, 0.0], [-3.0, 0.7], [0.07, 0.07]]
        v = on(vec(mt_herm(N))); Ls = [deepcopy(L.data) for _ in ps]
        call(k) = (w = similar(v); Ls[k](w, v, v, ps[k], 0.1k); Array(w))
        serial = [call(k) for k in eachindex(ps)]; bad = Threads.Atomic{Int}(0)
        @sync for k in eachindex(ps)
            Threads.@spawn for it in 1:40
                call(k) == serial[k] || Threads.atomic_add!(bad, 1)
            end
        end
        @test bad[] == 0
        ρs = [Qobj(on(mt_herm(N; seed=k)); dims=N) for k in 3:4]; tl = [0.0, 0.5]; as = [0.05, -0.2, 1.0]; ws = [1.3, 0.4]
        m = mesolve_map(L, ρs, tl; params=(as, ws), progress_bar=Val(false))
        @test all(m[i, j, k].states[end].data == mesolve(L, ρs[i], tl; params=(as[j], ws[k]), progress_bar=Val(false)).states[end].data for i in 1:2, j in 1:3, k in 1:2)
    end
end

# Circuits. Two transmons with kept leaves (the drive on transmon 1 folds into the coupling, the one on transmon 2
# keeps its product), three transmons with two extra couplings (every drive folds), and a raw charge axis beside a kept
# leaf (the drive on the raw axis is a diagonal and goes as :reference does, the one on the leaf folds into the
# coupling whose partner is the raw axis's diagonal). Against −i[H, ρ] with H from the dense operator and the dense
# ports of the node, in both frames on both devices.
@testset "bare kernels=:fast, riding drives, the couplings of transmon trees and a raw axis" begin
    n_(i) = (Symbol("phi_$i"), nport()); leaf(i, keep) = Node([Symbol("phi_$i") => ChargeBasis(8)]; solver=Dense(), keep, ports=[n_(i)])
    spec2 = load_spec(fixture("two_transmons.json")); θ2 = two_transmons_params(g=0.3)
    spec3 = load_spec(fixture("three_transmons.json")); θ3 = three_transmons_params(g=0.3); N3(i) = Factor(Symbol("phi_$i"), nport())
    cases = Any[(materialize(Node([leaf(1, lowest(4)), leaf(2, lowest(3))]; solver=Dense(), keep=lowest(12)), spec2, θ2), [n_(1) => MT_F0, n_(2) => MT_F2], [(:fold, [1])], [2], Int[]),
                (materialize(Node([leaf(1, lowest(3)), leaf(2, lowest(4)), leaf(3, lowest(3))]; solver=Dense(), keep=lowest(36)), spec3, θ3;
                             extra_terms=[Term(Coefficient(0.05), [N3(2), N3(3)]), Term(Coefficient(0.03), [N3(1), N3(3)])]),
                 [n_(1) => MT_F0, n_(2) => MT_F2, n_(3) => MT_F3], [(:fold, [1]), (:fold, [2]), (:fold, [3])], Int[], Int[]),
                (materialize(Node([:phi_1 => ChargeBasis(4), leaf(2, lowest(3))]; solver=Dense(), keep=lowest(12), ports=[n_(1), n_(2)]), spec2, θ2),
                 [n_(1) => MT_F0, n_(2) => MT_F2], [(:fold, [2])], Int[], [1])]
    for (sys, dr, rides, own, asref) in cases, on in MT_DEVICES, frame in (:lab, :interaction)
        node = sys.root.node; N = size(KronFreeCircuits.operator(sys, node), 1); ρ = mt_herm(N); t = 0.7
        H = 2π * (mt_dense(KronFreeCircuits.operator(sys, node)) + sum(f(MT_P0, t) * mt_dense(port_operator(sys, k)) for (k, f) in dr)); H = (H + H') / 2
        e = eigvals(Hermitian(H)); Lf, fr = drive_liouvillian(sys, dr; basis=:bare, frame, on, kernels=:fast); F = mt_fast(Lf)
        Ω = frame === :interaction ? fr.ω : Float64[]; s = (e[end] - e[1] + maximum(abs, Ω; init=0.0)) * norm(ρ)
        exact = frame === :lab ? mt_lind(H, Matrix{ComplexF64}[], ρ) : mt_lind(H, Matrix{ComplexF64}[], ρ, Ω, t)
        W = mt_out(Lf, on, ρ, N; t)
        @test norm(W - exact) <= mt_tol(s, Ω, t) && W == W'
        @test mt_rides(F) == rides && mt_own(F) == own && [k for k in eachindex(F.drives) if F.drives[k] === nothing] == asref
    end
end

# Solves from start to end with forms of a ride the other solves do not have. A fold read directly on the host (axes 2
# and 3), a join with two drives folded after the adjoint pass, and two drives folded into a complex partner
# (z G ⊗ x + z̄ G† ⊗ x), each with every kind of noise against a Liouvillian written as one dense matrix per
# coefficient, and from a pure state without noise against sesolve with the dense Hamiltonian. Both frames, both
# devices. The complex partner in the default tier, all three with the slow tests.
@testset "bare kernels=:fast, riding drives, mesolve with a direct fold, a join and a complex partner" begin
    rng = MersenneTwister(6); G3 = randn(rng, ComplexF64, 3, 3)
    cases = Any[([2, 3, 4], Any[(0.0, [(1, :num)]), (0.4, [(2, :x), (3, :x)]), (0.2, [(1, :x), (2, :y)])], Any[(3, :x) => MT_F0, (2, :y) => MT_F2], nothing, [(:fold, [1]), (:fold, [2])]),
                ([3, 4], Any[(0.3, [(2, :y)]), (0.4, [(1, :x), (2, :x)])], Any[(2, :y) => MT_F0, (1, :x) => MT_F2, (1, :x) => MT_F3], nothing, [(:join, [1]), (:fold, [2, 3])]),
                ([3, 4], Any[(0.3 * cis(0.7), [(1, :g), (2, :x)]), (0.3 * cis(-0.7), [(1, :gd), (2, :x)])], Any[(2, :x) => MT_F0, (2, :x) => MT_F2],
                 [Dict{Symbol,Any}(:g => G3, :gd => Matrix(G3')), Dict{Symbol,Any}()], [(:fold, [1, 2])])]
    for (ns, terms, hd, extra, rides) in (_SLOW_FAST ? cases : cases[3:3])
        sys, ch, _ = mt_gnode(ns; terms, extra); N = prod(ns); n = length(ns); tl = [0.0, 1.0, 2.5]
        kw = (; c_ops=Any[n => 0.2 * randn(rng, ComplexF64, ns[n], ns[n]), 1 => Matrix(Diagonal(0.2 .* randn(rng, ComplexF64, ns[1]))), 1 => 0.2 * randn(rng, ns[1], ns[1]),
                          n => mt_E(ns[n], 1, 2, 0.3 - 0.1im), (port_operator(sys, (ch[1].mode, Port(:y, 0))), 0.2)],
              jumps=[n => mt_randR(ns[n], 3)], dephasing=[1 => mt_randg(ns[1], 3)])
        Ls = mt_cops(ns, kw)
        for (a, R) in kw.jumps, s in 1:ns[a], l in 1:ns[a]
            (l == s || R[l, s] == 0) || push!(Ls, mt_onaxis(ns, a, mt_E(ns[a], l, s, sqrt(R[l, s]))))
        end
        for (a, g) in kw.dephasing, l in 1:ns[a]
            g[l] == 0 || push!(Ls, mt_onaxis(ns, a, mt_E(ns[a], l, l, sqrt(2g[l]))))
        end
        S0 = mt_superH(2π * mt_H0(ch, terms)) + sum(mt_superD, Ls; init=zeros(ComplexF64, N^2, N^2))
        Ld = QobjEvo((mt_sop(S0, N), ((mt_sop(mt_superH(2π * mt_onaxis(ns, a, ch[a].operators[k])), N), f) for ((a, k), f) in hd)...))
        ρ0 = mt_herm(N; seed=3); refs = [Array(s.data) for s in mt_tight(Ld, Qobj(ρ0; dims=N), tl).states]
        @test norm(refs[end] - refs[1]) > 0.1                                           # the state moves
        ψ0 = normalize(randn(MersenneTwister(9), ComplexF64, N))
        Hq = QobjEvo((Qobj(2π * mt_H0(ch, terms); dims=N), ((Qobj(2π * mt_onaxis(ns, a, ch[a].operators[k]); dims=N), f) for ((a, k), f) in hd)...))
        kets = [s.data for s in sesolve(Hq, Qobj(ψ0; dims=N), tl; reltol=1e-11, abstol=1e-13, progress_bar=Val(false)).states]
        for frame in (:lab, :interaction), on in MT_DEVICES
            L, fr = drive_liouvillian(sys, mt_drives(ch, hd); basis=:bare, frame, on, kernels=:fast, kw...)
            @test mt_rides(mt_fast(L)) == rides
            sol = mt_tight(L, Qobj(on(ρ0); dims=N), tl)
            labs = [Array(to_lab(fr, sol.states[k], tl[k]).data) for k in eachindex(tl)]
            @test maximum(k -> norm(labs[k] - refs[k]), eachindex(tl)) <= 1e-8 && maximum(X -> abs(tr(X) - 1), labs) <= 1e-10
            @test all(s -> (X = Array(s.data); X == X'), sol.states)
            Lp, fp = drive_liouvillian(sys, mt_drives(ch, hd); basis=:bare, frame, on, kernels=:fast)    # the pure state, no noise
            solp = mt_tight(Lp, Qobj(on(ψ0 * ψ0'); dims=N), tl)
            @test maximum(k -> norm(Array(to_lab(fp, solp.states[k], tl[k]).data) - kets[k] * kets[k]'), eachindex(tl)) <= 1e-8
        end
    end
end

# The bytes of a call with a ride. The host forms α G + τ I in a buffer of the step, in place, and sums the riders'
# share without a temporary, so a product with a fold, a fold after the adjoint pass, a join or three riders allocates no
# more than one of the same node without a ride, in both frames. The update before it allocates for the calls of the drives
# alone. The smallest of nine calls, as `@min_allocated`.
@testset "bare kernels=:fast, riding drives, a call with a ride allocates no more than one without" begin
    sys, ch, _ = mt_gnode([3, 4]; terms=Any[(0.07, [(1, :x), (2, :x)]), (0.02, [(2, :y)])])
    bytes(hd, frame) = (L = mt_build(sys, ch, hd, Array; frame); D = L.data; v = vec(mt_herm(12)); w = similar(v); D(w, v, v, nothing, 0.7);
                        (minimum((@allocated QuantumToolbox.SciMLOperators.update_coefficients!(D, v, nothing, 0.7)) for _ in 1:9), minimum((@allocated mul!(w, D, v)) for _ in 1:9), length(mt_rides(mt_fast(L)))))
    for frame in (:lab, :interaction)
        base = bytes(Any[(1, :y) => MT_F0], frame)
        @test base[3] == 0 && base[1] <= 32 && base[2] <= 1024
        for (hd, nr) in ((Any[(1, :x) => MT_F0], 1), (Any[(2, :x) => MT_F0], 1), (Any[(2, :y) => MT_F0], 1), (Any[(2, :x) => MT_F0, (2, :x) => MT_F2, (2, :y) => MT_F3], 2))
            b = bytes(hd, frame)
            @test b[3] == nr && b[1] <= 32length(hd) && b[2] <= base[2]
        end
    end
end

# A complex hosting coefficient. z G ⊗ x + z̄ G† ⊗ x with z = 0.3 cis θ and drives on x. The drives' share τ is
# complex in every fold, and both devices fold, into a complex G and into a real G = T alike (the device keeps T real
# and adds the complex share), for θ from 0 to π. Against the oracle and :reference.
@testset "bare kernels=:fast, riding drives, a complex hosting coefficient on a real and a complex partner" begin
    rng = MersenneTwister(9); G = randn(rng, ComplexF64, 3, 3); T = randn(rng, 3, 3)
    for (A, cplx) in ((G, true), (T, false)), θ in (0.0, 1e-3, 0.2, 0.7, 1.4, π)
        z = 0.3 * cis(θ); terms = Any[(z, [(1, :g), (2, :x)]), (conj(z), [(1, :gd), (2, :x)])]
        hd = Any[(2, :x) => MT_F0, (2, :x) => MT_F2, (1, :y) => MT_F3]
        sys, ch, _ = mt_gnode([3, 4]; terms, extra=[Dict{Symbol,Any}(:g => A, :gd => Matrix(A')), Dict{Symbol,Any}()])
        @test mt_check(sys, ch, terms, hd, (; c_ops=Any[2 => 0.2 * randn(rng, ComplexF64, 4, 4)]); ts=(0.0, 0.7))
        for on in MT_DEVICES
            F = mt_fast(mt_build(sys, ch, hd, on))
            @test mt_rides(F) == [(:fold, [1, 2])] && mt_own(F) == [3]
            @test isempty(only(s for s in F.H0 if s.fold).Gr) == cplx                       # the device keeps T real
        end
    end
end

# ---- Riding drives at the top of the floating-point range, against the Lindblad right-hand side in BigFloat (exact for
#      a coefficient near floatmax and a scaled density) and the size of the terms (the Frobenius norm of 2π H times
#      the norm of ρ). fv = [(axis, port) => value]. `:fast` forms 2π c, and for drives that share a product the sum of
#      their shares and on the host κ' A + τ I, before they meet the density (the `kernels` docstring). These testsets
#      pin the answer inside that range, the refusal at build of a coefficient whose product with 2π is not finite,
#      and the host fold that declines where κ' max|A| is not finite.
function mt_exact_big(ch, terms, fv, ρ)
    setprecision(BigFloat, 1024) do
        CB = Complex{BigFloat}; dims = mt_dims(ch)
        ax(a, M) = foldl(kron, reverse([b == a ? Matrix{CB}(M) : Matrix{CB}(I, dims[b], dims[b]) for b in eachindex(dims)]))
        H = sum(ax(a, Diagonal(big.(ch[a].energies))) for a in eachindex(ch))
        for (c, fs) in terms
            H += big(c) * prod(ax(a, ch[a].operators[k]) for (a, k) in fs)
        end
        for ((a, k), f) in fv
            H += big(f) * ax(a, ch[a].operators[k])
        end
        H *= 2 * big(π); ρb = Matrix{CB}(ρ)
        return ComplexF64.(-im * (H * ρb - ρb * H)), Float64(norm(H) * norm(ρb))
    end
end
mt_const(fv) = Any[port => ((p, t) -> f) for (port, f) in fv]

# A hosting coefficient whose product with the partner passes floatmax / 2π (c = 1e298 on x ⊗ (1e10 x)). On the host
# the fold would form κ' A with entries over floatmax, so the drive keeps its own product there, and the device, which
# applies κ' after the sum, folds. Both are right, with the drive on and off, directly and after the adjoint pass, and
# so is c = 2.8e297, where the host folds. Then the diagonal of the host's κ' A + τ I with c = 2.8e307 on x ⊗ x. A drive
# of either sign is right on the device, and on the host wherever the sum stays finite (the sign that cancels, and
# f = 1e307). The sign that adds is past the documented range on the host and is not asserted there.
@testset "bare kernels=:fast, riding drives, a hosting coefficient whose product with the partner passes floatmax / 2π" begin
    _, ch0, _ = mt_gnode([3, 4]; terms=Any[(0.07, [(1, :x), (2, :x)])])
    extra = [Dict{Symbol,Any}(:xb => 1e10 .* ch0[1].operators[:x]), Dict{Symbol,Any}(:xb => 1e10 .* ch0[2].operators[:x])]
    N = 12; ρ = 1e-305 .* mt_herm(N)
    shapes = ((c -> Any[(c, [(1, :x), (2, :xb)])], (1, :x)), (c -> Any[(c, [(1, :xb), (2, :x)])], (2, :x)))
    for (mkterms, port) in (_SLOW_FAST ? shapes : shapes[1:1]), c in (_SLOW_FAST ? (2.8e297, 1e298) : (1e298,))
        terms = mkterms(c); sys, ch, _ = mt_gnode([3, 4]; terms, extra)
        over = 2π * c * maximum(abs, extra[port[1] == 1 ? 2 : 1][:xb]) > floatmax()
        @test over == (c == 1e298)
        for fv in (_SLOW_FAST ? (0.0, 0.05) : (0.05,)), on in MT_DEVICES
            exact, s = mt_exact_big(ch, terms, [port => fv], ρ); hd = mt_const([port => fv])
            @test norm(mt_out(mt_build(sys, ch, hd, on; kernels=:reference), on, ρ, N) - exact) <= 1e-13 * s
            Lf = mt_build(sys, ch, hd, on); W = mt_out(Lf, on, ρ, N)
            @test mt_rides(mt_fast(Lf)) == (over && on === Array ? Tuple{Symbol,Vector{Int}}[] : [(:fold, [1])])
            @test norm(W - exact) <= 1e-13 * s && W == W'
            other = (port[1], :y); exact, s = mt_exact_big(ch, terms, [other => fv], ρ)     # the same term without a ride
            Ln = mt_build(sys, ch, mt_const([other => fv]), on); W = mt_out(Ln, on, ρ, N)
            @test isempty(mt_rides(mt_fast(Ln))) && norm(W - exact) <= 1e-13 * s && W == W'
        end
    end
    terms = Any[(2.8e307, [(1, :x), (2, :x)])]; sys, ch, _ = mt_gnode([3, 4]; terms); ρ = 1e-306 .* mt_herm(N)
    @test all(>(0), real.(diag(ch[2].operators[:x]))) && all(<(0), real.(diag(ch[1].operators[:x])))
    cases = (((1, :x), 2.8e307, true), ((1, :x), -2.8e307, false), ((2, :x), -2.8e307, true), ((2, :x), 2.8e307, false), ((2, :x), 1e307, false))
    for (port, fv, adds) in (_SLOW_FAST ? cases : cases[[1, 2]]), on in MT_DEVICES
        exact, s = mt_exact_big(ch, terms, [port => fv], ρ); hd = mt_const([port => fv])
        @test norm(mt_out(mt_build(sys, ch, hd, on; kernels=:reference), on, ρ, N) - exact) <= 1e-13 * s
        Lf = mt_build(sys, ch, hd, on); W = mt_out(Lf, on, ρ, N)
        @test mt_rides(mt_fast(Lf)) == [(:fold, [1])]
        adds && on === Array && continue                                           # past the documented range on the host
        @test norm(W - exact) <= 1e-13 * s && W == W'
    end
end

# Several riders. The shares are summed before they meet the density, on both devices, in a fold and in a join (where
# the sum joins the term's coefficient). Inside the documented range the answer is right. One rider of 2.8e307, two
# of 1.4e307 (their 2π sum still finite), two that cancel exactly (the bits of the drives off), and the same drives on
# a port that does not ride. Two riders of 1.5e307 each are past it, their 2π sum is not finite.
@testset "bare kernels=:fast, riding drives, riders whose 2π sum stays finite" begin
    N = 12; ρ = 1e-305 .* mt_herm(N)
    shapes = (("fold, axis 2", Any[(0.07, [(1, :x), (2, :x)])], (2, :x), :fold), ("fold, axis 1", Any[(0.07, [(1, :x), (2, :x)])], (1, :x), :fold),
              ("join", Any[(0.0, [(1, :num)]), (0.07, [(2, :x)])], (2, :x), :join))
    for (label, terms, port, form) in (_SLOW_FAST ? shapes : shapes[[1, 3]]), on in MT_DEVICES
        sys, ch, _ = mt_gnode([3, 4]; terms)
        out(pt, f1, f2; kernels=:fast) = (L = mt_build(sys, ch, mt_const([pt => f1, pt => f2]), on; kernels); (mt_out(L, on, ρ, N), L))
        for (f1, f2) in (_SLOW_FAST ? ((1.4e307, 1.4e307), (2.8e307, 0.0), (2e307, -2e307)) : ((1.4e307, 1.4e307), (2e307, -2e307)))
            exact, s = mt_exact_big(ch, terms, [port => f1, port => f2], ρ)
            s = max(s, 2π * ((abs(f1) + abs(f2)) * 1e-305))                                 # the size of the terms, not of their sum
            @test norm(first(out(port, f1, f2; kernels=:reference)) - exact) <= 1e-13 * s
            W, Lf = out(port, f1, f2)
            @test mt_rides(mt_fast(Lf)) == [(form, [1, 2])] && norm(W - exact) <= 1e-13 * s && W == W'
            other = (port[1], :y); exact, s2 = mt_exact_big(ch, terms, [other => f1, other => f2], ρ)
            W, Ln = out(other, f1, f2)                                                      # no ride, one product per drive
            @test isempty(mt_rides(mt_fast(Ln))) && norm(W - exact) <= 1e-13 * max(s, s2) && W == W'
        end
        @test first(out(port, 2e307, -2e307)) == first(out(port, 0.0, 0.0))                 # τ = 0 exactly, the bits of the drives off
    end
end

# τ between calls. One object through drive values that take τ to zero and back (the two compiled variants of the
# device kernel, the plain and the shifted product of the host), through −0.0, subnormal values, 1e300, NaN and ±Inf.
# Every call gives the bits of a fresh object at that value (nothing of the last call stays in the host buffer or in
# Z), agrees with :reference, is Hermitian to the bit, and NaN and Inf are not masked. Then two riders that cancel
# exactly, almost, and with a NaN in one of them. Every form, both frames and devices with the slow tests, a fold and
# a join in the lab frame by default.
@testset "bare kernels=:fast, riding drives, one object through τ = 0, −0.0, subnormal, huge, NaN and Inf" begin
    vals = Any[[0.05], [0.0], [-0.0], [5e-324], [0.0], [1e-300], [-0.05], [NaN], [0.05], [Inf], [0.0], [-Inf], [0.05], [1e300], [1e-18], [0.05]]
    two = Any[[0.05, -0.05], [0.05, 0.0], [0.05, -0.05 * (1 + 2.0^-40)], [NaN, 0.05], [0.05, 0.05], [0.0, NaN], [0.0, 0.0], [Inf, -Inf], [3.0, -3.0 + 1e-15],
              [5e-324, -5e-324], [0.05, 0.02]]
    for (label, ns, mk, port, form) in MT_RIDE_SHAPES[_SLOW_FAST ? (1:5) : [1, 5]], (ports, plist) in (([port], vals), ([port, port], two)), frame in (:lab, :interaction), on in MT_DEVICES
        _SLOW_FAST || (length(ports) == 1 && frame === :lab) || continue
        terms = mk(0.07); sys, ch, _ = mt_gnode(ns; terms); N = prod(ns); ρ = mt_herm(N); v = on(vec(ρ))
        hd = Any[pt => ((p, t) -> p[i]) for (i, pt) in enumerate(ports)]; dr = mt_drives(ch, hd)
        build(kernels) = drive_liouvillian(sys, dr; basis=:bare, frame, on, kernels)
        (Lf, fr) = build(:fast); Lr = first(build(:reference)); Ω = frame === :lab ? Float64[] : fr.ω
        @test mt_rides(mt_fast(Lf)) == [(form, collect(eachindex(ports)))]
        ok = true; bn = opnorm(Matrix{ComplexF64}(ch[port[1]].operators[port[2]])); h0 = mt_normH(mt_H(ch, terms, Any[], 0.3))
        for p in plist
            W = reshape(Array(mt_rhs(Lf, v, 0.3; p)), N, N); Wr = reshape(Array(mt_rhs(Lr, v, 0.3; p)), N, N)
            ok &= isequal(W, reshape(Array(mt_rhs(first(build(:fast)), v, 0.3; p)), N, N))
            if all(isfinite, p)
                s = (h0 + 2π * sum(abs, p) * bn + maximum(abs, Ω; init=0.0)) * norm(ρ)
                ok &= all(isfinite, W) && W == W' && norm(W - Wr) <= mt_tol(s, Ω, 0.3)
            else
                ok &= count(!isfinite, W) == N^2 == count(!isfinite, Wr)
            end
        end
        @test ok
    end
end

# A small share next to a term of size one. With f = 1e-6 on a hosting coefficient of 1 the drive's part of the answer,
# L(f) − L(0) on one object, is its exact part −2πi f [B, ρ] to 1e-8 of its own size (rounding of the size of the
# terms is 1e-10 of it), in every form on both devices. So a small nonzero τ is never taken as zero. And where the term
# gives exactly zero on the density (the partner acts on empty levels), the answer is right to rounding of its own size
# next to a hosting coefficient of 1e12 and of 1e300.
@testset "bare kernels=:fast, riding drives, a drive of 1e-6 riding on a term of size one keeps its part of the answer" begin
    f = 1e-6
    for (label, ns, mk, port, form) in MT_RIDE_SHAPES, on in MT_DEVICES
        terms = mk(1.0); sys, ch, _ = mt_gnode(ns; terms); N = prod(ns); ρ = mt_herm(N); v = on(vec(ρ))
        L = mt_build(sys, ch, Any[port => (p, t) -> p[1]], on)
        @test mt_rides(mt_fast(L)) == [(form, [1])]
        B = mt_onaxis(mt_dims(ch), port[1], ch[port[1]].operators[port[2]]); d = -2π * im * f * (B * ρ - ρ * B)
        D = reshape(Array(mt_rhs(L, v, 0.3; p=[f])) - Array(mt_rhs(L, v, 0.3; p=[0.0])), N, N)
        @test norm(D - d) <= 1e-8 * norm(d)
    end
    blk = zeros(4, 4); blk[3, 4] = blk[4, 3] = 1.0
    ρ = kron(Matrix(Diagonal([0.6, 0.4, 0.0, 0.0])), mt_herm(3)); ρ = (ρ + ρ') / 2
    for c in (1e12, 1e300), on in MT_DEVICES
        terms = Any[(c, [(1, :x), (2, :blk)])]; sys, ch, _ = mt_gnode([3, 4]; terms, extra=[Dict{Symbol,Any}(), Dict{Symbol,Any}(:blk => blk)])
        exact, _ = mt_exact_big(ch, terms, [(1, :x) => f], ρ)
        L = mt_build(sys, ch, mt_const([(1, :x) => f]), on); W = mt_out(L, on, ρ, 12)
        @test mt_rides(mt_fast(L)) == [(:fold, [1])] && norm(W - exact) <= 1e-14 * norm(exact) && W == W'
    end
end

# The bytes of a call with a ride on the device. A ride passes τ to the fiber kernel as a number or as `nothing` (two
# compiled variants). A call with a ride allocates no more than a call of the same node without one, with the drive on
# and off, in every form. The smallest of nine calls.
@testset "bare kernels=:fast, riding drives, on the device a call with a ride allocates no more than one without" begin
    if MT_GPU
        bytes(L, w, v, p) = (D = L.data; D(w, v, v, p, 0.3); minimum((@allocated D(w, v, v, p, 0.3)) for _ in 1:9))
        for (label, ns, mk, port, form) in MT_RIDE_SHAPES
            terms = mk(0.07); sys, ch, _ = mt_gnode(ns; terms); v = CuArray(vec(mt_herm(prod(ns)))); w = similar(v)
            Lf = mt_build(sys, ch, Any[port => (p, t) -> p[1]], CuArray); Ln = mt_build(sys, ch, Any[(port[1], :y) => (p, t) -> p[1]], CuArray)
            @test mt_rides(mt_fast(Lf)) == [(form, [1])] && isempty(mt_rides(mt_fast(Ln)))
            on_ = bytes(Lf, w, v, [0.05]); off = bytes(Lf, w, v, [0.0]); base = bytes(Ln, w, v, [0.05]); base0 = bytes(Ln, w, v, [0.0])
            @test off <= on_ <= base && off <= base0
        end
    end
end

# A term coefficient at and above floatmax / 2π = 2.86e307. :fast stores κ = −2πi c in its programs, so above it the
# build refuses the node with an ArgumentError that names the term, with a ride, without one and with no drive at
# all. :reference takes it and is right. Both kernels are right at c = 2.8e307.
@testset "bare kernels=:fast, a term coefficient at and above floatmax / 2π" begin
    N = 12; ρ = 1e-306 .* mt_herm(N); two = c -> Any[(c, [(1, :x), (2, :x)])]; one = c -> Any[(0.0, [(1, :num)]), (c, [(2, :x)])]
    cases = ((two, Any[]), (two, Any[(2, :x) => 0.05]), (two, Any[(2, :y) => 0.05]), (one, Any[(2, :x) => 0.05]))
    for (mkterms, fv) in (_SLOW_FAST ? cases : cases[[2, 4]]), c in (2.8e307, 3.0e307), on in MT_DEVICES
        terms = mkterms(c); sys, ch, _ = mt_gnode([3, 4]; terms); exact, s = mt_exact_big(ch, terms, fv, ρ); hd = mt_const(fv)
        @test norm(mt_out(mt_build(sys, ch, hd, on; kernels=:reference), on, ρ, N) - exact) <= 1e-13 * s
        if c > floatmax() / 2π
            m = mt_msg(() -> mt_build(sys, ch, hd, on))
            @test startswith(m, "ArgumentError: kernels=:fast cannot take term") && occursin("of H₀", m) && occursin("product with 2π is not finite", m)
            @test occursin("on the children of axes $(mkterms === two ? "1, 2" : "2") of the node", m)
        else
            W = mt_out(mt_build(sys, ch, hd, on), on, ρ, N)
            @test norm(W - exact) <= 1e-13 * s && W == W'
        end
    end
end

# The two other refusals of `_check_finite`. A separable diagonal of H0 whose product with 2π is not finite (an energy
# of 3e307 on axis 1) is refused by :fast at build and taken by :reference, and 2.8e307 is taken by both. A drive's
# port reaches the build as one term of coefficient one, the size of the port in its factor, so a port of entries
# 3e307 is taken by both kernels, and the refusal of a port's term is checked on that operator with its coefficient
# set to 3e307 by hand.
@testset "bare kernels=:fast, the diagonal of H0 and a drive port's term whose product with 2π is not finite" begin
    terms = Any[(0.07, [(1, :x), (2, :x)])]
    for E in (2.8e307, 3e307), on in MT_DEVICES
        sys, ch, _ = mt_gnode([3, 4]; terms, energies=[[0.0, 1.0, E], [0.0, 2.0, 3.0, 4.0]])
        m = mt_msg(() -> mt_build(sys, ch, Any[], on))
        @test m == (E > floatmax() / 2π ? "ArgumentError: kernels=:fast cannot take the diagonal of H₀. Its product with 2π is not finite. " *
                                          "kernels=:reference takes it" : "ACCEPTED")
        @test mt_msg(() -> mt_build(sys, ch, Any[], on; kernels=:reference)) == "ACCEPTED"
    end
    _, ch0, _ = mt_gnode([3, 4]; terms)
    xh = 3e307 .* ch0[2].operators[:x] ./ maximum(abs, ch0[2].operators[:x])
    sys, ch, _ = mt_gnode([3, 4]; terms, extra=[Dict{Symbol,Any}(), Dict{Symbol,Any}(:xh => xh)])
    O = port_operator(sys, mt_key(ch, (2, :xh)))
    @test only(O.terms).coeff == 1.0
    for on in MT_DEVICES
        @test mt_msg(() -> mt_build(sys, ch, Any[(2, :xh) => (p, t) -> 0.05], on)) == "ACCEPTED"
        @test mt_msg(() -> mt_build(sys, ch, Any[(2, :xh) => (p, t) -> 0.05], on; kernels=:reference)) == "ACCEPTED"
    end
    Oh = MT_KF.KronFreeOperator(O.dims, [MT_KF.AxisTerm(3e307, [(a, op) for (a, op, _) in only(O.terms).factors])])
    @test mt_msg(() -> MT_QTExt._check_finite(Oh, "the port of drive 1")) ==
          "ArgumentError: kernels=:fast cannot take term 1 of the port of drive 1, the term on the children of axes 2 of the node " *
          "(their order in node.children), of coefficient 3.0e307. Its product with 2π is not finite. kernels=:reference takes it"
    @test mt_msg(() -> MT_QTExt._check_finite(O, "the port of drive 1")) == "ACCEPTED"
end

# A hosting coefficient of exactly zero. In an H0 with a complex port the term is kept with its zero coefficient and
# hosts, 0·(S ×mid G) + τ S, on both devices, directly and after the adjoint pass. In an H0 of real ports alone the
# term is dropped when the node is built, and the drive keeps its own product. Either way the answer is right against
# the oracle and :reference, and the drive's part L(f) − L(0) on one object is its exact part to rounding.
@testset "bare kernels=:fast, riding drives, a hosting coefficient of exactly zero" begin
    f = 0.05; N = 12; ρ = mt_herm(N)
    for (terms, port, hosts) in ((Any[(0.0, [(1, :x), (2, :y)])], (1, :x), true), (Any[(0.0, [(1, :y), (2, :x)])], (2, :x), true),
                                 (Any[(0.0, [(1, :x), (2, :x)]), (0.03, [(1, :y), (2, :y)])], (2, :x), true), (Any[(0.0, [(1, :x), (2, :x)])], (2, :x), false))
        sys, ch, _ = mt_gnode([3, 4]; terms)
        @test mt_check(sys, ch, terms, Any[port => MT_F0], (;); ts=(0.0, 0.7))
        B = mt_onaxis(mt_dims(ch), port[1], ch[port[1]].operators[port[2]]); d = -2π * im * f * (B * ρ - ρ * B)
        for on in MT_DEVICES
            L = mt_build(sys, ch, Any[port => (p, t) -> p[1]], on); F = mt_fast(L); v = on(vec(ρ))
            @test (mt_rides(F) == [(:fold, [1])]) == hosts && isempty(mt_own(F)) == hosts
            D = reshape(Array(mt_rhs(L, v, 0.3; p=[f])) - Array(mt_rhs(L, v, 0.3; p=[0.0])), N, N)
            @test norm(D - d) <= 1e-12 * norm(d)
        end
    end
end

# ---- helpers of these tests
const MT_SB = QuantumToolbox.SciMLBase
const MT_RK = parentmodule(QuantumToolbox.DP5)                           # RK4 and the other low-order methods
mt_rngm(n, seed; s=0.3) = s * randn(MersenneTwister(seed), ComplexF64, n, n)
# the rank-one operators of per-child tables given with axis indices, and every collapse operator of kw, dense
function mt_table_ops(dims, kw)
    Ls = Matrix{ComplexF64}[]
    for (a, R) in something(get(kw, :jumps, nothing), ()), s in axes(R, 2), l in axes(R, 1)
        (l == s || R[l, s] == 0) && continue
        push!(Ls, mt_onaxis(dims, a, mt_E(dims[a], l, s, sqrt(R[l, s]))))
    end
    for (a, g) in something(get(kw, :dephasing, nothing), ()), l in eachindex(g)
        g[l] == 0 || push!(Ls, mt_onaxis(dims, a, mt_E(dims[a], l, l, sqrt(2g[l]))))
    end
    return Ls
end
mt_allcops(dims, kw) = [mt_cops(dims, kw); mt_table_ops(dims, kw)]
# The lab-frame Liouvillian of a node of given systems as QuantumToolbox's own QobjEvo of sparse N²×N² matrices on
# vec(ρ), from the children's energies and matrices alone. hd = [(axis, port) => f].
function mt_dense_liouvillian(ch, terms, hd, kw)
    dims = mt_dims(ch); N = prod(dims)
    S0 = mt_superH(2π * mt_H0(ch, terms)) + sum(mt_superD, mt_allcops(dims, kw); init=zeros(ComplexF64, N^2, N^2))
    dr = [(mt_sop(mt_superH(2π * mt_onaxis(dims, a, ch[a].operators[k])), N), f) for ((a, k), f) in hd]
    return isempty(dr) ? QobjEvo(mt_sop(S0, N)) : QobjEvo((mt_sop(S0, N), dr...))
end
# One solve from the lab-frame density ρ0 at tl[1], the states back in the lab frame on the host
function mt_solve(L, fr, ρ0, tl, on; kw...)
    start = to_lab(fr, Qobj(on(Matrix{ComplexF64}(ρ0)); dims=size(ρ0, 1)), -tl[1])
    sol = mesolve(L, start, tl; progress_bar=Val(false), kw...)
    return [Array(to_lab(fr, s, t).data) for (s, t) in zip(sol.states, sol.times_states)]
end
mt_maxdiff(A, B) = maximum(norm(a - b) for (a, b) in zip(A, B))
# The model of the end-to-end tests. Children of 3 and 4 levels, x ⊗ x and a one-factor term. Drive 1 folds into the
# coupling, drive 2 joins the one-factor term, drive 3 has a program of its own. Every kind of noise at once.
function mt_model()
    terms = Any[(0.091, [(1, :x), (2, :x)]), (0.02, [(2, :num)])]
    sys, ch, _ = mt_gnode([3, 4]; terms)
    hd = Any[(1, :x) => ((p, t) -> p[1] * cos(p[2] * t)), (2, :num) => ((p, t) -> 0.02 * sin(2t) + 0.01), (2, :y) => ((p, t) -> 0.03 * cos(0.7t + 1))]
    kw = (; c_ops=Any[2 => mt_rngm(4, 1), 1 => Matrix(Diagonal([0.1, 0.2im, 0.3 - 0.1im])), 2 => mt_E(4, 1, 3, 0.4 - 0.2im), 1 => 0.2 * mt_lower(3),
                      port_operator(sys, (ch[2].mode, Port(:x, 0))), (port_operator(sys, (ch[1].mode, Port(:y, 0))), 0.3)],
          jumps=[1 => mt_randR(3, 1), 2 => mt_randR(4, 2)], dephasing=[2 => [0.01, 0.02, 0.0, 0.03]])
    return sys, ch, terms, hd, kw
end

# ---- A node below the root. The default tier applies `:fast` at the root only (the transmon tree of
# test_bare_fast.jl runs with KRONFREE_SLOW_TESTS=1). Here a tree of given systems, root = [g1, mid = [g2, deep =
# [g3, g4]]]. `mid` has the product basis g2 × (5 kept states of deep), the root g1 × (9 of the 20 states of mid). The
# oracle is built from the children's energies and the ports of the node below as `port` returns them. A child given
# as a `Node`, as a `GivenSystem` and by its index, local operators of every route, tables, a drive that folds. The
# default tier checks both nodes on every device in the interaction frame at one time, and KRONFREE_SLOW_TESTS=1 adds
# the lab frame and a late time.
@testset "bare kernels=:fast, a node below the root and a root over a truncated node" begin
    g = [mt_given(Symbol("m", k), n, k) for (k, n) in enumerate((3, 4, 3, 2))]
    P(a, k) = (g[a].mode, Port(k, 0)); Fc(a, k) = Factor(g[a].mode, Port(k, 0))
    deep = Node([g[3], g[4]]; solver=Dense(), keep=lowest(5), ports=[P(3, :x), P(3, :y), P(4, :x)])
    mid = Node([g[2], deep]; solver=Dense(), keep=lowest(9), ports=[P(2, :x), P(2, :y), P(3, :x), P(4, :x)])
    root = Node([g[1], mid]; solver=Dense(), keep=lowest(27))
    T = [Term(Coefficient(c), [Fc(a, k) for (a, k) in fs]) for (c, fs) in Any[(0.08, [(3, :x), (4, :x)]), (0.07, [(2, :x), (3, :x)]), (0.05, [(2, :y), (4, :x)]),
                                                                              (0.06, [(1, :x), (2, :x)]), (0.04, [(1, :y), (3, :x)])]]
    sys = materialize(root, T, (;))
    function check(node, dims, H0, drives, Os, kw, kwo; ts=(0.7, 1e4))
        N = prod(dims); Ls = mt_allcops(dims, kwo); nL = sum(L -> opnorm(L)^2, Ls); ρ = mt_herm(N)
        for on in MT_DEVICES, frame in (_SLOW_FAST ? (:lab, :interaction) : (:interaction,)), t in (_SLOW_FAST ? ts : ts[1:1])
            Lf, fr = drive_liouvillian(sys, drives, node; basis=:bare, frame, on, kernels=:fast, kw...)
            Lr, _ = drive_liouvillian(sys, drives, node; basis=:bare, frame, on, kw...)
            F = mt_fast(Lf)
            @test F.H0 !== nothing && all(!isnothing, F.drives) && !isempty(mt_rides(F))        # programs, and a drive rides
            Ω = frame === :interaction ? fr.ω : Float64[]
            H = 2π * (H0 + sum(f(nothing, t) * O for ((_, f), O) in zip(drives, Os)))
            r = frame === :lab ? mt_lind(H, Ls, ρ) : mt_lind(H, Ls, ρ, Ω, t)
            s = (mt_normH(H) + nL + maximum(abs, Ω; init=0.0)) * norm(ρ); tol = mt_tol(s, Ω, t)
            W = mt_out(Lf, on, ρ, N; t)
            @test norm(W - r) <= tol
            @test W == W' && abs(tr(W)) <= 1e-13 * s
            @test norm(W - mt_out(Lr, on, ρ, N; t)) <= tol
        end
    end
    # mid, a direct child of the root
    Ed = energies(sys, deep); Xd(a, k) = Matrix{ComplexF64}(port(sys, g[a].mode, Port(k, 0), deep))
    dims = [4, 5]; ax(a, M) = mt_onaxis(dims, a, M)
    H0 = ax(1, Diagonal(g[2].energies)) + ax(2, Diagonal(Ed)) + 0.07 * ax(1, g[2].operators[:x]) * ax(2, Xd(3, :x)) + 0.05 * ax(1, g[2].operators[:y]) * ax(2, Xd(4, :x))
    Md = mt_rngm(5, 3); M2 = mt_rngm(4, 4); Rj = mt_randR(5, 6); gd = mt_randg(4, 7); Dg = Matrix(Diagonal([0.1, 0.2im, 0.0, -0.1]))
    check(mid, dims, H0, Pair[P(2, :x) => MT_F0, P(3, :x) => MT_F2, P(4, :x) => MT_F3], [ax(1, g[2].operators[:x]), ax(2, Xd(3, :x)), ax(2, Xd(4, :x))],
          (; c_ops=Any[deep => Md, 1 => M2, 2 => mt_E(5, 2, 4, 0.3im), g[2] => Dg], jumps=[deep => Rj], dephasing=[g[2] => gd]),
          (; c_ops=Any[2 => Md, 1 => M2, 2 => mt_E(5, 2, 4, 0.3im), 1 => Dg], jumps=[2 => Rj], dephasing=[1 => gd]))
    # the root, child 1 times the 9 kept states of mid
    Em = energies(sys, mid); Xm(a, k) = Matrix{ComplexF64}(port(sys, g[a].mode, Port(k, 0), mid))
    dims = [3, 9]; ax2(a, M) = mt_onaxis(dims, a, M)
    H0 = ax2(1, Diagonal(g[1].energies)) + ax2(2, Diagonal(Em)) + 0.06 * ax2(1, g[1].operators[:x]) * ax2(2, Xm(2, :x)) + 0.04 * ax2(1, g[1].operators[:y]) * ax2(2, Xm(3, :x))
    Mm = mt_rngm(9, 8); R9 = mt_randR(9, 9); g3 = mt_randg(3, 1)
    check(root, dims, H0, Pair[P(1, :x) => MT_F0, P(2, :x) => MT_F2, P(4, :x) => MT_F3], [ax2(1, g[1].operators[:x]), ax2(2, Xm(2, :x)), ax2(2, Xm(4, :x))],
          (; c_ops=Any[mid => Mm, g[1] => 0.2 * mt_lower(3)], jumps=[mid => R9], dephasing=[1 => g3]),
          (; c_ops=Any[2 => Mm, 1 => 0.2 * mt_lower(3)], jumps=[2 => R9], dephasing=[1 => g3]); ts=(0.7,))
    # a node two levels below the root is refused by both kernels with the same message
    m = mt_msg(() -> drive_liouvillian(sys, Pair[P(3, :x) => MT_F0], deep; basis=:bare, kernels=:fast))
    @test startswith(m, "ArgumentError") && m == mt_msg(() -> drive_liouvillian(sys, Pair[P(3, :x) => MT_F0], deep; basis=:bare))
end

# ---- mesolve under solvers other than the default. The suite solves with QuantumToolbox's default (DP5 at
# reltol 1e-6) and with tight tolerances of the same method. Here RK4 with a fixed step, where :fast, :reference and
# QuantumToolbox's own solve of the dense Liouvillian take the same steps, so they agree to rounding and not only to
# the truncation error, Vern7, and a coarse tolerance at which the two sets of kernels still take the same steps. The
# default tier keeps RK4 at a fixed step in the lab frame against the dense Liouvillian with `:fast`, and
# KRONFREE_SLOW_TESTS=1 adds `:reference`, the interaction frame, the truncation error of the step, Vern7 and the coarse
# tolerance.
@testset "bare kernels=:fast, mesolve with RK4 at a fixed step against the dense Liouvillian, Vern7 and a coarse tolerance" begin
    sys, ch, terms, hd, kw = mt_model(); N = 12; ρ0 = mt_herm(N; seed=5); par = [0.05, 1.3]; tl = [0.0, 0.2, 0.4]
    dr = mt_drives(ch, hd); Ld = mt_dense_liouvillian(ch, terms, hd, kw)
    rk = (; alg=MT_RK.RK4(), adaptive=false, dt=1e-3)
    dense_rk = [Array(s.data) for s in mesolve(Ld, Qobj(ρ0; dims=N), tl; params=par, progress_bar=Val(false), rk...).states]
    if _SLOW_FAST
        tight = [Array(s.data) for s in mesolve(Ld, Qobj(ρ0; dims=N), tl; params=par, reltol=1e-12, abstol=1e-14, progress_bar=Val(false)).states]
        @test 1e-12 < mt_maxdiff(dense_rk, tight) < 1e-6                                    # the truncation error of the step
    end
    for on in MT_DEVICES
        sols = Dict{Any,Any}()
        for frame in (_SLOW_FAST ? (:lab, :interaction) : (:lab,)), kern in (_SLOW_FAST ? (:fast, :reference) : (:fast,))
            L, fr = drive_liouvillian(sys, dr; basis=:bare, frame, on, kernels=kern, kw...)
            kern === :fast && @test mt_rides(mt_fast(L)) == [(:fold, [1]), (:join, [2])] && mt_own(mt_fast(L)) == [3]
            sols[(frame, kern)] = mt_solve(L, fr, ρ0, tl, on; params=par, rk...)
            @test all(s -> norm(s - s') <= 1e-14 && abs(tr(s) - 1) <= 1e-13, sols[(frame, kern)])
        end
        @test mt_maxdiff(sols[(:lab, :fast)], dense_rk) <= 1e-12                             # the same steps as the dense solve
        _SLOW_FAST || continue
        @test mt_maxdiff(sols[(:lab, :reference)], dense_rk) <= 1e-12
        @test mt_maxdiff(sols[(:interaction, :fast)], sols[(:interaction, :reference)]) <= 1e-12
        @test mt_maxdiff(sols[(:interaction, :fast)], tight) <= 1e-6
    end
    _SLOW_FAST && for (alg, tol, bound) in ((QuantumToolbox.Vern7(), (; reltol=1e-10, abstol=1e-12), 1e-8), (QuantumToolbox.DP5(), (; reltol=1e-3, abstol=1e-5), 1e-2)), frame in (:lab, :interaction)
        Lf, fr = drive_liouvillian(sys, dr; basis=:bare, frame, kernels=:fast, kw...); Lr, _ = drive_liouvillian(sys, dr; basis=:bare, frame, kw...)
        a = mt_solve(Lf, fr, ρ0, tl, Array; params=par, alg, tol...); b = mt_solve(Lr, fr, ρ0, tl, Array; params=par, alg, tol...)
        @test mt_maxdiff(a, tight) <= bound
        @test mt_maxdiff(a, b) <= 1e-10
    end
end

# ---- A callback that changes the state in the middle of a solve, with a stop at its time, and one that ends
# the solve. QuantumToolbox merges the user's callback and `tstops` with its own. The dense Liouvillian under the same
# callback is the oracle.
@testset "bare kernels=:fast, mesolve with a callback that changes the state, and one that ends the solve" begin
    sys, ch, terms, hd, kw = mt_model(); N = 12; ρ0 = mt_herm(N; seed=5); par = [0.05, 1.3]; tl = [0.0, 0.4]; tk = 0.17; σ = mt_herm(N; seed=11)
    dr = mt_drives(ch, hd); Ld = mt_dense_liouvillian(ch, terms, hd, kw)
    mkcb(σv) = MT_SB.DiscreteCallback((u, t, integ) -> t == tk, integ -> (integ.u .= 0.5 .* integ.u .+ 0.5 .* σv; MT_SB.u_modified!(integ, true)))
    tolkw = (; reltol=1e-11, abstol=1e-13, progress_bar=Val(false))
    refc = Array(mesolve(Ld, Qobj(ρ0; dims=N), tl; params=par, callback=mkcb(vec(σ)), tstops=[tk], tolkw...).states[end].data)
    refn = Array(mesolve(Ld, Qobj(ρ0; dims=N), tl; params=par, tolkw...).states[end].data)
    @test norm(refc - refn) > 1e-2                                                           # the callback matters
    for on in MT_DEVICES, kern in (:fast, :reference)
        L, _ = drive_liouvillian(sys, dr; basis=:bare, frame=:lab, on, kernels=kern, kw...)
        s = mesolve(L, Qobj(on(Matrix{ComplexF64}(ρ0)); dims=N), tl; params=par, callback=mkcb(on(vec(σ))), tstops=[tk], tolkw...)
        @test norm(Array(s.states[end].data) - refc) <= 1e-8
    end
    L, _ = drive_liouvillian(sys, dr; basis=:bare, kernels=:fast, kw...)
    s = mesolve(L, Qobj(Matrix{ComplexF64}(ρ0); dims=N), tl; params=par, callback=MT_SB.DiscreteCallback((u, t, integ) -> t >= 0.1, MT_SB.terminate!), progress_bar=Val(false))
    @test all(isfinite, s.states[end].data)
end

# ---- One object in the middle of a solve. After 15 steps of an integrator the object is copied (`copy` and
# `deepcopy`), the copies and the object itself are applied to another density at other times and parameters, an
# out-of-place update makes a copy that shares its scratch, and the integrator is deep-copied. The rest of the solve,
# and that of the copied integrator, give the bits of the solve that was not interrupted. The suite copies objects
# between calls and between solves, not inside one.
@testset "bare kernels=:fast, copies and foreign calls in the middle of a solve leave it to the bit" begin
    sys, ch, terms, hd, kw = mt_model(); N = 12; ρ0 = mt_herm(N; seed=5); par = [0.05, 1.3]; tl = [0.0, 0.3]; dr = mt_drives(ch, hd)
    for on in MT_DEVICES, frame in (:lab, :interaction)
        L, _ = drive_liouvillian(sys, dr; basis=:bare, frame, on, kernels=:fast, kw...)
        prob = mesolveProblem(L, Qobj(on(Matrix{ComplexF64}(ρ0)); dims=N), tl; params=par, progress_bar=Val(false), reltol=1e-9, abstol=1e-11)
        whole = Array(MT_SB.solve(prob.prob, QuantumToolbox.DP5()).u[end])
        integ = MT_SB.init(prob.prob, QuantumToolbox.DP5())
        for _ in 1:15
            MT_SB.step!(integ)
        end
        @test tl[1] < integ.t < tl[end]
        v = on(vec(mt_herm(N; seed=21))); w = similar(v)
        copy(L.data)(w, v, v, [9.0, 2.0], 123.0); deepcopy(L.data)(w, v, v, [9.0, 2.0], -7.0)
        L.data(w, v, v, [9.0, 2.0], 55.0)                                                    # the object itself, elsewhere
        mul!(w, MT_SB.SciMLOperators.update_coefficients(L.data, v, [3.0, 1.0], 9.0), v)     # shares the scratch of L
        integ2 = deepcopy(integ)
        MT_SB.solve!(integ); MT_SB.solve!(integ2)
        @test Array(integ.u) == whole
        @test Array(integ2.u) == whole
    end
end

# ---- Drift over many calls. 5000 steps of RK4 (20000 applications) with every kind of noise and the drives on.
# The trace stays one and the state Hermitian to rounding, with no growth over the run, in both frames, and :fast stays
# on :reference and on the dense Liouvillian under the same steps. The suite's long solves are adaptive and reach about
# a thousand applications. 1e5 applications in one solve give the same picture by the same check.
@testset "bare kernels=:fast, trace, Hermiticity and positivity over 20000 applications" begin
    sys, ch, terms, hd, kw = mt_model(); N = 12; ρ0 = mt_herm(N; seed=5); par = [0.05, 1.3]; dr = mt_drives(ch, hd)
    dt = 2e-3; tl = collect(range(0.0, 10.0; length=6)); rk = (; alg=MT_RK.RK4(), adaptive=false, dt, params=par, maxiters=10^7)
    dense = [Array(s.data) for s in mesolve(mt_dense_liouvillian(ch, terms, hd, kw), Qobj(ρ0; dims=N), tl; progress_bar=Val(false), rk...).states]
    @test norm(dense[end] - ρ0) > 0.1
    sols = Dict{Any,Any}()
    for frame in (:lab, :interaction), kern in (:fast, :reference)
        L, fr = drive_liouvillian(sys, dr; basis=:bare, frame, kernels=kern, kw...)
        sol = mesolve(L, Qobj(Matrix{ComplexF64}(ρ0); dims=N), tl; progress_bar=Val(false), rk...)
        raw = [Array(s.data) for s in sol.states]
        @test maximum(abs(tr(r) - 1) for r in raw) <= 1e-12
        @test maximum(norm(r - r') for r in raw) <= 1e-14
        @test minimum(minimum(eigvals(Hermitian((r + r') / 2))) for r in raw) >= -1e-10
        sols[(frame, kern)] = [Array(to_lab(fr, s, t).data) for (s, t) in zip(sol.states, sol.times_states)]
    end
    @test mt_maxdiff(sols[(:lab, :fast)], dense) <= 1e-11
    @test mt_maxdiff(sols[(:lab, :fast)], sols[(:lab, :reference)]) <= 1e-11
    @test mt_maxdiff(sols[(:interaction, :fast)], sols[(:interaction, :reference)]) <= 1e-11
end

# ---- A system saved and loaded. A ride is decided by `isequal` between a drive's port and a factor of a term
# of H0 as stored, so a loaded system rides as the built one only if its ports and factors come back with their bits.
# They do, the rides are the same and one application gives the bits of the built system, with both sets of kernels on
# both devices. The suite does not build a `drive_liouvillian` on a loaded system.
@testset "bare kernels=:fast, a system saved and loaded rides as the built one and gives its bits" begin
    spec2 = load_spec(fixture("two_transmons.json")); θ2 = two_transmons_params(g=0.3)
    n_(i) = (Symbol("phi_$i"), nport())
    leaf(i, k) = Node([Symbol("phi_$i") => ChargeBasis(8)]; solver=Dense(), keep=lowest(k), ports=[n_(i)])
    s = quiet(() -> materialize(Node([leaf(1, 4), leaf(2, 3)]; solver=Dense(), keep=lowest(12)), spec2, θ2))
    path = joinpath(mktempdir(), "sys.kfc"); save_system(path, s); s2 = load_system(path)
    kw = (; c_ops=Any[1 => 0.2 * mt_lower(4), 2 => mt_rngm(3, 1)], jumps=[1 => mt_randR(4, 1)]); ρ = mt_herm(12); dr = Pair[n_(1) => MT_F0, n_(2) => MT_F2]
    for on in MT_DEVICES, frame in (:lab, :interaction), kern in (:fast, :reference)
        L1 = first(drive_liouvillian(s, dr; basis=:bare, frame, on, kernels=kern, kw...)); L2 = first(drive_liouvillian(s2, dr; basis=:bare, frame, on, kernels=kern, kw...))
        if kern === :fast
            @test mt_rides(mt_fast(L1)) == mt_rides(mt_fast(L2)) == [(:fold, [1])]
            @test mt_steps(mt_fast(L1).H0) == mt_steps(mt_fast(L2).H0)
        end
        W1 = mt_out(L1, on, ρ, 12; t=0.7); W2 = mt_out(L2, on, ρ, 12; t=0.7)
        @test W1 == W2 && W2 == W2'
    end
end

# ---- Leaves and root solved on the device (Lanczos(on=CuArray)), then `:fast` on the host and on the device
# against the package's own dense operators. The suite's testset of a node solved on the device runs `:fast` only with
# KRONFREE_SLOW_TESTS=1, and on a raw node, where H0 is stored as bands and `:fast` applies it as `:reference` does.
# Here H0 has a program and a drive folds.
@testset "bare kernels=:fast, leaves and a root solved on the device" begin
    if !MT_GPU
        @test_skip "no functional CUDA device"
    else
        spec2 = load_spec(fixture("two_transmons.json")); θ2 = two_transmons_params(g=0.3)
        n_(i) = (Symbol("phi_$i"), nport())
        leaf(i, k) = Node([Symbol("phi_$i") => ChargeBasis(8)]; solver=MT_KF.Lanczos(on=CuArray), compute=k, keep=lowest(k), ports=[n_(i)])
        s = quiet(() -> materialize(Node([leaf(1, 4), leaf(2, 3)]; solver=MT_KF.Lanczos(on=CuArray), compute=6, keep=lowest(6)), spec2, θ2))
        dims = [4, 3]; N = 12; ρ = mt_herm(N); dr = Pair[n_(1) => MT_F0, n_(2) => MT_F2]
        kw = (; c_ops=Any[1 => 0.2 * mt_lower(4), 2 => mt_rngm(3, 1), port_operator(s, n_(2))], jumps=[1 => mt_randR(4, 1)], dephasing=[2 => mt_randg(3, 2)])
        H0 = mt_dense(operator(s)); Os = [mt_dense(port_operator(s, k)) for (k, _) in dr]
        Ls = mt_allcops(dims, kw); nL = sum(L -> opnorm(L)^2, Ls); t = 0.7
        H = 2π * (H0 + sum(f(nothing, t) * O for ((_, f), O) in zip(dr, Os)))
        for on in MT_DEVICES, frame in (:lab, :interaction)
            Lf, fr = drive_liouvillian(s, dr; basis=:bare, frame, on, kernels=:fast, kw...)
            @test mt_fast(Lf).H0 !== nothing && mt_rides(mt_fast(Lf)) == [(:fold, [1])]
            Ω = frame === :interaction ? fr.ω : Float64[]
            r = frame === :lab ? mt_lind(H, Ls, ρ) : mt_lind(H, Ls, ρ, Ω, t)
            sz = (mt_normH((H + H') / 2) + nL + maximum(abs, Ω; init=0.0)) * norm(ρ)
            W = mt_out(Lf, on, ρ, N; t)
            @test norm(W - r) <= 1e-13 * sz && W == W'
            @test norm(W - mt_out(first(drive_liouvillian(s, dr; basis=:bare, frame, on, kw...)), on, ρ, N; t)) <= 1e-13 * sz
        end
    end
end

# ---- Arithmetic on the QobjEvo. `2 * L`, `L / 2`, `-L`, `(1 + 2im) * L`, `L + L` and `L - L` give
# SciMLOperators' ScaledOperator and AddedOperator around the object, which apply it through the five-argument product
# and update it in place (the call form A(w, v, u, p, t)). They give the multiple of one application to rounding, `mesolve` of `2 * L` over half the
# time is the solve of `L` when no drive is on, and the five-argument product is α L v + β w for real and complex α
# and β, with an output that holds NaN before a call with β = 0.
@testset "bare kernels=:fast, 2L, L + L and the five-argument product" begin
    sys, ch, terms, hd, kw = mt_model(); N = 12; ρ = mt_herm(N); par = [0.05, 1.3]; dr = mt_drives(ch, hd)
    for on in MT_DEVICES
        L, _ = drive_liouvillian(sys, dr; basis=:bare, frame=:lab, on, kernels=:fast, kw...)
        v = on(vec(ρ)); w0 = Array(mt_rhs(L, v, 0.3; p=par)); @test norm(w0) > 0.1
        for (A, expect) in ((2 * L, 2 .* w0), (L / 2, w0 ./ 2), (-L, -w0), ((1 + 2im) * L, (1 + 2im) .* w0), (L + L, 2 .* w0), (L - L, 0 .* w0))
            w = similar(v); fill!(w, NaN); A.data(w, v, v, par, 0.3)
            @test norm(Array(w) - expect) <= 1e-14 * norm(w0)
        end
        L.data(similar(v), v, v, par, 0.3)                            # the coefficients at t = 0.3 for the plain products below
        for (α, β) in ((1, 0), (2.5, 0), (1, 1), (0.5, -2), (1 + 2im, 0), (1, 0.5im), (0, 1), (0, 0), (true, false))
            w = on(vec(mt_herm(N; seed=9))); start = Array(w); iszero(β) && fill!(w, NaN)
            mul!(w, L.data, v, α, β)
            @test norm(Array(w) - (iszero(β) ? α .* w0 : α .* w0 .+ β .* start)) <= 1e-14 * norm(w0)
        end
        L0, _ = drive_liouvillian(sys, Pair[]; basis=:bare, frame=:lab, on, kernels=:fast, kw...); ρq = Qobj(on(Matrix(ρ)); dims=N)
        a = mesolve(L0, ρq, [0.0, 0.4]; reltol=1e-11, abstol=1e-13, progress_bar=Val(false)).states[end].data
        b = mesolve(2 * L0, ρq, [0.0, 0.2]; reltol=1e-11, abstol=1e-13, progress_bar=Val(false)).states[end].data
        @test norm(Array(a) - Array(b)) <= 1e-11
    end
end

# ---- the scratch an object holds. An operator with a program is never applied through the core, so it keeps the
# scratch of one column, and on the device its second array is empty. S1 and S2 are N × N only when a step reads or
# writes them, so on the device, where a term of two factors takes no adjoint pass, S2 is empty for a node of two children.
@testset "bare kernels=:fast, the scratch an object holds" begin
    sys, ch, terms, hd, kw = mt_model(); dr = mt_drives(ch, hd); N = 12
    for on in MT_DEVICES, noise in (true, false)
        F = mt_fast(first(drive_liouvillian(sys, dr; basis=:bare, on, kernels=:fast, (noise ? kw : (;))...)))
        one_column(O) = size(O.buf1, 3) == 1 && size(O.buf2, 3) == (on === Array ? 1 : 0)
        @test F.H0 !== nothing && one_column(F.ref.H0)
        @test all(k -> F.drives[k] === nothing || one_column(F.ref.ops[k]), eachindex(F.drives))
        @test any(!isnothing, F.drives)
        steps = [F.H0; reduce(vcat, filter(!isnothing, F.drives)); F.noise]
        named(k) = any(s -> s.src == k || s.dst == k, steps)
        @test size(F.S1) == (named(MT_QTExt._S1) ? (N, N) : (0, 0))
        @test size(F.S2) == (named(MT_QTExt._S2) ? (N, N) : (0, 0))
        @test typeof(F.S1) == typeof(F.S2) == typeof(F.ref.ρr)
        on === CuArray && @test size(F.S2) == (0, 0) && size(F.S1) == (N, N)
        on === Array && @test size(F.S2) == (N, N)
    end
end

# ---- the out kernel with no commutator part (hasz = false), as when no term writes Z. It forms the damping and rates
# of the tables and the residual diagonal on ρr alone, against the dense Lindblad form of the tables with the residual
# diagonal r as the Hamiltonian, for α, β = 1, 0 and for α, β = 2, 0.5.
@testset "bare kernels=:fast, the out pass with no commutator part" begin
    sys, ch, _ = mt_gnode([3, 4]); dims = [3, 4]; N = 12; ρ = mt_herm(N)
    kw = (; jumps=[1 => mt_randR(3, 1), 2 => mt_randR(4, 2)], dephasing=[2 => mt_randg(4, 3)])
    Ls = mt_table_ops(dims, kw)
    for on in MT_DEVICES
        F = mt_fast(first(drive_liouvillian(sys, Pair[]; basis=:bare, frame=:lab, on, kernels=:fast, kw...)))
        @test !isempty(F.r) && !isempty(F.tab.rates)
        exact = mt_lind(Matrix(Diagonal(Array(F.r))), Ls, ρ)
        W0 = mt_herm(N; seed=3)
        for (α, β) in ((1.0, 0.0), (2.0, 0.5))
            W = on(iszero(β) ? fill(NaN + 0im, N, N) : W0); Z = on(fill(NaN + 0im, N, N))
            MT_KF._bare_fast_out!(W, Z, on(ρ), F.ref.ph, F.r, F.tab, false, true, false, α, β)
            @test norm(Array(W) - (α .* exact .+ β .* W0)) <= 1e-13 * norm(exact)
        end
    end
end

# ---- a local operator whose square is not finite. Its entries are finite and |m|² is not (|m| > sqrt(floatmax) =
# 1.34e154), so both kernels refuse it at build, as a single entry off the diagonal, as a diagonal entry and as a dense
# matrix. At 1e150 both take it and are right against the Lindblad form in BigFloat. At 1.3e154 the single and the
# diagonal entry are taken and right, and the dense matrix, whose M†M sums four squares, is refused.
@testset "bare, a local operator whose M†M is not finite is refused at build" begin
    terms = Any[(0.07, [(1, :x), (2, :x)])]; sys, ch, _ = mt_gnode([3, 4]; terms); N = 12; dims = [3, 4]
    dr = mt_drives(ch, Any[(1, :y) => (p, t) -> 0.05]); ρ0 = mt_herm(N)
    Dn = randn(MersenneTwister(3), ComplexF64, 4, 4); Dn ./= maximum(abs, Dn)
    function exact(M, ρ)
        setprecision(BigFloat, 2048) do
            CB = Complex{BigFloat}
            ax(b, X) = foldl(kron, reverse([c == b ? Matrix{CB}(X) : Matrix{CB}(I, dims[c], dims[c]) for c in eachindex(dims)]))
            H = 2 * big(π) * (Matrix{CB}(mt_H0(ch, terms)) + big(0.05) * ax(1, ch[1].operators[:y]))
            L = ax(2, M); ρb = Matrix{CB}(ρ)
            R = -im * (H * ρb - ρb * H) + L * ρb * L' - (L' * L * ρb + ρb * L' * L) / 2
            return ComplexF64.(R), Float64(norm(L)^2 * norm(ρb) + norm(H) * norm(ρb))
        end
    end
    shapes = (:single => c -> mt_E(4, 1, 3, c), :diagonal => c -> Matrix(Diagonal(ComplexF64[c, 0, 0, 0])), :dense => c -> c .* Dn)
    for (what, mk) in shapes, c in (1.0e150, 1.3e154, 1.4e154, 1.0e200)
        M = mk(c); refused = c > 1.3e154 || (what === :dense && c > 1e150)
        @test refused == !all(isfinite, M' * M)
        ρ = max(1e8 / c^2, 1e-300) .* ρ0; ρ = (ρ + ρ') / 2
        refused || (ex = exact(M, ρ))
        for kern in (:fast, :reference), on in MT_DEVICES
            build() = first(drive_liouvillian(sys, dr; basis=:bare, frame=:lab, on, kernels=kern, c_ops=Any[2 => M]))
            if refused
                @test mt_msg(build) == "ArgumentError: c_ops[1] is a local operator whose square M†M is not finite"
            else
                W = mt_out(build(), on, ρ, N); _, s = ex
                @test norm(W - ex[1]) <= 1e-13 * s
            end
        end
    end
end

# The sums kernels=:fast forms per child from local operators each finite with a finite square. Two equal dense
# operators whose M†M is 0.8 floatmax at its largest sum to a square that is not finite, and two equal single entries
# of |m|² = 0.8 floatmax to a rate that is not finite. kernels=:fast refuses both at build and kernels=:reference,
# which applies the operators one by one, takes them.
@testset "bare kernels=:fast, a sum over the local operators of a child that is not finite" begin
    sys, ch, _ = mt_gnode([3, 4]); dr = mt_drives(ch, Any[(1, :y) => (p, t) -> 0.05])
    Dn = randn(MersenneTwister(3), ComplexF64, 4, 4); Dn .*= sqrt(0.8 * floatmax() / maximum(abs, Dn' * Dn))
    E = mt_E(4, 1, 3, sqrt(0.8 * floatmax()))
    for M in (Dn, E), on in MT_DEVICES
        @test all(isfinite, M' * M) && !all(isfinite, 2 .* (M' * M))
        build(kernels) = first(drive_liouvillian(sys, dr; basis=:bare, on, kernels, c_ops=Any[2 => M, 2 => copy(M)]))
        @test mt_msg(() -> build(:fast)) == "ArgumentError: kernels=:fast cannot take the local operators of c_ops on axis 2. " *
                                            "The damping, rates or sum of M†M it forms from them is not finite. kernels=:reference takes them"
        @test mt_msg(() -> build(:reference)) == "ACCEPTED"
    end
end

# ---- a state on the other device. Every Liouvillian, bare with both kernels and dressed, refuses an input or an
# output on the device other than its own with an ArgumentError that names both, through the product and through
# mesolve.
@testset "a Liouvillian refuses a state on the other device" begin
    if !MT_GPU
        @test_skip "no functional CUDA device"
    else
        sys, ch, _ = mt_gnode([3, 4]); dr = mt_drives(ch, Any[(1, :y) => (p, t) -> 0.05]); N = 12; ρ = mt_herm(N)
        kw = (; c_ops=Any[2 => 0.1 * mt_lower(4)])
        objs = [((basis=:bare, kernels=:fast), kw), ((basis=:bare, kernels=:reference), kw), ((basis=:dressed,), (;))]
        for (how, k) in objs, on in (Array, CuArray)
            L = first(drive_liouvillian(sys, dr; how..., on, k...))
            other = on === Array ? CuArray : Array
            here, there = on === Array ? ("the host", "the device") : ("the device", "the host")
            v = on(vec(ρ)); vo = other(vec(ρ))
            m_in = mt_msg(() -> mt_rhs(L, vo, 0.3))
            @test startswith(m_in, "ArgumentError: the operator is on $here") && occursin("its input is on $there", m_in)
            m_out = mt_msg(() -> L.data(similar(vo), v, v, MT_P0, 0.3))
            @test startswith(m_out, "ArgumentError: the operator is on $here") && occursin("its output is on $there", m_out)
            @test mt_msg(() -> mt_rhs(L, v, 0.3)) == "ACCEPTED"
            m = mt_msg(() -> mesolve(L, Qobj(other(Matrix{ComplexF64}(ρ)); dims=N), [0.0, 0.1]; progress_bar=Val(false)))
            @test startswith(m, "ArgumentError: the operator is on $here")
        end
    end
end

# ---- a real factor on the device. A device program keeps a real factor as a real array of its own (Gr) beside the
# complex one, and the fiber kernel takes Gr. Zeroing Gr changes the output, and zeroing G with Gr kept gives the
# bits of the untouched object.
@testset "bare kernels=:fast, a real factor on the device is stored and applied real" begin
    if !MT_GPU
        @test_skip "no functional CUDA device"
    else
        sys, ch, _ = mt_gnode([3, 4]); N = 12; ρ = mt_herm(N)
        mk() = mt_fast(first(drive_liouvillian(sys, Pair[]; basis=:bare, on=CuArray, kernels=:fast)))
        F = mk(); real_steps = [s for s in F.H0 if s.kind == MT_QTExt._MODE && !isempty(s.Gr)]
        @test !isempty(real_steps)
        for s in real_steps
            @test s.Gr isa CuArray && eltype(s.Gr) === Float64 && size(s.Gr) == size(s.G)
            @test Array(s.Gr) == real(Array(s.G)) && iszero(imag(Array(s.G)))
        end
        out(F) = (v = CuArray(vec(ComplexF64.(ρ))); w = similar(v); MT_QTExt._apply!(F, w, v, 1.0, 0.0); Array(w))
        W = out(F)
        G = mk(); fill!(first(s for s in G.H0 if s.kind == MT_QTExt._MODE && !isempty(s.Gr)).Gr, 0)
        @test norm(out(G) - W) > 1e-3 * norm(W)
        G = mk(); foreach(s -> isempty(s.Gr) || fill!(s.G, 0), G.H0)
        @test out(G) == W
    end
end

println("kernels=:fast against the oracle of test_bare_fast_gaps.jl, the largest ‖fast − oracle‖ / (size of the terms) in mt_check: ", MT_WORST[])

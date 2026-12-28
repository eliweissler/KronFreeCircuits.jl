# Models and timing helpers shared by the profiling scripts in this folder. Not part of the package.
#   packet(C, n)        the packet's two GivenSystem children from cz_inputs.jls, as rhs_timing.jl builds it
#   given_model(ns)     GivenSystem children of sizes ns with seeded random matrices, a coupling per neighbouring
#                       pair, one drive on child 1, complex Hermitian operators unless real=true
using LinearAlgebra, Serialization, Statistics, Random, Printf
using QuantumToolbox, KronFreeCircuits, KronFreeCircuits.TimeEvolution
using KronFreeCircuits: GivenSystem, Term, Factor, Coefficient, Port, KronFreeOperator, AxisTerm, DenseOp
using CUDA, cuTENSOR

const KF = KronFreeCircuits
const QTExt = Base.get_extension(KronFreeCircuits, :KronFreeCircuitsQuantumToolboxExt)
const P0 = QuantumToolbox.NullParameters()

# ---- the packet, as in rhs_timing.jl -----------------------------------------------------------------------------------
function packet(C, n::Int)
    kids = GivenSystem[]; tabs = Tuple{Matrix{Float64},Vector{Float64}}[]
    for q in (0, 1)
        E = C["E_$q"][1:n]; M = C["n_$q"][1:n, 1:n]; M = (M + M') / 2
        γ = zeros(n); γ[2:n] .= C["dephase_$q"][2:n]
        R = zeros(n, n)
        for row in axes(C["decay_$q"], 1)
            l, s, r = Int(C["decay_$q"][row, 1]) + 1, Int(C["decay_$q"][row, 2]) + 1, C["decay_$q"][row, 3]
            l <= n && s <= n && (R[l, s] += r)
        end
        p = sortperm(E)
        push!(kids, GivenSystem(Symbol("q$(q + 1)"); energies=E[p], operators=Dict(:n => M[p, p])))
        push!(tabs, (R[p, p], γ[p]))
    end
    c1, c2 = kids
    sys = materialize(Node([c1, c2]; solver=Dense(), keep=lowest(n^2)),
                      [Term(Coefficient(C["g"]), [Factor(:q1, Port(:n, 0)), Factor(:q2, Port(:n, 0))])], (;))
    tg, Amp, detune = C["pulse"]; ωd = C["W_20_50"] + 2π * detune
    drives = [(:q2, Port(:n, 0)) => ((p, t) -> 0 <= t <= tg ? Amp * (exp(-8t * (t - tg) / tg^2) - 1) * cos(ωd * t) : 0.0)]
    return (; sys, kids=[c1, c2], drives, tabs, n=[n, n])
end

# ---- GivenSystem children with matrices of our own ----------------------------------------------------------------------
# Child a has energies 5 + 0.3a GHz per level with a negative anharmonicity, a charge-like Hermitian operator with
# entries falling off away from the diagonal (complex unless real), decay rates downward and pure dephasing.
function given_model(ns::Vector{Int}; real::Bool=false, seed::Int=20261216, g::Float64=0.02)
    rng = MersenneTwister(seed)
    kids = GivenSystem[]; tabs = Tuple{Matrix{Float64},Vector{Float64}}[]
    for (a, n) in enumerate(ns)
        E = [(5.0 + 0.3a) * k - 0.12 * k * (k - 1) / 2 + 0.01k^2 for k in 0:n-1]
        E = sort(E)
        M = zeros(ComplexF64, n, n)
        for i in 1:n, j in 1:n
            x = randn(rng) * exp(-abs(i - j) / 3) * sqrt(min(i, j))
            M[i, j] = real ? x : x * cis(2π * rand(rng))
        end
        M = (M + M') / 2
        R = [l < s ? 1e-5 * s * abs2(M[l, s]) : 0.0 for l in 1:n, s in 1:n]
        γ = [l == 1 ? 0.0 : 2e-6 * l for l in 1:n]
        push!(kids, GivenSystem(Symbol("c$a"); energies=E, operators=Dict(:n => M)))
        push!(tabs, (R, γ))
    end
    terms = [Term(Coefficient(g), [Factor(Symbol("c$a"), Port(:n, 0)), Factor(Symbol("c$(a + 1)"), Port(:n, 0))])
             for a in 1:length(ns)-1]
    sys = materialize(Node(kids; solver=Dense(), keep=lowest(prod(ns))), terms, (;))
    drives = [(:c1, Port(:n, 0)) => ((p, t) -> 0.01 * (exp(-8t * (t - 50) / 50^2) - 1) * cos(6.0 * t))]
    return (; sys, kids, drives, tabs, n=ns)
end

# ---- the noise forms ---------------------------------------------------------------------------------------------------
# Per child, one decay matrix Σ √R_ls |l⟩⟨s| and one dephasing matrix diag √(2γ), two local operators per child.
local_ops(m) = [c => M for (c, (R, γ)) in zip(m.kids, m.tabs) for M in (ComplexF64.(sqrt.(R)), ComplexF64.(Diagonal(sqrt.(2γ))))]
# Every nonzero entry of the per-child tables as its own local operator.
function local_equiv(m)
    ops = Pair[]
    for (c, (R, γ)) in zip(m.kids, m.tabs)
        k = length(γ)
        for s in 1:k, l in 1:k
            l != s && R[l, s] > 0 || continue
            M = zeros(ComplexF64, k, k); M[l, s] = sqrt(R[l, s]); push!(ops, c => M)
        end
        for l in 1:k
            γ[l] > 0 || continue
            M = zeros(ComplexF64, k, k); M[l, l] = sqrt(2γ[l]); push!(ops, c => M)
        end
    end
    return ops
end
tables_kw(m) = (; jumps=[c => t[1] for (c, t) in zip(m.kids, m.tabs)], dephasing=[c => t[2] for (c, t) in zip(m.kids, m.tabs)])

# A Hermitian collective operator Σ_a n_a (OperatorCollapse) and a non-Hermitian one Σ_a e^{iφ_a} n_a (GeneralCollapse),
# both built from the children's charge matrices on the node's product basis.
function collective(m; hermitian::Bool)
    dims = m.n
    terms = AxisTerm[]
    for (a, c) in enumerate(m.kids)
        M = c.operators[:n]
        push!(terms, AxisTerm(hermitian ? 0.01 : 0.01 * cis(0.7a), [(a, DenseOp(M))]))
    end
    return KronFreeOperator(dims, terms; hermitian)
end

function build_case(m, case::String, on)
    kw = case == "none" ? (;) :
         case == "tables" ? tables_kw(m) :
         case == "local" ? (; c_ops=local_ops(m)) :
         case == "local1" ? (; c_ops=local_ops(m)[1:1]) :
         case == "local_equiv" ? (; c_ops=local_equiv(m)) :
         case == "herm_op" ? (; c_ops=[collective(m; hermitian=true)]) :
         case == "general_op" ? (; c_ops=[collective(m; hermitian=false)]) : error("case $case")
    L, _ = drive_liouvillian(m.sys, m.drives; basis=:bare, on, kw...)
    return L, kw
end

function density(N; seed=7)
    A = randn(MersenneTwister(seed), ComplexF64, N, N)
    ρ = A * A'
    return ρ / tr(ρ)
end

# ---- timing ------------------------------------------------------------------------------------------------------------
# Median and minimum ms of f() over repeats filling about `budget` seconds (at least 15, at most `maxn`), after three
# warm-up calls. With gpu, the device is synchronized after every call (CUDA.@sync), so a figure includes the launch.
function tm(f; gpu::Bool, budget::Float64=1.5, maxn::Int=400)
    for _ in 1:3
        gpu ? CUDA.@sync(f()) : f()
    end
    t0 = time_ns(); gpu ? CUDA.@sync(f()) : f(); one = (time_ns() - t0) / 1e9
    reps = clamp(ceil(Int, budget / max(one, 1e-6)), 15, maxn)
    ms = Vector{Float64}(undef, reps)
    for k in 1:reps
        t0 = time_ns()
        gpu ? CUDA.@sync(f()) : f()
        ms[k] = (time_ns() - t0) / 1e6
    end
    return (med=median(ms), min=minimum(ms), n=reps)
end
fmt(r) = @sprintf("%8.4f ms (median of %d, min %.4f)", r.med, r.n, r.min)
row(io, label, r) = (println(io, rpad(label, 58), fmt(r)); flush(io))

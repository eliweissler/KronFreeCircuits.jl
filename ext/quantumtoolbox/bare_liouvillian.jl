# ---- the master equation in the bare basis, on vec(ρ) of the node's N product states, applied matrix free:
#      dρ/dt = −i [H(t), ρ],  H(t) = 2π [H0 − E₀ + Σ_k f_k(t) O_k].
# Every term acts on the lab-frame density ρr = D† ρh D (interaction, D = diag e^{iΩt}, Ω the subsystem frame of
# bare_frame.jl) or ρr = ρh (lab), ρh = (ρ + ρ†)/2 the Hermitian part of the input, and adds to one accumulator Z with
# dρr/dt = Z + Z†. With ρr Hermitian the commutator is Z = −i H ρr, one block apply of the node's operator on the N
# columns of ρr and one per drive port. E₀ drops out of Z + Z†. The output pass forms Z + Z† in Hermitian pairs,
# rotates it to the frame and adds i (Ω_i − Ω_j) ρh[i, j] with ρh the Hermitian part of ρ_I.
#
# Where noise goes. A collapse operator that is constant in the lab frame adds ½ L ρr L† − ½ L†L ρr to Z, between the
# commutator and the output pass (`c_ops`, below). The per-subsystem tables (`jumps`, `dephasing`) add half their term
# to Z the same way, from ρr. They commute with the phases of the subsystem frame, so on ρr inside the sandwich they
# are the same as on ρ_I.
#
# A real operator applied to the complex ρr takes the packed real block xr = [Re ρr | Im ρr] (N × 2N), packed once per
# call and shared by every real operator. A complex operator takes ρr itself. Both write into scratch shared by all
# operators (yr, yc), so the buffers do not grow with the number of drives.
mutable struct BareLiouvillian{V,C,M,RM,H<:KronFreeOperator,O<:Tuple,F<:Tuple,CO<:Tuple}
    Ω::V                 # rad/ns, where the state lives
    interaction::Bool
    H0::H                # the node's operator, applied with the coefficient −2πi
    ops::O               # the drive ports O_k, Hermitian, each applied with −2πi f_k(t)
    fs::F                # f_k(p, t), real
    cops::CO             # the collapse operators (LocalCollapse, OperatorCollapse, GeneralCollapse) and the tables
                         # (TableCollapse, last), () without noise
    pack::Bool           # some operator is real
    ph::C                # e^{iΩt}
    ρr::M                # the lab-frame density
    Z::M                 # dρr/dt = Z + Z†
    yc::M                # a complex operator applied to ρr (0×0 when every operator is real)
    xr::RM               # [Re ρr | Im ρr] (0×0 when every operator is complex)
    yr::RM               # a real operator applied to xr
    cx::M                # A† − A, A† or O†A for a complex collapse operator (0×0 without one)
    cxr::RM              # [Re | Im] of A† − A, A† or O†A for a real collapse operator (0×0 without one)
    c::Vector{Float64}   # f_k at the last update
    t::Float64           # the time of the last update
end

# The object with its buffers, of the sizes that the operators `applied` by the kernels below and the collapse operators
# need. Those are all of them, except with kernels=:fast, where most have a program of their own.
function BareLiouvillian(Ω, interaction::Bool, H0, ops::Tuple, fs::Tuple, cops::Tuple; applied=(H0, ops...))
    N = length(Ω)
    isrealop(O) = eltype(O) <: Real
    whole = [C.O for C in cops if C isa Union{OperatorCollapse,GeneralCollapse}]
    cr = any(isrealop, whole)
    cc = !all(isrealop, whole) || any(C -> C isa LocalCollapse, cops)            # the tables need no buffer
    pack = cr || any(isrealop, applied)
    cplx = cc || !all(isrealop, applied)
    square(used) = similar(Ω, ComplexF64, used ? N : 0, used ? N : 0)
    packed(used) = similar(Ω, Float64, used ? N : 0, used ? 2N : 0)
    return BareLiouvillian(Ω, interaction, H0, ops, fs, cops, pack, fill!(similar(Ω, ComplexF64), 1), square(true),
                           square(true), square(cplx), packed(pack), packed(pack), square(cc), packed(cr),
                           zeros(length(fs)), 0.0)
end

function _update!(L::BareLiouvillian, p, t)
    L.t = t
    _coefficients!(L.c, L.fs, p, t)
    return L
end

# Z = c O ρr (overwrite) or Z + c O ρr, through the packed block for a real O.
function _bare_term!(L::BareLiouvillian, O::KronFreeOperator, c, overwrite::Bool)
    if eltype(O) <: Real
        mul!(L.yr, O, L.xr)
        KronFreeCircuits._bare_accumulate!(L.Z, L.yr, L.yc, c, true, overwrite)
    else
        mul!(L.yc, O, L.ρr)
        KronFreeCircuits._bare_accumulate!(L.Z, L.yr, L.yc, c, false, overwrite)
    end
    return L.Z
end

# Z += −2πi f_k O_k ρr for each drive, by recursion so every call is concretely typed. A zero coefficient skips its
# apply.
_bare_drives!(L, ::Tuple{}, k) = L.Z
function _bare_drives!(L, ops::Tuple, k)
    f = L.c[k]
    iszero(f) || _bare_term!(L, first(ops), -2π * im * f, false)
    return _bare_drives!(L, Base.tail(ops), k + 1)
end

# Z = −i H(t) ρr, E₀ left out (it cancels in Z + Z†).
function _bare_commutator!(L::BareLiouvillian)
    _bare_term!(L, L.H0, -2π * im, true)
    return _bare_drives!(L, L.ops, 1)
end

_op_storage(L::BareLiouvillian) = L.ρr

function _apply!(L::BareLiouvillian, w, v, α, β)
    N = length(L.Ω)
    ρ = reshape(v, N, N); W = reshape(w, N, N)
    KronFreeCircuits._bare_density_in!(L.ph, L.ρr, L.xr, ρ, L.Ω, L.t, L.interaction, L.pack)
    _bare_commutator!(L)
    _bare_collapse!(L, L.cops)
    KronFreeCircuits._bare_density_out!(W, L.Z, ρ, L.ph, L.Ω, L.interaction, α, β)
    return w
end

# ---- collapse operators (`c_ops`), constant in the lab frame. Each adds ½ L ρr L† − ½ L†L ρr to Z, so that Z + Z†
# gets L ρr L† − ½{L†L, ρr}. In the interaction frame D L D† is the operator on ρ_I, and its dissipator of ρ_I is
# D (dissipator of L on ρr) D†, so every form acts on ρr inside the phase sandwich of the commutator. For a local
# operator that rotation is D_a L D_a† on its own axis, the same thing. A product with A† reads A after the adjoint
# kernel, so all operators share the scratch yc, yr, cx, cxr.

# M on one child's axis and the identity elsewhere, as a KronFreeOperator with one dense factor, and K = M†M likewise.
struct LocalCollapse{O<:KronFreeOperator}
    M::O
    K::O
end

# |c|² O for a Hermitian O on the node's product basis (c = 1 for a bare O).
struct OperatorCollapse{O<:KronFreeOperator}
    O::O
    s::Float64
end

# |c|² O for any other O on the node's product basis, with its adjoint Oa = O†.
struct GeneralCollapse{O<:KronFreeOperator}
    O::O
    Oa::O
    s::Float64
end

_bare_collapse!(L, ::Tuple{}) = L.Z
function _bare_collapse!(L, cops::Tuple)
    _bare_dissipator!(L, first(cops))
    return _bare_collapse!(L, Base.tail(cops))
end

# Z += ½ (M ρr M† − K ρr) with M ρr M† = M (M ρr)†. Three products on the N columns of ρr.
function _bare_dissipator!(L::BareLiouvillian, C::LocalCollapse)
    mul!(L.yc, C.M, L.ρr)
    KronFreeCircuits._bare_adjoint!(L.cx, L.cxr, L.yr, L.yc, false, false)
    mul!(L.yc, C.M, L.cx)
    KronFreeCircuits._bare_accumulate!(L.Z, L.yr, L.yc, 0.5, false, false)
    mul!(L.yc, C.K, L.ρr)
    KronFreeCircuits._bare_accumulate!(L.Z, L.yr, L.yc, -0.5, false, false)
    return L.Z
end

# Z += ½ s O (A† − A) with A = O ρr. With O Hermitian, O A† = O ρr O and O A = O² ρr, and Z + Z† adds the adjoint of
# O ρr O for ½ of it, so two products give the whole term. A real O takes the packed blocks.
function _bare_dissipator!(L::BareLiouvillian, C::OperatorCollapse)
    O = C.O
    if eltype(O) <: Real
        mul!(L.yr, O, L.xr)
        KronFreeCircuits._bare_adjoint!(L.cx, L.cxr, L.yr, L.yc, true, true)
        mul!(L.yr, O, L.cxr)
        KronFreeCircuits._bare_accumulate!(L.Z, L.yr, L.yc, C.s / 2, true, false)
    else
        mul!(L.yc, O, L.ρr)
        KronFreeCircuits._bare_adjoint!(L.cx, L.cxr, L.yr, L.yc, false, true)
        mul!(L.yc, O, L.cx)
        KronFreeCircuits._bare_accumulate!(L.Z, L.yr, L.yc, C.s / 2, false, false)
    end
    return L.Z
end

# Z += ½ s (B − C) with A = O ρr, B = O A† = O ρr O† and C = O† A = O†O ρr. Three products. C is formed first, into
# the adjoint scratch, so that A is still there for its adjoint.
function _bare_dissipator!(L::BareLiouvillian, C::GeneralCollapse)
    O = C.O
    if eltype(O) <: Real
        mul!(L.yr, O, L.xr)
        mul!(L.cxr, C.Oa, L.yr)
        KronFreeCircuits._bare_accumulate!(L.Z, L.cxr, L.yc, -C.s / 2, true, false)
        KronFreeCircuits._bare_adjoint!(L.cx, L.cxr, L.yr, L.yc, true, false)
        mul!(L.yr, O, L.cxr)
        KronFreeCircuits._bare_accumulate!(L.Z, L.yr, L.yc, C.s / 2, true, false)
    else
        mul!(L.yc, O, L.ρr)
        mul!(L.cx, C.Oa, L.yc)
        KronFreeCircuits._bare_accumulate!(L.Z, L.yr, L.cx, -C.s / 2, false, false)
        KronFreeCircuits._bare_adjoint!(L.cx, L.cxr, L.yr, L.yc, false, false)
        mul!(L.yc, O, L.cx)
        KronFreeCircuits._bare_accumulate!(L.Z, L.yr, L.yc, C.s / 2, false, false)
    end
    return L.Z
end

# ---- per-subsystem tables. `jumps = [child => R, ...]` and `dephasing = [child => g, ...]` stand for the local
# collapse operators √R[l, s] |l⟩⟨s| and √(2 g[l]) |l⟩⟨l| on one child's axis, in that child's kept order, as in the
# dressed basis on the node's own states. Child a damps each entry of ρ elementwise by damp_a[i_a, j_a] and moves the
# slab i_a = j_a = s into the slab i_a = j_a = l at R_a[l, s]. One kernel takes every axis at once (src/liouvillian.jl).
# A transfer keeps the phases of the subsystem frame (those of axis a cancel on a slab i_a = j_a, the other axes are
# unchanged), so the tables act on ρr like the c_ops.

# The damping and rate matrices of the axes with a table, flat and column major, at the offsets doff and roff (0 for
# none), with the axis indices idx[i, a] of each product state (N × axes, 0-based) and the strides st, on the device
# of the operator.
struct TableCollapse{X,I,R}
    idx::X
    dims::I
    st::I
    doff::I
    roff::I
    dtab::R
    rtab::R
end

_bare_dissipator!(L::BareLiouvillian, C::TableCollapse) =
    KronFreeCircuits._bare_tables!(L.Z, L.ρr, C.idx, C.dims, C.st, C.doff, C.roff, C.dtab, C.rtab)

_axis_name(node::Node, a::Int) = "axis $a ($(_child_string(node.children[a])))"

# The tables `x` (`jumps` or `dephasing`) as a Dict from axis to table. A table for the whole node, as the dressed basis
# takes it, is refused, as is any container but a vector, a tuple or a Dict of pairs, and a child named twice. An
# element of a vector or tuple is named by its position, an entry of a Dict by its child.
function _bare_table_pairs(node::Node, mn::MaterializedNode, x, name::Symbol, what::String)
    out = Dict{Int,Any}()
    x === nothing && return out
    numbers = x isa AbstractVector && (eltype(x) <: Number || (!isempty(x) && all(e -> e isa Number, x)))
    x isa Union{AbstractDict,Tuple} || (x isa AbstractVector && !numbers) ||
        throw(ArgumentError("in the bare basis $name is given per child, as child => $what pairs in a vector, a tuple " *
                            "or a Dict, got a $(typeof(x))"))
    for (k, p) in enumerate(x)
        p isa Pair || throw(ArgumentError("$name[$k] must be child => $what, got a $(typeof(p))"))
        a = _child_axis(node, p.first, x isa AbstractDict ? "$name" : "$name[$k]")
        mn.children[a] isa MaterializedNode ||
            throw(ArgumentError("$name names $(_axis_name(node, a)), which has no kept eigenstates. Give its noise " *
                                "as c_ops with a KronFreeOperator"))
        haskey(out, a) && throw(ArgumentError("$name names $(_axis_name(node, a)) twice"))
        out[a] = p.second
    end
    return out
end

# The damping and jump-rate matrices D[a] and R[a] of the tables, `nothing` for an axis without.
function _axis_tables(sys::System, node::Node, jumps, dephasing)
    mn = materialized(sys, node)
    J = _bare_table_pairs(node, mn, jumps, :jumps, "R")
    G = _bare_table_pairs(node, mn, dephasing, :dephasing, "g")
    D = Vector{Union{Nothing,Matrix{ComplexF64}}}(nothing, length(mn.dims))
    R = Vector{Union{Nothing,Matrix{Float64}}}(nothing, length(mn.dims))
    for (a, n) in enumerate(mn.dims)
        haskey(J, a) || haskey(G, a) || continue
        r = get(J, a, nothing); g = get(G, a, nothing)
        r === nothing || r isa AbstractMatrix ||
            throw(ArgumentError("jumps for $(_axis_name(node, a)) must be a matrix of $n×$n rates, got a $(typeof(r))"))
        g === nothing || g isa AbstractVector ||
            throw(ArgumentError("dephasing for $(_axis_name(node, a)) must be a vector of $n rates, got a $(typeof(g))"))
        rates, D[a] = try
            _rate_tables(r, g, n)
        catch e
            e isa ArgumentError ? throw(ArgumentError("for $(_axis_name(node, a)), $(e.msg)")) : rethrow()
        end
        iszero(rates) || (R[a] = rates)
    end
    return D, R
end

# D and R as the flat arrays that the kernels read, the fields of `TableCollapse` by name. The damping is stored real
# when every D[a] is.
function _flat_tables(D, R, dims)
    axs = eachindex(dims)
    doff = zeros(Int, length(dims)); roff = zeros(Int, length(dims))
    dtab = all(d -> d === nothing || isreal(d), D) ? Float64[] : ComplexF64[]; rtab = Float64[]
    for a in axs
        D[a] === nothing || (doff[a] = length(dtab) + 1; append!(dtab, vec(D[a])))
        R[a] === nothing || (roff[a] = length(rtab) + 1; append!(rtab, vec(R[a])))
    end
    st = [prod(dims[1:a-1]) for a in axs]
    idx = Int32[mod(div(i - 1, st[a]), dims[a]) for i in 1:prod(dims), a in axs]
    return (; idx, dims, st, doff, roff, dtab, rtab)
end

# The axis of `child` among `node`'s children, given as the `Node` or `GivenSystem` object in `node.children` or as an
# axis index. `what` (such as "c_ops[2]") starts the error messages.
function _child_axis(node::Node, child, what::AbstractString="the child")
    nc = length(node.children)
    on_modes = "the node on modes $(KronFreeCircuits.modes(node))"
    if child isa Integer
        1 <= child <= nc || throw(ArgumentError("$what names axis $child, outside 1:$nc, the children of $on_modes"))
        return Int(child)
    end
    child isa Union{Node,GivenSystem} ||
        throw(ArgumentError("$what names a child by a $(typeof(child)). A child is a Node, a GivenSystem or an axis index"))
    a = findfirst(c -> c === child, node.children)
    a === nothing && throw(ArgumentError("$what names $(_child_string(child)), which is not a child of $on_modes"))
    return a
end
_child_string(c::Node) = "the node on modes $(KronFreeCircuits.modes(c))"
_child_string(c::GivenSystem) = "the given system :$(c.mode)"
_child_string(c::Pair) = "the raw basis of :$(c.first)"

# `O` applying with the scratch of `S`, so collapse operators do not each keep scratch of N columns. The applies of one
# call run one after the other. An operator stored as global bands has no scratch to share.
_sharing_scratch(O::KronFreeOperator, S::KronFreeOperator) =
    O.bands === nothing ? KronFreeCircuits.with_shared_scratch(O, S) : O

# The collapse operators of `c_ops` on `node`'s product basis, on `on`, as a tuple. `carriers` holds the operators
# with scratch already (the node's and the drives'). An operator takes the scratch of the first carrier of its element
# type, or becomes a carrier itself.
function _bare_cops(sys::System, node::Node, c_ops, on, carriers::Vector)
    c_ops === nothing && return ()
    c_ops isa Union{AbstractMatrix,QuantumObject,KronFreeOperator,Pair} &&
        throw(ArgumentError("c_ops must be a collection of operators, got a single $(typeof(c_ops)), wrap it in [ ]"))
    c_ops isa Union{AbstractVector,Tuple,Base.Generator} ||
        throw(ArgumentError("c_ops must be a vector, tuple or generator of operators, got a $(typeof(c_ops))"))
    mn = materialized(sys, node)
    N = prod(mn.dims)
    width(O) = eltype(O) <: Real ? 2N : N
    function share(O)
        O.bands === nothing || return O
        i = findfirst(S -> S.bands === nothing && eltype(S) == eltype(O), carriers)
        i === nothing || return _sharing_scratch(O, carriers[i])
        S = KronFreeCircuits.with_block_capacity(O, width(O))
        push!(carriers, S)
        return S
    end
    cops = Any[]
    for (k, c) in enumerate(c_ops)
        C = _bare_cop(node, mn, c, k, on)
        push!(cops, C isa LocalCollapse ? LocalCollapse(share(C.M), share(C.K)) :
                    C isa GeneralCollapse ? GeneralCollapse(share(C.O), share(C.Oa), C.s) : OperatorCollapse(share(C.O), C.s))
    end
    return Tuple(cops)
end

const _BARE_FORMS = "child => M with M in that child's kept eigenbasis, a KronFreeOperator O on the node's product " *
                    "basis, or (O, c) for c O"

function _bare_cop(node::Node, mn::MaterializedNode, c, k::Int, on)
    if c isa Pair
        a = _child_axis(node, c.first, "c_ops[$k]")
        mn.children[a] isa MaterializedNode ||
            throw(ArgumentError("c_ops[$k] is a local operator on axis $a, which is a raw basis with no kept " *
                                "eigenstates. Give it as a KronFreeOperator on the node's product basis"))
        M = _dressed_cop(c.second, k, mn.dims[a])
        local_op(X) = KronFreeOperator(mn.dims, [KronFreeCircuits.AxisTerm(1.0, [(a, KronFreeCircuits.DenseOp(X))])];
                                       on, hermitian=false)
        K = M' * M
        all(isfinite, K) || throw(ArgumentError("c_ops[$k] is a local operator whose square M†M is not finite"))
        return LocalCollapse(local_op(M), local_op(K))
    elseif c isa KronFreeOperator
        return _operator_collapse(c, 1.0, k, mn, on)
    elseif c isa Tuple && length(c) == 2 && c[1] isa KronFreeOperator && c[2] isa Number
        s = abs2(ComplexF64(c[2]))                     # in double precision, not in the type of c (an Int8 wraps)
        isfinite(s) || throw(ArgumentError("c_ops[$k] has the coefficient $(c[2]), whose square |c|² = $s is not finite"))
        return _operator_collapse(c[1], s, k, mn, on)
    end
    throw(ArgumentError("c_ops[$k] must be $_BARE_FORMS in the bare basis, got a $(typeof(c))"))
end

# s O on the node's product basis, on `on`. A Hermitian O takes the two-apply path and any other the three-apply path
# with its adjoint. An operator in single (or any other) precision is rebuilt in double precision first, since ρr and
# the output are in double precision. Every operator is probed on a few fixed columns, and one with an entry that is
# not finite is refused. A flag `ishermitian(O)` that is false takes the general path whatever O is (a flag decided
# factor by factor can be false for a Hermitian product). A flag that is true is checked by the probe. An operator
# Hermitian to 1000 eps(Float64) takes the fast path. One Hermitian only to the tolerance `port_operator` flags a factor
# with (rtol 1e-10), or to 1000 eps of a lower precision it was built in, takes the general path, which is right for any
# operator. One further from Hermitian is an error, since its flag is wrong.
function _operator_collapse(O::KronFreeOperator, s::Float64, k::Int, mn::MaterializedNode, on)
    O.dims == mn.dims ||
        throw(ArgumentError("c_ops[$k] acts on dims $(O.dims), the node's product basis has dims $(mn.dims)"))
    Od = _on_storage(KronFreeCircuits._in_double_precision(O), on)
    Oa = Od'
    r = _probe_hermitian(Od, Oa, real(eltype(O)))
    r === :nonfinite &&
        throw(ArgumentError("c_ops[$k] is a KronFreeOperator with entries that are not finite"))
    ishermitian(O) || return GeneralCollapse(Od, Oa, s)
    r === :hermitian && return OperatorCollapse(Od, s)
    r === :close && return GeneralCollapse(Od, Oa, s)
    throw(ArgumentError("c_ops[$k] is a KronFreeOperator flagged hermitian=true that is not Hermitian, " *
                        "O and its adjoint differ by more than 1e-10 (or 1000 eps of the precision it was built " *
                        "in, if larger) relative to O on fixed test columns. Its flag " *
                        "is wrong. An operator built with KronFreeOperator takes hermitian=false for this, and the " *
                        "general path then serves it. For a port_operator, check that the matrices of its ports are " *
                        "Hermitian"))
end

# How close O X is to O† X for a fixed block X of pseudo-random columns (4 complex or 8 real), relative to the size of
# O X. `:hermitian` within 1000 eps(Float64), the precision O applies in, `:close` within the 1e-10 of `port_operator`
# or 1000 eps(R) if larger, R the real type O was built in, `:far` beyond, and `:nonfinite` when either product has an entry that is not finite. O applies through a copy with
# scratch of its own, so the caller's operator is never applied here. A spot check, not a proof (an operator built
# against these columns passes).
function _probe_hermitian(O::KronFreeOperator, Oa::KronFreeOperator, ::Type{R}) where {R<:Real}
    T = eltype(O)
    m = T <: Real ? 8 : 4
    X = adapt(O.on, randn(KronFreeCircuits.Random.MersenneTwister(20261215), T, size(O, 1), m))
    Y = Array(KronFreeCircuits.with_block_capacity(O, m) * X)
    Ya = Array(Oa * X)
    all(isfinite, Y) && all(isfinite, Ya) || return :nonfinite
    d = norm(Y - Ya); y = norm(Y); floor = floatmin(Float64) * norm(X)
    d <= 1000 * eps(Float64) * y + floor && return :hermitian         # O is in double precision here
    d <= max(1e-10, 1000 * eps(R)) * y + floor && return :close
    return :far
end

# `O` with scratch of its own for a block of m columns. An operator stored as global bands applies without scratch and
# is returned as is.
_own_scratch(O::KronFreeOperator, m::Int) = O.bands === nothing ? KronFreeCircuits.with_block_capacity(O, m) : O

function _bare_liouvillian(sys::System, drives, node::Node, c_ops, jumps, dephasing, n, frame::Symbol, on, kernels::Symbol)
    _check_request(sys, node, :bare, n, on)
    _check_drives(drives)
    H0 = operator(sys, node)
    N = size(H0, 1)
    ports = [port_operator(sys, k, node; on) for (k, _) in drives]
    for ((k, _), O) in zip(drives, ports)
        ishermitian(O) ||
            throw(ArgumentError("the port $k is not Hermitian on the product basis, so it cannot drive a Lindblad Hamiltonian"))
    end
    width(O) = eltype(O) <: Real ? 2N : N
    H = _on_storage(H0, on)
    H = _own_scratch(H, width(H))
    ops = Tuple(_own_scratch(O, width(O)) for O in ports)
    cops = _bare_cops(sys, node, c_ops, on, KronFreeOperator[O for O in (H, ops...) if O.bands === nothing])
    D, R = _axis_tables(sys, node, jumps, dephasing)
    dims = collect(Int, materialized(sys, node).dims)
    if kernels === :reference && any(!isnothing, D)
        cops = (cops..., TableCollapse(map(x -> adapt(on, x), _flat_tables(D, R, dims))...))
    end
    Ω = _bare_frequencies(_axis_frequencies(sys, node, H0))
    parts = (adapt(on, Ω), frame === :interaction, H, ops, _real_drives(drives), cops)
    L = kernels === :fast ? _bare_fast(parts..., D, R, dims, on) : BareLiouvillian(parts...)
    F = _scimlop(L, N^2, false; hermitian=false, constant=false)
    return QobjEvo(F; type=SuperOperator(), dims=_liouville_dims(N)), Frame(frame === :interaction ? Ω : nothing, true, :bare)
end

include("bare_fast.jl")

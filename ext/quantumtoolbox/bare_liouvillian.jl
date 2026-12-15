# ---- the master equation in the bare basis, on vec(ρ) of the node's N product states, applied matrix free:
#      dρ/dt = −i [H(t), ρ],  H(t) = 2π [H0 − E₀ + Σ_k f_k(t) O_k].
# Every term acts on the lab-frame density ρr = D† ρ_I D (interaction, D = diag e^{iΩt}, Ω the subsystem frame of
# bare_frame.jl) or ρr = ρ (lab), and adds to one accumulator Z with dρr/dt = Z + Z†. With ρ Hermitian the commutator
# is Z = −i H ρr, one block apply of the node's operator on the N columns of ρr and one per drive port. E₀ drops out of
# Z + Z†. The output pass forms Z + Z†, rotates it to the frame and adds i (Ω_i − Ω_j) ρ_I[i, j].
#
# Where noise goes. A collapse operator that is constant in the lab frame adds ½ L ρr L† − ½ L†L ρr to Z, between the
# commutator and the output pass. A term that acts on the rotating-frame density directly (a per-subsystem table) adds
# to W after the output pass, reading ρ = ρ_I.
#
# A real operator applied to the complex ρr takes the packed real block xr = [Re ρr | Im ρr] (N × 2N), packed once per
# call and shared by every real operator. A complex operator takes ρr itself. Both write into scratch shared by all
# operators (yr, yc), so the buffers do not grow with the number of drives.
mutable struct BareLiouvillian{V,C,M,RM,H<:KronFreeOperator,O<:Tuple,F<:Tuple}
    Ω::V                 # rad/ns, where the state lives
    interaction::Bool
    H0::H                # the node's operator, applied with the coefficient −2πi
    ops::O               # the drive ports O_k, Hermitian, each applied with −2πi f_k(t)
    fs::F                # f_k(p, t), real
    pack::Bool           # some operator is real
    ph::C                # e^{iΩt}
    ρr::M                # the lab-frame density
    Z::M                 # dρr/dt = Z + Z†
    yc::M                # a complex operator applied to ρr (0×0 when every operator is real)
    xr::RM               # [Re ρr | Im ρr] (0×0 when every operator is complex)
    yr::RM               # a real operator applied to xr
    c::Vector{Float64}   # f_k at the last update
    names::Vector{String}    # the drives' keys, for errors
    t::Float64           # the time of the last update
end

function _update!(L::BareLiouvillian, p, t)
    L.t = t
    _coefficients!(L.c, L.fs, p, t, 1, L.names)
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

function _apply!(L::BareLiouvillian, w, v, α, β)
    N = length(L.Ω)
    ρ = reshape(v, N, N); W = reshape(w, N, N)
    KronFreeCircuits._bare_density_in!(L.ph, L.ρr, L.xr, ρ, L.Ω, L.t, L.interaction, L.pack)
    _bare_commutator!(L)
    # collapse operators on ρr add to Z here
    KronFreeCircuits._bare_density_out!(W, L.Z, ρ, L.ph, L.Ω, L.interaction, α, β)
    # terms on the rotating-frame density ρ add to W here
    return w
end

# `O` with scratch of its own for a block of m columns. An operator stored as global bands applies without scratch and
# is returned as is.
_own_scratch(O::KronFreeOperator, m::Int) = O.bands === nothing ? KronFreeCircuits.with_block_capacity(O, m) : O

function _bare_liouvillian(sys::System, drives, node::Node, c_ops, jumps, dephasing, n, frame::Symbol, on)
    n === nothing ||
        throw(ArgumentError("n = $n applies to the dressed basis, the bare basis keeps every product state of the node"))
    for (name, x) in ((:c_ops, c_ops), (:jumps, jumps), (:dephasing, dephasing))
        x === nothing || throw(ArgumentError("$name is not available yet in the bare basis, use basis=:dressed"))
    end
    _check_request(sys, node, :bare, nothing, on)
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
    Ω = _bare_frequencies(_axis_frequencies(sys, node, H0))
    Ωd = adapt(on, Ω)
    all_ops = (H, ops...)
    pack = any(O -> eltype(O) <: Real, all_ops)
    cplx = any(O -> !(eltype(O) <: Real), all_ops)
    ρr = similar(Ωd, ComplexF64, N, N)
    xr = similar(Ωd, Float64, pack ? N : 0, pack ? 2N : 0)
    A = BareLiouvillian(Ωd, frame === :interaction, H, ops, Tuple(f for (_, f) in drives), pack,
                        fill!(similar(Ωd, ComplexF64), 1), ρr, similar(ρr), similar(ρr, cplx ? N : 0, cplx ? N : 0),
                        xr, similar(xr), zeros(length(drives)), String[string(k) for (k, _) in drives], 0.0)
    F = _function_operator(A, N^2, on, false; hermitian=false, constant=false)
    return QobjEvo(F; type=SuperOperator(), dims=_liouville_dims(N)), Frame(frame === :interaction ? Ω : nothing, true)
end

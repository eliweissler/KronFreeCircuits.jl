using Test, LinearAlgebra
using CUDA, cuTENSOR
using QuantumToolbox
using KronFreeCircuits, KronFreeCircuits.TimeEvolution

include("../helpers.jl")

@testset verbose=true "QuantumToolbox extension" begin
    include("test_quantumtoolbox.jl")
    include("test_liouvillian.jl")
    include("test_collapse_dressed.jl")
    include("test_bare_frame.jl")
    include("test_bare_liouvillian.jl")
    include("test_bare_fast.jl")
    include("test_bare_fast_gaps.jl")
    include("test_bare_fast_banded.jl")
    include("test_params.jl")
    include("test_node_levels.jl")
    include("test_node_levels_gaps.jl")
    include("test_cross_basis.jl")
    include("test_bare_by_hand.jl")
    include("test_one_task.jl")
    include("test_logical_channel.jl")
    include("test_evolution_gradient.jl")
    include("test_gate_loss.jl")
    include("test_first_order_noise.jl")
    include("test_skipped_pulse.jl")
    include("test_master_gradient.jl")
    include("test_pulse_stops.jl")
    include("test_cosine_drives.jl")
    include("test_kept_states.jl")
    include("test_optimize_pulse.jl")
    include("test_joint_optimization.jl")
    include("test_bare_gradient.jl")
    include("test_gpu_kets.jl")
end

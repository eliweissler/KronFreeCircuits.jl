using Test, LinearAlgebra, Random
using CUDA, cuTENSOR
using KronFreeCircuits

include("../helpers.jl")

@testset verbose=true "CUDA device" begin
    include("test_device.jl")
    include("test_kept_plans.jl")
    include("test_site_product_device.jl")
    include("test_derivatives_device.jl")
    include("test_adjoint_device.jl")
end

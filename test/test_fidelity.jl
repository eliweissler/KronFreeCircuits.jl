# average_gate_fidelity against direct averages of ⟨ψ|U₀† G(|ψ⟩⟨ψ|) U₀|ψ⟩ over pure states and against known channels.

# The d(d+1) states of d+1 mutually unbiased bases (d an odd prime) average any |⟨ψ|M|ψ⟩|² exactly as all pure states do.
unbiased_states(d) = [[ComplexF64.(1:d .== j) for j in 1:d];
                      vec([[cispi(2 * (k * l^2 + j * l) / d) / sqrt(d) for l in 0:d-1] for j in 0:d-1, k in 0:d-1])]
state_average(channel, U0) = (ψs = unbiased_states(size(U0, 1));
                              sum(real(dot(U0 * ψ, channel(ψ * ψ') * (U0 * ψ))) for ψ in ψs) / length(ψs))
# a fixed complex unitary with no symmetry
fidelity_unitary(d, s) = Matrix(qr([cis(s * i * j^2) + i / (j + s) for i in 1:d, j in 1:d]).Q)

@testset "average gate fidelity" begin
    d = 3
    U0 = fidelity_unitary(d, 0.7)
    leaky = fidelity_unitary(5, 1.3)[1:d, 1:d]                      # the block of a larger unitary
    krauses = [sqrt(0.6) * leaky, sqrt(0.4) * fidelity_unitary(5, 2.1)[1:d, 1:d]]
    channel(ρ) = sum(K * ρ * K' for K in krauses)

    @testset "a gate equal to the target up to a global phase has fidelity 1" begin
        @test average_gate_fidelity(cis(0.4) * U0, U0) ≈ 1 atol = 1e-14
    end

    @testset "a gate that leaks matches the average over pure states" begin
        @test norm(leaky' * leaky - I) > 0.1
        @test average_gate_fidelity(leaky, U0) ≈ state_average(ρ -> leaky * ρ * leaky', U0) atol = 1e-13
    end

    @testset "leakage counts as an error" begin
        V = Diagonal([1, 1, 1, sqrt(0.99)])                         # 1% leaves |11⟩
        @test average_gate_fidelity(V, Matrix(1.0I, 4, 4)) ≈ (3.99 + (3 + sqrt(0.99))^2) / 20 atol = 1e-14
    end

    @testset "Kraus operators match the average over pure states" begin
        @test average_gate_fidelity(krauses, U0) ≈ state_average(channel, U0) atol = 1e-13
        p = 0.9                                                     # depolarizing qubit, F = p + (1 − p)/2
        X, Y, Z = [0 1; 1 0], [0 -im; im 0], [1 0; 0 -1]
        depolarizing = [sqrt((1 + 3p) / 4) * Matrix(1.0I, 2, 2), (sqrt((1 - p) / 4) * P for P in (X, Y, Z))...]
        @test average_gate_fidelity(depolarizing, Matrix(1.0I, 2, 2)) ≈ 0.95 atol = 1e-14
    end

    @testset "a channel given as a function sees Hermitian inputs only" begin
        inputs = Matrix{ComplexF64}[]
        F = average_gate_fidelity(ρ -> (push!(inputs, copy(ρ)); channel(ρ)), U0)
        @test F ≈ average_gate_fidelity(krauses, U0) atol = 1e-13
        @test length(inputs) == d^2 && all(ishermitian, inputs)
    end

    @testset "the correction acts after the gate" begin
        C = fidelity_unitary(d, 0.3)
        for (gate, corrected) in ((leaky, C * leaky), (krauses, [C * K for K in krauses]), (channel, ρ -> C * channel(ρ) * C'))
            @test average_gate_fidelity(gate, U0; correction=C) ≈ average_gate_fidelity(corrected, U0) atol = 1e-13
            @test abs(average_gate_fidelity(gate, U0) - average_gate_fidelity(gate, U0; correction=C)) > 1e-3
        end
        @test average_gate_fidelity(C' * U0, U0; correction=C) ≈ 1 atol = 1e-14
    end

    @testset "inputs that would give a wrong number are refused" begin
        @test_throws "target must be unitary" average_gate_fidelity(U0, leaky)
        @test_throws "correction must be" average_gate_fidelity(U0, U0; correction=2I)
        @test_throws "correction must be" average_gate_fidelity(U0, U0; correction=leaky)
        @test_throws DimensionMismatch average_gate_fidelity(fidelity_unitary(5, 1.3), U0)
        @test_throws DimensionMismatch average_gate_fidelity(ρ -> zeros(5, 5), U0)
        @test_throws "no Kraus operators" average_gate_fidelity(Matrix{ComplexF64}[], U0)
    end
end

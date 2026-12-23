using KronFreeCircuits: _coefficient_string, _saved_coefficient, _identical, _make, phase_factor
rt(c) = _saved_coefficient(_coefficient_string(c), copy(c.deps))
@testset "coefficient text round trip" begin
    E_J = Coefficient("E_J", [:E_J]); phi = Coefficient("varphi_ext", [:varphi_ext])
    cases = [Coefficient(2), Coefficient(1.5), Coefficient(-0.25), Coefficient(1.0 + 0.0im), Coefficient(0.3 - 2.0im),
             Coefficient(1 // 3), Coefficient(Int128(2)^70), Coefficient(big(2)^130),
             -E_J, 4 * E_J, (0.5 + 1.0im) * E_J, (1 // 2) * E_J, E_J * phase_factor(Coefficient(0.7), 1),
             phase_factor(phi, -1), Coefficient("sqrt(E_J) * cos(pi * varphi_ext)", [:E_J, :varphi_ext])]
    for c in cases
        @test _identical(rt(c), c)
        @test rt(c)((E_J=3.0, varphi_ext=0.4)) == c((E_J=3.0, varphi_ext=0.4))
    end
    @test !_identical(Coefficient(1), Coefficient(1.0))                     # typeof matters
    @test !_identical(Coefficient(1.0 + 0.0im), Coefficient(1.0))
    @test_throws ArgumentError _saved_coefficient("run(`ls`)", Symbol[])     # allowlist still applies
    @test_throws ArgumentError _saved_coefficient("Complex(E_J, 1.0)", [:E_J])  # only literal arguments
    @test_throws ArgumentError _saved_coefficient("E_J", Symbol[])          # undeclared symbol
end

@testset "a unary minus on a number and an exact big rational survive a save" begin
    # The parser keeps `- 2` as a call of minus on 2, not as the literal -2, and the saved text must read back as that call.
    for src in ("- 2*E_J", "-(2)*E_J", "+(2)*E_J", "-(2.5)", "E_J - (-(3))")
        c = Coefficient(src, [:E_J])
        @test _identical(rt(c), c)
        @test rt(c)((E_J=3.0,)) == c((E_J=3.0,))
    end
    # numerators and denominators beyond Int64
    for x in (Int128(10)^20 // 3, -(Int128(10)^20) // 3, big(10)^40 // 7, 1 // Int128(10)^20)
        @test _identical(rt(Coefficient(x)), Coefficient(x))
    end
end

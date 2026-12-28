using Test, KronFreeCircuits
@testset "spectrum" begin
    c = dc_two_transmons()
    y = spectrum(c.root, c.spec, c.θ; ports=[(:phi_1, nport())])
    sys = materialize(c.root, c.spec, c.θ)
    @test y.energies == energies(sys) && y.ports[1] == port(sys, :phi_1, nport()) && y.ports[1] !== port(sys, :phi_1, nport())
    @test_throws ArgumentError spectrum(c.root, c.spec, c.θ; ports=[(:phi_2, n2port())])        # not formed at the root
end

@testset "the core depends on no autodiff package" begin
    text = read(joinpath(pkgdir(KronFreeCircuits), "Project.toml"), String)
    deps = match(r"\[deps\]\n(.*?)\n\["s, text * "\n[").captures[1]           # the [deps] table alone
    weak = match(r"\[weakdeps\]\n(.*?)\n\["s, text * "\n[").captures[1]
    @test !occursin("ChainRulesCore", deps) && !occursin("ForwardDiff", deps) && !occursin("Zygote", text)
    @test occursin("ChainRulesCore", weak) && occursin("ForwardDiff", weak)
end

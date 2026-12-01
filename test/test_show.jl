# Printing a tree: `show` of a `Node` (its settings) and of a `System` (the same tree with each node's dimensions).
const _SHOW_SPECS = joinpath(@__DIR__, "fixtures", "generated")

@testset "show: Node" begin
    q1 = Node([:phi_1 => ChargeBasis(10)]; keep=lowest(4), name="qubit 1")
    q2 = Node([:phi_2 => ChargeBasis(10)]; keep=lowest(4))
    root = Node([q1, q2]; keep=lowest(6), name="root")
    @test q1.name == "qubit 1" && q2.name === nothing
    @test sprint(show, MIME"text/plain"(), root) == """
        root  keep=lowest(6)
        ├─ qubit 1  phi_1 ChargeBasis(10)  keep=lowest(4)
        └─ leaf  phi_2 ChargeBasis(10)  keep=lowest(4)"""
    @test sprint(show, root) == "Node(\"root\"; modes phi_1, phi_2)"
    @test sprint(show, q2) == "Node(modes phi_2)"
    @test Node([:x => ChargeBasis(2)]; name=:sym).name == "sym"

    # nesting, every basis, the rules, a given system, and the settings shown only when not the default
    res = GivenSystem(:res; energies=[0.0, 1.0, 2.0], operators=Dict(:x => [0 1.0 0; 1.0 0 1.0; 0 1.0 0]))
    leaf = Node([:theta => ChargeBasis(15), :phi => PhaseGrid(-6π, 6π, 121)]; compute=12, keep=within(4.0; max=10),
                solver=LOBPCG())
    zeta = Node([:zeta => FockBasis(20; phi_zpf=0.5)]; keep=indices([1, 3]))
    per = Node([:chi => PeriodicGrid(64; order=4)]; keep=follow())
    inner = Node([leaf, zeta]; keep=lowest(8), name="qubit")
    top = Node([inner, per, res]; keep=connected([1, 2], (:theta, nport()), 1e-3), solver=Dense())
    @test sprint(show, MIME"text/plain"(), top) == """
        node  keep=connected([1, 2], (theta, n), 0.001)  solver=Dense()
        ├─ qubit  keep=lowest(8)
        │  ├─ leaf  theta ChargeBasis(15), phi PhaseGrid(-6π, 6π, 121)  compute=12  keep=within(4.0; max=10)  solver=LOBPCG()
        │  └─ leaf  zeta FockBasis(20; phi_zpf=0.5)  keep=indices([1, 3])
        ├─ leaf  chi PeriodicGrid(64; order=4)  keep=follow()
        └─ given res  3 levels"""
    @test occursin("PhaseGrid(-1.5, 2.25, 31; order=4)",
                   sprint(show, MIME"text/plain"(), Node([:p => PhaseGrid(-1.5, 2.25, 31; order=4)]; keep=lowest(2))))
end

@testset "show: System" begin
    spec = load_spec(joinpath(_SHOW_SPECS, "two_transmons.json"))
    θ = (E_J1=30.0, E_C1=1.2, n_g1=0.25, E_J2=25.0, E_C2=1.0, n_g2=0.0, g=0.3)
    q1 = Node([:phi_1 => ChargeBasis(10)]; keep=lowest(4), name="qubit 1")
    q2 = Node([:phi_2 => ChargeBasis(10)]; keep=lowest(3))
    root = Node([q1, q2]; keep=lowest(6))
    sys = materialize(root, spec, θ)
    @test sprint(show, MIME"text/plain"(), sys) == """
        System with 6 kept states on modes phi_1, phi_2
        node  keep=lowest(6)  12 states, 6 kept
        ├─ qubit 1  phi_1 ChargeBasis(10)  keep=lowest(4)  21 states, 4 kept
        └─ leaf  phi_2 ChargeBasis(10)  keep=lowest(3)  21 states, 3 kept"""
    @test sprint(show, sys) == "System(6 kept states; modes phi_1, phi_2)"

    # a name survives saving
    p = tempname() * ".jld2"
    save_system(p, sys)
    back = load_system(p)
    @test back.root.node.children[1].name == "qubit 1" && back.root.node.name === nothing
end

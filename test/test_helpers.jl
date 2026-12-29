@testset "kron_reference" begin
    A = ComplexF64[1 2; 3 4]; B = ComplexF64[0 1; 1 0]
    H = kron_reference([2, 2], [(1.0 + 0im, [(1, A)]), (2.0 + 0im, [(2, B)])])
    @test H ≈ kron(I(2), A) + 2 * kron(B, I(2))   # axis 1 fastest
end

@testset "circuit-quantization interface without PythonCall" begin
    @test_throws "load PythonCall" circuit_quantization()
    spec = load_spec(joinpath(@__DIR__, "fixtures", "transmon.json"))
    @test_throws "load PythonCall" record_json(spec; circuit=nothing)
    @test_throws "load PythonCall" save_record(joinpath(mktempdir(), "record.json"), spec; circuit=nothing)
    @test_throws "load PythonCall" load_record("{}")
end

# The core may name PythonCall in prose (the hint and the docstrings of src/pyinterface.jl), but no code under src/ may
# load or call it: only the extension does.
const PYTHON_CODE_USE = r"using\s+PythonCall|import\s+PythonCall|PythonCall\.|pyimport"

@testset "the core never mentions Python" begin
    src = joinpath(pkgdir(KronFreeCircuits), "src")
    files = [joinpath(root, f) for (root, _, fs) in walkdir(src) for f in fs if endswith(f, ".jl")]
    @test !isempty(files)
    for f in files
        m = match(PYTHON_CODE_USE, read(f, String))
        name = relpath(f, src)
        @test (name => (m === nothing ? nothing : m.match)) == (name => nothing)   # a failure names the file and the match
    end
    @test Base.get_extension(KronFreeCircuits, :KronFreeCircuitsPythonCallExt) === nothing
end

@testset "time evolution lives in its own module" begin
    names14 = (:qt_hamiltonian, :qt_operator, :qt_ket, :to_dressed, :drive_hamiltonian, :drive_liouvillian, :Frame, :to_lab,
               :evolve_states, :evolution_gradient, :top_population, :skipped_pulse_check, :average_gate_fidelity, :logical_channel)
    TE = KronFreeCircuits.TimeEvolution
    @test all(n -> Base.isexported(TE, n), names14)
    @test Set(names(TE)) == Set([names14..., :TonePulse, :WaveformPulse, :gate_loss, :optimize_pulse, :TimeEvolution])     # and no others
    @test !any(n -> isdefined(KronFreeCircuits, n), names14)
    @test Base.ispublic(KronFreeCircuits, :TimeEvolution)
end

@testset "the error for a name of TimeEvolution says how to get it" begin
    message(scope, name=:qt_ket) = sprint(showerror, UndefVarError(name, scope)); hint = "`using KronFreeCircuits.TimeEvolution`"
    user = Module(); Core.eval(user, :(using KronFreeCircuits))
    @test occursin("qt_ket is in the module KronFreeCircuits.TimeEvolution. Add $hint", sprint(showerror, try Core.eval(user, :(qt_ket(1))) catch e; e end))
    @test occursin(hint, message(KronFreeCircuits))                       # KronFreeCircuits.qt_ket
    named = Module(); redirect_stderr(() -> Core.eval(named, :(using KronFreeCircuits: qt_ket)), devnull)      # Julia warns too
    VERSION < v"1.12" || @test occursin(hint, message(named))
    @test !occursin("TimeEvolution", message(user, :qt_kets))
    @test !occursin("TimeEvolution", message(user, :_loss_value))        # in the module, but not an export
    @test !occursin("TimeEvolution", message(:local, :Frame)) && !occursin("TimeEvolution", message(:static_parameter, :Frame))
    @test !occursin("TimeEvolution", message(Module(), :Frame))          # a module that does not use the package
    @test !occursin("TimeEvolution", sprint(showerror, UndefVarError(:Frame)))
    # the module is there already, so the name is not defined for another reason, such as a second package with the same name
    Core.eval(user, :(using KronFreeCircuits.TimeEvolution)); @test !occursin(hint, message(user))
end

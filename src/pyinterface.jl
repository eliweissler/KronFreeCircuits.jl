# The circuit-quantization interface: stubs whose methods live in the PythonCall extension
# (ext/KronFreeCircuitsPythonCallExt.jl), so the core loads and runs without Python.

"""
    circuit_quantization()

Return the Python module `circuit_quantization`, imported once and cached.
Defined by the PythonCall extension. Load PythonCall to use the circuit-quantization interface.
The Python interpreter is the one PythonCall uses. Select it with the environment variables `JULIA_PYTHONCALL_EXE` and `JULIA_CONDAPKG_BACKEND=Null`.
"""
function circuit_quantization end

"""
    QuantizedCircuit{H}

A circuit quantized by circuit-quantization at fixed parameter values.
`handle` is the Python numeric Hamiltonian in the base frame, and `values` is the `NamedTuple` of parameter values used, as `Float64` in the circuit's parameter order.
`mode_names` names the retained modes in order, as the circuit-quantization spec of the circuit does.
The numeric Hamiltonian carries no names, so they are taken once, at construction, and every frame keeps them.
Constructed by the PythonCall extension, as `QuantizedCircuit(res; values)`.
"""
struct QuantizedCircuit{H}
    handle::H
    values::NamedTuple
    mode_names::Vector{Symbol}
end

"""
    record_json(spec::Spec; circuit, frame=nothing, values=nothing, metadata=(;), zero_rtol=1e-12, zero_atol=0.0,
                check=true) -> String

The record of a run that solved `spec`, as JSON text.
It is a kronfree-spec document whose spec fields are those of `spec`, written as [`spec_json`](@ref) writes them, so `parse_spec` of the text gives `spec` back coefficient for coefficient.
It also carries what rebuilds the run, and `circuit_quantization.load_record` can read it too.

Keywords
- `circuit` is the circuit-quantization `Result` the run started from.
- `frame` is the real square matrix `S` that takes `circuit` to the coordinates `φ = S φ′` of `spec`, under the rules of `Spec(circuit; frame)`.
- `values` are the parameter values in the frame of `circuit`, one for every parameter, as `QuantizedCircuit(circuit; values)` takes them.
  A spec of constants needs them.
  In a new frame the sector label `n_g{j}` of a compact mode is a new parameter, and the record gives it the transformed offset `S_ccᵀ n_g`, with `S_cc` the compact block of `S`.
- `zero_rtol` and `zero_atol` are the round-off zeroing tolerances `spec` was built with.
  They need circuit-quantization 0.1.0 or later.
- `metadata` is written under `_metadata` and must be JSON-serializable.
  It takes `nothing`, `Bool`s, integers, finite floats, strings, and vectors, tuples, `NamedTuple`s and `Dict`s of these.
- `check = true` rebuilds the spec from the other keywords, and a mismatch is an `ArgumentError` that names the first field that differs, with both values.
  `check = false` writes the record without comparing.

The check rebuilds `Spec(QuantizedCircuit(circuit; values), frame)` with `values` and `Spec(circuit; frame)` without, in both cases with the mode names of `spec` and the given tolerances.
The parameters, mode names and mode types must be the same.
Numbers must agree to a relative `1e-9`, so round-off passes against an exact zero, and so does an entry that another zeroing tolerance would have removed.
Symbolic coefficients are compared at one fixed sample point of the parameters, and one that cannot be evaluated there, such as the square root of a negative number, is an `ArgumentError`.
A spec built with `subs` that replaces parameters, or edited by hand, does not match its circuit and needs `check = false`.
A loop that writes many records can use `check = false` to save time.

A spec that circuit-quantization cannot read, such as one with `charge_cosines`, is an `ArgumentError` whatever `check` is.
This package's version and git commit are written under `_generator.kronfree`, the commit as `null` when it is not known.
Defined by the PythonCall extension. Load PythonCall to use the circuit-quantization interface.
"""
function record_json end

"""
    save_record(path::AbstractString, spec::Spec; circuit, frame=nothing, values=nothing, metadata=(;),
                zero_rtol=1e-12, zero_atol=0.0, check=true) -> path

Write [`record_json`](@ref) of `spec`, with the same keywords, to `path`, followed by a newline, and return `path`.
Nothing is written when `record_json` throws.
[`load_record`](@ref) reads the file back.
Defined by the PythonCall extension. Load PythonCall to use the circuit-quantization interface.
"""
function save_record end

"""
    load_record(source) -> (; result, spec, frame, values, zero_rtol, zero_atol)

Read a record written by [`save_record`](@ref) or [`record_json`](@ref).
`source` is JSON text when its first non-blank character is `{`, and otherwise the path of a file.
Write a path that begins with `{` as `./{...`.

- `spec` is the spec the run solved, as it was given to `record_json`.
- `result` is the symbolic `Result` that was passed as `circuit`, in its own frame.
- `frame` is the frame that was passed, a `Matrix{Float64}` or `nothing`.
- `values` are the parameter values that were passed, in the frame of `result`, a `NamedTuple` of `Float64` or `nothing`.
- `zero_rtol` and `zero_atol` are the round-off zeroing tolerances of the run.

`Spec(result; frame, zero_rtol, zero_atol)` is the symbolic spec of the run.
With `values`, `Spec(QuantizedCircuit(result; values), frame; zero_rtol, zero_atol)` rebuilds the spec of constants.
A record written with `check = false` may differ from both.
Nothing in the document is evaluated as code.
Numbers are read as JSON numbers, and expressions by circuit-quantization's parser.
Defined by the PythonCall extension. Load PythonCall to use the circuit-quantization interface.
"""
function load_record end

const _PYINTERFACE_HINT = "load PythonCall to use the circuit-quantization interface"

# Functions whose methods live in an extension, and the text that a MethodError on them adds to say how to load it.
const _EXTENSION_HINTS = (
    (:KronFreeCircuitsPythonCallExt, _PYINTERFACE_HINT, (circuit_quantization, record_json, save_record, load_record)),
    (:KronFreeCircuitsQuantumToolboxExt, TimeEvolution._QT_HINT,
     (TimeEvolution.qt_hamiltonian, TimeEvolution.qt_operator, TimeEvolution.qt_ket, TimeEvolution.to_dressed,
      TimeEvolution.drive_hamiltonian, TimeEvolution.drive_liouvillian, TimeEvolution.to_lab, TimeEvolution.evolve_states,
      TimeEvolution.evolution_gradient, TimeEvolution.top_population, TimeEvolution.skipped_pulse_check,
      TimeEvolution.logical_channel)),
    (:KronFreeCircuitsOptimizationExt, TimeEvolution._OPTIMIZE_HINT, (TimeEvolution.optimize_pulse,)),
    (:KronFreeCircuitsForwardDiffExt, TimeEvolution._FORWARDDIFF_HINT, (TimeEvolution._gate_cotangent, TimeEvolution._pull)))

# A MethodError on one of them while its extension is not loaded says how to load it.
function _extension_hint(io::IO, exc::MethodError, argtypes, kwargs)
    for (extension, hint, functions) in _EXTENSION_HINTS
        exc.f in functions && Base.get_extension(@__MODULE__, extension) === nothing && print(io, "\n", hint)
    end
    exc.f === TimeEvolution.to_lab && print(io, "\nto_lab takes a frame, a state and a time, as in to_lab(frame, ψ, t)")
end

# An UndefVarError on an export of TimeEvolution says how to get it, for code from before the names moved there. Only where the
# name was asked of this package, as in KronFreeCircuits.qt_ket, or in a module that has this package without TimeEvolution.
# Elsewhere it is another name.
function _moved_hint(io::IO, exc::UndefVarError)
    Base.isexported(TimeEvolution, exc.var) && isdefined(exc, :scope) && exc.scope isa Module || return
    asked = Base.binding_module(exc.scope, exc.var) === @__MODULE__
    asked || isdefined(exc.scope, :KronFreeCircuits) && !isdefined(exc.scope, :TimeEvolution) || return
    print(io, "\n$(exc.var) is in the module $TimeEvolution. Add `using $TimeEvolution`")
end

function __init__()
    Base.Experimental.register_error_hint(_extension_hint, MethodError)
    Base.Experimental.register_error_hint(_moved_hint, UndefVarError)
    TimeEvolution._REMINDED[] = false            # once per session, also when a precompile image baked the flag in
end

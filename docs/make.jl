# Build the documentation site: julia --project=docs docs/make.jl
# The examples run during the build, with the working directory set to the circuit-quantization-generated specs in
# test/fixtures/generated, so a page writes `load_spec("transmon.json")` as a user would.
using Documenter, KronFreeCircuits, KronFreeCircuits.TimeEvolution

DocMeta.setdocmeta!(KronFreeCircuits, :DocTestSetup, :(using KronFreeCircuits); recursive=true)

makedocs(;
    sitename="KronFreeCircuits.jl",
    modules=[KronFreeCircuits],
    authors="Eli Weissler",
    workdir=joinpath(pkgdir(KronFreeCircuits), "test", "fixtures", "generated"),
    checkdocs=:exports,
    doctest=false,
    format=Documenter.HTML(; prettyurls=get(ENV, "CI", nothing) == "true", edit_link="main",
                           size_threshold=400 * 1024, size_threshold_warn=200 * 1024),
    pages=[
        "Home" => "index.md",
        "Getting started" => "getting_started.md",
        "Manual" => [
            "Building circuits" => "manual/circuits.md",
            "Trees and truncation" => "manual/trees.md",
            "Solvers" => "manual/solvers.md",
            "Derivatives" => "manual/derivatives.md",
            "Wavefunctions" => "manual/wavefunctions.md",
            "Saving and loading" => "manual/saveload.md",
            "Real arithmetic" => "manual/real_arithmetic.md",
            "Time evolution with QuantumToolbox" => "manual/quantumtoolbox.md",
        ],
        "Examples" => [
            "Transmon charge dispersion" => "examples/transmon.md",
            "Fluxonium flux sweep" => "examples/fluxonium.md",
            "Qubit and resonator" => "examples/transmon_resonator.md",
            "Checking convergence" => "examples/convergence.md",
            "Two tunable transmons" => "examples/two_transmons_zz.md",
            "Tuning a circuit" => "examples/tuning_a_circuit.md",
            "A soft zero-pi qubit" => "examples/soft_zero_pi.md",
            "Two coupled soft zero-pi qubits" => "examples/two_zero_pi.md",
            "Time evolution of two transmons" => "examples/time_evolution.md",
            "Tuning a readout with gradients" => "examples/readout_gradient.md",
        ],
        "Limitations and pitfalls" => "limitations.md",
        "Extending" => "extending.md",
        "Experimental" => "experimental.md",
        "API reference" => ["Exported" => "api/exported.md", "Public and experimental" => "api/public.md"],
        "Development" => "development.md",
    ],
)

deploydocs(; repo="github.com/eliweissler/KronFreeCircuits.jl.git", devbranch="main", push_preview=false)

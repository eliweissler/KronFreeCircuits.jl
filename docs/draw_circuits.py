"""Draw the documentation's circuit figures with circuit-quantization's built-in drawer.

Each figure is drawn from the same Circuit that test/fixtures/generate_specs.py quantizes into
the spec the page loads, with node positions fixed by hand. The drawer boxes a junction with its
own capacitance, so the transmon figures split each junction's capacitance in half and draw one
half as a shunt capacitor Cs in parallel: the spec depends only on the total capacitance. The SVGs are committed under
docs/src/assets/circuits, so building the docs never runs Python.

Run from the repository root, only to redraw the committed files (the drawer needs
circuit-quantization's optional dependencies: pip install 'circuit-quantization[draw]'):

    python docs/draw_circuits.py
"""

import os
import sys
from pathlib import Path

# Reproducible SVGs: a fixed date and fixed element ids, so redrawing changes a file only when its figure changes.
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
import matplotlib  # noqa: E402

matplotlib.rcParams["svg.hashsalt"] = "kronfree-docs"

import circuit_quantization as cq
from circuit_quantization import Branch, Circuit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "test" / "fixtures"))
import generate_specs  # noqa: E402

OUT = ROOT / "docs" / "src" / "assets" / "circuits"


def shunted(circuit):
    """The same circuit with each junction J<k> drawn as J<k> in parallel with a capacitor Cs<k>, splitting its C in half."""
    branches = []
    for b in circuit.branches:
        if b.type == "J":
            branches += [Branch(b.name, b.tail, b.head, C=b.C / 2, EJ=b.EJ),
                         Branch("Cs" + b.name[1:], b.tail, b.head, C=b.C / 2)]
        else:
            branches.append(b)
    return Circuit(branches, ground=circuit.ground)


# Spec name -> (node positions, draw_circuit_diagram keywords, shunt the junctions?).
# The layouts are the ones shown on the documentation pages.
FIGURES = {
    "transmon": ({1: (0, 1), 0: (0, 0)}, dict(scale=2.5, spread=1.2), True),
    "two_transmons": ({1: (0, 1), 2: (3, 1)}, dict(scale=2.5, spread=1.2, grounds="below"), True),
    "transmon_resonator": ({1: (0, 1), 2: (3, 1)}, dict(scale=2.5, spread=1.2, grounds="below"), True),
    "soft_zero_pi": ({1: (0, 0), 2: (1, 1.7), 3: (2, 0), 4: (1, 0.7)}, dict(scale=3), False),
    # The layout of circuit-quantization's coupled zero-pi example (docs/examples/coupled_zero_pi.ipynb).
    "two_soft_zero_pi": ({1: (-1, 1), 2: (-1, 0), 3: (-2, 0), 4: (-2, 1), 5: (1, 1), 6: (1, 0), 7: (2, 0), 8: (2, 1),
                          9: (0, -0.6), 10: (0, 1.6)},
                         dict(grounds="radial", label=False,
                              element_positions={name: 0.3 for name in ("C1a", "C1b", "C2a", "C2b")},
                              flux_labels={r"$\Phi_{L1b}$": (-1.68, 0.5), r"$\Phi_{L2b}$": (1.68, 0.5)}),
                         False),
}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (layout, keywords, shunt) in FIGURES.items():
        circuit = generate_specs.BUILDERS[name]().res.circuit
        drawing = cq.draw_circuit_diagram(shunted(circuit) if shunt else circuit, layout=layout, **keywords)
        drawing.save(str(OUT / f"{name}.svg"), transparent=False)   # white, so it reads on the dark themes
        print(f"wrote {name}.svg")

"""Draw the documentation's circuit figures with circuit-quantization's built-in drawer.

Each figure is drawn from the same Circuit that test/fixtures/generate_specs.py quantizes into
the spec the page loads, with node positions fixed by hand. The SVGs are committed under
docs/src/assets/circuits, so building the docs never runs Python.

Run from the repository root, only to redraw the committed files (the drawer needs
circuit-quantization's optional dependencies: pip install 'circuit-quantization[draw]'):

    python docs/draw_circuits.py
"""

import sys
from pathlib import Path

import circuit_quantization as cq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "test" / "fixtures"))
import generate_specs  # noqa: E402

OUT = ROOT / "docs" / "src" / "assets" / "circuits"

# Spec name -> (node positions, scale). The layouts are the ones shown on the documentation pages.
FIGURES = {
    "transmon": ({1: (0, 1), 0: (0, 0)}, 2.5),
    "two_transmons": ({1: (0, 1), 2: (3, 1), 0: (1.5, -0.2)}, 2.5),
    "soft_zero_pi": ({1: (0, 0), 2: (1, 1.7), 3: (2, 0), 4: (1, 0.7)}, 3),
}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (layout, scale) in FIGURES.items():
        circuit = generate_specs.BUILDERS[name]().res.circuit
        drawing = cq.draw_circuit_diagram(circuit, layout=layout, scale=scale)
        drawing.save(str(OUT / f"{name}.svg"), transparent=False)   # white, so it reads on the dark themes
        print(f"wrote {name}.svg")

# How much to shear a frame mode onto a junction: a rule of thumb (2026-11-12)

Question: in the frames x_f = y_f + a x_J of `../circuit.jl` (`sheared_coordinates`), which keep every junction cosine
single-mode, how much of the full shear a* = −E_L[f,f]⁻¹ E_L[f,J] should a harmonic frame mode f take, given what the
linearized circuit shows? Everything below is on ewdesktop, CPU; energies in GHz.

## Result

**Rule.** Shear frame mode f onto junction J by the fraction

    s* = Ω_f / (Ω_f + ω_J)          of the full shear a*_fJ = −E_L[f,J] / E_L[f,f],

where Ω_f = √(8 E_C[f] E_L[f,f]) and ω_J is the frequency at which the junction phase x_J moves. Full shear is the
limit Ω_f ≫ ω_J, no shear the limit Ω_f ≪ ω_J, half at resonance. The shear only matters when the tree truncates
between f and J: if they share a node that is solved in the untruncated product of its children, any shear between
them is a change of basis inside that node and changes nothing.

"The frequency at which x_J moves" is, for a junction whose phase sits in one well, the well frequency
ω_J = √(8 E_C[J] (E_L^Schur[J,J] + E_J cos φ_min)). For a junction whose low states spread over several wells (the
fluxonia at half flux) it is far below the well frequency, because the phase fluctuation is carried by the slow
inter-well transition. The general formula, of which the line above is the harmonic case, uses two moments of the
junction leaf's ground state:

    s* = (1 + r₁) / (1 + 2 r₁ + r₂²),    r₁ = ω₁/Ω_f,  r₂ = ω₂/Ω_f,
    ω₁ = 4 E_C[J] / ⟨δx_J²⟩,            ω₂ = 8 E_C[J] √(⟨n_J²⟩ / ⟨δx_J²⟩).

(Equivalently s* = Ω_f / (Ω_f + ω_eff) with ω_eff = (ω₁ + ω₂²/Ω_f) / (1 + ω₁/Ω_f).) A harmonic junction has
ω₁ = ω₂ = ω_J. A symmetric double well with minima at ±φ_w and well frequency ω_p has ⟨δx²⟩ ≈ φ_w² + 4E_C/ω_p and
⟨n²⟩ ≈ ω_p/16E_C, so ω₁ ≈ 4E_C/φ_w² and ω₂ ≈ √(ω₁ ω_p): both read off the classical potential.

For this circuit:

| pair | Ω_f | ω_J used | s* predicted | observed optimum |
|---|---|---|---|---|
| f3 → q (fluxonium, half flux) | 14.56 | ω₁ 0.32, ω₂ 1.35 (ω_eff 0.44) | **0.971** | 0.970, 0.971, 0.974 (binary tree, three sizes); 0.973, 0.974 (tree-aware optima) |
| f2 → q | 4.84 | same | 0.88 | not resolvable (coupling 0.03 GHz) |
| f1 → c (coupler) | 3.18 (3.24 at s*) | well frequency 7.0–9.6 over Φ_c | **0.26–0.31** (0.28 at Φ_c = 0.3) | 0.34–0.36 (junction-pair tree, Φ_c = 0.3) |

How well it held up, in one paragraph: the f3 prediction is exact to the resolution of the scans. For f1 the rule
puts the optimum at 0.28 where the tree has it at 0.35, and its qualitative content is right and was not known before:
the best frame for the soft mode is neither "none" nor "full" but about a third, which is 3 to 8 times more accurate
than no shear and 30 to 150 times more accurate than the full shear in the tree where c and f1 are split. The rule
also reproduces the shears found by the product-energy optimization (which uses the well frequency for the fluxonia,
since the mean field localizes them) to within 6 %. It does not predict the tree-aware optimum's shear of f1 onto q1,
which has no direct coupling to act on (section 5).

## 1. Derivation

**Setting and assumptions.** One junction coordinate x (any single-coordinate potential V(x), here
½E_L x² − E_J cos(x + θ)) and one harmonic frame mode f:

    H = 4E_C n² + V(x) + 4E_Cf n_f² + ½E_Lf f² + g x f.

(A1) E_C has no junction–frame entries and E_L[F,F] is diagonal, as in `circuit.jl`; then every (f, J) pair of the
full circuit has this form and the pairs add. (A2) The coupling is treated to first order in the states (second order
in the energies). (A3) In the low-energy states of interest the frame mode is in its ground state.

**Step 1: the sheared Hamiltonian (exact).** With f = y + a x, a = −s g/E_Lf (s is the fraction of the full shear),
the momenta become n → n − a n_y, n_f = n_y, and

    H = [4E_C n² + V(x) − (2s − s²)(g²/2E_Lf) x²] + [4E_Cf′ n_y² + ½E_Lf y²] + (1 − s) g x y + 8E_C s (g/E_Lf) n n_y,
    E_Cf′ = E_Cf + a² E_C.

The first bracket is the junction leaf H_J (its inductance moves toward the Schur complement as s → 1), the second
the frame leaf with Ω = √(8E_Cf′E_Lf) and zero-point spread σ = (2E_Cf′/E_Lf)^¼. (`shear_checks.py`, check 1.)

**Step 2: the coupling in the junction's eigenbasis (exact).** With y = σ(b + b†), n_y = i(b† − b)/2σ and
2σ²E_Lf = Ω, the coupling is H_c = b† O + b O† with

    O = g σ [(1 − s) x + i s (8E_C/Ω) n].

Because V depends on x only, [H_J, x] = −8i E_C n, so between eigenstates of the junction leaf,
⟨m| i 8E_C n |k⟩ = −ω_mk x_mk with ω_mk = E_m − E_k, and

    ⟨m| O |k⟩ = g σ x_mk [(1 − s) − s ω_mk/Ω].                                                        (1)

This is the whole mechanism. The inductive coupling acts on a junction transition with weight 1; the charge coupling
that the shear creates acts with weight ω_mk/Ω and, when the junction goes up while the frame goes up, with the
opposite sign. A full shear therefore multiplies every junction–frame matrix element by ω_mk/Ω: it is a high-pass
filter on the junction's transitions. It removes the coupling of transitions slower than the frame mode and amplifies
that of faster ones. (Identity checked on the grid eigenstates to 2·10⁻¹² GHz, and the f-sum rule
Σ_m ω_mk |x_mk|² = 4E_C to all printed digits, in `shear_toy.py`.)

**Step 3: harmonic junction (exact).** If the junction leaf is an oscillator of frequency ω (operators a, a†), (1)
gives

    H_c = g σ_x σ { [(1 − s) − s ω/Ω] (a†b† + a b) + [(1 − s) + s ω/Ω] (a†b + a b†) },

so s = Ω/(Ω + ω) removes the pair-creation term exactly. What is left is the excitation-conserving exchange with
coefficient g σ_x σ · 2ω/(Ω + ω), which does not touch the product vacuum. No shear leaves both terms at g σ_x σ, the
full shear leaves both at g σ_x σ · ω/Ω. (Check 2.) ω and Ω here are those of the sheared frame, so s* is found by
iterating; for the pairs of this circuit the iteration moves it by under 0.01.

**Step 4: general junction (approximation).** By (A3) and (1), the weight that H_c moves from the low state |k, 0_f⟩
into the sector with one frame quantum is

    ‖P₁ H_c |k, 0⟩‖² = g²σ² Σ_m |x_mk|² [(1 − s) − s ω_mk/Ω]² = g²σ² [(1 − s)² X − 2s(1 − s) c + s² P],     (2)
    X = ⟨δx²⟩_k,   c = 4E_C/Ω,   P = (8E_C/Ω)² ⟨n²⟩_k,

using the f-sum rule for the cross term, which makes c independent of the state. (The m = k term, a static force
⟨x⟩ on the frame mode, is left out of X: it displaces the mode and does not depend on the junction's dynamics.)
When the tree cuts between J and f and cannot keep the product states with a frame quantum, the second-order error of
level k is (2) with each term divided by its denominator ω_mk + Ω. Taking the denominators as equal (valid to relative
order ω/Ω of the transitions that carry the weight; this is the approximation) the error is minimized where (2) is:

    s* = (X + c) / (X + 2c + P),      residual  g²σ² (X P − c²)/(X + 2c + P)                            (3)

(check 3), which is the formula in "Result" with r₁ = c/X and r₂² = P/X. For a harmonic junction c = rX, P = r²X and
(3) reduces to step 3 with zero residual; for any junction XP ≥ c² (Cauchy–Schwarz), so the residual is the junction's
anharmonicity.

**What sets ω_J.** (3) weights the junction's transitions by |x_mk|². For a fluxonium at half flux that weight is
almost all on the 0–1 transition (13 MHz in the leaf) and the leading correction comes from the plasmons through
⟨n²⟩, so ω_eff ≈ ω₁ + ω₂²/Ω ≈ 0.44 GHz against a well frequency of 6.5 GHz: the mode is 33 times stiffer than the
junction's motion, not 2.2 times.

**Which truncation.** (2) is the right weight when the truncation removes frame quanta (the frame-cut regime, what
one wants for a stiff mode). If the frame mode's states are all kept and the junction's are cut, the transitions that
reach the discarded space are the junction's fast ones, and (1) then favours a smaller s: s = Ω/(Ω + ω) at the ω of
those transitions. The toy shows both regimes. If the frame mode is frozen out altogether (one level kept) the
coupling terms vanish and only the leaf Hamiltonians matter: then s = 1 is optimal, which is the adiabatic
(Born–Oppenheimer) statement and the "full shear" intuition.

**Several junctions and frame modes.** Under (A1), with x_F = y_F + A x_J and G = E_L[F,J] + E_L[F,F] A,
⟨m|O_f|k⟩ for a transition of junction J is σ_f x^J_mk (G_fJ + A_fJ E_L[f,f] ω_mk/Ω_f), entry by entry, so the rule
applies to each entry: A_fJ = s*_fJ a*_fJ. Two side effects of the shear are not in the rule: each frame mode's
couplings to other coordinates are copied onto the junction with factor A_fJ (the junction–junction terms of the Schur
complement, e.g. −0.059 x_q1 x_q2 from f3), and E_C[F,F] gains A E_C[J,J] Aᵀ.

## 2. The rule, operationally

1. For each frame mode f and junction J with E_L[f,J] ≠ 0 that the tree separates by a truncation, compute Ω_f and
   ω_J (well frequency if the leaf's low states sit in one well; ω₁, ω₂ from the leaf's ⟨δx²⟩, ⟨n²⟩ or from φ_w, ω_p
   otherwise) and shear by s* = Ω_f/(Ω_f + ω_eff).
2. A mode at least ~10 times stiffer than ω_eff: full shear is within 10 % of optimal in fraction and the error is
   flat there; use it. A mode softer than the junction (Ω_f < ω_J): s* < ½; either keep it in the junction's node
   (then the shear is immaterial, so apply none and keep the term list short) or shear by s*, never fully.
3. By (2), the full shear changes the error from that coupling by the factor P/X = (ω₂/Ω_f)² relative to none
   ((ω_J/Ω_f)² for a single well): a gain when the mode is stiffer than the junction's motion, a loss by the same
   measure when it is softer.

## 3. Toy model (`shear_toy.py`, log `shear_toy.log`)

One junction plus one oscillator, E_Cf = 0.3874, g = 0.25 √(E_L E_Lf) (the circuit has 0.26 for f1–c and 0.19 for
f3–q), E_Lf scanned from 0.5 to 150. "Tree": keep k_J eigenstates of the junction leaf and k_f Fock levels of the
frame leaf, solve their product; worst error of the transitions among the lowest six levels against a converged
solve (which agrees between s = 0 and s = 1 to 10⁻⁶ GHz). The best s is found on a grid of 0.01.

Coupler-like junction (E_C 0.775, E_L 12.11, E_J 3.5, Φ_c = 0.3; one well, ω_well ≈ 8.4–8.6):

| E_Lf | Ω | s* (3) | Ω/(Ω+ω_well) | best s: (40,1) | (40,2) | (40,3) | (10,4) | (4,20) | (8,20) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.80 | 0.175 | 0.174 | 1.00 | 0.87 | 0.35 | 0.59 | 0.11 | 0.03 |
| 3.27 | 3.24 | 0.277 | 0.276 | 1.00 | 0.86 | 0.40 | 0.31 | 0.27 | 0.07 |
| 7.56 | 4.91 | 0.368 | 0.366 | 1.00 | 0.72 | 0.61 | 0.40 | 0.35 | 0.15 |
| 20 | 7.94 | 0.487 | 0.485 | 1.00 | 0.79 | 0.53 | 0.52 | 0.47 | 0.17 |
| 68.4 | 14.63 | 0.637 | 0.635 | 1.00 | 0.85 | 0.67 | 0.65 | 0.64 | 0.41 |
| 150 | 21.62 | 0.722 | 0.720 | 1.00 | 0.89 | 0.74 | 0.73 | 0.72 | 0.48 |

Error (MHz) of the (k_J, k_f) = (10, 4) tree at s = 0, 1, the rule's s*, and the best s:

| E_Lf | s = 0 | s = 1 | s* | best |
|---|---|---|---|---|
| 3.27 | 237 | 996 | 46.5 | 45 |
| 7.56 | 273 | 512 | 31.9 | 30.3 |
| 20 | 6.15 | 3.78 | 0.0162 | 0.0050 |
| 68.4 | 1.77 | 0.045 | 0.00019 | 0.00019 |
| 150 | 0.76 | 0.0020 | 0.000011 | 0.000005 |

For a single-well junction the rule's partial shear is the optimum to within a few hundredths over the whole range
once the frame keeps three or more levels and the junction is not cut hard, and the gain over the full shear is two
orders of magnitude even for a mode 1.7 times stiffer than the junction (E_Lf = 68.4). A mode softer than the junction
(E_Lf = 3.27, the f1–c case) is made four times worse by the full shear and five times better by s* = 0.28.
The columns (40,1) and (40,2) show the frozen-frame limit (s = 1) and the approach to it; (4,20) and (8,20) the
junction-cut regime, with smaller optimal s.

Fluxonium-like junction (E_C 0.553, E_L 1.635, E_J 8.98, half flux; ω₁ = 0.32, ω₂ = 1.35, ω_well = 6.49):

| E_Lf | Ω | s* (3) | Ω/(Ω+ω_well) | best s: (40,1) | (40,2) | (40,3) | (10,4) | (4,20) | (8,20) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.81 | 0.617 | 0.218 | 1.00 | 0.08 | 0.85 | 0.75 | 0.09 | 0.00 |
| 3.27 | 3.23 | 0.801 | 0.332 | 1.00 | 0.91 | 0.83 | 0.69 | 0.42 | 0.24 |
| 7.56 | 4.88 | 0.883 | 0.429 | 1.00 | 0.94 | 0.87 | 0.69 | 0.48 | 0.31 |
| 20 | 7.90 | 0.938 | 0.549 | 1.00 | 0.96 | 0.91 | 0.68 | 0.52 | 0.28 |
| 68.4 | 14.57 | 0.971 | 0.692 | 1.00 | 0.97 | 0.95 | 0.46 | −0.06 | 0.63 |
| 150 | 21.57 | 0.982 | 0.769 | 1.00 | 0.97 | 0.96 | 0.55 | −0.12 | 0.70 |

In the frame-cut column (40,3) the sum-rule value is right to 0.03 for Ω ≥ 3, and (40,2) lies between it and 1; the
well-frequency value is far off: for a multi-well junction ω_J is not the well frequency. The gain of s* over s = 1 is small here
(error 0.45 against 0.80 MHz at E_Lf = 3.27, 1.86·10⁻⁵ against 2.16·10⁻⁵ at 68.4) because s* is close to 1; against
s = 0 it is a factor 10²–10⁴. When the junction is cut to 10 or fewer states the optimum is lower and scattered
(0.5–0.7, or erratic), and in the stiffest rows with (10,4) the full shear is no better than none (0.017 against 0.012
MHz at E_Lf = 68.4): there the error is the junction truncation itself, on which the charge coupling of the sheared
frame acts more strongly (weight ω_mk/Ω on the fast transitions). The rule does not cover that regime beyond its sign.

## 4. The circuit: shear-fraction scans (`shear_scan.jl`)

Frames x_f = y_f + Σ_J s_fJ a*_fJ x_J, no mixing among the frame modes. Rule inputs and predictions are printed by
`shear_predict.py` (log `shear_predict.log`), from the matrices written by `shear_dump.jl`.

### 4a. Binary tree, benchmark settings (k1 40/20, k2 60), log `shear_scan_binary.log`

Worst transition error among the lowest eight levels over the six fluxes against the converged reference
("reference: flat local, kc 80" of `results/cpu-ladder-20261111-1916`), kHz; f2 fully sheared, f1 not:

| s_f3 | kM 60 | kM 120 | kM 240 |
|---|---|---|---|
| 0 | 9 814 | 1 046 | 252.3 |
| 0.25 | 8 137 | 592 | 125.0 |
| 0.5 | 6 927 | 315 | 49.9 |
| 0.75 | 6 203 | 191 | 12.3 |
| 0.9 | 6 009 | 176.2 | 3.98 |
| 0.95 | 5 985 | 174.5 | 3.92 |
| 1 | 5 981 | 174.4 | 3.93 |
| 1.05 | 5 998 | 175.9 | 3.99 |
| 1.1 | 6 035 | 178.9 | 5.73 |
| 1.25 | 6 267 | 197.9 | 18.2 |

The error falls monotonically to a flat minimum at 0.95–1.0 and rises beyond; near the minimum it is hidden under the
floor that other couplings set at each kM (3.9 kHz at kM 240). The rows s = 0 and 1 reproduce the frame_opt README
(252, 3.9). Above the floor the shape follows (2): the excess over the floor relative to s = 0 at kM 240 is 0.49,
0.19, 0.034, 0.058 at s = 0.25, 0.5, 0.75, 1.25, against 0.55, 0.24, 0.052, 0.083 from (2) above its own minimum, with
X = 6.92, c = 0.152, P = 0.060 (same ordering and curvature; the measured excess is 10–35 % lower, and a
worst-transition error need not add to a floor).

To locate the minimum under the floor, the same tree was scored by the sum of its lowest eight levels at Φ_c = 0.3,
which is an upper bound of the exact sum (Ky Fan) and smooth in s (log `shear_scan_variational.log`, and
`shear_scan_jpair.log` for the small tree; root tolerance 10⁻⁸). Sum above its minimum, kHz, f3 sheared onto q2 by s:

| s | k2 30, kM 60 | k2 60, kM 120 | k2 60, kM 240 |
|---|---|---|---|
| 0.90 | 367 | 12.27 | 1.376 |
| 0.925 | 161 | 4.91 | 0.560 |
| 0.95 | 38.6 | 0.94 | 0.106 |
| 0.975 | 0 | 0 | 0 |
| 1.00 | 45.0 | 1.98 | 0.240 |
| 1.025 | 174 | 7.04 | 0.831 |
| minimum (parabola) | **0.974** | **0.971** | **0.970** |

Prediction: 0.971 (from the leaf's moments; 0.972 from φ_w = 2.66 and ω_p = 6.49 alone). The well-frequency version
would give 0.69, where the error at kM 240 is about 20 kHz (interpolated between the rows 0.5 and 0.75) instead of 3.9.

Which entries matter (same log):

- f3 onto q2 alone reproduces the whole f3 column above to every digit, and f3 onto q1 alone (s from 0 to 1.1) leaves
  the error at 5 981.30 / 174.36 / 3.93 to every digit. q1 and f3 share a pair node whose 1D leaves are not
  effectively truncated, so the shear between them is a unitary inside that node. Only the entry that crosses a
  truncating cut (the root cut M | (q2, f2)) matters.
- For the same reason shearing f1 onto c (s = 0.25 to 1) changes nothing in the binary tree (174.36 → 174.32 at
  s = 1): c and f1 share a pair.
- f2: s_f2 = 0, 0.5, 1, 1.5 give 5 982.3, 5 981.4, 5 981.3, 5 982.0 at kM 60 and 3.93 at kM 240 throughout. Its
  coupling to the fluxonia is 0.03 GHz at the zero-point scale and the Ky Fan sum moves by under 0.2 kHz over the
  scan, below the solver tolerance. The prediction (0.88) is untested.

### 4b. Junction-pair tree: the soft mode f1 against the coupler (logs `shear_scan_jpair.log`, `shear_scan_jpair40.log`)

The archive's tree with leaves (q1, c), (q2, f3), (f1, f2) keeping k states each, in which the c–f1 coupling crosses
a leaf boundary; f2, f3 fully sheared, f1 sheared onto c by s. Worst transition error (kHz) as above, and the Ky Fan
sum at Φ_c = 0.3 above its minimum (kHz):

| s_f1 | error, k 30 | error, k 40 | sum, k 30 | sum, k 40 |
|---|---|---|---|---|
| 0 | 297 | 16.6 | 305 | 13.7 |
| 0.1 | 193 | 8.9 | 145 | 5.8 |
| 0.2 | 129 | 4.7 | 51.5 | 1.8 |
| 0.25 | 108 | 3.4 | 22.5 | 0.66 |
| 0.3 | 93 | 2.6 | 3.9 | 0 |
| 0.4 | 81 | 2.2 | 0 | 0.19 |
| 0.5 | 101 | 3.6 | 61 | 3.8 |
| 0.75 | 557 | 41 | 1 128 | 85 |
| 1 | 2 979 | 338 | 7 789 | 827 |
| minimum (parabola) | | | 0.36 | 0.34 |

The end rows reproduce the archive (0.30 MHz unsheared, 2.98 MHz fully sheared at k = 30). Prediction: s* = 0.28 at
Φ_c = 0.3 and 0.26–0.31 over the fluxes, since the coupler's well frequency runs from 9.6 (Φ_c = 0) to 7.0 (0.5)
against Ω_f1 = 3.2. The optimum is at 0.34–0.36 at Φ_c = 0.3 and at 0.3–0.4 over the fluxes: the rule is 0.07 low, and
at the rule's value the error is 93 against the best 81 (k 30) and 2.6 against 2.2 (k 40). The toy's coupler rows at
E_Lf = 3.27 show the same spread (0.27–0.40 depending on the truncation).

## 5. Does the rule explain the earlier findings?

**The archive's f1 result: yes.** By (1) the full shear multiplies the c–f1 coupling by ω_c/Ω_f1′ ≈ 8.37/3.90 = 2.15
(Ω_f1 rises from 3.18 to 3.90 under the full shear because E_C[f1] gains a*² E_C[c]); the zero-point couplings of
the harmonic diagonals give 0.682 → 1.649, ratio 2.4. Error scales as the coupling squared and more, hence 0.30 →
2.98 MHz. The rule says not to shear f1 fully, and section 4b shows that a third of the shear is better than none.

A correction to the archive README's numbers: its sheared (charge) couplings are half of 8 E_C′[J,f]/(4σ_Jσ_f), the
coefficient that `hamiltonian_terms` puts on n_J n_f times the two zero-point charges. With the same definition as its
inductive values (0.59, 0.035, 0.68) the charge values are 0.108, 0.019 and 1.65 GHz, not 0.054, 0.0095 and 0.82.
The ratios charge/inductive are then 0.183, 0.551 and 2.42, equal to ω_J/Ω_f of the harmonic diagonals (0.181, 0.546,
2.15), as (1) requires. The README's conclusion is unchanged, but "0.59 → 0.054" overstates the harmonic-scale
reduction by two; with the fluxonium's true matrix elements the root-mean-square coupling (2) goes from 1.72 to 0.159
GHz (0.151 at s*), a factor 11.

**The benchmark's choice (f2, f3 full, f1 none): yes.** f3 is 33 times stiffer than the fluxonium's phase motion,
s* = 0.97 and the error is flat between 0.95 and 1; f1 shares a pair with c, so its shear is immaterial there.

**The tree-aware optimum (`optimum_tree.json`), entry by entry** (full shear f3: −0.02926 per fluxonium, f2: −0.00888):

| entry | optimum, two starts | fraction of a* | rule | verdict |
|---|---|---|---|---|
| f3 → q2 (root cut) | −0.02846, −0.02851 | 0.973, 0.974 | 0.971 | explained |
| f3 → q1 (same pair) | −0.0189, −0.0015 | 0.65, 0.05 | immaterial | explained: flat direction, the two starts disagree |
| f2 → q2 (same pair) | −0.0102, −0.0340 | 1.2, 3.8 | immaterial | explained: flat direction |
| f2 → q1 (root cut) | −0.0119, −0.0005 | 1.3, 0.05 | 0.88 | not determined by the data (coupling 0.03 GHz) |
| f1 → c (same pair) | −0.012, +0.003 (a* = 0.5) | ≈ 0 | immaterial | explained |
| f1 → q1 (pair cut inside M) | +0.188, +0.154 | a* = 0 | 0 | **not explained** |
| f1–f2 mixing (R), 0.16–0.28 | | | outside the rule | not addressed |

The f1 → q1 shear has no direct inductive coupling to remove, so the pair rule gives zero. What it acts on is the
junction–junction term 0.817 x_c x_q1: shearing f1 onto q1 by a changes it to (0.817 − 1.635a) x_c x_q1 and adds
3.27a x_q1 y_f1 and a charge term, i.e. it moves part of q1's coupling from the coupler-like 8.7 GHz normal mode of
the pair (c, f1) to its soft 3.1 GHz mode. Scanned alone, this entry has its optimum at a ≈ 0.30 in the small tree of
the optimization (k2 30, kM 60: the Ky Fan sum falls by 330 kHz) and is worth under 1 kHz at k2 = 60 (worst error
3.93 → 3.71 kHz at kM 240 for a = 0.17): it is a unitary inside M and acts only through the pair truncation k2.
Two estimates in the spirit of the rule (`shear_predict.py`, harmonic pair (c, f1)): minimizing the weight (2) that
q1's coupling moves out of the pair's ground state gives a = 0.04–0.07, the right sign and three to four times too
small; asking that q1's coupling to the coupler-like mode alone vanish gives a = 0.26 (for q1's plasmon) to 0.43 (for
its slow transition), which brackets the 0.30 of the scan. The second is after the fact; a rule for this entry would
need the weights of the discarded states of the pair, which (2) does not have.

**The product-energy optimum (`optimum.json`, `optimum_normalized.json`): yes, with the well frequency.** All four
runs of experiment 0 end at the same shear: f3 → q −0.0209 (0.714 of a*), f2 → q −0.0040 (0.45), f1 → c 0.134 (0.27).
The rule with the well frequency ω_p = 6.49 for the fluxonia gives 0.692, 0.427 and 0.28. This is step 3: the product
state is the exact ground state once the pair-creation term is gone, and the mean field localizes each fluxonium in
one well, where it is a 6.5 GHz oscillator. That is also one concrete reason the product optimum is the wrong frame
for the tree, besides the frame-mode mixing the frame_opt README identifies: the tree's fluxonium leaves keep both
wells, for which the right fraction is 0.97, and at s_f3 = 0.75 the binary tree's error at kM 240 is 12 kHz instead
of 3.9.

## 6. What the rule does not cover

- Shears with no direct coupling to act on (f1 → q1 above), and mixing among the frame modes (R). Both trade
  junction–junction or frame–frame couplings across particular cuts and depend on the tree.
- The junction-cut regime (frame states all kept, junction states truncated hard): the optimum is below s* and the
  rule gives only the direction.
- Second-order accuracy only: one frame quantum, equal energy denominators, frame mode in its ground state. For a
  frame mode that is thermally or coherently occupied in the states of interest, the lowering term has weight
  (1 − s) + sω/Ω and pulls the optimum up toward 1.
- Flux dependence: for the coupler ω_J moves with Φ_c (s* 0.26 → 0.31); one frame for the whole sweep is a compromise.
- Tested on one circuit and two trees; the f2 prediction (0.88) could not be tested, and the soft-mode prediction is
  0.07 below the measured optimum.
- Cost: a partial shear keeps both the inductive and the charge term, so a node that holds both carries one more
  coupling term per (f, J) pair than with s = 0 or 1.

## 7. Files

| file | what |
|---|---|
| `shear_checks.py` | SymPy checks of steps 1, 3, 4 |
| `shear_toy.py`, `shear_toy.log` | toy model, section 3 (about 5 min) |
| `shear_dump.jl`, `shear_matrices.json` | local E_C, E_L, the full shear and the saved optima |
| `shear_predict.py`, `shear_predict.log` | rule inputs and predictions for the circuit, zero-point couplings, f1 → q1 estimates |
| `shear_scan.jl` | scans; stages `binary` (15 min), `variational` (5 min), `small jpair` (5 min), `jpair40` (4 min) |
| `shear_scan_binary.log`, `shear_scan_variational.log`, `shear_scan_jpair.log`, `shear_scan_jpair40.log` | their output |

Julia: `$HOME/.juliaup/bin/julia --gcthreads=1 -t 8 --project=bench/hensel_two_fluxonia/frame_opt
bench/hensel_two_fluxonia/frame_opt/shear_scan.jl <stages>` from the worktree root. Python: the scripts need numpy and
sympy, which the system `python3` lacks; they were run with `~/anaconda3/envs/cq-z4/bin/python`.
